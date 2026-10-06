"""Build a Qlib-format US equity dataset from yfinance.

Deliberately bypasses Qlib's own `scripts/data_collector/yahoo/collector.py`.
That collector calls `get_us_stock_symbols()`, which pulls from akshare
(Eastmoney) across 897 paginated requests -- measured at 631 seconds just to
list symbols -- and Eastmoney geo-blocks the Azure IP ranges GitHub Actions
runs on. Both problems disappear if the universe is a known list instead of a
discovered one.

The downstream format is unchanged, so `dump_bin.py` and everything above it
in Qlib work exactly as documented.

Pipeline:
    1. Resolve the universe (S&P 500 constituents, or every listed common
       stock trimmed to the most liquid N)
    2. Batch-download OHLCV via yfinance (threaded, ~1 min for 500 names)
    3. Write per-symbol CSVs in the layout dump_bin.py expects
    4. Write instruments/<market>.txt, which Qlib has no prebuilt equivalent of
    5. Invoke dump_bin.py to produce the binary store

Usage:
    python us_qlib_data.py --steps all
    python us_qlib_data.py --steps all --universe broad --top-n 3000
    python us_qlib_data.py --steps fetch --start 2015-01-01
    python us_qlib_data.py --steps dump
    python us_qlib_data.py --steps verify

Two universes:
    sp500  ~500 index constituents. Small cross-section: on a given day the
           top decile is 50 names, so the ranking is noisy.
    broad  every listed common stock, ranked by median dollar volume and cut
           to --top-n. Approximates Russell 3000, whose exact membership is a
           licensed product with no dependable free source.
"""

from __future__ import annotations

import argparse
import io
import logging
import os
import shutil
import subprocess
import sys
from datetime import date, datetime
from pathlib import Path

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s %(levelname)-7s %(message)s"
)
logger = logging.getLogger("us_qlib_data")

# ── Paths ─────────────────────────────────────────────────────────────────────

QLIB_ROOT = Path(
    os.environ.get("QLIB_US_ROOT", Path.home() / ".qlib" / "qlib_data" / "us_data")
)
SOURCE_ROOT = Path(
    os.environ.get("QLIB_US_SOURCE", Path.home() / ".qlib" / "stock_data" / "us_source")
)

# Where dump_bin.py lives once qlib is installed. It ships in the sdist under
# scripts/, not inside the importable package, so it is fetched separately.
DUMP_BIN = Path(__file__).parent / "scripts" / "dump_bin.py"
DUMP_BIN_URL = (
    "https://raw.githubusercontent.com/microsoft/qlib/main/scripts/dump_bin.py"
)

DEFAULT_START = "2015-01-01"

# Benchmark ETFs, downloaded alongside the constituents but kept out of the
# tradable universe.
#
# Relative-to-market features (beta, residual volatility) reference the
# benchmark through Qlib's ChangeInstrument, which resolves against whatever
# is in the binary store. If SPY is absent the expression still compiles and
# silently returns NaN for every row -- a whole feature block quietly missing
# rather than an error. So they are downloaded here, and excluded from
# instruments/sp500.txt so no model can try to rank them.
BENCHMARKS: list[tuple[str, str]] = [
    ("SPY", "SPDR S&P 500 ETF"),
    ("QQQ", "Invesco QQQ Trust"),
    ("IWM", "iShares Russell 2000 ETF"),
]

UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/124.0 Safari/537.36"
)


# ── Universe ──────────────────────────────────────────────────────────────────

def fetch_sp500_constituents() -> list[tuple[str, str]]:
    """Return [(ticker, company name)] for the current S&P 500.

    Qlib ships instrument files for CSI300/CSI500 but nothing equivalent for
    US indices, so the membership list has to come from outside Qlib.

    Primary source is a version-controlled CSV; Wikipedia is the fallback.
    Wikipedia rejects the default urllib user-agent with a 403, hence the
    explicit header.
    """
    import pandas as pd
    import requests

    sources = [
        (
            "datahub",
            "https://raw.githubusercontent.com/datasets/s-and-p-500-companies"
            "/main/data/constituents.csv",
        ),
        ("wikipedia", "https://en.wikipedia.org/wiki/List_of_S%26P_500_companies"),
    ]

    for name, url in sources:
        try:
            if name == "wikipedia":
                response = requests.get(url, headers={"User-Agent": UA}, timeout=30)
                response.raise_for_status()
                frame = pd.read_html(io.StringIO(response.text))[0]
            else:
                frame = pd.read_csv(url)

            symbol_col = "Symbol"
            name_col = "Security" if "Security" in frame.columns else frame.columns[1]

            pairs = [
                # yfinance uses BRK-B where the indices publish BRK.B.
                (str(row[symbol_col]).strip().replace(".", "-"),
                 str(row[name_col]).strip())
                for _, row in frame.iterrows()
                if str(row.get(symbol_col, "")).strip()
            ]

            # A partial list silently shrinks the universe, so treat a short
            # response as a failed source rather than a small index.
            if len(pairs) < 450:
                raise ValueError(f"only {len(pairs)} constituents, expected ~500")

            logger.info("S&P 500 constituents from %s: %d symbols", name, len(pairs))
            return pairs

        except Exception as exc:
            logger.warning("constituent source %s failed: %s", name, exc)

    raise RuntimeError("could not resolve S&P 500 constituents from any source")


# Security-name fragments that mark a listing as something other than common
# stock. Warrants and units in particular trade thinly and erratically, and
# their price series would be noise in a cross-sectional ranking model.
_NON_COMMON_MARKERS = (
    "Warrant", "Preferred", "Right", " Unit", "Units", "Depositary",
    "% Note", "% Senior", "when-issued", "Convertible", "Trust Preferred",
)


def fetch_broad_universe(limit: int | None = None) -> list[tuple[str, str]]:
    """Return every listed US common stock, from the NASDAQ symbol directory.

    Used instead of an exact Russell 3000 membership list, which is a licensed
    product with no reliable free source -- iShares' IWV holdings endpoint now
    returns HTML rather than CSV. Russell itself ranks by market cap, so
    downloading a wide net and trimming by traded value approximates it well
    enough for a research universe, and avoids depending on a scrape that
    breaks silently.

    The NASDAQ FTP files cover every US listing and carry the flags needed to
    drop ETFs, test issues, warrants and units. What survives is roughly 5,700
    common stocks; `--limit`, applied after the liquidity ranking in main(),
    is what cuts that to a workable size.
    """
    import pandas as pd

    symbols: dict[str, str] = {}

    for listing in ("nasdaqtraded", "otherlisted"):
        url = f"ftp://ftp.nasdaqtrader.com/SymbolDirectory/{listing}.txt"
        try:
            frame = pd.read_csv(url, sep="|")
        except Exception as exc:
            logger.warning("symbol directory %s failed: %s", listing, exc)
            continue

        frame = frame.rename(columns={"ACT Symbol": "Symbol"})

        for _, row in frame.iterrows():
            symbol = str(row.get("Symbol", "")).strip()
            if not symbol or symbol == "nan":
                continue
            if str(row.get("ETF", "N")).strip() == "Y":
                continue
            if str(row.get("Test Issue", "N")).strip() == "Y":
                continue

            name = str(row.get("Security Name", ""))
            if any(marker in name for marker in _NON_COMMON_MARKERS):
                continue

            # Real tickers are 1-5 letters, optionally with a class suffix.
            # Anything else is a structured product yfinance will not resolve.
            if len(symbol) > 5 or not symbol.replace("-", "").isalpha():
                continue

            symbols[symbol] = name.replace(" Common Stock", "").strip()[:60]

    if not symbols:
        raise RuntimeError("could not resolve a broad universe from any source")

    pairs = sorted(symbols.items())
    logger.info("broad universe: %d common stocks before liquidity filter", len(pairs))

    if limit:
        pairs = pairs[:limit]

    return pairs


def rank_by_liquidity(
    frames: dict, top_n: int, min_days: int = 500, min_price: float = 5.0
) -> dict:
    """Keep the *top_n* symbols by median dollar volume.

    This is the step that turns "every listing" into a research universe, and
    it does the work an index membership list would: Russell ranks by market
    cap, which correlates strongly with traded value.

    Two things get filtered here that a name-based filter cannot catch:
    pre-revenue SPACs, which pass every structural check but trade a few
    thousand dollars a day, and recent IPOs with too little history for the
    250-day features to warm up.

    Dollar volume rather than share volume: a $3 stock trading a million
    shares is not as liquid as a $300 stock trading a hundred thousand, and
    only the dollar figure says which one a position can actually be built in.

    ``min_price`` is a separate gate because dollar volume alone does not
    exclude penny stocks: a $0.40 name trading five million shares clears a
    $2M threshold comfortably. The first broad build let 27 sub-$1 names into
    the universe, two of which (DFNS, FFAI) reverse-split during the test
    window. yfinance rescales pre-split history, so the label read entry at
    $0.47 and exit at the post-split price -- a 10-day return of +130,638%.
    Under MSE that single row outweighs a million ordinary ones.

    Penny stocks are worth excluding on their own merits regardless: spreads
    of 5-10% mean the modelled return is unreachable in practice.

    Both medians are over the *last* 250 days, and the names kept here keep
    their whole history. So the universe for 2016 is decided by 2025-26
    liquidity: a 2016 small cap is in only if it grew into today's top
    3000, which mostly means it went up. This is selection on the future,
    on top of survivorship; see docs/research-workflow.md section 4.11.
    """
    scored: list[tuple[float, str]] = []
    too_cheap = 0

    for symbol, frame in frames.items():
        if len(frame) < min_days:
            continue

        columns = {str(c).lower(): c for c in frame.columns}
        if "close" not in columns or "volume" not in columns:
            continue

        close = frame[columns["close"]]
        volume = frame[columns["volume"]]

        # Median rather than last close: a name that spent years as a penny
        # stock and recently spiked is still a penny stock for most of the
        # training history the model learns from.
        if min_price > 0 and close.tail(250).median() < min_price:
            too_cheap += 1
            continue

        # Median over the last year, so a single squeeze does not promote an
        # otherwise untradeable name into the universe.
        dollar_volume = (close * volume).tail(250).median()
        if dollar_volume and dollar_volume > 0:
            scored.append((float(dollar_volume), symbol))

    scored.sort(reverse=True)
    kept = {symbol for _, symbol in scored[:top_n]}

    if too_cheap:
        logger.info("price filter: dropped %d name(s) under $%.2f", too_cheap, min_price)

    if scored:
        cutoff = scored[min(top_n, len(scored)) - 1][0]
        logger.info(
            "liquidity filter: kept %d of %d (cutoff $%.1fM median daily volume)",
            len(kept), len(scored), cutoff / 1e6,
        )

    return {symbol: frame for symbol, frame in frames.items() if symbol in kept}


# ── Download ──────────────────────────────────────────────────────────────────

def fetch_prices(
    symbols: list[str],
    start: str,
    end: str | None = None,
    batch_size: int = 100,
    pause_seconds: float = 0.0,
    max_retries: int = 2,
) -> dict:
    """Download daily OHLCV for *symbols*, returning {symbol: DataFrame}.

    yfinance batches multiple symbols per request, far faster than the
    per-symbol loop Qlib's collector uses: measured at 0.17s/symbol threaded,
    so the S&P 500 completes in about a minute.

    Rate limiting is the hazard at scale. Downloading ~5,700 symbols triggered
    Yahoo throttling partway through, and its failure mode is dangerous: the
    error text says "possibly delisted; no price data found" for names like KO
    and JNJ, which are plainly neither. Left unchecked that silently removes
    real companies from the universe, and every downstream metric is then
    computed on a universe nobody chose.

    Two defences. Failed symbols are retried in smaller batches after a pause,
    since throttling is transient. And a symbol that never arrives is counted
    and reported, so a degraded download is visible rather than assumed.
    """
    import time

    import pandas as pd
    import yfinance as yf

    end = end or date.today().isoformat()
    frames: dict = {}

    def download_batch(batch: list[str]) -> None:
        """Fetch one batch, recording whatever comes back."""
        try:
            raw = yf.download(
                batch,
                start=start,
                end=end,
                interval="1d",
                auto_adjust=True,
                progress=False,
                threads=True,
                group_by="ticker",
            )
        except Exception as exc:
            logger.warning("batch of %d failed: %s", len(batch), exc)
            return

        if raw is None or raw.empty:
            return

        for symbol in batch:
            try:
                # A single-symbol batch comes back without the ticker level.
                frame = raw[symbol] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue

            frame = frame.dropna(how="all")
            if not frame.empty:
                frames[symbol] = frame

    for offset in range(0, len(symbols), batch_size):
        batch = symbols[offset:offset + batch_size]
        logger.info(
            "downloading %d-%d of %d ...",
            offset + 1, min(offset + batch_size, len(symbols)), len(symbols),
        )
        download_batch(batch)

        # Throttling builds up over a long run, so an optional pause between
        # batches keeps the request rate under Yahoo's threshold.
        if pause_seconds:
            time.sleep(pause_seconds)

    # Retry whatever is missing. Smaller batches and a longer pause, because
    # the first pass failing is itself evidence the rate was too high.
    for attempt in range(1, max_retries + 1):
        missing = [s for s in symbols if s not in frames]
        if not missing:
            break

        logger.info(
            "retry %d/%d for %d missing symbol(s)", attempt, max_retries, len(missing)
        )
        time.sleep(5 * attempt)

        smaller = max(10, batch_size // (4 * attempt))
        for offset in range(0, len(missing), smaller):
            download_batch(missing[offset:offset + smaller])
            time.sleep(1.0)

    still_missing = [s for s in symbols if s not in frames]
    logger.info("downloaded %d/%d symbols", len(frames), len(symbols))

    if still_missing:
        # Loud, with examples: a caller seeing this needs to judge whether the
        # gap is genuine delistings or a throttled run worth repeating.
        logger.warning(
            "%d symbol(s) never returned data, e.g. %s%s",
            len(still_missing),
            ", ".join(still_missing[:10]),
            " ..." if len(still_missing) > 10 else "",
        )

    return frames


# ── CSV output ────────────────────────────────────────────────────────────────

def write_csvs(frames: dict, source_dir: Path) -> int:
    """Write per-symbol CSVs in the shape dump_bin.py expects.

    Required columns: date, symbol, open, high, low, close, volume. The
    ``factor`` column is set to 1.0 because auto_adjust=True already applied
    split and dividend adjustment -- Qlib expects an explicit factor and would
    otherwise treat the data as unadjusted.
    """
    source_dir.mkdir(parents=True, exist_ok=True)
    written = 0

    for symbol, frame in frames.items():
        out = frame.copy()
        out.columns = [str(c).lower() for c in out.columns]

        required = {"open", "high", "low", "close", "volume"}
        if not required.issubset(out.columns):
            logger.warning("%s: missing columns %s", symbol, required - set(out.columns))
            continue

        out = out[["open", "high", "low", "close", "volume"]].copy()

        # Alpha158 references $vwap, which yfinance does not provide. Without
        # this column the VWAP0 feature comes back 100% NaN -- measured on the
        # first full build. The typical price (H+L+C)/3 is the standard proxy;
        # it is not true volume-weighted VWAP, but it is a real intraday price
        # level rather than a hole in the feature matrix.
        out["vwap"] = (out["high"] + out["low"] + out["close"]) / 3.0

        out.index.name = "date"
        out = out.reset_index()
        out["date"] = out["date"].dt.strftime("%Y-%m-%d")
        out["symbol"] = symbol
        out["factor"] = 1.0

        # Rows with no close are untradeable and confuse downstream returns.
        out = out.dropna(subset=["close"])
        if out.empty:
            continue

        out.to_csv(source_dir / f"{symbol}.csv", index=False)
        written += 1

    logger.info("wrote %d CSVs to %s", written, source_dir)
    return written


def write_instruments(
    frames: dict,
    pairs: list[tuple[str, str]],
    qlib_dir: Path,
    benchmarks: set[str] | None = None,
    market_name: str = "sp500",
) -> None:
    """Write instruments/<market>.txt: symbol, first date, last date, tab-separated.

    Qlib provides no US index membership file, so writing this is what makes
    `D.instruments(market=...)` resolve at all.

    The dates are each symbol's actual data range, not index membership dates.
    The universe is therefore survivorship-biased: today's members projected
    backwards, so a backtest over it flatters itself. Point-in-time membership
    would need a historical constituent source. For ``broad`` it is also
    selected on future liquidity (filter_by_liquidity ranks the last 250
    days); a liquidity ranking redone as of each date is buildable from the
    data at hand, delisted names are not.
    """
    instruments_dir = qlib_dir / "instruments"
    instruments_dir.mkdir(parents=True, exist_ok=True)

    benchmarks = benchmarks or set()

    def line_for(symbol: str, frame) -> str:
        return (
            f"{symbol}\t{frame.index[0].strftime('%Y-%m-%d')}"
            f"\t{frame.index[-1].strftime('%Y-%m-%d')}"
        )

    tradable = []
    benchmark_lines = []

    for symbol, frame in sorted(frames.items()):
        if frame.empty:
            continue
        if symbol in benchmarks:
            benchmark_lines.append(line_for(symbol, frame))
        else:
            tradable.append(line_for(symbol, frame))

    # The named market is the tradable universe: benchmarks are excluded so a
    # model cannot rank an ETF against the constituents it is built from.
    (instruments_dir / f"{market_name}.txt").write_text(
        "\n".join(tradable) + "\n", encoding="utf-8"
    )

    # "all" includes the benchmarks. ChangeInstrument resolves against the
    # binary store rather than an instruments file, so this is for
    # convenience and inspection rather than a requirement.
    (instruments_dir / "all.txt").write_text(
        "\n".join(tradable + benchmark_lines) + "\n", encoding="utf-8"
    )

    logger.info(
        "wrote instruments/%s.txt (%d tradable) and all.txt (%d incl. %d benchmarks)",
        market_name,
        len(tradable),
        len(tradable) + len(benchmark_lines),
        len(benchmark_lines),
    )


# ── dump_bin ──────────────────────────────────────────────────────────────────

def ensure_dump_bin() -> Path:
    """Fetch dump_bin.py if absent. It ships in Qlib's repo, not the wheel."""
    if DUMP_BIN.is_file():
        return DUMP_BIN

    import requests

    DUMP_BIN.parent.mkdir(parents=True, exist_ok=True)
    logger.info("fetching dump_bin.py from the qlib repository")

    response = requests.get(DUMP_BIN_URL, timeout=60)
    response.raise_for_status()
    DUMP_BIN.write_text(response.text, encoding="utf-8")

    return DUMP_BIN


def run_dump_bin(source_dir: Path, qlib_dir: Path) -> None:
    """Convert the CSVs into Qlib's binary store."""
    script = ensure_dump_bin()

    command = [
        sys.executable,
        str(script),
        "dump_all",
        "--data_path", str(source_dir),
        "--qlib_dir", str(qlib_dir),
        "--freq", "day",
        "--date_field_name", "date",
        "--symbol_field_name", "symbol",
        "--exclude_fields", "date,symbol",
        "--file_suffix", ".csv",
    ]

    logger.info("running dump_bin: %s", " ".join(command[2:]))
    result = subprocess.run(command, capture_output=True, text=True)

    if result.returncode != 0:
        logger.error("dump_bin failed:\n%s\n%s", result.stdout[-2000:], result.stderr[-2000:])
        raise RuntimeError("dump_bin.py failed")

    logger.info("dump_bin completed")


# ── Verification ──────────────────────────────────────────────────────────────

def verify(qlib_dir: Path, market_name: str = "sp500") -> bool:
    """Initialize Qlib against the dataset and read a few features back.

    This is the step that actually proves the pipeline worked: files on disk
    say nothing about whether Qlib can parse them.
    """
    try:
        import qlib
        from qlib.constant import REG_US
        from qlib.data import D
    except ImportError:
        logger.error("pyqlib is not installed: pip install pyqlib")
        return False

    try:
        qlib.init(provider_uri=str(qlib_dir), region=REG_US)
    except Exception as exc:
        logger.error("qlib.init failed: %s", exc)
        return False

    logger.info("qlib.init OK (region=us, provider_uri=%s)", qlib_dir)

    try:
        instruments = D.list_instruments(
            D.instruments(market=market_name), as_list=True
        )
        logger.info("%s universe resolves to %d instruments", market_name, len(instruments))

        calendar = D.calendar(freq="day")
        logger.info(
            "calendar spans %s .. %s (%d trading days)",
            calendar[0].strftime("%Y-%m-%d"),
            calendar[-1].strftime("%Y-%m-%d"),
            len(calendar),
        )

        sample = instruments[:5]
        features = D.features(
            sample,
            ["$close", "$volume", "Ref($close, 1)", "Mean($close, 20)"],
            start_time=calendar[-30].strftime("%Y-%m-%d"),
            end_time=calendar[-1].strftime("%Y-%m-%d"),
            freq="day",
        )

        if features is None or features.empty:
            logger.error("feature read returned nothing")
            return False

        logger.info("read %d feature rows for %s", len(features), ", ".join(sample))
        print()
        print(features.tail(8).to_string())
        print()
        return True

    except Exception as exc:
        logger.error("verification failed: %s", exc)
        return False


# ── Orchestration ─────────────────────────────────────────────────────────────

def main() -> int:
    parser = argparse.ArgumentParser(
        description="Build a Qlib-format US equity dataset from yfinance"
    )
    parser.add_argument(
        "--steps",
        default="all",
        choices=["all", "fetch", "dump", "verify"],
        help="Which stage to run",
    )
    parser.add_argument("--start", default=DEFAULT_START)
    parser.add_argument("--end", default=None)
    parser.add_argument("--qlib-dir", default=str(QLIB_ROOT))
    parser.add_argument("--source-dir", default=str(SOURCE_ROOT))
    parser.add_argument(
        "--universe",
        default="sp500",
        choices=["sp500", "broad"],
        help=(
            "sp500: index constituents only (~500). "
            "broad: every listed common stock, trimmed to --top-n by liquidity"
        ),
    )
    parser.add_argument(
        "--top-n",
        type=int,
        default=3000,
        help="For --universe broad: keep this many names by median dollar volume",
    )
    parser.add_argument(
        "--market-name",
        default=None,
        help="instruments/<name>.txt to write; defaults to the universe name",
    )
    parser.add_argument(
        "--min-price",
        type=float,
        default=5.0,
        help=(
            "Exclude names whose median close is below this. Dollar volume "
            "alone does not filter penny stocks, and their reverse splits "
            "produce corrupt labels (see rank_by_liquidity)"
        ),
    )
    parser.add_argument(
        "--pause",
        type=float,
        default=0.0,
        help=(
            "Seconds to wait between download batches. Yahoo throttles a long "
            "run and reports it as 'possibly delisted', so a wide universe "
            "needs a pause here (2-3s for several thousand symbols)"
        ),
    )
    parser.add_argument(
        "--keep-all",
        action="store_true",
        help=(
            "For --universe broad: store every listing, not only the --top-n "
            "kept. The market file still lists the top-n; instruments/"
            "all_listed.txt lists everything, which scripts/pit_universe.py "
            "needs to rank each month with only the data known then"
        ),
    )
    parser.add_argument(
        "--limit", type=int, default=None,
        help="Only take the first N symbols (for a quick smoke test)",
    )
    parser.add_argument(
        "--clean", action="store_true", help="Delete existing output first"
    )
    args = parser.parse_args()

    qlib_dir = Path(args.qlib_dir)
    source_dir = Path(args.source_dir)

    if args.clean:
        for path in (qlib_dir, source_dir):
            if path.exists():
                logger.info("removing %s", path)
                shutil.rmtree(path)

    started = datetime.now()

    market_name = args.market_name or args.universe

    if args.steps in ("all", "fetch"):
        if args.universe == "broad":
            pairs = fetch_broad_universe()
        else:
            pairs = fetch_sp500_constituents()

        if args.limit:
            pairs = pairs[: args.limit]
            logger.info("limited to %d symbols", len(pairs))

        # Benchmarks ride along with the constituents so the relative-to-market
        # features have something to reference.
        benchmark_symbols = {ticker for ticker, _ in BENCHMARKS}
        constituents = [t for t, _ in pairs if t not in benchmark_symbols]
        symbols = constituents + sorted(benchmark_symbols)

        frames = fetch_prices(
            symbols, start=args.start, end=args.end, pause_seconds=args.pause
        )

        if not frames:
            logger.error("no price data downloaded")
            return 1

        # A throttled run returns a plausible-looking but incomplete universe,
        # and everything downstream would be computed on it without complaint.
        # Below 90% the result is not the universe that was asked for.
        coverage = len(frames) / len(symbols)
        if coverage < 0.90:
            logger.error(
                "only %.0f%% of symbols returned data (%d/%d). This usually means "
                "Yahoo throttled the run rather than that the names are delisted. "
                "Re-run with --pause 3 rather than trusting this universe.",
                coverage * 100, len(frames), len(symbols),
            )
            return 1

        missing = benchmark_symbols - set(frames)
        if missing:
            # Not fatal, but it would leave the beta features NaN everywhere,
            # so it must be loud rather than discovered during training.
            logger.warning(
                "benchmark(s) missing from download: %s -- "
                "relative-to-market features will be NaN",
                ", ".join(sorted(missing)),
            )

        everything = frames
        if args.universe == "broad" and args.top_n:
            # Benchmarks are held out of the ranking: they are ETFs and would
            # otherwise occupy top slots meant for tradable names.
            held_out = {s: f for s, f in frames.items() if s in benchmark_symbols}
            candidates = {s: f for s, f in frames.items() if s not in benchmark_symbols}
            frames = {
                **rank_by_liquidity(
                    candidates, top_n=args.top_n, min_price=args.min_price
                ),
                **held_out,
            }

        write_csvs(everything if args.keep_all else frames, source_dir)
        write_instruments(
            frames, pairs + BENCHMARKS, qlib_dir, benchmark_symbols, market_name
        )
        if args.keep_all and everything is not frames:
            # Written last, so all.txt names everything the store holds.
            write_instruments(
                everything, pairs + BENCHMARKS, qlib_dir, benchmark_symbols, "all_listed"
            )

    if args.steps in ("all", "dump"):
        if not source_dir.is_dir() or not any(source_dir.glob("*.csv")):
            logger.error("no CSVs in %s; run --steps fetch first", source_dir)
            return 1
        run_dump_bin(source_dir, qlib_dir)

    if args.steps in ("all", "verify"):
        if not verify(qlib_dir, market_name):
            return 1

    logger.info("done in %.1fs", (datetime.now() - started).total_seconds())
    return 0


if __name__ == "__main__":
    sys.exit(main())
