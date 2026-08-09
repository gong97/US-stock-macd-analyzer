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
    1. Resolve the S&P 500 constituent list
    2. Batch-download OHLCV via yfinance (threaded, ~1 min for 500 names)
    3. Write per-symbol CSVs in the layout dump_bin.py expects
    4. Write instruments/sp500.txt, which Qlib has no prebuilt equivalent of
    5. Invoke dump_bin.py to produce the binary store

Usage:
    python us_qlib_data.py --steps all
    python us_qlib_data.py --steps fetch --start 2015-01-01
    python us_qlib_data.py --steps dump
    python us_qlib_data.py --steps verify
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


# ── Download ──────────────────────────────────────────────────────────────────

def fetch_prices(
    symbols: list[str],
    start: str,
    end: str | None = None,
    batch_size: int = 100,
) -> dict:
    """Download daily OHLCV for *symbols*, returning {symbol: DataFrame}.

    yfinance batches multiple symbols per request, which is far faster than the
    per-symbol loop Qlib's collector uses: measured at 0.17s/symbol threaded,
    so the S&P 500 completes in roughly a minute.
    """
    import pandas as pd
    import yfinance as yf

    end = end or date.today().isoformat()
    frames: dict = {}

    for offset in range(0, len(symbols), batch_size):
        batch = symbols[offset:offset + batch_size]
        logger.info(
            "downloading %d-%d of %d ...",
            offset + 1, min(offset + batch_size, len(symbols)), len(symbols),
        )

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
            logger.warning("batch starting at %d failed: %s", offset, exc)
            continue

        if raw is None or raw.empty:
            logger.warning("batch starting at %d returned nothing", offset)
            continue

        for symbol in batch:
            try:
                # A single-symbol batch comes back without the ticker level.
                frame = raw[symbol] if isinstance(raw.columns, pd.MultiIndex) else raw
            except KeyError:
                continue

            frame = frame.dropna(how="all")
            if frame.empty:
                continue

            frames[symbol] = frame

    logger.info("downloaded %d/%d symbols", len(frames), len(symbols))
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
) -> None:
    """Write instruments/sp500.txt: symbol, first date, last date, tab-separated.

    Qlib provides no US index membership file, and `get_us_stock_symbols()`
    reads exactly this path when given a qlib_data_path. Writing it here is
    what makes `D.instruments(market="sp500")` resolve.

    The dates are each symbol's actual data range, not index membership dates.
    That means the universe is survivorship-biased: it is today's members
    projected backwards, so a backtest over it will look better than reality.
    Point-in-time membership would need a historical constituent source.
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

    # sp500 is the tradable universe: benchmarks are excluded so a model
    # cannot rank an ETF against the constituents it is built from.
    (instruments_dir / "sp500.txt").write_text(
        "\n".join(tradable) + "\n", encoding="utf-8"
    )

    # "all" includes the benchmarks. ChangeInstrument resolves against the
    # binary store rather than an instruments file, so this is for
    # convenience and inspection rather than a requirement.
    (instruments_dir / "all.txt").write_text(
        "\n".join(tradable + benchmark_lines) + "\n", encoding="utf-8"
    )

    logger.info(
        "wrote instruments/sp500.txt (%d tradable) and all.txt (%d incl. %d benchmarks)",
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

def verify(qlib_dir: Path) -> bool:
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
            D.instruments(market="sp500"), as_list=True
        )
        logger.info("sp500 universe resolves to %d instruments", len(instruments))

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

    if args.steps in ("all", "fetch"):
        pairs = fetch_sp500_constituents()
        if args.limit:
            pairs = pairs[: args.limit]
            logger.info("limited to %d symbols", len(pairs))

        # Benchmarks ride along with the constituents so the relative-to-market
        # features have something to reference.
        benchmark_symbols = {ticker for ticker, _ in BENCHMARKS}
        constituents = [t for t, _ in pairs if t not in benchmark_symbols]
        symbols = constituents + sorted(benchmark_symbols)

        frames = fetch_prices(symbols, start=args.start, end=args.end)

        if not frames:
            logger.error("no price data downloaded")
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

        write_csvs(frames, source_dir)
        write_instruments(frames, pairs + BENCHMARKS, qlib_dir, benchmark_symbols)

    if args.steps in ("all", "dump"):
        if not source_dir.is_dir() or not any(source_dir.glob("*.csv")):
            logger.error("no CSVs in %s; run --steps fetch first", source_dir)
            return 1
        run_dump_bin(source_dir, qlib_dir)

    if args.steps in ("all", "verify"):
        if not verify(qlib_dir):
            return 1

    logger.info("done in %.1fs", (datetime.now() - started).total_seconds())
    return 0


if __name__ == "__main__":
    sys.exit(main())
