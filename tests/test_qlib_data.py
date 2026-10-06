"""Tests for the Qlib US data pipeline.

Network-dependent stages are mocked. The tests that matter here are about the
output *format*: dump_bin.py fails opaquely on a malformed CSV, and Qlib
silently reads a wrong universe from a malformed instruments file, so both
shapes are pinned explicitly.
"""

from pathlib import Path
from unittest.mock import MagicMock, patch

import pandas as pd
import pytest

import us_qlib_data as pipeline


def _frame(days: int = 30, start: str = "2024-01-01") -> pd.DataFrame:
    index = pd.date_range(start, periods=days, freq="B")
    return pd.DataFrame(
        {
            "Open": range(100, 100 + days),
            "High": range(101, 101 + days),
            "Low": range(99, 99 + days),
            "Close": range(100, 100 + days),
            "Volume": [1_000_000] * days,
        },
        index=index,
    )


# ── Constituents ──────────────────────────────────────────────────────────────


def test_constituents_normalize_dots_to_hyphens() -> None:
    """Indices publish BRK.B; yfinance wants BRK-B."""
    frame = pd.DataFrame({
        "Symbol": ["AAPL", "BRK.B", "BF.B"] + [f"T{i}" for i in range(500)],
        "Security": ["Apple", "Berkshire", "Brown-Forman"] + [f"Co{i}" for i in range(500)],
    })

    with patch("pandas.read_csv", return_value=frame):
        pairs = pipeline.fetch_sp500_constituents()

    symbols = [ticker for ticker, _ in pairs]
    assert "BRK-B" in symbols
    assert "BF-B" in symbols
    assert "BRK.B" not in symbols


def test_short_constituent_list_is_rejected() -> None:
    """A truncated response would silently shrink the universe."""
    short = pd.DataFrame({"Symbol": ["AAPL"], "Security": ["Apple"]})

    with patch("pandas.read_csv", return_value=short), \
         patch("requests.get", side_effect=RuntimeError("wikipedia down")):
        with pytest.raises(RuntimeError, match="could not resolve"):
            pipeline.fetch_sp500_constituents()


def test_falls_back_to_wikipedia_when_primary_fails() -> None:
    full = pd.DataFrame({
        "Symbol": [f"T{i}" for i in range(503)],
        "Security": [f"Co{i}" for i in range(503)],
    })

    response = MagicMock()
    response.text = "<html></html>"
    response.raise_for_status = MagicMock()

    with patch("pandas.read_csv", side_effect=RuntimeError("csv down")), \
         patch("requests.get", return_value=response), \
         patch("pandas.read_html", return_value=[full]):
        pairs = pipeline.fetch_sp500_constituents()

    assert len(pairs) == 503


# ── CSV output ────────────────────────────────────────────────────────────────


def test_csv_has_the_columns_dump_bin_requires(tmp_path: Path) -> None:
    written = pipeline.write_csvs({"AAPL": _frame()}, tmp_path)
    assert written == 1

    out = pd.read_csv(tmp_path / "AAPL.csv")
    for column in ("date", "open", "high", "low", "close", "volume", "symbol", "factor"):
        assert column in out.columns, f"dump_bin.py needs a {column} column"


def test_factor_column_is_one_because_prices_are_preadjusted(tmp_path: Path) -> None:
    """auto_adjust=True already applied splits and dividends.

    Qlib expects an explicit factor and treats its absence as unadjusted data,
    which would double-count the adjustment.
    """
    pipeline.write_csvs({"AAPL": _frame()}, tmp_path)
    out = pd.read_csv(tmp_path / "AAPL.csv")
    assert (out["factor"] == 1.0).all()


def test_dates_are_iso_formatted(tmp_path: Path) -> None:
    pipeline.write_csvs({"AAPL": _frame()}, tmp_path)
    out = pd.read_csv(tmp_path / "AAPL.csv")
    assert out["date"].iloc[0] == "2024-01-01"


def test_rows_without_close_are_dropped(tmp_path: Path) -> None:
    frame = _frame(10)
    frame.loc[frame.index[3], "Close"] = None

    pipeline.write_csvs({"AAPL": frame}, tmp_path)
    out = pd.read_csv(tmp_path / "AAPL.csv")

    assert len(out) == 9
    assert out["close"].notna().all()


def test_frame_missing_columns_is_skipped(tmp_path: Path) -> None:
    incomplete = pd.DataFrame(
        {"Close": [1, 2, 3]}, index=pd.date_range("2024-01-01", periods=3, freq="B")
    )
    assert pipeline.write_csvs({"BAD": incomplete}, tmp_path) == 0
    assert not (tmp_path / "BAD.csv").exists()


def test_empty_frame_writes_nothing(tmp_path: Path) -> None:
    assert pipeline.write_csvs({}, tmp_path) == 0


# ── Instruments file ──────────────────────────────────────────────────────────


def test_instruments_file_is_tab_separated_triples(tmp_path: Path) -> None:
    """Qlib parses this as symbol/start/end; the wrong shape yields a wrong universe."""
    frames = {"AAPL": _frame(), "MSFT": _frame()}
    pipeline.write_instruments(frames, [("AAPL", "Apple"), ("MSFT", "Microsoft")], tmp_path)

    content = (tmp_path / "instruments" / "sp500.txt").read_text(encoding="utf-8")
    lines = [line for line in content.splitlines() if line.strip()]

    assert len(lines) == 2
    for line in lines:
        parts = line.split("\t")
        assert len(parts) == 3, "expected symbol<TAB>start<TAB>end"
        pd.Timestamp(parts[1])   # raises if not a date
        pd.Timestamp(parts[2])


def test_both_sp500_and_all_are_written(tmp_path: Path) -> None:
    """Most Qlib examples default to market='all'."""
    pipeline.write_instruments({"AAPL": _frame()}, [("AAPL", "Apple")], tmp_path)
    assert (tmp_path / "instruments" / "sp500.txt").is_file()
    assert (tmp_path / "instruments" / "all.txt").is_file()


def test_instrument_dates_match_the_data_range(tmp_path: Path) -> None:
    frame = _frame(days=50, start="2020-06-01")
    pipeline.write_instruments({"AAPL": frame}, [("AAPL", "Apple")], tmp_path)

    line = (tmp_path / "instruments" / "sp500.txt").read_text(encoding="utf-8").strip()
    symbol, first, last = line.split("\t")

    assert symbol == "AAPL"
    assert first == frame.index[0].strftime("%Y-%m-%d")
    assert last == frame.index[-1].strftime("%Y-%m-%d")


# ── Download ──────────────────────────────────────────────────────────────────

def test_fetch_prices_survives_a_failed_batch() -> None:
    """One bad batch must not lose the whole download."""
    good = pd.concat({"AAPL": _frame()}, axis=1)

    # time.sleep is patched throughout: the retry path waits several seconds
    # between attempts, which is right in production and pointless in a test.
    with patch("yfinance.download", side_effect=[RuntimeError("boom"), good, good]), \
         patch("time.sleep"):
        frames = pipeline.fetch_prices(
            ["X"] * 100 + ["AAPL"], start="2024-01-01", batch_size=100
        )

    assert "AAPL" in frames


def test_fetch_prices_skips_empty_response() -> None:
    with patch("yfinance.download", return_value=pd.DataFrame()), \
         patch("time.sleep"):
        assert pipeline.fetch_prices(["AAPL"], start="2024-01-01") == {}


# ── dump_bin invocation ───────────────────────────────────────────────────────


def test_dump_bin_command_passes_required_flags(tmp_path: Path) -> None:
    """Omitting date/symbol field names makes dump_bin fail unhelpfully."""
    completed = MagicMock(returncode=0, stdout="", stderr="")

    with patch.object(pipeline, "ensure_dump_bin", return_value=Path("dump_bin.py")), \
         patch("subprocess.run", return_value=completed) as run:
        pipeline.run_dump_bin(tmp_path, tmp_path)

    command = run.call_args.args[0]
    assert "dump_all" in command
    assert "--date_field_name" in command
    assert "--symbol_field_name" in command
    assert "--freq" in command
    assert command[command.index("--freq") + 1] == "day"


def test_dump_bin_failure_raises(tmp_path: Path) -> None:
    failed = MagicMock(returncode=1, stdout="out", stderr="err")

    with patch.object(pipeline, "ensure_dump_bin", return_value=Path("dump_bin.py")), \
         patch("subprocess.run", return_value=failed):
        with pytest.raises(RuntimeError, match="dump_bin.py failed"):
            pipeline.run_dump_bin(tmp_path, tmp_path)


# ── Broad universe ────────────────────────────────────────────────────────────
# The wide universe exists to answer whether the S&P 500 result was a
# sample-size artifact, so its filters have to be right: a universe polluted
# with warrants and SPACs would produce a zero for the wrong reason.


def _directory_frame() -> pd.DataFrame:
    return pd.DataFrame({
        "Symbol": ["AAPL", "SPY", "TESTX", "ABCW", "BRKB", "TOOLONGX", "GOOD"],
        "Security Name": [
            "Apple Inc. Common Stock",
            "SPDR S&P 500 ETF Trust",
            "Test Issue Common Stock",
            "Acme Corp Warrant",
            "Berkshire Hathaway Class B Common Stock",
            "Overlong Ticker Common Stock",
            "Good Company Common Stock",
        ],
        "ETF": ["N", "Y", "N", "N", "N", "N", "N"],
        "Test Issue": ["N", "N", "Y", "N", "N", "N", "N"],
    })


def test_broad_universe_drops_etfs_and_test_issues() -> None:
    with patch("pandas.read_csv", return_value=_directory_frame()):
        pairs = pipeline.fetch_broad_universe()

    symbols = {ticker for ticker, _ in pairs}
    assert "AAPL" in symbols
    assert "SPY" not in symbols, "ETFs must not enter the tradable universe"
    assert "TESTX" not in symbols, "test issues are not real listings"


def test_broad_universe_drops_warrants() -> None:
    """Warrants trade thinly and erratically; their series is noise."""
    with patch("pandas.read_csv", return_value=_directory_frame()):
        pairs = pipeline.fetch_broad_universe()

    assert "ABCW" not in {ticker for ticker, _ in pairs}


def test_broad_universe_drops_malformed_tickers() -> None:
    """Anything over five letters is a structured product yfinance won't resolve."""
    with patch("pandas.read_csv", return_value=_directory_frame()):
        pairs = pipeline.fetch_broad_universe()

    assert "TOOLONGX" not in {ticker for ticker, _ in pairs}


def test_broad_universe_raises_when_every_source_fails() -> None:
    with patch("pandas.read_csv", side_effect=RuntimeError("ftp down")):
        with pytest.raises(RuntimeError, match="could not resolve a broad universe"):
            pipeline.fetch_broad_universe()


# ── Liquidity ranking ─────────────────────────────────────────────────────────


def _liquid_frame(price: float, volume: float, days: int = 600) -> pd.DataFrame:
    index = pd.date_range("2023-01-01", periods=days, freq="B")
    return pd.DataFrame(
        {
            "Open": [price] * days,
            "High": [price] * days,
            "Low": [price] * days,
            "Close": [price] * days,
            "Volume": [volume] * days,
        },
        index=index,
    )


def test_liquidity_ranking_keeps_the_most_traded() -> None:
    frames = {
        "BIG": _liquid_frame(100, 1_000_000),      # $100M/day
        "MID": _liquid_frame(50, 100_000),         # $5M/day
        "TINY": _liquid_frame(2, 10_000),          # $20k/day
    }
    kept = pipeline.rank_by_liquidity(frames, top_n=2)

    assert set(kept) == {"BIG", "MID"}


def test_liquidity_uses_dollars_not_shares() -> None:
    """A $2 stock on a million shares is less liquid than $300 on 50k."""
    frames = {
        "PENNY": _liquid_frame(2, 1_000_000),      # $2M/day
        "PRICEY": _liquid_frame(300, 50_000),      # $15M/day
    }
    kept = pipeline.rank_by_liquidity(frames, top_n=1)

    assert set(kept) == {"PRICEY"}


def test_liquidity_ranking_drops_short_history() -> None:
    """Recent IPOs cannot warm up the 250-day features."""
    frames = {
        "OLD": _liquid_frame(100, 1_000_000, days=600),
        "NEW": _liquid_frame(100, 9_000_000, days=100),
    }
    kept = pipeline.rank_by_liquidity(frames, top_n=5, min_days=500)

    assert "NEW" not in kept, "insufficient history must exclude a name"
    assert "OLD" in kept


def test_liquidity_ranking_survives_zero_volume() -> None:
    frames = {
        "HALTED": _liquid_frame(100, 0),
        "TRADING": _liquid_frame(100, 500_000),
    }
    kept = pipeline.rank_by_liquidity(frames, top_n=5)

    assert "TRADING" in kept
    assert "HALTED" not in kept


def test_liquidity_ranking_returns_everything_when_top_n_exceeds_input() -> None:
    frames = {"A": _liquid_frame(100, 1_000_000), "B": _liquid_frame(50, 500_000)}
    assert set(pipeline.rank_by_liquidity(frames, top_n=99)) == {"A", "B"}


# ── Market naming ─────────────────────────────────────────────────────────────


def test_instruments_file_takes_the_market_name(tmp_path: Path) -> None:
    """D.instruments(market=...) resolves against this filename."""
    pipeline.write_instruments(
        {"AAPL": _frame()}, [("AAPL", "Apple")], tmp_path, market_name="broad"
    )
    assert (tmp_path / "instruments" / "broad.txt").is_file()
    assert (tmp_path / "instruments" / "all.txt").is_file()


# ── Rate-limit resilience ─────────────────────────────────────────────────────
# A throttled Yahoo run reports "possibly delisted; no price data found" for
# names like KO and JNJ. Trusting that silently drops real companies from the
# universe, so retries and a coverage floor both matter.


def test_missing_symbols_are_retried() -> None:
    """First pass misses one; the retry pass recovers it."""
    good = pd.concat({"AAPL": _frame()}, axis=1)
    both = pd.concat({"AAPL": _frame(), "KO": _frame()}, axis=1)

    with patch("yfinance.download", side_effect=[good, both, both]), \
         patch("time.sleep"):
        frames = pipeline.fetch_prices(["AAPL", "KO"], start="2024-01-01")

    assert set(frames) == {"AAPL", "KO"}, "the retry pass must recover KO"


def test_retries_stop_once_everything_arrives() -> None:
    """No wasted requests when the first pass is complete."""
    both = pd.concat({"AAPL": _frame(), "KO": _frame()}, axis=1)

    with patch("yfinance.download", return_value=both) as download, \
         patch("time.sleep"):
        pipeline.fetch_prices(["AAPL", "KO"], start="2024-01-01", batch_size=100)

    assert download.call_count == 1


def test_persistently_missing_symbols_are_reported(caplog) -> None:
    """Silence here would hide a degraded universe."""
    only_aapl = pd.concat({"AAPL": _frame()}, axis=1)

    with patch("yfinance.download", return_value=only_aapl), \
         patch("time.sleep"), \
         caplog.at_level("WARNING"):
        frames = pipeline.fetch_prices(["AAPL", "KO"], start="2024-01-01", max_retries=1)

    assert set(frames) == {"AAPL"}
    assert any("never returned data" in record.message for record in caplog.records)


def test_pause_between_batches_is_applied() -> None:
    """The pause is what keeps a long run under Yahoo's threshold."""
    frame = pd.concat({"AAPL": _frame()}, axis=1)

    with patch("yfinance.download", return_value=frame), \
         patch("time.sleep") as sleep:
        pipeline.fetch_prices(
            ["AAPL"], start="2024-01-01", pause_seconds=2.5, max_retries=0
        )

    assert any(call.args and call.args[0] == 2.5 for call in sleep.call_args_list)


# ── --keep-all ────────────────────────────────────────────────────────────────


def test_keep_all_stores_every_listing_but_lists_only_the_top_n(tmp_path: Path, monkeypatch) -> None:
    """scripts/pit_universe.py ranks each month from the full store, so broad
    must not decide which names get stored."""
    import sys

    names = [f"S{i}" for i in range(5)]
    monkeypatch.setattr(pipeline, "fetch_broad_universe", lambda: [(n, n) for n in names])

    def fake_fetch(symbols, **kw):
        out = {}
        for i, s in enumerate(symbols):
            f = _frame(days=600).copy()
            f["Volume"] = f["Volume"] * (i + 1)       # S4 most liquid
            out[s] = f
        return out

    monkeypatch.setattr(pipeline, "fetch_prices", fake_fetch)
    monkeypatch.setattr(sys, "argv", [
        "us_qlib_data.py", "--steps", "fetch", "--universe", "broad", "--top-n", "2",
        "--keep-all", "--qlib-dir", str(tmp_path / "q"), "--source-dir", str(tmp_path / "src"),
    ])
    assert pipeline.main() == 0

    stored = {p.stem for p in (tmp_path / "src").glob("*.csv")}
    assert set(names) <= stored
    inst = tmp_path / "q" / "instruments"
    broad = {l.split("\t")[0] for l in (inst / "broad.txt").read_text().splitlines() if l}
    listed = {l.split("\t")[0] for l in (inst / "all_listed.txt").read_text().splitlines() if l}
    assert broad == {"S3", "S4"}
    assert listed == set(names)
