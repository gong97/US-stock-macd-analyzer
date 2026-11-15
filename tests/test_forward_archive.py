"""The forward price archive must keep delisted names and one price basis."""

from __future__ import annotations

import pandas as pd
import pytest

from us_forward_archive import load_symbols, merge, to_long, write_archive


def _rows(symbol: str, dates: list[str], close: list[float], volume: list[float] | None = None) -> pd.DataFrame:
    volume = volume or [1_000.0] * len(dates)
    return pd.DataFrame({
        "symbol": symbol,
        "date": pd.to_datetime(dates),
        "open": close, "high": close, "low": close, "close": close,
        "volume": volume,
    })


def test_first_run_stores_everything() -> None:
    fresh = _rows("AAA", ["2026-10-06", "2026-10-07"], [10.0, 11.0])
    merged, stats = merge(fresh.iloc[0:0], fresh)
    assert len(merged) == 2
    assert stats["new_symbols"] == 1


def test_dates_outside_the_new_download_are_kept() -> None:
    old = _rows("AAA", ["2026-10-06", "2026-10-07", "2026-10-08"], [10.0, 11.0, 12.0])
    new = _rows("AAA", ["2026-10-07", "2026-10-08", "2026-10-09"], [11.0, 12.0, 13.0])
    merged, stats = merge(old, new)
    assert merged["date"].dt.strftime("%m-%d").tolist() == ["10-06", "10-07", "10-08", "10-09"]
    assert merged["close"].tolist() == [10.0, 11.0, 12.0, 13.0]
    assert stats["rescaled"] == []


def test_a_name_that_stops_returning_data_keeps_its_history() -> None:
    """The point of the archive: Yahoo drops delisted names, the archive must not."""
    old = pd.concat([_rows("GONE", ["2026-10-06", "2026-10-07"], [5.0, 4.0]),
                     _rows("LIVE", ["2026-10-06", "2026-10-07"], [10.0, 11.0])])
    new = _rows("LIVE", ["2026-10-07", "2026-10-08"], [11.0, 12.0])
    merged, _ = merge(old, new)
    gone = merged[merged["symbol"] == "GONE"]
    assert gone["close"].tolist() == [5.0, 4.0]


def test_a_split_rescales_older_rows_onto_the_new_basis() -> None:
    """2-for-1 split after the first run: Yahoo halves every earlier price and doubles volume."""
    old = _rows("SPL", ["2026-10-06", "2026-10-07", "2026-10-08"], [100.0, 104.0, 106.0], [1e3, 1e3, 1e3])
    new = _rows("SPL", ["2026-10-07", "2026-10-08", "2026-10-09"], [52.0, 53.0, 54.0], [2e3, 2e3, 2e3])
    merged, stats = merge(old, new)
    first = merged[merged["date"] == "2026-10-06"].iloc[0]
    assert first["close"] == pytest.approx(50.0)
    assert first["volume"] == pytest.approx(2e3)
    # The return across the split is the same as before it.
    closes = merged["close"].tolist()
    assert closes[-1] / closes[0] == pytest.approx(54.0 / 50.0)
    assert stats["rescaled"] == ["SPL"]


def test_a_dividend_rescales_prices_but_not_volume() -> None:
    old = _rows("DIV", ["2026-10-06", "2026-10-07"], [100.0, 100.0], [1e3, 1e3])
    new = _rows("DIV", ["2026-10-07", "2026-10-08"], [99.0, 99.5], [1e3, 1e3])
    merged, _ = merge(old, new)
    first = merged[merged["date"] == "2026-10-06"].iloc[0]
    assert first["close"] == pytest.approx(99.0)
    assert first["volume"] == pytest.approx(1e3)


def test_no_overlap_is_recorded_as_a_basis_break() -> None:
    old = _rows("GAP", ["2026-10-06"], [10.0])
    new = _rows("GAP", ["2027-02-01"], [20.0])
    merged, stats = merge(old, new)
    assert len(merged) == 2
    assert stats["basis_breaks"] == ["GAP"]


def test_to_long_normalises_yfinance_frames() -> None:
    idx = pd.DatetimeIndex(["2026-10-06", "2026-10-07"], name="Date", tz="America/New_York")
    frame = pd.DataFrame({"Open": [1.0, 2.0], "High": [1.0, 2.0], "Low": [1.0, 2.0],
                          "Close": [1.0, None], "Volume": [10, 20]}, index=idx)
    out = to_long({"AAA": frame})
    assert out.columns.tolist() == ["symbol", "date", "open", "high", "low", "close", "volume"]
    assert len(out) == 1
    assert out["date"].iloc[0] == pd.Timestamp("2026-10-06")


def test_frozen_lists_load() -> None:
    symbols = load_symbols()
    assert 3000 <= len(symbols) <= 3503
    assert "AAPL" in symbols


def test_an_implausible_ratio_is_logged_as_suspect() -> None:
    """A 100x jump is rescaled like any other (one basis per window) but flagged for a look."""
    old = _rows("BAD", ["2026-10-06", "2026-10-07"], [10.0, 10.0])
    new = _rows("BAD", ["2026-10-07", "2026-10-08"], [1000.0, 1000.0])
    merged, stats = merge(old, new)
    assert stats["suspect"] == ["BAD"]
    assert stats["rescaled"] == ["BAD"]
    assert merged[merged["date"] == "2026-10-06"].iloc[0]["close"] == pytest.approx(1000.0)


def test_a_plain_split_is_not_suspect() -> None:
    old = _rows("SPL", ["2026-10-06", "2026-10-07"], [100.0, 104.0])
    new = _rows("SPL", ["2026-10-07", "2026-10-08"], [52.0, 53.0])
    _, stats = merge(old, new)
    assert stats["suspect"] == []


def test_write_archive_keeps_the_previous_table(tmp_path) -> None:
    """One bad download must be undoable: the table being replaced survives as .prev."""
    path = tmp_path / "prices.parquet"
    first = _rows("AAA", ["2026-10-06"], [10.0])
    second = _rows("AAA", ["2026-10-06", "2026-10-07"], [10.0, 11.0])

    write_archive(first, path)
    assert not (tmp_path / "prices.prev.parquet").exists()

    write_archive(second, path)
    assert len(pd.read_parquet(path)) == 2
    assert len(pd.read_parquet(tmp_path / "prices.prev.parquet")) == 1
    assert not (tmp_path / "prices.parquet.tmp").exists()
