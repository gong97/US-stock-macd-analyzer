"""The published small/mid-cap ranking: who is in it and what gets flagged."""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from us_ml_publish import members_on, rank_smallmid


def test_large_caps_are_excluded_and_ranks_span_the_rest() -> None:
    scores = pd.Series({"AAPL": 9.0, "A": 1.0, "B": 2.0, "C": 3.0, "D": 4.0})
    table = rank_smallmid(scores, exclude={"AAPL"}, avoid_share=0.25)
    assert "AAPL" not in set(table["symbol"])
    assert table["symbol"].tolist() == ["A", "B", "C", "D"]     # weakest first
    assert table["rank_pct"].tolist() == [0.25, 0.5, 0.75, 1.0]
    assert table["avoid"].tolist() == [True, False, False, False]


def test_missing_scores_are_dropped_not_ranked() -> None:
    table = rank_smallmid(pd.Series({"A": 1.0, "B": float("nan"), "C": 2.0}), exclude=set())
    assert set(table["symbol"]) == {"A", "C"}


def test_membership_is_read_from_the_span_covering_the_day(tmp_path: Path) -> None:
    f = tmp_path / "broad_pit.txt"
    f.write_text("A\t2026-01-02\t2026-03-31\nA\t2026-06-01\t2026-10-02\nB\t2026-01-02\t2026-05-29\n")
    assert members_on(f, pd.Timestamp("2026-10-02")) == {"A"}
    assert members_on(f, pd.Timestamp("2026-04-15")) == {"B"}


def test_ranking_log_keeps_one_copy_per_date_and_feeds_the_archive(tmp_path: Path) -> None:
    from us_ml_publish import log_ranking

    table = rank_smallmid(pd.Series({"A": 1.0, "B": 2.0, "C": 3.0}), exclude=set())
    log_ranking(table, "2026-10-09", archive_dir=tmp_path)
    log_ranking(table, "2026-10-09", archive_dir=tmp_path)          # a rerun the same week
    log_ranking(table.iloc[:1], "2026-10-16", archive_dir=tmp_path)
    log = pd.read_csv(tmp_path / "ml_rank_log.csv")
    assert log.groupby("as_of").size().to_dict() == {"2026-10-09": 3, "2026-10-16": 1}
    assert (tmp_path / "ml_symbols.txt").read_text().split() == ["A", "B", "C"]


def test_names_under_the_current_price_floor_are_not_ranked() -> None:
    """broad_pit's $5 rule reads adjusted history, which reverse splits inflate."""
    scores = pd.Series({"PENNY": 0.0, "OK": 1.0, "NOPRICE": 2.0, "HIGH": 3.0})
    closes = pd.Series({"PENNY": 1.23, "OK": 7.0, "HIGH": 40.0})
    table = rank_smallmid(scores, exclude=set(), last_close=closes)
    assert table["symbol"].tolist() == ["OK", "HIGH"]


def test_bottom_list_filters_on_price_first_then_takes_the_lowest() -> None:
    from us_ml_publish import bottom_list

    scores = pd.Series({"CHEAP_LOW": -9.0, "LOW": -5.0, "MID": 0.0, "HIGH": 5.0, "LOW2": -4.0})
    table = rank_smallmid(scores, exclude=set())
    closes = pd.Series({"CHEAP_LOW": 6.0, "LOW": 12.0, "MID": 50.0, "HIGH": 80.0, "LOW2": 10.0})
    picked = bottom_list(table, closes, size=2, min_close=10.0)
    assert [p["symbol"] for p in picked] == ["LOW", "LOW2"]          # CHEAP_LOW under $10
    assert [p["position"] for p in picked] == [1, 2]
    assert picked[0]["eligible"] == 4


def test_vol_thin_flags_volatile_thinly_traded_names_only() -> None:
    import numpy as np

    from us_ml_publish import vol_thin_ranks

    idx = pd.bdate_range("2026-06-01", periods=70)
    rng = np.random.default_rng(0)
    vols = {"CALM_BIG": 0.002, "CALM_SMALL": 0.002, "WILD_BIG": 0.06, "WILD_SMALL": 0.06, "MID": 0.02, "MID2": 0.02}
    close = pd.DataFrame({s: 50 * np.exp(np.cumsum(rng.normal(0, v, len(idx)))) for s, v in vols.items()}, index=idx)
    volume = pd.DataFrame({s: (1e7 if "BIG" in s else 1e4) for s in vols}, index=idx)
    volume["MID"], volume["MID2"] = 1e6, 1e6
    out = vol_thin_ranks(close, volume, eligible=list(vols))
    assert out["vol_thin"].to_dict() == {
        "CALM_BIG": False, "CALM_SMALL": False, "WILD_BIG": False, "WILD_SMALL": True, "MID": False, "MID2": False}


def test_bottom_list_carries_the_vol_thin_flag_and_log_keeps_one_copy(tmp_path: Path) -> None:
    from us_ml_publish import bottom_list, log_vol_thin

    table = rank_smallmid(pd.Series({"A": -2.0, "B": -1.0, "C": 1.0}), exclude=set())
    closes = pd.Series({"A": 20.0, "B": 20.0, "C": 20.0})
    flags = pd.DataFrame({"vol_rank": [0.9, 0.2, 0.5], "liq_rank": [0.1, 0.9, 0.5],
                          "vol_thin": [True, False, False]}, index=["A", "B", "C"])
    picked = bottom_list(table, closes, size=2, min_close=10.0, vol_thin=flags)
    assert [(p["symbol"], p["vol_thin"]) for p in picked] == [("A", True), ("B", False)]
    log_vol_thin(table, flags, "2026-10-16", archive_dir=tmp_path)
    log_vol_thin(table, flags, "2026-10-16", archive_dir=tmp_path)
    logged = pd.read_csv(tmp_path / "ml_vol_thin_log.csv")
    assert len(logged) == 3 and set(logged.columns) == {"as_of", "symbol", "vol_rank", "liq_rank", "vol_thin"}
