"""Buy and sell triggers must not use bars that were not yet known.

A divergence's extrema are only confirmed ``window`` bars after the later of
the price and MACD extremum (``_find_local_minima`` needs the bars on both
sides). A trigger dated before that bar is one the daily report could never
have shown on its date: the report would first surface the divergence days
later, with a trigger price that was no longer available.

Checked here:
  * ``confirm_idx`` is exactly the first bar on which both extrema exist --
    one bar earlier the later of them cannot be found;
  * no trigger is dated before ``confirm_idx``;
  * prerequisites are settled by ``confirm_idx`` and later bars do not change
    them (the volume check used to average the last 30 bars of the frame);
  * a trigger at bar ``k`` comes out the same when the data stops at ``k``.
"""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from us_macd_analyzer import (
    DivergenceResult,
    compute_indicators,
    detect_buy_signal,
    detect_divergences,
    detect_sell_signal,
    _find_local_maxima,
    _find_local_minima,
)


def _random_walk(seed: int, n: int = 400) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    close = 100.0 * np.exp(np.cumsum(rng.normal(0.0, 0.02, n)))
    open_price = close * (1.0 + rng.normal(0.0, 0.01, n))
    high = np.maximum(open_price, close) * (1.0 + np.abs(rng.normal(0.0, 0.01, n)))
    low = np.minimum(open_price, close) * (1.0 - np.abs(rng.normal(0.0, 0.01, n)))
    # Volume trends up 4.5x across the frame, as real names go through volume
    # regimes; a prerequisite that averages volume past the trough then reads
    # a different average from the one known at the time.
    volume = rng.lognormal(13.0, 0.4, n) * np.exp(np.linspace(0.0, 1.5, n))
    index = pd.date_range("2020-01-02", periods=n, freq="B", name="date")
    df = pd.DataFrame(
        {"open": open_price, "high": high, "low": low, "close": close, "volume": volume},
        index=index,
    )
    df.attrs["ticker"] = f"RW{seed}"
    # Every indicator is causal, so computing once and slicing equals
    # recomputing on each truncated frame.
    compute_indicators(df)
    return df


def _upto(df: pd.DataFrame, last: int) -> pd.DataFrame:
    out = df.iloc[: last + 1].copy()
    out.attrs["ticker"] = df.attrs["ticker"]
    return out


def _live_divergences(df: pd.DataFrame) -> tuple[list[DivergenceResult], list[DivergenceResult]]:
    """Each distinct divergence as the daily report would first have seen it."""
    seen_bull: dict[int, DivergenceResult] = {}
    seen_bear: dict[int, DivergenceResult] = {}
    for t in range(150, len(df)):
        bull, bear = detect_divergences(_upto(df, t), lookback=60)
        if bull is not None:
            seen_bull.setdefault(bull.price_idx_2, bull)
        if bear is not None:
            seen_bear.setdefault(bear.price_idx_2, bear)
    return list(seen_bull.values()), list(seen_bear.values())


SEEDS = range(30)


@pytest.fixture(scope="module")
def cases() -> list[tuple[pd.DataFrame, list[DivergenceResult], list[DivergenceResult]]]:
    out = []
    for seed in SEEDS:
        df = _random_walk(seed)
        bulls, bears = _live_divergences(df)
        out.append((df, bulls, bears))
    return out


def _extrema_known(df: pd.DataFrame, div: DivergenceResult, last: int) -> bool:
    finder = _find_local_minima if div.kind == "bullish" else _find_local_maxima
    price = finder(df["close"].iloc[: last + 1], window=3)
    macd = finder(df["macd"].iloc[: last + 1], window=3)
    return div.price_idx_2 in price and div.macd_idx_2 in macd


def test_confirm_idx_is_the_first_bar_both_extrema_are_known(cases) -> None:
    checked = 0
    for df, bulls, bears in cases:
        for div in bulls + bears:
            assert div.confirm_idx is not None
            assert _extrema_known(df, div, div.confirm_idx),                 f"{df.attrs['ticker']}: extrema not yet known at confirm_idx {div.confirm_idx}"
            assert not _extrema_known(df, div, div.confirm_idx - 1),                 f"{df.attrs['ticker']}: extrema already known before confirm_idx {div.confirm_idx}"
            checked += 1
    assert checked > 0


def test_prerequisites_are_settled_at_confirmation(cases) -> None:
    for df, bulls, bears in cases:
        for bull in bulls:
            at_confirm = detect_buy_signal(_upto(df, bull.confirm_idx), bull)
            assert at_confirm.prerequisites_met == detect_buy_signal(df, bull).prerequisites_met,                 f"{df.attrs['ticker']}: buy prerequisites at {bull.price_idx_2} change with later bars"


def test_buy_trigger_uses_only_known_bars(cases) -> None:
    fired = 0
    for df, bulls, _ in cases:
        for bull in bulls:
            sig = detect_buy_signal(df, bull)
            if sig.trigger_idx is None:
                continue
            fired += 1
            assert sig.trigger_idx >= bull.confirm_idx, (
                f"{df.attrs['ticker']}: buy trigger at {sig.trigger_idx} "
                f"before the divergence is confirmed at {bull.confirm_idx}"
            )
            live = detect_buy_signal(_upto(df, sig.trigger_idx), bull)
            assert (live.trigger_type, live.trigger_idx) == (sig.trigger_type, sig.trigger_idx), (
                f"{df.attrs['ticker']}: trigger at {sig.trigger_idx} changes when "
                "the data stops there, so it depends on later bars"
            )
    assert fired > 0, "fixture produced no buy triggers; the test checks nothing"


def test_sell_triggers_use_only_known_bars(cases) -> None:
    fired = 0
    for df, _, bears in cases:
        for bear in bears:
            for sig in detect_sell_signal(df, bear):
                if sig.trigger_idx is None:
                    continue
                fired += 1
                assert sig.trigger_idx >= bear.confirm_idx, (
                    f"{df.attrs['ticker']}: {sig.trigger_type} at {sig.trigger_idx} "
                    f"before the divergence is confirmed at {bear.confirm_idx}"
                )
                live = detect_sell_signal(_upto(df, sig.trigger_idx), bear)
                assert (sig.trigger_type, sig.trigger_idx) in {
                    (s.trigger_type, s.trigger_idx) for s in live
                }, (
                    f"{df.attrs['ticker']}: {sig.trigger_type} at {sig.trigger_idx} "
                    "disappears when the data stops there"
                )
    assert fired > 0, "fixture produced no sell triggers; the test checks nothing"


def test_a_buy_trigger_once_issued_is_never_rewritten(cases) -> None:
    """Outside review 2026-10-06: ma_cross was searched over the whole range
    before candle_break, so a candle_break shown on day 160 was replaced by a
    ma_cross on day 165 once that day arrived. The day-by-day report must
    never take back a buy it has already shown."""
    checked = 0
    for df, bulls, _ in cases:
        for bull in bulls:
            first = None
            for t in range(bull.confirm_idx, min(bull.price_idx_2 + 60, len(df))):
                sig = detect_buy_signal(_upto(df, t), bull)
                if sig.trigger_idx is None:
                    continue
                now = (sig.trigger_type, sig.trigger_idx)
                if first is None:
                    first = now
                    checked += 1
                assert now == first, (
                    f"{df.attrs['ticker']}: buy shown as {first} was rewritten to {now} on bar {t}"
                )
    assert checked > 0


def test_sell_triggers_once_issued_stay_issued(cases) -> None:
    checked = 0
    for df, _, bears in cases:
        for bear in bears:
            seen: set = set()
            for t in range(bear.confirm_idx, min(bear.price_idx_2 + 60, len(df))):
                now = {(s.trigger_type, s.trigger_idx)
                       for s in detect_sell_signal(_upto(df, t), bear) if s.trigger_idx is not None}
                assert seen <= now, f"{df.attrs['ticker']}: sell triggers {seen - now} vanished on bar {t}"
                checked += len(now - seen)
                seen = now
    assert checked > 0
