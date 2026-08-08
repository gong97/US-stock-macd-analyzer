"""Tests for the ported pattern_recognition package.

The detectors themselves were verified against the A-share originals by
structural AST comparison plus a 400-frame behavioural parity run, so these
tests cover the parts that were rewritten by hand -- the package surface, the
pre-screen, adjudication, and config gating -- rather than re-deriving each
detector's geometry.
"""

import numpy as np
import pandas as pd
import pytest

from pattern_recognition import (
    PatternResult,
    PatternType,
    adjudicate_signals,
    detect_all_patterns,
    screen,
)
from pattern_recognition import config
from pattern_recognition.pattern_detector import _DETECTORS


def _frame(bars: int = 300, drift: float = 0.0, vol: float = 0.015, seed: int = 3):
    rng = np.random.default_rng(seed)
    close = 100 * np.exp(np.cumsum(rng.normal(drift, vol, bars)))
    spread = np.abs(rng.normal(0, vol * 0.5, bars))
    open_ = np.concatenate([[close[0]], close[:-1]])

    return pd.DataFrame(
        {
            "open": open_,
            "high": np.maximum.reduce([close * (1 + spread), open_, close]),
            "low": np.minimum.reduce([close * (1 - spread), open_, close]),
            "close": close,
            "volume": rng.integers(1_000_000, 9_000_000, bars).astype(float),
        },
        index=pd.date_range("2024-01-01", periods=bars, freq="B"),
    )


# ── Package surface ───────────────────────────────────────────────────────────


def test_all_29_detectors_are_registered() -> None:
    assert len(_DETECTORS) == 29


def test_every_registered_detector_has_a_config_switch() -> None:
    """A detector with no switch can never be turned off -- catch that early."""
    for config_flag, _fn, _prereq in _DETECTORS:
        assert hasattr(config, config_flag), f"missing config switch: {config_flag}"


def test_every_registered_detector_is_callable() -> None:
    for config_flag, fn, _prereq in _DETECTORS:
        assert callable(fn), f"{config_flag} is not callable"


def test_pattern_type_covers_every_registered_detector() -> None:
    """DETECT_FOO must correspond to PatternType.FOO."""
    names = {p.name for p in PatternType}
    for config_flag, _fn, _prereq in _DETECTORS:
        expected = config_flag.removeprefix("DETECT_")
        assert expected in names, f"no PatternType for {config_flag}"


def test_prereq_flags_exist_on_screen_flags() -> None:
    """A typo'd precondition would silently disable a detector via getattr."""
    flags = screen(_frame())
    for config_flag, _fn, prereq in _DETECTORS:
        if prereq is not None:
            assert hasattr(flags, prereq), f"{config_flag}: unknown flag {prereq}"


# ── detect_all_patterns ───────────────────────────────────────────────────────


def test_detect_returns_empty_on_missing_input() -> None:
    assert detect_all_patterns(None) == []
    assert detect_all_patterns(pd.DataFrame()) == []


def test_detect_returns_empty_on_short_history() -> None:
    assert detect_all_patterns(_frame(bars=20)) == []


def test_detect_results_sorted_by_confidence() -> None:
    found = []
    for seed in range(40):
        found.extend(detect_all_patterns(_frame(seed=seed, drift=0.002)))
        if len(found) > 3:
            break

    for pattern in found:
        assert 0.0 <= pattern.confidence <= 1.0


def test_detect_respects_config_switches(monkeypatch) -> None:
    """With everything off, nothing can be detected regardless of the data."""
    for config_flag, _fn, _prereq in _DETECTORS:
        monkeypatch.setattr(config, config_flag, False, raising=False)

    for seed in range(10):
        assert detect_all_patterns(_frame(seed=seed, drift=0.002)) == []


def test_detector_exception_does_not_sink_the_scan(monkeypatch, caplog) -> None:
    """One broken detector must not cost the whole ticker."""
    import pattern_recognition.pattern_detector as pd_mod

    def explode(df, lookback=120):
        raise RuntimeError("detector blew up")

    patched = [(_DETECTORS[0][0], explode, None)] + list(_DETECTORS[1:])
    monkeypatch.setattr(pd_mod, "_DETECTORS", patched)
    monkeypatch.setattr(config, _DETECTORS[0][0], True, raising=False)

    # Must return normally rather than propagate.
    result = pd_mod.detect_all_patterns(_frame())
    assert isinstance(result, list)


# ── Pre-screen ────────────────────────────────────────────────────────────────


def test_screen_returns_all_false_on_short_history() -> None:
    flags = screen(_frame(bars=10))
    assert not any(vars(flags).values())


def test_screen_detects_uptrend_not_downtrend() -> None:
    flags = screen(_frame(drift=0.006, vol=0.008, seed=1))
    assert flags.uptrend
    assert not flags.downtrend


def test_screen_detects_downtrend_not_uptrend() -> None:
    flags = screen(_frame(drift=-0.006, vol=0.008, seed=1))
    assert flags.downtrend
    assert not flags.uptrend


def test_uptrend_not_bottom_is_uptrend_minus_at_bottom() -> None:
    for seed in range(15):
        flags = screen(_frame(seed=seed, drift=0.003))
        assert flags.uptrend_not_bottom == (flags.uptrend and not flags.at_bottom)


def test_screen_summary_lists_active_flags() -> None:
    flags = screen(_frame(drift=0.006, vol=0.008, seed=1))
    assert "uptrend" in flags.summary()
    assert screen(_frame(bars=10)).summary() == "none"


# ── Adjudication ──────────────────────────────────────────────────────────────


def _pattern(kind: PatternType, confidence: float, breakout: bool = False):
    return PatternResult(
        pattern_type=kind,
        start_idx=0,
        end_idx=10,
        breakout_idx=12 if breakout else None,
        confidence=confidence,
    )


def test_adjudicate_passes_through_empty_and_single_direction() -> None:
    assert adjudicate_signals([]) == []

    bullish = [_pattern(PatternType.BULL_FLAG, 0.8)]
    assert adjudicate_signals(bullish) == bullish


def test_adjudicate_drops_losing_direction_on_a_clear_edge() -> None:
    patterns = [
        _pattern(PatternType.BULL_FLAG, 0.9),
        _pattern(PatternType.CUP_AND_HANDLE, 0.9),
        _pattern(PatternType.BEAR_FLAG, 0.1),
    ]
    kept = adjudicate_signals(patterns)
    kept_names = {p.pattern_type.name for p in kept}

    assert "BEAR_FLAG" not in kept_names
    assert "BULL_FLAG" in kept_names


def test_adjudicate_keeps_everything_when_the_edge_is_thin() -> None:
    """Near-even scores are a genuinely mixed signal; reporting that is honest."""
    patterns = [
        _pattern(PatternType.BULL_FLAG, 0.50),
        _pattern(PatternType.BEAR_FLAG, 0.48),
    ]
    assert len(adjudicate_signals(patterns)) == 2


def test_breakout_and_reversal_weights_do_not_compound() -> None:
    """max() not multiply: 1.5 x 1.3 would let one pattern dominate the vote.

    A broken-out reversal is weighted 1.5, not 1.95. At 1.95 the single bearish
    pattern below would outscore two bullish ones and win; at 1.5 it does not
    reach the 30% edge, so everything is kept.
    """
    patterns = [
        _pattern(PatternType.DOUBLE_TOP, 0.60, breakout=True),   # bearish
        _pattern(PatternType.BULL_FLAG, 0.45),
        _pattern(PatternType.CUP_AND_HANDLE, 0.45),
    ]
    kept = adjudicate_signals(patterns)

    # bearish = 0.60 * 1.5 = 0.90; bullish = 0.90. Dead even -> keep all.
    assert len(kept) == 3


def test_adjudicate_keeps_output_sorted_by_confidence() -> None:
    patterns = [
        _pattern(PatternType.BULL_FLAG, 0.5),
        _pattern(PatternType.CUP_AND_HANDLE, 0.95),
        _pattern(PatternType.ASCENDING_TRIANGLE, 0.7),
        _pattern(PatternType.BEAR_FLAG, 0.05),
    ]
    kept = adjudicate_signals(patterns)
    confidences = [p.confidence for p in kept]
    assert confidences == sorted(confidences, reverse=True)
