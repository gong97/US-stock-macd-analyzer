"""Pattern detection entry point.

Pipeline:
  1. screener.screen(df) -- O(n) pre-screen producing ScreenFlags
  2. skip detectors whose precondition flag is False
  3. skip detectors disabled via config.DETECT_*
  4. run the survivors, merge results, sort by confidence
  5. adjudicate_signals() -- resolve bullish/bearish conflicts
"""

import logging

import pandas as pd

from . import config
from .models import PatternResult
from .screener import ScreenFlags, screen
from .patterns import (
    ascending_triangle,
    bear_flag,
    bear_pennant,
    bearish_engulfing,
    bearish_rectangle,
    bull_flag,
    bull_pennant,
    bullish_engulfing,
    bullish_rectangle,
    continuation_gap,
    cup_and_handle,
    descending_triangle,
    double_bottom,
    double_top,
    downside_gap,
    evening_star,
    falling_channel,
    falling_wedge,
    head_and_shoulders,
    high_tight_flag,
    inverse_head_and_shoulders,
    measured_move_down,
    morning_star,
    rising_channel,
    rising_wedge,
    rounding_bottom,
    symmetrical_triangle,
    symmetrical_triangle_down,
    triple_top,
)

logger = logging.getLogger(__name__)

# ── Direction classification, used by the adjudication layer ──────────────────
_BULLISH_PATTERNS: frozenset[str] = frozenset({
    # Bullish continuation
    "BULL_FLAG", "BULL_PENNANT", "ASCENDING_TRIANGLE",
    "SYMMETRICAL_TRIANGLE_UP", "BULLISH_RECTANGLE", "CUP_AND_HANDLE",
    "RISING_CHANNEL", "CONTINUATION_GAP", "HIGH_TIGHT_FLAG",
    # Bottom reversal
    "INVERSE_HEAD_AND_SHOULDERS", "DOUBLE_BOTTOM", "FALLING_WEDGE",
    "ROUNDING_BOTTOM", "BULLISH_ENGULFING", "MORNING_STAR",
})

_BEARISH_PATTERNS: frozenset[str] = frozenset({
    # Bearish continuation
    "BEAR_FLAG", "BEAR_PENNANT", "DESCENDING_TRIANGLE",
    "SYMMETRICAL_TRIANGLE_DOWN", "BEARISH_RECTANGLE", "FALLING_CHANNEL",
    "DOWNSIDE_GAP", "MEASURED_MOVE_DOWN",
    # Top reversal
    "HEAD_AND_SHOULDERS", "DOUBLE_TOP", "RISING_WEDGE",
    "BEARISH_ENGULFING", "EVENING_STAR", "TRIPLE_TOP",
})

# Reversals outrank continuations: a reversal is the stronger claim.
_REVERSAL_PATTERNS: frozenset[str] = frozenset({
    "HEAD_AND_SHOULDERS", "DOUBLE_TOP", "RISING_WEDGE",
    "BEARISH_ENGULFING", "EVENING_STAR", "TRIPLE_TOP",
    "INVERSE_HEAD_AND_SHOULDERS", "DOUBLE_BOTTOM", "FALLING_WEDGE",
    "ROUNDING_BOTTOM", "BULLISH_ENGULFING", "MORNING_STAR",
})

# ── Detector registry: (config switch, detect fn, required screen flag) ───────
_DETECTORS: list[tuple[str, object, str | None]] = [
    # Bullish continuation
    ("DETECT_BULL_FLAG",               bull_flag.detect,            "surge"),
    ("DETECT_BULL_PENNANT",            bull_pennant.detect,         "surge"),
    ("DETECT_ASCENDING_TRIANGLE",      ascending_triangle.detect,   "uptrend"),
    # A symmetrical triangle is direction-neutral, so it only needs a base to
    # break out of -- requiring an uptrend would miss the setup entirely.
    ("DETECT_SYMMETRICAL_TRIANGLE_UP", symmetrical_triangle.detect, "consolidating"),
    ("DETECT_BULLISH_RECTANGLE",       bullish_rectangle.detect,    "consolidating"),
    # Cup and handle is a high-level consolidation: it needs an uptrend and
    # must not be a bounce off the lows.
    ("DETECT_CUP_AND_HANDLE",          cup_and_handle.detect,       "uptrend_not_bottom"),
    ("DETECT_RISING_CHANNEL",          rising_channel.detect,       "rising_channel"),
    ("DETECT_CONTINUATION_GAP",        continuation_gap.detect,     "gap_up"),
    ("DETECT_HIGH_TIGHT_FLAG",         high_tight_flag.detect,      "big_surge"),
    # Bearish continuation
    ("DETECT_BEAR_FLAG",                 bear_flag.detect,                 "plunge"),
    ("DETECT_BEAR_PENNANT",              bear_pennant.detect,              "plunge"),
    ("DETECT_DESCENDING_TRIANGLE",       descending_triangle.detect,       "downtrend"),
    ("DETECT_SYMMETRICAL_TRIANGLE_DOWN", symmetrical_triangle_down.detect, "downtrend"),
    ("DETECT_BEARISH_RECTANGLE",         bearish_rectangle.detect,         "consolidating"),
    ("DETECT_FALLING_CHANNEL",           falling_channel.detect,           "falling_channel"),
    ("DETECT_DOWNSIDE_GAP",              downside_gap.detect,              "gap_down"),
    ("DETECT_MEASURED_MOVE_DOWN",        measured_move_down.detect,        "plunge"),
    # Top reversal
    ("DETECT_HEAD_AND_SHOULDERS", head_and_shoulders.detect, "at_top"),
    ("DETECT_DOUBLE_TOP",         double_top.detect,         "at_top"),
    # A rising wedge is both a top reversal and a bearish continuation, so
    # gating it on at_top would drop the continuation case.
    ("DETECT_RISING_WEDGE",       rising_wedge.detect,       None),
    ("DETECT_BEARISH_ENGULFING",  bearish_engulfing.detect,  "at_top"),
    ("DETECT_EVENING_STAR",       evening_star.detect,       "at_top"),
    ("DETECT_TRIPLE_TOP",         triple_top.detect,         "at_top"),
    # Bottom reversal (all require the at_bottom precondition)
    ("DETECT_INVERSE_HEAD_AND_SHOULDERS", inverse_head_and_shoulders.detect, "at_bottom"),
    ("DETECT_DOUBLE_BOTTOM",              double_bottom.detect,              "at_bottom"),
    ("DETECT_FALLING_WEDGE",              falling_wedge.detect,              "at_bottom"),
    ("DETECT_ROUNDING_BOTTOM",            rounding_bottom.detect,            "at_bottom"),
    ("DETECT_BULLISH_ENGULFING",          bullish_engulfing.detect,          "at_bottom"),
    ("DETECT_MORNING_STAR",               morning_star.detect,               "at_bottom"),
]


def detect_all_patterns(
    df: pd.DataFrame,
    lookback: int = config.LOOKBACK,
) -> list[PatternResult]:
    """Run every enabled detector against one ticker.

    Args:
        df:       Date-indexed DataFrame with open/high/low/close/volume.
        lookback: Detection lookback in trading days.

    Returns:
        Detected patterns, highest confidence first, after adjudication.
    """
    if df is None or df.empty:
        return []

    flags: ScreenFlags = screen(df)
    logger.debug("pre-screen flags: %s", flags.summary())

    skipped = 0
    ran = 0
    results: list[PatternResult] = []

    for config_flag, detect_fn, prereq in _DETECTORS:
        if not getattr(config, config_flag, False):
            continue

        if prereq is not None and not getattr(flags, prereq, True):
            skipped += 1
            logger.debug("pre-screen skipped %s (%s=False)", config_flag, prereq)
            continue

        ran += 1
        try:
            found = detect_fn(df, lookback=lookback)
            if found:
                logger.debug(
                    "found %d %s pattern(s)", len(found), found[0].pattern_type.value
                )
                results.extend(found)
        except Exception as exc:
            # One bad detector must not sink the rest of the scan.
            logger.warning("pattern detection failed (%s): %s", config_flag, exc)

    logger.debug(
        "detection complete: ran %d, skipped %d, found %d pattern(s)",
        ran, skipped, len(results),
    )

    results.sort(key=lambda r: r.confidence, reverse=True)
    return adjudicate_signals(results)


def adjudicate_signals(patterns: list[PatternResult]) -> list[PatternResult]:
    """Drop the losing side when bullish and bearish patterns both fire.

    Scoring:
      - base score is the pattern's confidence
      - a pattern that has already broken out weighs 1.5x
      - a reversal weighs 1.3x

    If neither direction clears ``config.ADJUDICATION_MIN_EDGE`` share of the
    total, the signal is genuinely mixed and everything is kept -- reporting
    the conflict is more honest than picking a side on a coin flip.

    Patterns in neither set are always kept.
    """
    if not patterns:
        return patterns

    bullish: list[PatternResult] = []
    bearish: list[PatternResult] = []
    neutral: list[PatternResult] = []

    for pattern in patterns:
        key = pattern.pattern_type.name
        if key in _BULLISH_PATTERNS:
            bullish.append(pattern)
        elif key in _BEARISH_PATTERNS:
            bearish.append(pattern)
        else:
            neutral.append(pattern)

    # Only one direction present: nothing to adjudicate.
    if not bullish or not bearish:
        return patterns

    def _score(group: list[PatternResult]) -> float:
        total = 0.0
        for pattern in group:
            # max() rather than multiplying the two weights: compounding gives
            # 1.5 x 1.3 = 1.95, nearly doubling a single broken-out reversal,
            # which lets one high-confidence pattern outweigh several genuine
            # continuation signals and distorts the verdict.
            multiplier = 1.0
            if pattern.breakout_idx is not None:
                multiplier = max(multiplier, 1.5)
            if pattern.pattern_type.name in _REVERSAL_PATTERNS:
                multiplier = max(multiplier, 1.3)
            total += pattern.confidence * multiplier
        return total

    bull_score = _score(bullish)
    bear_score = _score(bearish)
    total_score = bull_score + bear_score

    if total_score == 0:
        return patterns

    bull_edge = bull_score / total_score
    bear_edge = bear_score / total_score

    if abs(bull_edge - bear_edge) < config.ADJUDICATION_MIN_EDGE:
        logger.warning(
            "conflicting signals: bullish %.2f (%d patterns) vs bearish %.2f "
            "(%d patterns); edge below %.0f%%, keeping all",
            bull_score, len(bullish),
            bear_score, len(bearish),
            config.ADJUDICATION_MIN_EDGE * 100,
        )
        return patterns

    if bull_score > bear_score:
        winner, loser = "bullish", "bearish"
        kept, dropped = bullish + neutral, bearish
    else:
        winner, loser = "bearish", "bullish"
        kept, dropped = bearish + neutral, bullish

    logger.info(
        "adjudicated: %s wins (%.2f vs %.2f), dropping %d %s pattern(s): %s",
        winner,
        max(bull_score, bear_score),
        min(bull_score, bear_score),
        len(dropped),
        loser,
        ", ".join(p.pattern_type.value for p in dropped),
    )

    kept.sort(key=lambda r: r.confidence, reverse=True)
    return kept
