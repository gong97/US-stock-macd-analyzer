"""Data models for the price pattern analyzer.

Defines the pattern type enum, per-pattern detection result, and the
per-ticker analysis result.
"""

from dataclasses import dataclass, field
from enum import Enum

import pandas as pd


class PatternType(Enum):
    """The 29 detectable price patterns.

    Grouped as 9 bullish continuation, 8 bearish continuation, 6 top reversal,
    and 6 bottom reversal. The star rating reflects historical completion rate:
    three stars are the patterns with published completion rates above ~60%.
    """

    # ── Bullish continuation ─────────────────────────────────────────────────
    BULL_FLAG = "Bull Flag ***"
    BULL_PENNANT = "Bull Pennant **"
    ASCENDING_TRIANGLE = "Ascending Triangle ***"
    SYMMETRICAL_TRIANGLE_UP = "Symmetrical Triangle (upside breakout) **"
    BULLISH_RECTANGLE = "Bullish Rectangle **"
    CUP_AND_HANDLE = "Cup and Handle ***"
    RISING_CHANNEL = "Rising Channel"
    CONTINUATION_GAP = "Continuation Gap **"
    HIGH_TIGHT_FLAG = "High Tight Flag"

    # ── Bearish continuation ─────────────────────────────────────────────────
    BEAR_FLAG = "Bear Flag ***"
    BEAR_PENNANT = "Bear Pennant **"
    DESCENDING_TRIANGLE = "Descending Triangle ***"
    SYMMETRICAL_TRIANGLE_DOWN = "Symmetrical Triangle (downside breakout) **"
    BEARISH_RECTANGLE = "Bearish Rectangle **"
    FALLING_CHANNEL = "Falling Channel"
    DOWNSIDE_GAP = "Downside Continuation Gap"
    MEASURED_MOVE_DOWN = "Measured Move Down **"

    # ── Top reversal ─────────────────────────────────────────────────────────
    HEAD_AND_SHOULDERS = "Head and Shoulders ***"
    DOUBLE_TOP = "Double Top ***"
    RISING_WEDGE = "Rising Wedge **"
    BEARISH_ENGULFING = "Bearish Engulfing **"
    EVENING_STAR = "Evening Star **"
    TRIPLE_TOP = "Triple Top **"

    # ── Bottom reversal ──────────────────────────────────────────────────────
    INVERSE_HEAD_AND_SHOULDERS = "Inverse Head and Shoulders ***"
    DOUBLE_BOTTOM = "Double Bottom ***"
    FALLING_WEDGE = "Falling Wedge **"
    ROUNDING_BOTTOM = "Rounding Bottom **"
    BULLISH_ENGULFING = "Bullish Engulfing **"
    MORNING_STAR = "Morning Star **"


@dataclass
class PatternResult:
    """A single detected pattern."""

    pattern_type: PatternType
    start_idx: int            # Positional index in df where the pattern starts
    end_idx: int              # Positional index where it ends
    breakout_idx: int | None  # Breakout position; None means not yet broken out
    confidence: float         # 0.0-1.0
    notes: str = ""           # Extra detail (pole height, gap size, ...)


@dataclass
class TickerAnalysis:
    """Full pattern analysis for one ticker."""

    ticker: str
    name: str
    df: pd.DataFrame
    patterns: list[PatternResult] = field(default_factory=list)
    chart_bytes: bytes | None = None   # PNG bytes, kept in memory
    error: str | None = None

    @property
    def has_patterns(self) -> bool:
        return len(self.patterns) > 0
