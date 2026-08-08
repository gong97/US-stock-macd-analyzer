"""Price pattern recognition.

Ported from the A-share analyzer. The 29 detectors operate purely on OHLCV
geometry, so they carry over to US equities unchanged; their inline commentary
is still in Chinese, which is deliberate -- see the note in
tests/test_repository_hygiene.py.

Public surface:
    detect_all_patterns(df, lookback)  -> list[PatternResult]
    PatternResult, PatternType, TickerAnalysis
    screen(df) -> ScreenFlags
"""

from .models import PatternResult, PatternType, TickerAnalysis
from .pattern_detector import adjudicate_signals, detect_all_patterns
from .screener import ScreenFlags, screen

__all__ = [
    "PatternResult",
    "PatternType",
    "TickerAnalysis",
    "ScreenFlags",
    "adjudicate_signals",
    "detect_all_patterns",
    "screen",
]
