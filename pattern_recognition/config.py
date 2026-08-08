"""Tunable parameters for the price pattern analyzer.

Everything adjustable lives here so the detectors themselves stay untouched.
Each switch may be overridden by an environment variable of the same name
(``DETECT_BULL_FLAG=false``), which lets a CI run widen or narrow the set
without a code change.
"""

import os

# ── Data ──────────────────────────────────────────────────────────────────────

PERIOD: int = 300            # Trading days of history to fetch
LOOKBACK: int = 120          # Pattern detection lookback window (trading days)
MIN_UPTREND_BARS: int = 20   # Minimum bars of prior uptrend
MIN_UPTREND_PCT: float = 0.15   # Minimum prior advance


def _flag(name: str, default: bool) -> bool:
    """Read a DETECT_* switch from the environment, falling back to *default*."""
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


# ── Detector switches ─────────────────────────────────────────────────────────
# Defaults enable only the patterns with the strongest published completion
# rates. The rest are implemented and tested but off, because enabling all 29
# produces more noise than signal on a watchlist-sized universe.

# Bullish continuation
DETECT_BULL_FLAG: bool = _flag("DETECT_BULL_FLAG", True)                      # ~67% completion
DETECT_BULL_PENNANT: bool = _flag("DETECT_BULL_PENNANT", False)
DETECT_ASCENDING_TRIANGLE: bool = _flag("DETECT_ASCENDING_TRIANGLE", True)    # ~72% completion
DETECT_SYMMETRICAL_TRIANGLE_UP: bool = _flag("DETECT_SYMMETRICAL_TRIANGLE_UP", False)
DETECT_BULLISH_RECTANGLE: bool = _flag("DETECT_BULLISH_RECTANGLE", False)
DETECT_CUP_AND_HANDLE: bool = _flag("DETECT_CUP_AND_HANDLE", True)            # ~61% completion
DETECT_RISING_CHANNEL: bool = _flag("DETECT_RISING_CHANNEL", False)
DETECT_CONTINUATION_GAP: bool = _flag("DETECT_CONTINUATION_GAP", False)
DETECT_HIGH_TIGHT_FLAG: bool = _flag("DETECT_HIGH_TIGHT_FLAG", False)

# Bearish continuation
DETECT_BEAR_FLAG: bool = _flag("DETECT_BEAR_FLAG", True)                      # ~67% completion
DETECT_BEAR_PENNANT: bool = _flag("DETECT_BEAR_PENNANT", False)
DETECT_DESCENDING_TRIANGLE: bool = _flag("DETECT_DESCENDING_TRIANGLE", True)  # ~64% completion
DETECT_SYMMETRICAL_TRIANGLE_DOWN: bool = _flag("DETECT_SYMMETRICAL_TRIANGLE_DOWN", False)
DETECT_BEARISH_RECTANGLE: bool = _flag("DETECT_BEARISH_RECTANGLE", False)
DETECT_FALLING_CHANNEL: bool = _flag("DETECT_FALLING_CHANNEL", False)
DETECT_DOWNSIDE_GAP: bool = _flag("DETECT_DOWNSIDE_GAP", False)
DETECT_MEASURED_MOVE_DOWN: bool = _flag("DETECT_MEASURED_MOVE_DOWN", False)

# Top reversal
DETECT_HEAD_AND_SHOULDERS: bool = _flag("DETECT_HEAD_AND_SHOULDERS", True)    # ~83% completion, avg -16% after neckline break
DETECT_DOUBLE_TOP: bool = _flag("DETECT_DOUBLE_TOP", True)                    # ~76% completion, avg -18%
DETECT_RISING_WEDGE: bool = _flag("DETECT_RISING_WEDGE", False)
DETECT_BEARISH_ENGULFING: bool = _flag("DETECT_BEARISH_ENGULFING", False)
DETECT_EVENING_STAR: bool = _flag("DETECT_EVENING_STAR", False)
DETECT_TRIPLE_TOP: bool = _flag("DETECT_TRIPLE_TOP", False)

# Bottom reversal
DETECT_INVERSE_HEAD_AND_SHOULDERS: bool = _flag("DETECT_INVERSE_HEAD_AND_SHOULDERS", True)  # ~89% completion, avg +38%
DETECT_DOUBLE_BOTTOM: bool = _flag("DETECT_DOUBLE_BOTTOM", True)              # ~78% completion, avg +35%
DETECT_FALLING_WEDGE: bool = _flag("DETECT_FALLING_WEDGE", False)
DETECT_ROUNDING_BOTTOM: bool = _flag("DETECT_ROUNDING_BOTTOM", False)
DETECT_BULLISH_ENGULFING: bool = _flag("DETECT_BULLISH_ENGULFING", False)
DETECT_MORNING_STAR: bool = _flag("DETECT_MORNING_STAR", False)

# ── Charting ──────────────────────────────────────────────────────────────────

CHART_LOOKBACK: int = 60     # Bars shown on the pattern chart

# ── Signal adjudication ───────────────────────────────────────────────────────

# Minimum share-of-score edge before one direction overrides the other.
# At 0.30 a 65/35 split is still treated as unclear; only 70/30 or wider
# adjudicates. A lower threshold fires on distributions that are not
# meaningfully directional.
ADJUDICATION_MIN_EDGE: float = 0.30
