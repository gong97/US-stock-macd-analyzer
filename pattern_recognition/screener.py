"""Cheap O(n) pre-screen that decides which detectors are worth running.

Before any pattern detection, a handful of linear scans establish which
preconditions a ticker satisfies. Detectors declare the flag they depend on,
and those whose flag is False are skipped entirely.

Typical effect:
  - range-bound names skip every flag and pennant (no surge or plunge)
  - strong uptrends skip all bearish patterns
  - names with no gaps skip the gap patterns

In practice 60-70% of tickers end up running only 3-6 detectors.
"""

import logging
from dataclasses import dataclass

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# ── Parameters ────────────────────────────────────────────────────────────────
_UPTREND_BARS = 20            # Uptrend detection window
_UPTREND_PCT = 0.10           # Minimum advance to count as an uptrend
_DOWNTREND_BARS = 20          # Downtrend detection window
_DOWNTREND_PCT = 0.08         # Minimum decline to count as a downtrend
_SURGE_BARS = 15              # Surge detection window
_SURGE_PCT = 0.12             # Minimum surge (precondition for flags/pennants)
_PLUNGE_BARS = 15             # Plunge detection window
_PLUNGE_PCT = 0.10            # Minimum plunge
_BIG_SURGE_BARS = 25          # Large-surge window (high tight flag)
_BIG_SURGE_PCT = 0.35         # Minimum large surge
_GAP_SCAN_BARS = 5            # Scan this many recent bars for gaps
_CHANNEL_BARS = 30            # Minimum bars for channel detection
_CHANNEL_R2 = 0.65            # Minimum linear-fit R^2 for a channel
_CONSOLIDATION_BARS = 15      # Minimum bars for a consolidation box
_CONSOLIDATION_MAX_RANGE = 0.12   # Maximum box amplitude
_REVERSAL_UPTREND_BARS = 30       # Prior-advance window for top reversals
_REVERSAL_UPTREND_PCT = 0.12      # Minimum prior advance for top reversals
_HIGH_ZONE_BARS = 30              # High/low zone detection window
_HIGH_ZONE_TOL = 0.08             # Within 8% of the recent extreme counts as in-zone


@dataclass
class ScreenFlags:
    """Which pattern preconditions a ticker currently satisfies."""

    uptrend: bool             # Recent uptrend (ascending triangle, rectangle, cup, channel)
    downtrend: bool           # Recent downtrend (descending triangle, rectangle, channel)
    surge: bool               # Recent surge (bull flag, pennant)
    plunge: bool              # Recent plunge (bear flag, pennant, measured move)
    big_surge: bool           # Large recent surge (high tight flag)
    gap_up: bool              # Recent upside gap (continuation gap)
    gap_down: bool            # Recent downside gap
    rising_channel: bool      # Price in a rising channel
    falling_channel: bool     # Price in a falling channel
    consolidating: bool       # Sideways consolidation (rectangle, cup handle)
    at_top: bool              # Near recent highs after an advance (top reversals)
    at_bottom: bool           # Near recent lows after a decline (bottom reversals)
    uptrend_not_bottom: bool  # Uptrend but not near lows (cup and handle)

    def summary(self) -> str:
        """Names of all True flags, for logging."""
        flags = [k for k, v in self.__dict__.items() if v]
        return ", ".join(flags) if flags else "none"


def screen(df: pd.DataFrame) -> ScreenFlags:
    """Run the pre-screen for one ticker.

    Every computation here is a linear scan; no scipy, no argrelextrema. The
    screen must stay cheap enough that running it is always worth it.

    Args:
        df: OHLCV frame indexed by date. Insufficient history yields all-False.
    """
    _false = ScreenFlags(
        uptrend=False, downtrend=False, surge=False, plunge=False,
        big_surge=False, gap_up=False, gap_down=False,
        rising_channel=False, falling_channel=False,
        consolidating=False, at_top=False, at_bottom=False,
        uptrend_not_bottom=False,
    )

    if df is None or len(df) < max(_UPTREND_BARS, _CHANNEL_BARS) + 5:
        return _false

    closes = df["close"].values
    highs = df["high"].values
    lows = df["low"].values
    opens = df["open"].values
    n = len(closes)

    # ── Trend ─────────────────────────────────────────────────────────────────
    ref_up = closes[-(1 + _UPTREND_BARS)]
    ref_down = closes[-(1 + _DOWNTREND_BARS)]
    current = closes[-1]

    uptrend = (current - ref_up) / ref_up > _UPTREND_PCT
    downtrend = (ref_down - current) / ref_down > _DOWNTREND_PCT

    # ── Surge / plunge ────────────────────────────────────────────────────────
    window_surge = closes[-(1 + _SURGE_BARS):-1]
    window_plunge = closes[-(1 + _PLUNGE_BARS):-1]

    surge = (
        len(window_surge) > 0
        and (current - window_surge.min()) / window_surge.min() > _SURGE_PCT
    )
    plunge = (
        len(window_plunge) > 0
        and (window_plunge.max() - current) / window_plunge.max() > _PLUNGE_PCT
    )

    # ── Large surge (high tight flag) ─────────────────────────────────────────
    window_big = closes[-(1 + _BIG_SURGE_BARS):-1]
    big_surge = (
        len(window_big) > 0
        and (current - window_big.min()) / window_big.min() > _BIG_SURGE_PCT
    )

    # ── Gaps ──────────────────────────────────────────────────────────────────
    gap_up = False
    gap_down = False
    scan_start = max(1, n - _GAP_SCAN_BARS)
    for i in range(scan_start, n):
        if opens[i] > highs[i - 1] and lows[i] > highs[i - 1]:
            gap_up = True
        if opens[i] < lows[i - 1] and highs[i] < lows[i - 1]:
            gap_down = True

    # ── Channels ──────────────────────────────────────────────────────────────
    rising_channel = False
    falling_channel = False
    if n >= _CHANNEL_BARS:
        x = np.arange(_CHANNEL_BARS, dtype=float)
        seg_h = highs[-_CHANNEL_BARS:]
        seg_l = lows[-_CHANNEL_BARS:]

        # R^2 gauges how orderly the channel is; both rails must qualify.
        r2_h = _r_squared(x, seg_h)
        r2_l = _r_squared(x, seg_l)

        if r2_h >= _CHANNEL_R2 and r2_l >= _CHANNEL_R2:
            slope_h = _slope(x, seg_h)
            slope_l = _slope(x, seg_l)
            if slope_h > 0 and slope_l > 0:
                rising_channel = True
            elif slope_h < 0 and slope_l < 0:
                falling_channel = True

    # ── Consolidation ─────────────────────────────────────────────────────────
    consolidating = False
    if n >= _CONSOLIDATION_BARS:
        seg_c = closes[-_CONSOLIDATION_BARS:]
        rng = (seg_c.max() - seg_c.min()) / seg_c.min()
        consolidating = rng <= _CONSOLIDATION_MAX_RANGE

    # ── High zone: prior advance plus price near the recent high ──────────────
    at_top = False
    if n >= _REVERSAL_UPTREND_BARS + _HIGH_ZONE_BARS:
        rev_ref = closes[-(1 + _REVERSAL_UPTREND_BARS)]
        rev_pct = (current - rev_ref) / rev_ref
        recent_high = highs[-_HIGH_ZONE_BARS:].max()
        dist_from_high = (recent_high - current) / recent_high
        at_top = rev_pct >= _REVERSAL_UPTREND_PCT and dist_from_high <= _HIGH_ZONE_TOL

    # ── Low zone: prior decline plus price near the recent low ────────────────
    at_bottom = False
    if n >= _REVERSAL_UPTREND_BARS + _HIGH_ZONE_BARS:
        rev_ref_down = closes[-(1 + _REVERSAL_UPTREND_BARS)]
        rev_pct_down = (rev_ref_down - current) / rev_ref_down
        recent_low = lows[-_HIGH_ZONE_BARS:].min()
        dist_from_low = (current - recent_low) / recent_low
        at_bottom = (
            rev_pct_down >= _REVERSAL_UPTREND_PCT and dist_from_low <= _HIGH_ZONE_TOL
        )

    flags = ScreenFlags(
        uptrend=uptrend,
        downtrend=downtrend,
        surge=surge,
        plunge=plunge,
        big_surge=big_surge,
        gap_up=gap_up,
        gap_down=gap_down,
        rising_channel=rising_channel,
        falling_channel=falling_channel,
        consolidating=consolidating,
        at_top=at_top,
        at_bottom=at_bottom,
        uptrend_not_bottom=uptrend and not at_bottom,
    )
    logger.debug("pre-screen flags: %s", flags.summary())
    return flags


# ── Internal helpers ──────────────────────────────────────────────────────────

def _slope(x: np.ndarray, y: np.ndarray) -> float:
    """Least-squares slope, hand-rolled to keep scipy out of the pre-screen."""
    x_mean = x.mean()
    y_mean = y.mean()
    denom = ((x - x_mean) ** 2).sum()
    if denom == 0:
        return 0.0
    return float(((x - x_mean) * (y - y_mean)).sum() / denom)


def _r_squared(x: np.ndarray, y: np.ndarray) -> float:
    """R^2 of a linear fit, measuring how cleanly the points form a line."""
    x_mean = x.mean()
    y_mean = y.mean()
    denom_x = ((x - x_mean) ** 2).sum()
    if denom_x == 0:
        return 0.0
    slope = ((x - x_mean) * (y - y_mean)).sum() / denom_x
    intercept = y_mean - slope * x_mean
    y_pred = slope * x + intercept
    ss_res = ((y - y_pred) ** 2).sum()
    ss_tot = ((y - y_mean) ** 2).sum()
    if ss_tot == 0:
        return 1.0
    return float(1 - ss_res / ss_tot)
