# Pattern detector modules: 9 bullish continuation, 8 bearish continuation,
# 6 top reversal, 6 bottom reversal.
from . import (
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

__all__ = [
    # Bullish continuation
    "bull_flag", "bull_pennant", "ascending_triangle", "symmetrical_triangle",
    "bullish_rectangle", "cup_and_handle", "rising_channel",
    "continuation_gap", "high_tight_flag",
    # Bearish continuation
    "bear_flag", "bear_pennant", "descending_triangle", "symmetrical_triangle_down",
    "bearish_rectangle", "falling_channel", "downside_gap", "measured_move_down",
    # Top reversal
    "head_and_shoulders", "double_top", "rising_wedge",
    "bearish_engulfing", "evening_star", "triple_top",
    # Bottom reversal
    "inverse_head_and_shoulders", "double_bottom", "falling_wedge",
    "rounding_bottom", "bullish_engulfing", "morning_star",
]
