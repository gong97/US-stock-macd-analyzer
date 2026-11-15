"""
signal_detector.py — Six Skills Scanner and Composite Score Module

Responsibilities:
  - Compute Relative Volume (volume / rolling mean) as a proxy for turnover rate
  - Evaluate six trading skills based on price, volume, and trend conditions
  - Compute a composite buy score from the active skills
  - Classify signal strength into labeled categories

The six skills are:
  Skill 1: Pullback to MA (price touches SMA5/10 with volume contraction)
  Skill 2: Low-zone activity (price near 60-day low with moderate volume)
  Skill 3: High RV risk — danger signal (high relative volume, no breakout)
  Skill 4: High-zone surge risk — extreme danger (very high RV near 60-day high)
  Skill 5: Low-volume consolidation (tight range, low volume, uptrend)
  Skill 6: Trend filter (positive SMA20 slope, price above SMA20)

Composite score formula: (s1 + s2 + s5) * s6 + macd_boost
  - Zeroed when Skill 3 or Skill 4 is active (danger override)
  - MACD divergence boost adds +1 when a bullish divergence is confirmed

The composite score is retired from the report (2026-09-29). Tested on the
S&P 500 2016-2026 (scripts/skill_eval.py, pre-registered), none of the bonus
flags nor the score itself had a measurable edge, and "Strong Buy" leaned
negative in both halves. The report no longer sorts or labels by it; the
function stays for research (it no longer gates the ML rank, which is never
scored since 2026-10-06). Skill 4 was the one
effective flag, so danger_label is what the report shows -- since 2026-11-11 as a
weak reference on the muted detail line, not a bold verdict: its evidence is marginal (t -1.94 against a
permutation threshold of 1.71) and a technical rule with no theory behind it; the ledger-wide check
(Macd-Qlib-Analyzer scripts/ledger_fdr_check.py) puts its Bayesian p at 0.82 on a 2% prior, i.e. more
likely false than true. Forward review skill4-forward (2028-11-15) decides whether it earns more.

All text labels are English/ASCII only — no CJK characters.
"""

from __future__ import annotations

import os

import pandas as pd


def compute_relative_volume(
    volume: pd.Series,
    window: int = 20,
) -> pd.Series:
    """Return volume / rolling_mean(volume, window)."""
    rolling_mean = volume.shift(1).rolling(window=window, min_periods=window).mean()
    return volume / rolling_mean


def skill_1_pullback_to_ma(df: pd.DataFrame, rv: pd.Series | None = None) -> bool:
    """Price touches SMA5/10 within ±1%, RV < 0.7, trend up."""
    if len(df) < 6 or "close" not in df.columns or "volume" not in df.columns:
        return False

    last_close = df["close"].iloc[-1]
    rv = compute_relative_volume(df["volume"]) if rv is None else rv
    if pd.isna(rv.iloc[-1]) or rv.iloc[-1] >= 0.7:
        return False

    touch_close = False
    for sma in ("sma5", "sma10"):
        if sma in df.columns:
            sma_value = df[sma].iloc[-1]
            if pd.notna(sma_value) and sma_value > 0:
                if abs(last_close - sma_value) / sma_value <= 0.01:
                    touch_close = True
                    break
    if not touch_close:
        return False

    return bool(last_close > df["close"].iloc[-6])


def skill_2_low_zone_activity(df: pd.DataFrame, rv: pd.Series | None = None) -> bool:
    """Price within 120% of 60-day low, RV 1.0–2.5, prev 5-day avg RV < 0.8."""
    if len(df) < 61 or "close" not in df.columns or "volume" not in df.columns:
        return False

    last_close = df["close"].iloc[-1]
    low_60 = df["close"].iloc[-60:].min()
    if pd.isna(low_60) or low_60 <= 0 or last_close > 1.2 * low_60:
        return False

    rv = compute_relative_volume(df["volume"]) if rv is None else rv
    rv_last = rv.iloc[-1]
    if pd.isna(rv_last) or not (1.0 <= rv_last <= 2.5):
        return False

    prev_avg = rv.iloc[-6:-1].mean()
    if pd.isna(prev_avg) or prev_avg >= 0.8:
        return False

    return True


def skill_3_high_rv_risk(df: pd.DataFrame, rv: pd.Series | None = None) -> bool:
    """RV > 3.0 and daily change < 7% — danger signal."""
    if len(df) < 2 or "close" not in df.columns or "volume" not in df.columns:
        return False

    rv = compute_relative_volume(df["volume"]) if rv is None else rv
    rv_last = rv.iloc[-1]
    if pd.isna(rv_last) or rv_last <= 3.0:
        return False

    prev_close = df["close"].iloc[-2]
    last_close = df["close"].iloc[-1]
    if pd.isna(prev_close) or prev_close <= 0:
        return False

    return bool(abs(last_close - prev_close) / prev_close < 0.07)


def skill_4_high_zone_surge_risk(df: pd.DataFrame, rv: pd.Series | None = None) -> bool:
    """RV > 4.0, change > 5%, price > 80% of 60-day high — extreme danger."""
    if len(df) < 61 or "close" not in df.columns or "volume" not in df.columns:
        return False

    rv = compute_relative_volume(df["volume"]) if rv is None else rv
    rv_last = rv.iloc[-1]
    if pd.isna(rv_last) or rv_last <= 4.0:
        return False

    prev_close = df["close"].iloc[-2]
    last_close = df["close"].iloc[-1]
    if pd.isna(prev_close) or prev_close <= 0:
        return False

    if abs(last_close - prev_close) / prev_close <= 0.05:
        return False

    high_60 = df["close"].iloc[-60:].max()
    if pd.isna(high_60) or high_60 <= 0:
        return False

    return bool(last_close > 0.8 * high_60)


def skill_5_low_volume_consolidation(df: pd.DataFrame, rv: pd.Series | None = None) -> bool:
    """3-day max RV < 0.5, 3-day price range < 3%, trend up."""
    if len(df) < 5 or "close" not in df.columns or "volume" not in df.columns:
        return False

    rv = compute_relative_volume(df["volume"]) if rv is None else rv
    last_three_rv = rv.iloc[-3:]
    if last_three_rv.isna().any() or last_three_rv.max() >= 0.5:
        return False

    last_three_close = df["close"].iloc[-3:]
    if last_three_close.min() <= 0:
        return False

    if (last_three_close.max() - last_three_close.min()) / last_three_close.min() >= 0.03:
        return False

    return bool(df["close"].iloc[-1] > df["close"].iloc[-4])


def skill_6_trend_filter(df: pd.DataFrame) -> bool:
    """20-day SMA slope positive over 5 bars and price above SMA20."""
    if len(df) < 26 or "close" not in df.columns or "sma20" not in df.columns:
        return False

    sma20 = df["sma20"].iloc[-6:]
    if sma20.isna().any():
        return False

    if sma20.iloc[-1] <= sma20.iloc[0]:
        return False

    last_close = df["close"].iloc[-1]
    return bool(pd.notna(last_close) and last_close > sma20.iloc[-1])


# Report labels (2026-11-11): weak references, worded as what they are. compute_composite_score keeps its
# old labels; it is research only and never reaches the report.
EXTREME_DANGER_LABEL = "Surge near 60-day high (weak evidence)"
DANGER_LABEL = "High volume, no breakout (no edge in test)"


def danger_label(skill_3: bool, skill_4: bool) -> str | None:
    """The report's only verdict from the six skills, or None.

    Skill 4 wins when both fire: it is the flag that passed (t -1.94 against a
    permutation threshold of 1.71), narrowly -- the report shows it as a weak
    reference. Skill 3 failed the same test; it is kept as a guard, and its
    label says so.
    """
    if skill_4:
        return EXTREME_DANGER_LABEL
    if skill_3:
        return DANGER_LABEL
    return None


def evaluate_skills(df: pd.DataFrame, rv: pd.Series | None = None) -> dict[str, bool]:
    """All six flags in one pass, relative volume computed once.

    Skills 1-5 each take the relative volume series; passing *rv* (or letting
    this compute it) saves five recomputations per ticker. Skill 6 does not
    use it.
    """
    if rv is None and "volume" in df.columns:
        rv = compute_relative_volume(df["volume"])
    return {
        "skill_1": bool(skill_1_pullback_to_ma(df, rv=rv)),
        "skill_2": bool(skill_2_low_zone_activity(df, rv=rv)),
        "skill_3": bool(skill_3_high_rv_risk(df, rv=rv)),
        "skill_4": bool(skill_4_high_zone_surge_risk(df, rv=rv)),
        "skill_5": bool(skill_5_low_volume_consolidation(df, rv=rv)),
        "skill_6": bool(skill_6_trend_filter(df)),
    }


def composite_from_flags(
    flags: dict[str, bool],
    has_macd_divergence: bool = False,
) -> tuple[float, str]:
    """Return (score, signal_label) from flags already computed by evaluate_skills."""
    s1, s2, s3, s4, s5, s6 = (flags[f"skill_{i}"] for i in range(1, 7))

    if s3 or s4:
        label = "⚠️ Danger" if s3 else "🚨 Extreme Danger"
        return 0.0, label

    score = (int(s1) + int(s2) + int(s5)) * int(s6)
    if has_macd_divergence:
        score += 1

    if score >= 2:
        label = "🔥 Strong Buy"
    elif score == 1 and has_macd_divergence:
        label = "🎯 Divergence Confirmed"
    elif score == 1:
        label = "📌 Watch Opportunity"
    else:
        label = "—"

    return float(score), label


def compute_composite_score(
    df: pd.DataFrame,
    has_macd_divergence: bool = False,
) -> tuple[float, str]:
    """Return (score, signal_label) applying the composite scoring formula."""
    return composite_from_flags(evaluate_skills(df), has_macd_divergence)


# ── ML ──────────────────────────────────────────────────────────────────────
# The model's rank is shown as a weak reference and never changes a score or
# a label (decided 2026-10-06, as in the A-share report). The confirm /
# downgrade rules that used to live here were removed with that decision.


