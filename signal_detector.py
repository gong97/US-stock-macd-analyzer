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
function stays for research and to gate the ML overlay. Skill 4 was the one
effective flag, so danger_label is what the report shows.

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


def skill_1_pullback_to_ma(df: pd.DataFrame) -> bool:
    """Price touches SMA5/10 within ±1%, RV < 0.7, trend up."""
    if len(df) < 6 or "close" not in df.columns or "volume" not in df.columns:
        return False

    last_close = df["close"].iloc[-1]
    rv = compute_relative_volume(df["volume"])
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


def skill_2_low_zone_activity(df: pd.DataFrame) -> bool:
    """Price within 120% of 60-day low, RV 1.0–2.5, prev 5-day avg RV < 0.8."""
    if len(df) < 61 or "close" not in df.columns or "volume" not in df.columns:
        return False

    last_close = df["close"].iloc[-1]
    low_60 = df["close"].iloc[-60:].min()
    if pd.isna(low_60) or low_60 <= 0 or last_close > 1.2 * low_60:
        return False

    rv = compute_relative_volume(df["volume"])
    rv_last = rv.iloc[-1]
    if pd.isna(rv_last) or not (1.0 <= rv_last <= 2.5):
        return False

    prev_avg = rv.iloc[-6:-1].mean()
    if pd.isna(prev_avg) or prev_avg >= 0.8:
        return False

    return True


def skill_3_high_rv_risk(df: pd.DataFrame) -> bool:
    """RV > 3.0 and daily change < 7% — danger signal."""
    if len(df) < 2 or "close" not in df.columns or "volume" not in df.columns:
        return False

    rv = compute_relative_volume(df["volume"])
    rv_last = rv.iloc[-1]
    if pd.isna(rv_last) or rv_last <= 3.0:
        return False

    prev_close = df["close"].iloc[-2]
    last_close = df["close"].iloc[-1]
    if pd.isna(prev_close) or prev_close <= 0:
        return False

    return bool(abs(last_close - prev_close) / prev_close < 0.07)


def skill_4_high_zone_surge_risk(df: pd.DataFrame) -> bool:
    """RV > 4.0, change > 5%, price > 80% of 60-day high — extreme danger."""
    if len(df) < 61 or "close" not in df.columns or "volume" not in df.columns:
        return False

    rv = compute_relative_volume(df["volume"])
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


def skill_5_low_volume_consolidation(df: pd.DataFrame) -> bool:
    """3-day max RV < 0.5, 3-day price range < 3%, trend up."""
    if len(df) < 5 or "close" not in df.columns or "volume" not in df.columns:
        return False

    rv = compute_relative_volume(df["volume"])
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


EXTREME_DANGER_LABEL = "🚨 Extreme Danger"
DANGER_LABEL = "⚠️ Danger (unvalidated)"


def danger_label(skill_3: bool, skill_4: bool) -> str | None:
    """The report's only verdict from the six skills, or None.

    Skill 4 wins when both fire: it is the flag that tested effective (t -1.94
    against a permutation threshold of 1.71). compute_composite_score shows the
    milder skill-3 label in that case, which understated the validated one.
    Skill 3 failed the same test; it is kept as a guard, and its label says so.
    """
    if skill_4:
        return EXTREME_DANGER_LABEL
    if skill_3:
        return DANGER_LABEL
    return None


def compute_composite_score(
    df: pd.DataFrame,
    has_macd_divergence: bool = False,
) -> tuple[float, str]:
    """Return (score, signal_label) applying the composite scoring formula."""
    s1 = skill_1_pullback_to_ma(df)
    s2 = skill_2_low_zone_activity(df)
    s3 = skill_3_high_rv_risk(df)
    s4 = skill_4_high_zone_surge_risk(df)
    s5 = skill_5_low_volume_consolidation(df)
    s6 = skill_6_trend_filter(df)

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


# ── ML confirmation ───────────────────────────────────────────────────────────

# Percentile thresholds at which the model's ranking modifies a technical
# signal. Symmetric by design: if the top quintile earns a point, the bottom
# quintile should lose one, or the score inflates over time.
ML_BULLISH_RANK = float(os.environ.get("ML_BULLISH_RANK", "0.80"))
ML_BEARISH_RANK = float(os.environ.get("ML_BEARISH_RANK", "0.20"))


def apply_ml_confirmation(
    composite_score: float,
    signal_label: str,
    ml_rank: float | None,
    bullish_rank: float = ML_BULLISH_RANK,
    bearish_rank: float = ML_BEARISH_RANK,
) -> tuple[float, int, str]:
    """Let the model's cross-sectional rank confirm or downgrade a signal.

    Args:
        composite_score: the six-skill score from compute_composite_score
        signal_label:    its label; danger labels take precedence over the model
        ml_rank:         percentile in today's cross-section, 0 weakest to 1
                         strongest, or None when no model is available

    Returns:
        (final_score, ml_adjustment, status)

    Two rules do most of the work here, and both are deliberate:

    **The model cannot create a buy on its own.** A score of 0 stays 0 no
    matter how highly ranked the name is. The model ranks; it does not
    originate. Without that, every run would surface the top-ranked names
    whether or not anything technical happened, and a cross-sectional rank
    always has a top quintile -- even on a day when nothing is worth buying.

    **Danger overrides everything.** High relative volume in a high zone means
    do not touch it, and a model that has not seen that risk is not entitled to
    override it.
    """
    score = max(0.0, float(composite_score))
    label = (signal_label or "").strip()

    # compute_composite_score already zeroes the score on danger, but the
    # label is what carries the reason, and it must not be silently upgraded.
    if "Danger" in label:
        return 0.0, 0, "blocked_by_danger"

    if score == 0:
        return 0.0, 0, "no_technical_setup"

    if ml_rank is None or not isinstance(ml_rank, (int, float)) or ml_rank != ml_rank:
        return score, 0, "ml_unavailable"

    if ml_rank >= bullish_rank:
        return score + 1, 1, "confirmed"

    if ml_rank <= bearish_rank:
        return max(0.0, score - 1), -1, "downgraded"

    return score, 0, "neutral"


def final_signal_label(final_score: float, ml_status: str, base_label: str) -> str:
    """Label the post-ML score, keeping why it changed visible.

    The base label is preserved when the model stayed out of it, so a reader
    can tell "the model agreed" from "the model had no opinion".
    """
    if ml_status == "blocked_by_danger":
        return base_label

    if ml_status == "confirmed":
        return f"{base_label} + ML confirmed"

    if ml_status == "downgraded":
        if final_score <= 0:
            return "ML downgraded to no-trade"
        return f"{base_label} - ML doubts"

    return base_label
