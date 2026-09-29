import pandas as pd
import pytest

import signal_detector as sd


def test_relative_volume_formula_property() -> None:
    volume = pd.Series([float(i) for i in range(1, 31)])
    rv = sd.compute_relative_volume(volume, window=5)

    assert rv.iloc[:5].isna().all()
    for i in range(5, len(volume)):
        expected = volume.iloc[i] / volume.iloc[i - 5 : i].mean()
        assert rv.iloc[i] == pytest.approx(expected)


def test_compute_composite_score_formula_invariant(monkeypatch) -> None:
    dummy_df = pd.DataFrame({"close": [1.0, 1.1], "volume": [1.0, 1.0], "sma20": [1.0, 1.1]})

    def patch_skill(name: str, value: bool) -> None:
        monkeypatch.setattr(sd, name, lambda df: value)

    for s1 in (False, True):
        for s2 in (False, True):
            for s3 in (False, True):
                for s4 in (False, True):
                    for s5 in (False, True):
                        for s6 in (False, True):
                            for has_div in (False, True):
                                patch_skill("skill_1_pullback_to_ma", s1)
                                patch_skill("skill_2_low_zone_activity", s2)
                                patch_skill("skill_3_high_rv_risk", s3)
                                patch_skill("skill_4_high_zone_surge_risk", s4)
                                patch_skill("skill_5_low_volume_consolidation", s5)
                                patch_skill("skill_6_trend_filter", s6)

                                score, label = sd.compute_composite_score(dummy_df, has_macd_divergence=has_div)

                                if s3 or s4:
                                    expected_score = 0.0
                                    expected_label = "⚠️ Danger" if s3 else "🚨 Extreme Danger"
                                else:
                                    expected_score = float((int(s1) + int(s2) + int(s5)) * int(s6) + (1 if has_div else 0))
                                    if expected_score >= 2:
                                        expected_label = "🔥 Strong Buy"
                                    elif expected_score == 1 and has_div:
                                        expected_label = "🎯 Divergence Confirmed"
                                    elif expected_score == 1:
                                        expected_label = "📌 Watch Opportunity"
                                    else:
                                        expected_label = "—"

                                assert score == expected_score
                                assert label == expected_label


@pytest.mark.parametrize(
    "s1,s2,s3,s4,s5,s6,has_div,expected_label",
    [
        (True, True, False, False, True, True, False, "🔥 Strong Buy"),
        (False, False, False, False, False, True, True, "🎯 Divergence Confirmed"),
        (False, False, False, False, True, True, False, "📌 Watch Opportunity"),
        (False, False, False, False, False, True, False, "—"),
        (False, False, True, False, False, True, False, "⚠️ Danger"),
        (False, False, False, True, False, True, False, "🚨 Extreme Danger"),
    ],
)
def test_compute_composite_score_classification_thresholds(
    monkeypatch,
    s1,
    s2,
    s3,
    s4,
    s5,
    s6,
    has_div,
    expected_label,
) -> None:
    dummy_df = pd.DataFrame({"close": [1.0, 1.1], "volume": [1.0, 1.0], "sma20": [1.0, 1.1]})
    monkeypatch.setattr(sd, "skill_1_pullback_to_ma", lambda df: s1)
    monkeypatch.setattr(sd, "skill_2_low_zone_activity", lambda df: s2)
    monkeypatch.setattr(sd, "skill_3_high_rv_risk", lambda df: s3)
    monkeypatch.setattr(sd, "skill_4_high_zone_surge_risk", lambda df: s4)
    monkeypatch.setattr(sd, "skill_5_low_volume_consolidation", lambda df: s5)
    monkeypatch.setattr(sd, "skill_6_trend_filter", lambda df: s6)

    score, label = sd.compute_composite_score(dummy_df, has_macd_divergence=has_div)

    assert label == expected_label
    if s3 or s4:
        assert score == 0.0
    elif expected_label == "—":
        assert score == 0.0
    elif expected_label == "📌 Watch Opportunity":
        assert score == 1.0
    elif expected_label == "🎯 Divergence Confirmed":
        assert score == 1.0
    else:
        assert score >= 2.0


# ── Danger label (the report's only six-skill verdict) ───────────────────────


def test_skill4_wins_when_both_danger_flags_fire() -> None:
    """Skill 4 tested effective; skill 3 did not. The validated label must show."""
    from signal_detector import EXTREME_DANGER_LABEL, danger_label

    assert danger_label(skill_3=True, skill_4=True) == EXTREME_DANGER_LABEL


def test_skill3_alone_is_labelled_unvalidated() -> None:
    from signal_detector import danger_label

    label = danger_label(skill_3=True, skill_4=False)
    assert "Danger" in label and "unvalidated" in label


def test_no_danger_no_label() -> None:
    from signal_detector import danger_label

    assert danger_label(skill_3=False, skill_4=False) is None
