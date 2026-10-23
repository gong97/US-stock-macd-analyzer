"""build_red_flags: quality flags and company risks from the US valuation template."""

from build_red_flags import classify_flag, extract_company_risks, extract_red_flags

REPORT = """# Example Corp (EXM) Valuation Analysis

## 2. Data Sources and Quality Checks

| Item | Value |
|---|---|
| Audit opinion | ⚠️ Material weakness disclosed in FY2025 10-K |
| Goodwill / equity | 12% ✅ |

- Receivables grew 40% vs revenue 8% -- a red flag for revenue quality.
- No material weakness in prior years.
- Segment data for FY2022 was not available.

## 10. Key Risks

**Company**
- Customer concentration: top client is 35% of revenue.
- Pending restatement of FY2024 segment results.

**Industry**
- Cyclical end markets.
"""


def test_flags_keep_marked_and_named_items_only():
    flags = extract_red_flags(REPORT)
    assert flags == [
        "Audit opinion: ⚠️ Material weakness disclosed in FY2025 10-K",
        "Receivables grew 40% vs revenue 8% -- a red flag for revenue quality.",
    ]


def test_company_risks_stop_at_next_group():
    assert extract_company_risks(REPORT) == [
        "Customer concentration: top client is 35% of revenue.",
        "Pending restatement of FY2024 segment results.",
    ]


def test_clean_report_has_no_flags():
    text = "## 2. Data Sources and Quality Checks\n\n- data quality 100/100, 0 critical issues, no red flags.\n"
    assert extract_red_flags(text) == []


def test_negated_red_flag_list_is_not_a_flag():
    """AMZN 2026-10: the only "flag" extracted was a sentence saying there were none."""
    text = ("## 2. Data Sources and Quality Checks\n\n"
            "- No goodwill, going-concern, or audit-opinion red flags surfaced in the search.\n"
            "- Receivables grew 40% vs revenue 8% -- a red flag for revenue quality.\n")
    assert extract_red_flags(text) == ["Receivables grew 40% vs revenue 8% -- a red flag for revenue quality."]


def test_flag_kinds():
    assert classify_flag("Audit opinion: ⚠️ Material weakness disclosed in FY2025 10-K") == "major"
    assert classify_flag("⚠️ Pending restatement of FY2024 segment results") == "major"
    assert classify_flag("🚩 SEC opened an investigation into revenue recognition") == "major"
    assert classify_flag("Receivables grew 40% vs revenue 8% -- a red flag for revenue quality.") == "other"
    assert classify_flag("⚠️ Goodwill is 45% of equity; no material weakness and no restatement") == "other"
