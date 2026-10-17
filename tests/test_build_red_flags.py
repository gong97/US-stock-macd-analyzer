"""build_red_flags: quality flags and company risks from the US valuation template."""

from build_red_flags import extract_company_risks, extract_red_flags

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
