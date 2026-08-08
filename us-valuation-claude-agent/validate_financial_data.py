#!/usr/bin/env python3
"""
validate_financial_data.py — quality gate for US equity financial data.

Run before modeling. Produces a Markdown report of data-quality issues and a
confidence score, so a valuation built on bad inputs is caught at the input
stage rather than argued about at the conclusion.

Usage:
    python validate_financial_data.py --input data.json
    python validate_financial_data.py --input data.json --wacc 0.09 --terminal-growth 0.025

Expected JSON shape (all monetary values in USD millions):
    {
      "ticker": "AAPL",
      "basic_info":  {"current_price":..., "diluted_shares":..., "market_cap":...},
      "income_statement":  [{"fiscal_year":"2024","revenue":...,"net_income":..., ...}, ...],
      "balance_sheet":     [{"fiscal_year":"2024","cash":...,"total_debt":..., ...}, ...],
      "cashflow_statement":[{"fiscal_year":"2024","operating_cash_flow":...,"capex":..., ...}, ...]
    }

Checks that are specific to US filings, and absent from the A-share original:
  - stock-based compensation as a share of revenue and of operating cash flow
  - GAAP vs non-GAAP net income divergence
  - operating lease liabilities excluded from net debt (ASC 842)
  - fiscal year not ending in December, which breaks naive peer comparison
"""

import argparse
import json
import sys
from dataclasses import dataclass, field
from typing import Any, Optional

for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


# ─────────────────────────────────────────────
# Data structures
# ─────────────────────────────────────────────

@dataclass
class ValidationIssue:
    level: str           # 'CRITICAL' | 'WARNING' | 'INFO'
    category: str        # 'unit' | 'logic' | 'quality' | 'completeness'
    field: str
    message: str
    value_a: Any = None
    value_b: Any = None
    recommendation: str = ""


@dataclass
class ValidationResult:
    ticker: str
    issues: list[ValidationIssue] = field(default_factory=list)
    data_quality_score: float = 100.0
    confidence_level: str = "High"
    summary: str = ""

    def add_issue(self, issue: ValidationIssue) -> None:
        self.issues.append(issue)
        if issue.level == "CRITICAL":
            self.data_quality_score -= 15
        elif issue.level == "WARNING":
            self.data_quality_score -= 5
        self.data_quality_score = max(0.0, self.data_quality_score)

    def finalize(self) -> None:
        if self.data_quality_score >= 80:
            self.confidence_level = "High"
        elif self.data_quality_score >= 60:
            self.confidence_level = "Medium"
        else:
            self.confidence_level = "Low"

        criticals = sum(1 for i in self.issues if i.level == "CRITICAL")
        warnings = sum(1 for i in self.issues if i.level == "WARNING")
        self.summary = (
            f"Data quality: {self.data_quality_score:.0f}/100 | "
            f"Confidence: {self.confidence_level} | "
            f"Critical: {criticals} | Warnings: {warnings}"
        )


# ─────────────────────────────────────────────
# Helpers
# ─────────────────────────────────────────────

def safe_float(value: Any) -> Optional[float]:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def pct_change(a: Optional[float], b: Optional[float]) -> Optional[float]:
    if a is None or b is None or b == 0:
        return None
    return (a - b) / abs(b)


def find_field(record: dict, keywords: list[str]) -> tuple[str, Optional[float]]:
    """Locate a field whose name contains any keyword, case-insensitively.

    Statement field names vary by data source (``capex`` /
    ``capital_expenditures`` / ``purchases_of_ppe``), so the checks match on
    substrings rather than requiring one exact schema.
    """
    for key in record:
        lowered = str(key).lower()
        if any(kw in lowered for kw in keywords):
            return key, safe_float(record[key])
    return "", None


def latest(records: list) -> dict:
    return records[0] if records else {}


# ─────────────────────────────────────────────
# Checks
# ─────────────────────────────────────────────

def check_completeness(data: dict, result: ValidationResult) -> None:
    for section in (
        "basic_info", "income_statement", "balance_sheet", "cashflow_statement"
    ):
        if not data.get(section):
            result.add_issue(ValidationIssue(
                level="CRITICAL",
                category="completeness",
                field=section,
                message=f"Missing {section}; a full valuation is not possible",
                recommendation="Re-fetch from SEC EDGAR or supply the statements manually",
            ))

    basic = data.get("basic_info", {}) or {}
    for name in ("current_price", "diluted_shares", "market_cap"):
        value = safe_float(basic.get(name))
        if value is None or value == 0:
            result.add_issue(ValidationIssue(
                level="CRITICAL" if name == "current_price" else "WARNING",
                category="completeness",
                field=f"basic_info.{name}",
                message=f"{name} is missing or zero",
                recommendation="Supply price, diluted share count, and market cap",
            ))

    income = data.get("income_statement", []) or []
    if 0 < len(income) < 3:
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="completeness",
            field="income_statement",
            message=f"Only {len(income)} year(s) of income data; 3+ preferred",
            recommendation="Add historical 10-K figures to support trend analysis",
        ))


def check_market_cap_consistency(data: dict, result: ValidationResult) -> None:
    """Price x diluted shares should reconcile to reported market cap.

    A mismatch here almost always means a units error or a stale share count,
    and both invalidate every per-share figure downstream.
    """
    basic = data.get("basic_info", {}) or {}
    price = safe_float(basic.get("current_price"))
    shares = safe_float(basic.get("diluted_shares"))
    market_cap = safe_float(basic.get("market_cap"))

    if not all(v not in (None, 0) for v in (price, shares, market_cap)):
        return

    implied = price * shares
    delta = abs(implied - market_cap) / market_cap

    if delta > 0.10:
        result.add_issue(ValidationIssue(
            level="CRITICAL",
            category="unit",
            field="basic_info.market_cap",
            message=(
                f"price x diluted shares = {implied:,.0f}M but market_cap is "
                f"{market_cap:,.0f}M ({delta:.0%} apart)"
            ),
            value_a=implied,
            value_b=market_cap,
            recommendation=(
                "Check units: shares must be in millions. Also check for a "
                "stale share count or an unaccounted second share class."
            ),
        ))


def check_income_quality(data: dict, result: ValidationResult) -> None:
    """Compare earnings against the cash they generate."""
    income = data.get("income_statement", []) or []
    cashflow = data.get("cashflow_statement", []) or []

    if len(income) < 2 or not cashflow:
        return

    _, rev_now = find_field(income[0], ["revenue", "sales", "total_revenue"])
    _, rev_prev = find_field(income[1], ["revenue", "sales", "total_revenue"])
    _, ocf_now = find_field(cashflow[0], ["operating_cash", "cash_from_operations", "ocf"])

    if len(cashflow) >= 2:
        _, ocf_prev = find_field(
            cashflow[1], ["operating_cash", "cash_from_operations", "ocf"]
        )
        rev_growth = pct_change(rev_now, rev_prev)
        ocf_growth = pct_change(ocf_now, ocf_prev)

        if rev_growth is not None and ocf_growth is not None:
            gap = rev_growth - ocf_growth
            if abs(gap) > 0.50:
                result.add_issue(ValidationIssue(
                    level="WARNING",
                    category="quality",
                    field="revenue vs operating_cash_flow",
                    message=(
                        f"Revenue growth {rev_growth:+.1%} diverges from operating "
                        f"cash flow growth {ocf_growth:+.1%}"
                    ),
                    value_a=rev_growth,
                    value_b=ocf_growth,
                    recommendation=(
                        "Check revenue recognition timing, receivables build, "
                        "and any one-off working capital swing"
                    ),
                ))

    # Net income far above operating cash flow is the classic accrual warning.
    _, net_income = find_field(income[0], ["net_income", "net_earnings"])
    if net_income and ocf_now and ocf_now != 0:
        ratio = net_income / ocf_now
        if ratio > 1.3:
            result.add_issue(ValidationIssue(
                level="WARNING",
                category="quality",
                field="net_income / operating_cash_flow",
                message=(
                    f"Net income is {ratio:.2f}x operating cash flow; earnings "
                    "are not converting to cash"
                ),
                recommendation="Review accruals, receivables, and non-cash gains",
            ))


def check_stock_based_compensation(data: dict, result: ValidationResult) -> None:
    """SBC checks. US-specific and material for technology names.

    A company expensing 15% of revenue as stock issues real claims on future
    equity. Non-GAAP figures add SBC back, so an 'adjusted' margin can look
    healthy while shareholders are diluted every year. There is no close
    A-share analogue, so this check has no counterpart in the original.
    """
    income = data.get("income_statement", []) or []
    cashflow = data.get("cashflow_statement", []) or []
    if not income:
        return

    _, revenue = find_field(income[0], ["revenue", "sales"])
    _, sbc = find_field(
        cashflow[0] if cashflow else {},
        ["stock_based_comp", "share_based_comp", "sbc"],
    )

    if sbc is None:
        _, sbc = find_field(income[0], ["stock_based_comp", "share_based_comp", "sbc"])

    if sbc is None or not revenue:
        return

    sbc_pct = sbc / revenue
    if sbc_pct > 0.15:
        level, note = "CRITICAL", "very high"
    elif sbc_pct > 0.10:
        level, note = "WARNING", "high"
    else:
        return

    result.add_issue(ValidationIssue(
        level=level,
        category="quality",
        field="stock_based_compensation",
        message=f"SBC is {sbc_pct:.1%} of revenue ({note})",
        value_a=sbc,
        value_b=revenue,
        recommendation=(
            "Use GAAP earnings, treat SBC as a real cost in the DCF, and check "
            "whether buybacks merely offset dilution rather than shrinking the count"
        ),
    ))

    _, ocf = find_field(cashflow[0] if cashflow else {},
                        ["operating_cash", "cash_from_operations"])
    if ocf and ocf > 0 and sbc / ocf > 0.30:
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="quality",
            field="sbc / operating_cash_flow",
            message=f"SBC equals {sbc / ocf:.0%} of operating cash flow",
            recommendation="Free cash flow is materially overstated if SBC is ignored",
        ))


def check_gaap_vs_non_gaap(data: dict, result: ValidationResult) -> None:
    """Flag a wide gap between GAAP and adjusted earnings."""
    income = data.get("income_statement", []) or []
    if not income:
        return

    _, gaap = find_field(income[0], ["net_income", "net_earnings"])
    _, adjusted = find_field(income[0], ["non_gaap", "adjusted_net", "adj_net"])

    if gaap is None or adjusted is None or gaap == 0:
        return

    gap = (adjusted - gaap) / abs(gaap)
    if gap > 0.25:
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="quality",
            field="non_gaap vs gaap",
            message=f"Adjusted earnings exceed GAAP by {gap:.0%}",
            value_a=adjusted,
            value_b=gaap,
            recommendation=(
                "Itemize the add-backs. Recurring 'one-off' charges and SBC "
                "add-backs should not be excluded from a valuation base."
            ),
        ))


def check_balance_sheet_quality(data: dict, result: ValidationResult) -> None:
    balance = data.get("balance_sheet", []) or []
    income = data.get("income_statement", []) or []
    if not balance:
        return

    current = balance[0]
    _, goodwill = find_field(current, ["goodwill"])
    _, equity = find_field(current, ["total_equity", "shareholders_equity", "stockholders_equity"])

    if goodwill and equity and equity > 0:
        ratio = goodwill / equity
        if ratio > 0.30:
            result.add_issue(ValidationIssue(
                level="WARNING",
                category="quality",
                field="goodwill / equity",
                message=f"Goodwill is {ratio:.0%} of equity",
                recommendation="Assess impairment risk; test the acquisition track record",
            ))

    # Receivables and inventory outrunning revenue.
    if len(balance) >= 2 and len(income) >= 2:
        _, rev_now = find_field(income[0], ["revenue", "sales"])
        _, rev_prev = find_field(income[1], ["revenue", "sales"])
        rev_growth = pct_change(rev_now, rev_prev)

        for keywords, label in (
            (["receivable"], "Receivables"),
            (["inventor"], "Inventory"),
        ):
            _, now = find_field(balance[0], keywords)
            _, prev = find_field(balance[1], keywords)
            growth = pct_change(now, prev)

            if growth is None or rev_growth is None:
                continue
            if growth > max(0.0, rev_growth) * 2 and growth > 0.20:
                result.add_issue(ValidationIssue(
                    level="WARNING",
                    category="quality",
                    field=label.lower(),
                    message=(
                        f"{label} grew {growth:+.1%} against revenue {rev_growth:+.1%}"
                    ),
                    recommendation=(
                        "Check channel stuffing, collection quality, or "
                        "obsolescence risk depending on the item"
                    ),
                ))


def check_operating_leases(data: dict, result: ValidationResult) -> None:
    """Operating leases are debt under ASC 842 and belong in net debt."""
    balance = data.get("balance_sheet", []) or []
    if not balance:
        return

    _, lease = find_field(balance[0], ["operating_lease", "lease_liab"])
    _, debt = find_field(balance[0], ["total_debt", "long_term_debt"])

    if lease is None:
        result.add_issue(ValidationIssue(
            level="INFO",
            category="completeness",
            field="operating_lease_liabilities",
            message="No operating lease liability found",
            recommendation=(
                "Confirm none exist. Retail, restaurant and airline names carry "
                "large lease obligations that belong in net debt under ASC 842."
            ),
        ))
        return

    if debt and debt > 0 and lease / debt > 0.20:
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="logic",
            field="operating_lease_liabilities",
            message=f"Operating leases are {lease / debt:.0%} of reported debt",
            value_a=lease,
            value_b=debt,
            recommendation="Include leases in net debt or enterprise value is understated",
        ))


def check_fiscal_year(data: dict, result: ValidationResult) -> None:
    """A non-December fiscal year end breaks naive peer comparison."""
    basic = data.get("basic_info", {}) or {}
    fiscal_end = basic.get("fiscal_year_end")

    if not fiscal_end:
        return

    text = str(fiscal_end).lower()
    if not any(token in text for token in ("12", "dec")):
        result.add_issue(ValidationIssue(
            level="INFO",
            category="logic",
            field="fiscal_year_end",
            message=f"Fiscal year ends {fiscal_end}, not December",
            recommendation=(
                "Align periods before comparing against calendar-year peers; "
                "TTM figures will span a different window"
            ),
        ))


def check_net_debt_consistency(data: dict, result: ValidationResult) -> None:
    """Recompute net debt from components and compare to any supplied figure."""
    balance = data.get("balance_sheet", []) or []
    if not balance:
        return

    current = balance[0]
    _, cash = find_field(current, ["cash_and", "cash_equiv", "cash"])
    _, investments = find_field(current, ["short_term_invest", "marketable_sec"])
    _, debt = find_field(current, ["total_debt"])
    _, lease = find_field(current, ["operating_lease", "lease_liab"])
    _, stated = find_field(current, ["net_debt"])

    if debt is None or cash is None:
        return

    computed = debt + (lease or 0.0) - cash - (investments or 0.0)

    if stated is not None and abs(computed - stated) > max(1.0, abs(stated) * 0.10):
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="logic",
            field="net_debt",
            message=(
                f"Stated net debt {stated:,.0f}M differs from computed "
                f"{computed:,.0f}M (debt + leases - cash - investments)"
            ),
            value_a=stated,
            value_b=computed,
            recommendation="Reconcile the definition before using it in the EV bridge",
        ))


def check_wacc_constraint(
    wacc: Optional[float], terminal_growth: Optional[float], result: ValidationResult
) -> None:
    """WACC must exceed terminal growth, and g must stay below nominal GDP."""
    if wacc is None or terminal_growth is None:
        return

    if wacc <= terminal_growth:
        result.add_issue(ValidationIssue(
            level="CRITICAL",
            category="logic",
            field="wacc vs terminal_growth",
            message=(
                f"WACC {wacc:.2%} does not exceed terminal growth "
                f"{terminal_growth:.2%}; the Gordon formula is undefined"
            ),
            value_a=wacc,
            value_b=terminal_growth,
            recommendation="Raise WACC or lower terminal growth",
        ))

    if terminal_growth > 0.03:
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="logic",
            field="terminal_growth",
            message=(
                f"Terminal growth {terminal_growth:.2%} exceeds long-run US "
                "nominal GDP growth"
            ),
            recommendation=(
                "Perpetual growth above GDP implies the company eventually "
                "becomes the whole economy; cap it near 2-3%"
            ),
        ))

    if wacc is not None and not 0.04 <= wacc <= 0.20:
        result.add_issue(ValidationIssue(
            level="WARNING",
            category="logic",
            field="wacc",
            message=f"WACC {wacc:.2%} is outside the usual 4-20% range",
            recommendation="Re-check the risk-free rate, beta, and ERP inputs",
        ))


# ─────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────

def format_report_markdown(result: ValidationResult) -> str:
    lines = [
        f"# Data Validation — {result.ticker}",
        "",
        result.summary,
        "",
    ]

    if not result.issues:
        lines.append("No issues found. All checks passed.")
        return "\n".join(lines)

    for level, heading in (
        ("CRITICAL", "Critical (blocking)"),
        ("WARNING", "Warnings"),
        ("INFO", "Notes"),
    ):
        subset = [i for i in result.issues if i.level == level]
        if not subset:
            continue

        lines.append(f"## {heading} ({len(subset)})")
        lines.append("")
        lines.append("| Field | Issue | Recommendation |")
        lines.append("|---|---|---|")
        for issue in subset:
            lines.append(
                f"| `{issue.field}` | {issue.message} | {issue.recommendation} |"
            )
        lines.append("")

    if any(i.level == "CRITICAL" for i in result.issues):
        lines.append(
            "> Critical issues must be resolved before publishing a valuation, "
            "or the conclusion must be labelled Low confidence with the reason "
            "stated."
        )

    return "\n".join(lines)


def validate(data: dict, wacc: Optional[float] = None,
             terminal_growth: Optional[float] = None) -> ValidationResult:
    """Run every check and return the finalized result."""
    result = ValidationResult(ticker=data.get("ticker", "UNKNOWN"))

    check_completeness(data, result)
    check_market_cap_consistency(data, result)
    check_income_quality(data, result)
    check_stock_based_compensation(data, result)
    check_gaap_vs_non_gaap(data, result)
    check_balance_sheet_quality(data, result)
    check_operating_leases(data, result)
    check_fiscal_year(data, result)
    check_net_debt_consistency(data, result)
    check_wacc_constraint(wacc, terminal_growth, result)

    result.finalize()
    return result


def main() -> int:
    parser = argparse.ArgumentParser(
        description="Validate US equity financial data before valuation"
    )
    parser.add_argument("--input", required=True, help="JSON data file")
    parser.add_argument("--wacc", type=float, default=None)
    parser.add_argument("--terminal-growth", type=float, default=None)
    parser.add_argument("--output", default=None, help="Write Markdown report here")
    parser.add_argument(
        "--fail-on-critical",
        action="store_true",
        help="Exit non-zero when a critical issue is found",
    )
    args = parser.parse_args()

    with open(args.input, encoding="utf-8") as handle:
        data = json.load(handle)

    result = validate(data, wacc=args.wacc, terminal_growth=args.terminal_growth)
    report = format_report_markdown(result)

    print(report)

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            handle.write(report)
        print(f"\nReport written to {args.output}")

    if args.fail_on_critical and any(i.level == "CRITICAL" for i in result.issues):
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
