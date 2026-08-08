"""Tests for the US valuation agent: DCF math, data validation, and summary parsing.

The DCF assertions check the arithmetic against hand-computed values rather
than against the implementation, so a refactor that changes a formula fails
here instead of quietly producing different valuations.
"""

import importlib.util
import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
AGENT_DIR = ROOT / "us-valuation-claude-agent"


def _load(name: str):
    """Import a module from the hyphenated agent directory.

    The folder name is not a valid identifier, so a normal import will not
    reach it.
    """
    spec = importlib.util.spec_from_file_location(name, AGENT_DIR / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


dcf = _load("build_dcf_model")
validator = _load("validate_financial_data")

import build_valuation_summary as summary  # noqa: E402  (repo root module)


# ── FCFF projection ───────────────────────────────────────────────────────────


def test_fcff_matches_hand_calculation() -> None:
    result = dcf.project_fcff(
        base_revenue=1000,
        revenue_cagr=0.10,
        ebit_margin=0.20,
        tax_rate=0.21,
        da_ratio=0.08,
        capex_ratio=0.05,
        nwc_change_ratio=0.02,
        years=3,
        wacc=0.09,
    )

    year_one = result["years_data"][0]

    # revenue 1000 * 1.1 = 1100; EBIT 220; NOPAT 220 * 0.79 = 173.8
    # FCFF = 173.8 + 88 - 55 - 22 = 184.8
    assert year_one["revenue"] == pytest.approx(1100.0)
    assert year_one["ebit"] == pytest.approx(220.0)
    assert year_one["nopat"] == pytest.approx(173.8, abs=0.05)
    assert year_one["fcff"] == pytest.approx(184.8, abs=0.05)
    assert year_one["pv_fcff"] == pytest.approx(184.8 / 1.09, abs=0.05)


def test_fcff_identity_holds_every_year() -> None:
    """FCFF must equal NOPAT + D&A - capex - change in NWC, always."""
    result = dcf.project_fcff(
        base_revenue=5000, revenue_cagr=0.05, ebit_margin=0.18, tax_rate=0.25,
        da_ratio=0.06, capex_ratio=0.09, nwc_change_ratio=0.01, years=5, wacc=0.10,
    )

    for entry in result["years_data"]:
        expected = (
            entry["nopat"] + entry["da"] - entry["capex"] - entry["nwc_change"]
        )
        assert entry["fcff"] == pytest.approx(expected, abs=0.15)


def test_pv_sum_equals_sum_of_discounted_years() -> None:
    result = dcf.project_fcff(
        base_revenue=2000, revenue_cagr=0.07, ebit_margin=0.22, tax_rate=0.21,
        da_ratio=0.05, capex_ratio=0.06, nwc_change_ratio=0.02, years=5, wacc=0.085,
    )
    total = sum(e["pv_fcff"] for e in result["years_data"])
    assert result["pv_fcff_sum"] == pytest.approx(total, abs=0.5)


# ── Terminal value ────────────────────────────────────────────────────────────


def test_gordon_terminal_value() -> None:
    result = dcf.calc_terminal_value(
        last_fcff=100, terminal_growth=0.02, wacc=0.09, years=5
    )
    # 100 * 1.02 / (0.09 - 0.02) = 1457.14
    assert result["terminal_value"] == pytest.approx(1457.1, abs=0.5)
    assert result["pv_terminal_value"] == pytest.approx(1457.1 / 1.09**5, abs=0.5)


def test_terminal_value_rejects_growth_at_or_above_wacc() -> None:
    """The Gordon denominator goes to zero or negative; refuse rather than emit nonsense."""
    for growth in (0.09, 0.10):
        with pytest.raises(ValueError, match="must exceed terminal growth"):
            dcf.calc_terminal_value(
                last_fcff=100, terminal_growth=growth, wacc=0.09, years=5
            )


def test_exit_multiple_terminal_value() -> None:
    result = dcf.calc_terminal_value(
        last_fcff=100, terminal_growth=0.02, wacc=0.09, years=5,
        method="exit_multiple", exit_ebitda_multiple=12.0, last_ebitda=200.0,
    )
    assert result["terminal_value"] == pytest.approx(2400.0)


def test_exit_multiple_requires_its_inputs() -> None:
    with pytest.raises(ValueError, match="exit_multiple requires"):
        dcf.calc_terminal_value(
            last_fcff=100, terminal_growth=0.02, wacc=0.09, years=5,
            method="exit_multiple",
        )


# ── Equity bridge ─────────────────────────────────────────────────────────────


def test_equity_bridge_arithmetic() -> None:
    result = dcf.calc_equity_value(
        pv_fcff_sum=1000, pv_tv=2000, net_debt=500,
        minority_interest=100, diluted_shares=200,
    )
    assert result["enterprise_value"] == pytest.approx(3000.0)
    assert result["equity_value"] == pytest.approx(2400.0)
    assert result["per_share_value"] == pytest.approx(12.0)


def test_per_share_needs_no_unit_conversion() -> None:
    """Shares are in millions like every other figure, so this is plain division.

    The A-share original mixed 100M-share units with million-yuan amounts and
    needed a 1e8/1e6 factor at exactly one line. Keeping one unit throughout
    removes that entire failure mode.
    """
    result = dcf.calc_equity_value(
        pv_fcff_sum=1_269_583, pv_tv=0, net_debt=0,
        minority_interest=0, diluted_shares=15_400,
    )
    assert result["per_share_value"] == pytest.approx(1_269_583 / 15_400, abs=0.01)


def test_equity_bridge_rejects_zero_shares() -> None:
    with pytest.raises(ValueError, match="diluted_shares must be positive"):
        dcf.calc_equity_value(
            pv_fcff_sum=100, pv_tv=100, net_debt=0,
            minority_interest=0, diluted_shares=0,
        )


def test_terminal_value_share_is_reported() -> None:
    """A TV-dominated valuation is mostly an assumption, so surface the ratio."""
    result = dcf.calc_equity_value(
        pv_fcff_sum=200, pv_tv=800, net_debt=0,
        minority_interest=0, diluted_shares=100,
    )
    assert result["tv_as_pct_ev"] == pytest.approx(80.0)


# ── WACC ──────────────────────────────────────────────────────────────────────


def test_wacc_decomposition() -> None:
    result = dcf.calc_wacc(
        equity_value=800, debt_value=200, risk_free=0.042, beta=1.1,
        erp=0.05, alpha=0.0, cost_of_debt=0.05, tax_rate=0.21,
    )
    # Ke = 4.2% + 1.1 * 5% = 9.7%; Kd after tax = 5% * 0.79 = 3.95%
    # WACC = 0.8 * 9.7% + 0.2 * 3.95% = 8.55%
    assert result["cost_of_equity"] == pytest.approx(0.097, abs=0.0005)
    assert result["after_tax_cost_of_debt"] == pytest.approx(0.0395, abs=0.0005)
    assert result["wacc"] == pytest.approx(0.0855, abs=0.0005)
    assert result["weight_equity"] + result["weight_debt"] == pytest.approx(1.0)


def test_wacc_rejects_empty_capital_structure() -> None:
    with pytest.raises(ValueError, match="must be positive"):
        dcf.calc_wacc(
            equity_value=0, debt_value=0, risk_free=0.04, beta=1.0,
            erp=0.05, alpha=0.0, cost_of_debt=0.05, tax_rate=0.21,
        )


# ── Sensitivity tables ────────────────────────────────────────────────────────


def test_sensitivity_marks_invalid_wacc_growth_pairs() -> None:
    """Cells where g >= WACC must read N/A, not a fabricated price."""
    params = {
        "revenue_cagr": 0.08, "ebit_margin": 0.20, "tax_rate": 0.21,
        "da_ratio": 0.05, "capex_ratio": 0.06, "nwc_change_ratio": 0.02, "years": 5,
    }
    rows = dcf.build_sensitivity_table(
        base_revenue=1000, base_fcff_params=params, net_debt=0,
        minority_interest=0, diluted_shares=100, years=5,
        wacc_range=[0.03, 0.09], g_range=[0.02, 0.05],
    )
    # WACC 3% with g 5% is invalid.
    assert rows[1][2] == "N/A"
    # WACC 9% with g 2% is valid and priced.
    assert rows[2][1].startswith("$")


def test_margin_sensitivity_grid_shape() -> None:
    params = {
        "revenue_cagr": 0.08, "ebit_margin": 0.20, "tax_rate": 0.21,
        "da_ratio": 0.05, "capex_ratio": 0.06, "nwc_change_ratio": 0.02, "years": 5,
    }
    rows = dcf.build_margin_sensitivity_table(
        base_revenue=1000, base_fcff_params=params, terminal_growth=0.025,
        wacc=0.09, net_debt=0, minority_interest=0, diluted_shares=100,
        years=5, cagr_range=[0.04, 0.08, 0.12], margin_range=[0.15, 0.20, 0.25],
    )
    assert len(rows) == 4          # header + 3 growth rows
    assert len(rows[0]) == 4       # label + 3 margin columns


def test_higher_margin_raises_value() -> None:
    """Monotonicity: more margin cannot be worth less, all else equal."""
    params = {
        "revenue_cagr": 0.08, "tax_rate": 0.21, "da_ratio": 0.05,
        "capex_ratio": 0.06, "nwc_change_ratio": 0.02, "years": 5,
    }
    values = []
    for margin in (0.15, 0.20, 0.25):
        projection = dcf.project_fcff(
            base_revenue=1000, wacc=0.09, ebit_margin=margin, **params
        )
        tv = dcf.calc_terminal_value(
            last_fcff=projection["years_data"][-1]["fcff"],
            terminal_growth=0.025, wacc=0.09, years=5,
        )
        equity = dcf.calc_equity_value(
            pv_fcff_sum=projection["pv_fcff_sum"], pv_tv=tv["pv_terminal_value"],
            net_debt=0, minority_interest=0, diluted_shares=100,
        )
        values.append(equity["per_share_value"])

    assert values == sorted(values)


# ── Validator ─────────────────────────────────────────────────────────────────


def _base_data() -> dict:
    return {
        "ticker": "TEST",
        "basic_info": {
            "current_price": 100.0,
            "diluted_shares": 1000.0,
            "market_cap": 100000.0,
        },
        "income_statement": [
            {"fiscal_year": "2024", "revenue": 50000, "net_income": 6000},
            {"fiscal_year": "2023", "revenue": 45000, "net_income": 5500},
            {"fiscal_year": "2022", "revenue": 41000, "net_income": 5000},
        ],
        "balance_sheet": [
            {"fiscal_year": "2024", "cash": 8000, "total_debt": 10000,
             "goodwill": 2000, "total_equity": 30000,
             "receivables": 5000, "inventory": 3000},
            {"fiscal_year": "2023", "cash": 7000, "total_debt": 9000,
             "goodwill": 2000, "total_equity": 27000,
             "receivables": 4600, "inventory": 2800},
        ],
        "cashflow_statement": [
            {"fiscal_year": "2024", "operating_cash_flow": 7000, "capex": 2000},
            {"fiscal_year": "2023", "operating_cash_flow": 6300, "capex": 1800},
        ],
    }


def test_clean_data_scores_high() -> None:
    result = validator.validate(_base_data(), wacc=0.09, terminal_growth=0.025)
    assert result.confidence_level == "High"
    assert not [i for i in result.issues if i.level == "CRITICAL"]


def test_market_cap_mismatch_is_critical() -> None:
    """Price x shares not reconciling to market cap is almost always a units bug."""
    data = _base_data()
    data["basic_info"]["market_cap"] = 500000.0   # implies 5x the share count
    result = validator.validate(data)

    assert any(
        i.level == "CRITICAL" and "market_cap" in i.field for i in result.issues
    )


def test_missing_price_is_critical() -> None:
    data = _base_data()
    data["basic_info"]["current_price"] = None
    result = validator.validate(data)
    assert any(i.level == "CRITICAL" for i in result.issues)


def test_high_sbc_is_flagged() -> None:
    data = _base_data()
    data["cashflow_statement"][0]["stock_based_compensation"] = 9000  # 18% of revenue
    result = validator.validate(data)

    sbc_issues = [i for i in result.issues if "sbc" in i.field.lower()
                  or "stock_based" in i.field.lower()]
    assert sbc_issues
    assert any(i.level == "CRITICAL" for i in sbc_issues)


def test_wacc_below_terminal_growth_is_critical() -> None:
    result = validator.validate(_base_data(), wacc=0.05, terminal_growth=0.06)
    assert any(
        i.level == "CRITICAL" and "wacc" in i.field.lower() for i in result.issues
    )


def test_terminal_growth_above_gdp_warns() -> None:
    result = validator.validate(_base_data(), wacc=0.10, terminal_growth=0.045)
    assert any("terminal_growth" in i.field for i in result.issues)


def test_operating_leases_flagged_when_material() -> None:
    data = _base_data()
    data["balance_sheet"][0]["operating_lease_liabilities"] = 5000  # 50% of debt
    result = validator.validate(data)
    assert any("lease" in i.field.lower() for i in result.issues)


def test_goodwill_heavy_balance_sheet_warns() -> None:
    data = _base_data()
    data["balance_sheet"][0]["goodwill"] = 15000   # 50% of equity
    result = validator.validate(data)
    assert any("goodwill" in i.field.lower() for i in result.issues)


def test_report_renders_markdown() -> None:
    result = validator.validate(_base_data(), wacc=0.09, terminal_growth=0.025)
    report = validator.format_report_markdown(result)
    assert report.startswith("# Data Validation")
    assert "Data quality:" in report


# ── Summary parser ────────────────────────────────────────────────────────────


def test_parse_implied_upside_variants() -> None:
    assert summary.parse_implied_upside("+11.2%") == pytest.approx(11.2)
    assert summary.parse_implied_upside("-9%") == pytest.approx(-9.0)
    assert summary.parse_implied_upside("approx -43%") == pytest.approx(-43.0)
    # A range collapses to its midpoint for ordering.
    assert summary.parse_implied_upside("-13% to -18%") == pytest.approx(-15.5)
    # Unicode minus and full-width percent.
    assert summary.parse_implied_upside("−18％") == pytest.approx(-18.0)


def test_parse_implied_upside_non_numeric() -> None:
    assert summary.parse_implied_upside("fairly valued") == 0.0
    assert summary.parse_implied_upside("—") is None
    assert summary.parse_implied_upside("") is None


def test_parse_report_extracts_blended_table(tmp_path: Path) -> None:
    report = tmp_path / "AAPL_20260808.md"
    report.write_text(
        "# Apple Inc. (AAPL) Valuation Analysis\n"
        "\n"
        "Valuation date: 2026-08-08 | Confidence: High\n"
        "\n"
        "| Method | Bear | Base | Bull | Weight | Weighted |\n"
        "|---|---|---|---|---|---|\n"
        "| DCF | 180 | 240 | 300 | 70% | 168 |\n"
        "| Blended valuation | 185 | 245 | 305 | 100% | 245 |\n"
        "| Current price | — | 313.33 | — | — | — |\n"
        "| Implied upside | -41% | -22% | -3% | — | — |\n",
        encoding="utf-8",
    )

    parsed = summary.parse_report(report)

    assert parsed is not None
    assert parsed["ticker"] == "AAPL"
    assert parsed["name"] == "Apple Inc."
    assert parsed["valuation_date"] == "2026-08-08"
    assert parsed["confidence"] == "High"
    assert parsed["base"] == "245"
    assert parsed["current_price"] == "313.33"
    assert parsed["upside_value"] == pytest.approx(-22.0)


def test_parse_report_falls_back_to_filename(tmp_path: Path) -> None:
    """A malformed title must not lose the ticker; the filename is canonical."""
    report = tmp_path / "MSFT_20260808.md"
    report.write_text(
        "# Some Company Without Parens\n"
        "\n"
        "| Method | Bear | Base | Bull |\n"
        "|---|---|---|---|\n"
        "| Blended valuation | 100 | 200 | 300 |\n",
        encoding="utf-8",
    )
    parsed = summary.parse_report(report)
    assert parsed is not None
    assert parsed["ticker"] == "MSFT"


def test_parse_report_ignores_reports_without_blended_table(tmp_path: Path) -> None:
    report = tmp_path / "XYZ_20260808.md"
    report.write_text("# Nothing (XYZ)\n\nNo tables here.\n", encoding="utf-8")
    assert summary.parse_report(report) is None


def test_build_summary_sorts_most_undervalued_first() -> None:
    entries = [
        {"ticker": "A", "name": "A Co", "valuation_date": "2026-08-08",
         "confidence": "High", "bear": "", "base": "", "bull": "",
         "current_price": "", "implied_upside": "-20%", "upside_value": -20.0},
        {"ticker": "B", "name": "B Co", "valuation_date": "2026-08-08",
         "confidence": "High", "bear": "", "base": "", "bull": "",
         "current_price": "", "implied_upside": "+35%", "upside_value": 35.0},
        {"ticker": "C", "name": "C Co", "valuation_date": "2026-08-08",
         "confidence": "Low", "bear": "", "base": "", "bull": "",
         "current_price": "", "implied_upside": "n/a", "upside_value": None},
    ]
    text = summary.build_summary(entries)

    # Most upside first, unparseable last.
    assert text.index("| B |") < text.index("| A |") < text.index("| C |")
