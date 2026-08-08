#!/usr/bin/env python3
"""
build_dcf_model.py — FCFF DCF model for US-listed companies.

Basic use:
    python build_dcf_model.py \\
        --revenue-base 100000 \\
        --ebit-margin-base 0.25 \\
        --revenue-cagr-base 0.08 \\
        --wacc-base 0.09 \\
        --terminal-growth 0.025 \\
        --tax-rate 0.21 \\
        --da-ratio 0.05 \\
        --capex-ratio 0.06 \\
        --nwc-ratio 0.02 \\
        --net-debt 20000 \\
        --minority-interest 0 \\
        --diluted-shares 15500 \\
        --years 5

From a JSON data file:
    python build_dcf_model.py --input data.json [other flags]

Output:
    - stdout: Markdown DCF tables and sensitivity grids
    - file: dcf_result.json when --output is given

UNITS: every monetary input and output is **USD millions**, including the
diluted share count (so 15.5bn shares is --diluted-shares 15500). Keeping one
unit end to end removes the class of error where a share count in billions is
divided into an equity value in millions. The A-share original mixed millions
of yuan with hundred-million-share units and needed a 1e8/1e6 correction
factor at exactly one line; that factor does not exist here because it cannot
be needed.

SCOPE: non-financial companies only. Banks, insurers and brokers must use
P/B-ROE, DDM or P/EV instead, because their debt is operating capital and
cannot be netted off enterprise value.
"""

import argparse
import json
import sys
from typing import Optional

# The Windows console defaults to cp1252, which cannot encode the symbols used
# in the report tables. Without this the script dies on its own output.
for _stream in (sys.stdout, sys.stderr):
    if hasattr(_stream, "reconfigure"):
        _stream.reconfigure(encoding="utf-8")


# ─────────────────────────────────────────────
# Core calculations
# ─────────────────────────────────────────────

def project_fcff(
    base_revenue: float,
    revenue_cagr: float,
    ebit_margin: float,
    tax_rate: float,
    da_ratio: float,
    capex_ratio: float,
    nwc_change_ratio: float,
    years: int,
    wacc: float,
) -> dict:
    """Project FCFF over the explicit forecast horizon and discount it.

    FCFF = EBIT x (1 - t) + D&A - Capex - change in NWC

    Args:
        base_revenue:     Base-year revenue (USD millions)
        revenue_cagr:     Revenue compound annual growth rate
        ebit_margin:      EBIT margin
        tax_rate:         Effective tax rate
        da_ratio:         D&A as a share of revenue
        capex_ratio:      Capex as a share of revenue
        nwc_change_ratio: Increase in working capital as a share of revenue
                          (positive consumes cash)
        years:            Forecast years, typically 5
        wacc:             Weighted average cost of capital

    Returns:
        dict with per-year detail and the summed present value.
    """
    years_data = []
    pv_fcff_sum = 0.0

    for year in range(1, years + 1):
        revenue = base_revenue * (1 + revenue_cagr) ** year
        ebit = revenue * ebit_margin
        nopat = ebit * (1 - tax_rate)
        da = revenue * da_ratio
        capex = revenue * capex_ratio
        nwc_change = revenue * nwc_change_ratio

        fcff = nopat + da - capex - nwc_change
        discount_factor = 1 / (1 + wacc) ** year
        pv_fcff = fcff * discount_factor
        pv_fcff_sum += pv_fcff

        years_data.append({
            "year": year,
            "revenue": round(revenue, 1),
            "ebit": round(ebit, 1),
            "nopat": round(nopat, 1),
            "da": round(da, 1),
            "capex": round(capex, 1),
            "nwc_change": round(nwc_change, 1),
            "fcff": round(fcff, 1),
            "discount_factor": round(discount_factor, 4),
            "pv_fcff": round(pv_fcff, 1),
        })

    return {"years_data": years_data, "pv_fcff_sum": round(pv_fcff_sum, 1)}


def calc_terminal_value(
    last_fcff: float,
    terminal_growth: float,
    wacc: float,
    years: int,
    method: str = "gordon",
    exit_ebitda_multiple: Optional[float] = None,
    last_ebitda: Optional[float] = None,
) -> dict:
    """Compute terminal value and discount it to present.

    Args:
        last_fcff:            Final forecast-year FCFF
        terminal_growth:      Perpetual growth rate
        wacc:                 Discount rate
        years:                Forecast horizon, for discounting
        method:               'gordon' or 'exit_multiple'
        exit_ebitda_multiple: Exit EV/EBITDA, required for exit_multiple
        last_ebitda:          Final-year EBITDA, required for exit_multiple
    """
    if wacc <= terminal_growth:
        raise ValueError(
            f"WACC ({wacc:.1%}) must exceed terminal growth "
            f"({terminal_growth:.1%}); the model is undefined otherwise."
        )

    if method == "gordon":
        tv = last_fcff * (1 + terminal_growth) / (wacc - terminal_growth)
    elif method == "exit_multiple":
        if exit_ebitda_multiple is None or last_ebitda is None:
            raise ValueError(
                "exit_multiple requires both --exit-ebitda-multiple and last_ebitda"
            )
        tv = last_ebitda * exit_ebitda_multiple
    else:
        raise ValueError(f"Unknown terminal value method: {method}")

    pv_tv = tv / (1 + wacc) ** years

    return {
        "terminal_value": round(tv, 1),
        "pv_terminal_value": round(pv_tv, 1),
        "method": method,
    }


def calc_equity_value(
    pv_fcff_sum: float,
    pv_tv: float,
    net_debt: float,
    minority_interest: float,
    diluted_shares: float,
) -> dict:
    """Bridge enterprise value to intrinsic value per share.

    Equity value = EV - net debt - minority interest

    All arguments are USD millions, including ``diluted_shares`` (millions of
    shares), so per-share value falls out as a plain division.

    Net debt should already include operating lease liabilities under ASC 842 —
    excluding them materially understates leverage for retail and restaurant
    names in particular.
    """
    ev = pv_fcff_sum + pv_tv
    equity_value = ev - net_debt - minority_interest

    if diluted_shares <= 0:
        raise ValueError("diluted_shares must be positive")

    per_share = equity_value / diluted_shares

    return {
        "enterprise_value": round(ev, 1),
        "net_debt": round(net_debt, 1),
        "minority_interest": round(minority_interest, 1),
        "equity_value": round(equity_value, 1),
        "diluted_shares_m": diluted_shares,
        "per_share_value": round(per_share, 2),
        # A terminal value above ~75% of EV means the explicit forecast barely
        # matters and the answer is essentially an assumption about perpetuity.
        "tv_as_pct_ev": round(pv_tv / ev * 100, 1) if ev > 0 else None,
    }


def build_sensitivity_table(
    base_revenue: float,
    base_fcff_params: dict,
    net_debt: float,
    minority_interest: float,
    diluted_shares: float,
    years: int,
    wacc_range: list,
    g_range: list,
) -> list[list]:
    """WACC x terminal growth grid of per-share values."""
    header = ["WACC \\ g"] + [f"g={g:.1%}" for g in g_range]
    rows = [header]

    for wacc in wacc_range:
        row = [f"WACC={wacc:.1%}"]
        for g in g_range:
            try:
                if wacc <= g:
                    row.append("N/A")
                    continue
                projection = project_fcff(
                    base_revenue=base_revenue, wacc=wacc, **base_fcff_params
                )
                tv_res = calc_terminal_value(
                    last_fcff=projection["years_data"][-1]["fcff"],
                    terminal_growth=g,
                    wacc=wacc,
                    years=years,
                )
                equity = calc_equity_value(
                    pv_fcff_sum=projection["pv_fcff_sum"],
                    pv_tv=tv_res["pv_terminal_value"],
                    net_debt=net_debt,
                    minority_interest=minority_interest,
                    diluted_shares=diluted_shares,
                )
                row.append(f"${equity['per_share_value']:.2f}")
            except Exception:
                row.append("N/A")
        rows.append(row)

    return rows


def build_margin_sensitivity_table(
    base_revenue: float,
    base_fcff_params: dict,
    terminal_growth: float,
    wacc: float,
    net_debt: float,
    minority_interest: float,
    diluted_shares: float,
    years: int,
    cagr_range: list,
    margin_range: list,
) -> list[list]:
    """Revenue growth x EBIT margin grid of per-share values."""
    header = ["Growth \\ Margin"] + [f"EBIT={m:.0%}" for m in margin_range]
    rows = [header]

    for cagr in cagr_range:
        row = [f"CAGR={cagr:.0%}"]
        for margin in margin_range:
            try:
                params = {
                    **base_fcff_params,
                    "revenue_cagr": cagr,
                    "ebit_margin": margin,
                }
                projection = project_fcff(
                    base_revenue=base_revenue, wacc=wacc, **params
                )
                tv_res = calc_terminal_value(
                    last_fcff=projection["years_data"][-1]["fcff"],
                    terminal_growth=terminal_growth,
                    wacc=wacc,
                    years=years,
                )
                equity = calc_equity_value(
                    pv_fcff_sum=projection["pv_fcff_sum"],
                    pv_tv=tv_res["pv_terminal_value"],
                    net_debt=net_debt,
                    minority_interest=minority_interest,
                    diluted_shares=diluted_shares,
                )
                row.append(f"${equity['per_share_value']:.2f}")
            except Exception:
                row.append("N/A")
        rows.append(row)

    return rows


def calc_wacc(
    equity_value: float,
    debt_value: float,
    risk_free: float,
    beta: float,
    erp: float,
    alpha: float,
    cost_of_debt: float,
    tax_rate: float,
) -> dict:
    """Decompose WACC so the report can show the build, not a bare number.

    WACC = We x (Rf + beta x ERP + alpha) + Wd x Rd x (1 - t)
    """
    total = equity_value + debt_value
    if total <= 0:
        raise ValueError("equity_value + debt_value must be positive")

    weight_equity = equity_value / total
    weight_debt = debt_value / total

    cost_of_equity = risk_free + beta * erp + alpha
    after_tax_debt = cost_of_debt * (1 - tax_rate)
    wacc = weight_equity * cost_of_equity + weight_debt * after_tax_debt

    return {
        "weight_equity": round(weight_equity, 4),
        "weight_debt": round(weight_debt, 4),
        "risk_free": risk_free,
        "beta": beta,
        "erp": erp,
        "alpha": alpha,
        "cost_of_equity": round(cost_of_equity, 4),
        "cost_of_debt": cost_of_debt,
        "after_tax_cost_of_debt": round(after_tax_debt, 4),
        "tax_rate": tax_rate,
        "wacc": round(wacc, 4),
    }


# ─────────────────────────────────────────────
# Formatting
# ─────────────────────────────────────────────

def format_markdown_table(rows: list[list]) -> str:
    """Render a list of rows as a Markdown table."""
    if not rows:
        return ""

    lines = ["| " + " | ".join(str(c) for c in rows[0]) + " |"]
    lines.append("|" + "|".join(["---"] * len(rows[0])) + "|")
    for row in rows[1:]:
        lines.append("| " + " | ".join(str(c) for c in row) + " |")
    return "\n".join(lines)


def print_dcf_report(
    scenario_name: str, fcff_res: dict, tv_res: dict, eq_res: dict
) -> None:
    """Print one scenario's projection and bridge as Markdown."""
    print(f"\n### {scenario_name}\n")

    header = [
        "Year", "Revenue", "EBIT", "NOPAT", "D&A", "Capex",
        "chg NWC", "FCFF", "DF", "PV(FCFF)",
    ]
    rows = [header]
    for entry in fcff_res["years_data"]:
        rows.append([
            f"Y{entry['year']}",
            f"{entry['revenue']:,.0f}",
            f"{entry['ebit']:,.0f}",
            f"{entry['nopat']:,.0f}",
            f"{entry['da']:,.0f}",
            f"{entry['capex']:,.0f}",
            f"{entry['nwc_change']:,.0f}",
            f"{entry['fcff']:,.0f}",
            f"{entry['discount_factor']:.4f}",
            f"{entry['pv_fcff']:,.0f}",
        ])
    print(format_markdown_table(rows))

    print(f"\n**Summary (USD millions):**\n")
    print(f"- PV of forecast FCFF: {fcff_res['pv_fcff_sum']:,.0f}")
    print(f"- Terminal value ({tv_res['method']}): {tv_res['terminal_value']:,.0f}")
    print(f"- PV of terminal value: {tv_res['pv_terminal_value']:,.0f}")
    print(f"- Enterprise value: {eq_res['enterprise_value']:,.0f}")
    print(f"- Net debt: {eq_res['net_debt']:,.0f}")
    print(f"- Minority interest: {eq_res['minority_interest']:,.0f}")
    print(f"- **Equity value: {eq_res['equity_value']:,.0f}**")
    print(f"- Diluted shares (M): {eq_res['diluted_shares_m']:,.0f}")
    print(f"- **Value per share: ${eq_res['per_share_value']:.2f}**")

    tv_pct = eq_res["tv_as_pct_ev"]
    if tv_pct is not None:
        flag = "  <- terminal value dominates; treat with caution" if tv_pct > 75 else ""
        print(f"- Terminal value as % of EV: {tv_pct:.1f}%{flag}")


def main() -> int:
    parser = argparse.ArgumentParser(
        description="FCFF DCF model for US-listed companies (USD millions)"
    )
    parser.add_argument("--revenue-base", type=float, help="Base-year revenue ($M)")
    parser.add_argument("--ebit-margin-base", type=float, default=0.20)
    parser.add_argument("--revenue-cagr-base", type=float, default=0.08)
    parser.add_argument("--wacc-base", type=float, default=0.09)
    parser.add_argument("--terminal-growth", type=float, default=0.025,
                        help="Perpetual growth; keep at or below long-run nominal GDP")
    parser.add_argument("--tax-rate", type=float, default=0.21,
                        help="Effective rate; US federal is 21% before state")
    parser.add_argument("--da-ratio", type=float, default=0.05)
    parser.add_argument("--capex-ratio", type=float, default=0.06)
    parser.add_argument("--nwc-ratio", type=float, default=0.02)
    parser.add_argument("--net-debt", type=float, default=0.0,
                        help="$M, positive = net debt; include operating leases")
    parser.add_argument("--minority-interest", type=float, default=0.0)
    parser.add_argument("--diluted-shares", type=float, default=1.0,
                        help="Millions of diluted shares")
    parser.add_argument("--years", type=int, default=5)
    parser.add_argument("--exit-ebitda-multiple", type=float, default=None)
    parser.add_argument("--input", type=str, default=None,
                        help="JSON file with a revenue_base field")
    parser.add_argument("--output", type=str, default=None,
                        help="Write results to this JSON path")
    args = parser.parse_args()

    base_revenue = args.revenue_base

    if args.input:
        with open(args.input, encoding="utf-8") as handle:
            payload = json.load(handle)
        base_revenue = base_revenue or payload.get("revenue_base")

    if not base_revenue:
        parser.error("--revenue-base is required (or provide it via --input)")

    fcff_params = {
        "revenue_cagr": args.revenue_cagr_base,
        "ebit_margin": args.ebit_margin_base,
        "tax_rate": args.tax_rate,
        "da_ratio": args.da_ratio,
        "capex_ratio": args.capex_ratio,
        "nwc_change_ratio": args.nwc_ratio,
        "years": args.years,
    }

    print("=" * 60)
    print("  US Equity FCFF DCF Model")
    print("=" * 60)
    print(f"\nAll monetary figures in USD millions. "
          f"Base revenue {base_revenue:,.0f}, {args.years}-year forecast.")

    # Bear / base / bull differ in growth and margin; the discount rate moves
    # with them because a business missing plan is also a riskier one.
    scenarios = {
        "Bear": {
            "revenue_cagr": args.revenue_cagr_base * 0.5,
            "ebit_margin": args.ebit_margin_base * 0.85,
            "wacc": args.wacc_base + 0.01,
        },
        "Base": {
            "revenue_cagr": args.revenue_cagr_base,
            "ebit_margin": args.ebit_margin_base,
            "wacc": args.wacc_base,
        },
        "Bull": {
            "revenue_cagr": args.revenue_cagr_base * 1.4,
            "ebit_margin": args.ebit_margin_base * 1.12,
            "wacc": args.wacc_base - 0.01,
        },
    }

    results = {}
    for name, overrides in scenarios.items():
        params = {**fcff_params}
        params["revenue_cagr"] = overrides["revenue_cagr"]
        params["ebit_margin"] = overrides["ebit_margin"]
        wacc = overrides["wacc"]

        projection = project_fcff(base_revenue=base_revenue, wacc=wacc, **params)
        tv_res = calc_terminal_value(
            last_fcff=projection["years_data"][-1]["fcff"],
            terminal_growth=args.terminal_growth,
            wacc=wacc,
            years=args.years,
        )
        equity = calc_equity_value(
            pv_fcff_sum=projection["pv_fcff_sum"],
            pv_tv=tv_res["pv_terminal_value"],
            net_debt=args.net_debt,
            minority_interest=args.minority_interest,
            diluted_shares=args.diluted_shares,
        )

        print_dcf_report(f"{name} case (WACC {wacc:.1%})", projection, tv_res, equity)
        results[name.lower()] = {
            "wacc": wacc,
            "projection": projection,
            "terminal": tv_res,
            "equity": equity,
        }

    print("\n\n### Sensitivity: WACC x terminal growth\n")
    wacc_range = [args.wacc_base - 0.01, args.wacc_base, args.wacc_base + 0.01]
    g_range = [
        args.terminal_growth - 0.005,
        args.terminal_growth,
        args.terminal_growth + 0.005,
    ]
    print(format_markdown_table(build_sensitivity_table(
        base_revenue=base_revenue,
        base_fcff_params=fcff_params,
        net_debt=args.net_debt,
        minority_interest=args.minority_interest,
        diluted_shares=args.diluted_shares,
        years=args.years,
        wacc_range=wacc_range,
        g_range=g_range,
    )))

    print("\n\n### Sensitivity: revenue growth x EBIT margin\n")
    cagr_range = [
        args.revenue_cagr_base * 0.5,
        args.revenue_cagr_base,
        args.revenue_cagr_base * 1.4,
    ]
    margin_range = [
        args.ebit_margin_base * 0.85,
        args.ebit_margin_base,
        args.ebit_margin_base * 1.12,
    ]
    print(format_markdown_table(build_margin_sensitivity_table(
        base_revenue=base_revenue,
        base_fcff_params=fcff_params,
        terminal_growth=args.terminal_growth,
        wacc=args.wacc_base,
        net_debt=args.net_debt,
        minority_interest=args.minority_interest,
        diluted_shares=args.diluted_shares,
        years=args.years,
        cagr_range=cagr_range,
        margin_range=margin_range,
    )))

    if args.output:
        with open(args.output, "w", encoding="utf-8") as handle:
            json.dump(results, handle, indent=2)
        print(f"\n\nResults written to {args.output}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
