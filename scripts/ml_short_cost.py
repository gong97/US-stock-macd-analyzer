r"""Does shorting the ML bottom-10 small/mid caps for 10 sessions, hedged with IWM, pay after spread and borrow cost (mean, not median)?

Why test this / what came before
--------------------------------
2026-11-09: the user asked for a cost re-check of the US conclusions, as was
just done for A-shares (Macd-Qlib-Analyzer scripts/warning_sell_value.py and
warning_sell_value_cap.py: a confirmed "avoid" signal does not by itself say
that acting on it pays once costs are paid; there, three of seven did not).
Every US research result so far is a cost-free relative return
(docs/book-notes/chan-quantitative-trading.md, section 1).

Most US signals cost nothing to act on: the user holds no US stocks
(us_valuation_holdings.txt is empty), so skill4 and the rest only mean "don't
buy". reversal-us-broad needs no new run: its mean-relative excess is already
about 0 (-0.01%) before costs. The one signal that would be traded is the
daily report's "Small/Mid-Cap ML Bottom 10", shown "with market data for a
short decision" (us_ml_avoid.py). Puts on it were closed by
ml-avoid-h21 / -h42 (2026-10-07). The user says they will short stocks later
but is not ready yet; this answers, before then, whether a 10-session short
of the list pays at all, and up to what borrow fee.

A short loses on the right tail: one squeeze can cost more than many names
earn. So the statistic is the mean P&L, not a median or a percentile (the
same reason the A-share sell test used the mean).

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
From docs/ml_put_horizon.json (2026-10-07), the same 202 weekly lists and
predictions as below, H = 10 positive control:
- list minus pool percentile -0.0700 (NW t -4.46), 64% of weeks negative,
  halves -0.0885 / -0.0514; by year 2022 -0.093 ... 2026 -0.082
- the list's mean raw return close[d+10]/open[d+1]-1 = -2.14%, -2.15% against
  the pool median; |r| > 200% were masked in those numbers
- at H = 21: list return quantiles 5% -48%, 25% -23%, 50% -6.7%; median RV60
  of listed names 117% a year
Also seen: 2025-01 ~ 2026-08 single-model numbers (-0.183, about -9.3% vs the
median) quoted in ml_put_horizon.py; walk-forward Rank IC on broad_pit.
Nothing has been computed against IWM, with any cost, or without the 200%
mask. No borrow-fee data has been looked at for any name.

Definitions
-----------
    Lists        exactly as scripts/ml_put_horizon.py (its "Definitions"):
                 registered walk-forward predictions on broad_pit, 9 windows,
                 test 2022-01-30 ~ 2026-06-30; list day d = last session of
                 each calendar week; universe = broad_pit members on d outside
                 today's S&P 500, raw close >= $5; list = the 10 lowest scores
                 with raw close >= $10. Reuse its cached predictions and split
                 history (~/.qlib/research/ml_put_horizon_preds.parquet,
                 ml_put_horizon_splits.json); retrain with its --train only
                 if the cache is gone, and say so in the output.
    Trade        sell short at open[d+1], buy to cover at close[d+10] (the
                 model's own label horizon); at the same prices buy IWM for
                 the same dollar amount and sell it. Adjusted prices, so the
                 dividends a short owes are already inside the stock return.
    Gross        g = r_IWM - r_name, r = close[d+10]/open[d+1] - 1.
                 NO mask on large |r|: the right tail is the risk being
                 measured. A name with no close at d+10 (delisted, halted)
                 is dropped, as in ml_put_horizon; this favours the long side
                 of the trade, i.e. it understates the short's P&L when the
                 delisting is a collapse and overstates it after a buyout.
                 Count both kinds from the data (last close vs open[d+1]).
    Spread cost  round trip on the stock, by the name's median daily dollar
                 volume over the 20 sessions to d (close x volume, adjusted
                 data): < $5M 0.60%; $5-20M 0.30%; $20-100M 0.15%;
                 >= $100M 0.08%. Plus IWM 0.02% round trip and SEC fee
                 0.003% on each sale (short sale and IWM sale). Commission 0.
                 These are assumed half-spreads x 2 for retail size, written
                 before any spread data was looked at.
    Borrow cost  annual fee f x 14 / 360 (10 sessions ~ 14 calendar days).
                 Primary f = 5%; also 0.5% (general collateral) and 20%
                 (hard to borrow). Free data has no fee history.
    Net          n = g - spread cost - borrow cost (f = 5%).
    Statistic    per list: equal-weight mean of n over the listed names with
                 a return; weeks with < 5 such names dropped. Quarter of a
                 week = calendar quarter of d.
    t            Newey-West (Bartlett) on the weekly means, lag 2 (10-session
                 holds overlap 2 later weeks).
    Null         common-shift permutation as in ml_put_horizon: each week's
                 real list scored on the IWM-hedged net returns of the week k
                 later, circular over the weeks, one k for all weeks, every
                 |k| >= 21 weeks once. Threshold = 97.5th percentile of the
                 null t, never below 1.96. This asks for more than "mean > 0":
                 the list must beat a random week's list of the same names
                 (small caps lag IWM or not, for reasons that are not the
                 model).
    Halves       first and second half of the weeks in date order.

Pre-registered criteria (written 2026-11-09, before anything against IWM, with any cost, or unmasked was computed)
------------------------------------------------------------------------------------------------------------------
Family of 1 (ml-short-cost). Passes when ALL hold:
  1. mean weekly net n (f = 5%) > 0 and its NW t >= the threshold above;
  2. >= 60% of quarters with a positive mean net (quarters with >= 5 weeks);
  3. both halves positive;
  4. >= 8 such quarters.

Reported but not used to decide
-------------------------------
- Break-even borrow fee: the f at which the mean net is 0, overall, by half,
  by year. This is the number to hold a broker's quoted fee against.
- Net at f = 0.5% and 20%; at 2 x the spread costs; gross g.
- Unhedged short (-r_name - costs), and n with |r| > 200% masked (to compare
  with the numbers already seen).
- The tail: worst single-name n, share of total P&L lost to the worst 1% and
  5% of name-weeks, worst week, max drawdown of the cumulative weekly mean,
  how many name-weeks lost more than 50% / 100%.
- By year; by spread tier; delisted-collapse vs buyout counts.
- Names flagged at the time by us_ml_avoid's squeeze rules where computable
  from data on d (days to cover needs short interest history, which free
  data lacks: say so rather than approximate).

Biases, stated before running
-----------------------------
- broad_pit holds only names still listed today (ml_put_horizon's note):
  stocks that collapsed and delisted are missing, which understates the short.
- No borrow availability: a name may not have been borrowable at any fee.
  Hard-to-borrow names are likely over-represented in this list (small, high
  volatility, falling). The 20% line is a floor for those, not a ceiling.
- Spread tiers are assumptions, not measurements; 2 x is listed.
- Same predictions and weeks as the H = 10 control already seen: this is a
  cost re-check of a known gross lag, not a fresh test of the ranking.

Decided in advance
------------------
- Pass -> the report's ML bottom-10 section gets one line: the historical
  mean 10-session net short return after costs at f = 5%, and the break-even
  borrow fee ("check the broker's fee; above X%, a short did not pay on
  average"). Nothing is scored; ml-avoid-forward still decides whether the
  list stays at all. Before the user's first real short, the same rule on
  the forward weeks is added to that review.
- Fail, gross g > 0 -> the section says the lag does not survive spread and
  borrow on average: avoid-only, not a short list. The line closes for 10
  sessions; other horizons, other list sizes or costs are new hypotheses.
- Gross g <= 0 -> as above, and note that the percentile lag does not show up
  as a hedged return (as with the A-share right-tail cases).

Handoff (written on a machine without the US data)
--------------------------------------------------
Only these rules were written here. The code is to be written on the machine
that holds ~/.qlib/qlib_data/us_data_pit and the ml_put_horizon caches, where
it can be smoke-run on real data. Import the list-building pieces from
scripts/ml_put_horizon.py rather than copying them. IWM: yfinance auto-adjusted
daily open/close for 2022-01 ~ 2026-07, cached next to the other caches.
Volume for the dollar-volume tiers: the qlib $volume field. Any change to
these definitions found necessary while coding goes into an "Amendment"
section here, dated, before the first number against IWM is computed, and
into the ledger note. Output: docs/ml_short_cost.json; then the ledger entry
gets status, numbers and decided date in the same sitting.

Usage (run as a file: qlib may start worker processes)
------------------------------------------------------
    .\.venv\Scripts\python.exe scripts\ml_short_cost.py --limit-weeks 20   # smoke run, no verdict
    .\.venv\Scripts\python.exe scripts\ml_short_cost.py
"""

from __future__ import annotations

import sys


def main() -> int:
    raise SystemExit("Registered 2026-11-09; not implemented yet. See the Handoff section of the docstring.")


if __name__ == "__main__":
    sys.exit(main())
