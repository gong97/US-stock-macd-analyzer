# ML confirmation: where it works and where it does not

Measured 2026-08-11, re-measured 2026-09-28 at the deployed capacity (60
trees). Per-window data: `walkforward_60trees_broad_vs_sp500.json` and
`walkforward_60trees_sp500.json`; the August runs are in
`walkforward_broad_vs_sp500.json`.

## Summary

The Qlib/Alpha158 model produces a real cross-sectional signal on a broad US
universe and **no usable signal on the S&P 500**. So the report gives large caps
no ML at all; since 2026-10-06 the model's only output is the weekly small/mid-cap
bottom-10 list (`us_ml_publish.py`, "Where the edge sits" below).

**Point-in-time re-test, 2026-10-05: the broad signal survives.** The broad
universe is today's top 3000 by last-year dollar volume, projected back to
2015, so it was selected on future liquidity as well as survival
(research-workflow section 4.11). Rebuilt month by month with only the
liquidity known at the time (`scripts/pit_universe.py`), the same walk-forward
gives mean Rank IC +0.0589, t +5.80, 9/9 windows
(`walkforward_pit_broad_vs_sp500.json`); today's list on the same data gives
+0.0307, t +4.39, 8/9 (`walkforward_today_broad_same_data.json`). The
selection did not create the signal. Survivorship remains (delisted names
cannot be downloaded), the S&P 500 is still about zero (+0.0005, t +0.06), and
the signal fades in recent windows (PIT halves +0.0825 / +0.0400).
Caveat found 2026-10-06: the point-in-time $5 rule reads adjusted closes,
which later reverse splits inflate, so some collapsed penny stocks got in
(FFAI: adjusted 250-day median $55.50, last close $1.23). Part of PIT's lead
over the control may come from them; until the rule is rebuilt from split
history, the control (+0.0307, t +4.39) is the safer figure.

| configuration | training universe | scored on | mean Rank IC | t | positive windows | August (1000 trees) |
|---|---|---|---:|---:|---|---|
| A | sp500 (497) | sp500 | +0.0181 | +1.77 | 6/9 | +0.0131, t +1.06, 6/9 |
| B | broad (3000) | broad | **+0.0294** | **+4.57** | **8/9** | +0.0240, t +5.69, 9/9 |
| C | broad (3000) | sp500 (497) | +0.0071 | +1.09 | 5/9 | +0.0082, t +0.81, 4/9 |

Walk-forward: 9 expanding windows, 6-month steps, 2022-01 to 2026-06,
30-day embargo between segments, label horizon 10 sessions.

B and C are **the same nine models**, fitted once per window and scored twice.
The only difference is which names are included when computing the metric.

### Why there are two runs

The August run measured the wrong model. Walk-forward has no validation
segment, so LightGBM silently disabled early stopping and every window grew
1000 trees, while production early-stopped at 23-39. Both paths now grow a
fixed 60 (`fit_fixed_capacity` in `us_qlib_lgb_params.py`); the table's main
columns are that configuration.

Tree count made no measurable difference. Paired across windows, B moved
+0.0054 (t +0.93, 6/9 better) and C -0.0011 (t -0.12, 4/9). The S&P 500 data
was also refreshed between the runs, so those deltas mix both changes -- they
bound the effect of tree count rather than isolate it. `--fixed-trees 1000`
reproduces the August setting.


## Where the edge sits: the bottom of small and mid caps (2026-10-06)

Measured for the pick-list design (`scripts/ml_picklist_design.py`,
`ml_picklist_design.json`): a model trained on the point-in-time universe to
2024-12-31, scored 2025-01-30 ~ 2026-08-11, weekly Friday lists. These weeks
overlap the walk-forward's last windows, so this is description, not a test.

| list (outside the S&P 500 unless stated) | 10-day percentile vs median | t | weeks better |
|---|---:|---:|---:|
| top 20 | +0.0007 | +0.07 | 49% |
| top 50 | +0.0084 | +1.05 | 53% |
| top decile | +0.0137 | +2.73 | 52% |
| bottom decile | -0.0417 | -3.26 | 40% |
| bottom 20 | **-0.1404** | **-8.03** | 21% |
| bottom 10 with close >= $10 (the report's list since 2026-10-06) | **-0.1831** | **-9.32** | 16% |
| S&P 500 names in the market-wide bottom 20%, vs the market | +0.0316 | +2.46 | 69% |

- The ordering's edge is in its **bottom tail**, as in the A-share model.
  The top 20 is no better than the median and turns over 76% a week, so a
  "top picks" list is not offered.
- The bottom tail is a **small/mid-cap** effect. Large caps the model ranks
  at the bottom of the market do not lag; if anything they lead. A
  bottom-tail warning on the report's tickers (all S&P 500) would mislead.
- Delay costs little: Rank IC +0.0292 acted on next open, +0.0247 four
  sessions later. Weekly predictions are enough.
- **No "ML more reliable" tag in the US (2026-10-18,
  `scripts/ml_vol_liquidity_us.py`).** The A-share model ranks much better
  among high-volatility, liquid names (IC 0.130 vs 0.055) and that report tags
  them. Replicated on the broad_pit walk-forward predictions: inside that
  subset IC +0.053 (t 5.21), elsewhere +0.059 -- no better (difference t
  -0.73). Volatility helps here too (IC by volatility third 0.027 / 0.017 /
  0.082), but liquidity runs the other way: within today's top 3000 the model
  is best on thinly traded names (illiquid half 0.080, liquid half 0.030).
  Described, not tested: a volatile-and-illiquid tag would be a new hypothesis.
- **Confirmed on unused data (2026-10-18, `scripts/ml_vol_illiquid_us.py`):**
  new walk-forward predictions for 2019-2021 (6 windows), pool raw close >= $5.
  Among names in the day's top third by predicted volatility and below the
  median 20-day dollar volume, IC +0.066 against +0.029 for the rest
  (difference t 3.50, 5/6 windows; the subset alone t 6.68, 6/6). The edge
  inside that subset is the bottom tail: lowest score quintile -0.055
  percentile (t -6.32), highest about zero.

## The difference is real, not noise

Paired test of B against C across the nine windows: **t = +4.15** at 60 trees
(+2.08 in August), so the gap is statistically significant, and more clearly
so at the deployed capacity. On the S&P 500 the broad-trained model keeps 24%
of its broad-universe Rank IC (34% in August).

A trained on the S&P 500 itself now edges C (+0.0110 paired, t +0.90, 6/9),
but neither clears t = 1.96. Neither way of fitting finds a usable S&P 500
signal.

**A retracted argument.** The August version of this section explained the
gap by decomposition: narrowing 3000 names to 497 should make the estimate
`sqrt(3000/497)` = 2.46x noisier, the observed std ratio was 2.41, so the
leftover drop in the mean had to be real. At 60 trees the std ratio is
**1.01**. The match did not replicate, and it was not a sound test to begin
with -- that factor describes the noise in one day's IC, while the spread
across six-month window means is dominated by regime changes between windows.
The paired t above is the evidence; the decomposition is not.

## Why this was expected

Not a bug, and not a tuning problem. Price/volume technical features are known
to weaken in large caps:

- **Hong, Lim & Stein (2000)**, *Bad News Travels Slowly*
  ([NBER w6553](https://www.nber.org/papers/w6553)) — momentum profitability
  "declines sharply with firm size" and is strongest where analyst coverage is
  low. The mechanism is gradual information diffusion, which barely operates in
  the most-covered universe in the world.
- **Hou, Xue & Zhang (2020)**, *Replicating Anomalies*
  ([RFS](https://global-q.org/uploads/1/2/2/6/122679606/houxuezhang2020rfs.pdf))
  — with microcaps controlled for, 65% of 452 anomalies fail t>1.96, and **96%
  of the trading-frictions category** — the Alpha158 family — fails.
- **Avramov et al. (2013)** — momentum and volatility anomalies draw their
  profitability from high-credit-risk, illiquid firms, which the S&P 500
  excludes by construction.

The premise that heavy institutional participation should make prices *more*
predictable is inverted: institutional participation improves price discovery,
which removes the predictability.

## The A-share comparison was never like-for-like

The A-share pipeline's working configuration is `market="all"` — the full
~5000-name CN market with a liquidity floor (20-day average turnover above
10M CNY) and **no market-cap filter**. That is a broad universe.

Comparing it against a 497-name US large-cap universe compared two different
experiments. The US broad-universe equivalent (config B) works.

## Realistic expectations

- Documented range for genuine equity factors: **Rank IC 0.02-0.05**
- Large-cap US specifically: expect the **low end, 0.010-0.025**
- Qlib's own LightGBM+Alpha158 benchmark reaches IC 0.0399 on CSI300
  ([Qlib benchmarks](https://github.com/microsoft/qlib/blob/main/examples/benchmarks/README.md)),
  but CSI300 is retail-dominated and not a fair comparator for the S&P 500
- Anything materially above 0.03 on the S&P 500 should be treated as a bug
  until proven otherwise

## Tried and rejected: residual momentum + industry-relative

Both transforms were implemented and measured. **They did not help, and are
off by default** behind `US_QLIB_EXTRA_TRANSFORMS`.

As standalone features they looked excellent — measured on this dataset,
S&P 500, 2024-2026, 312k rows:

| feature | Rank IC | ICIR |
|---|---:|---:|
| raw 60-day momentum | +0.0098 | +0.053 |
| industry-relative | +0.0205 | +0.134 |
| residual (market removed) | +0.0201 | +0.117 |
| both | **+0.0272** | **+0.191** |

Added to the full Alpha158 model, the result went the other way:

| configuration | test Rank IC | ICIR |
|---|---:|---:|
| baseline (broad → sp500) | +0.0291 | +0.217 |
| + residual + industry-relative | **-0.0091** | -0.071 |

**Why the standalone number misled.** A standalone Rank IC answers "how much
does this feature know versus nothing". The question that matters is "how much
does it add to 158 existing features", and those are very different when the
information is already present — residual and raw momentum correlate at 0.91,
and Alpha158 already carries beta and volatility measures. The eleven extra
columns also widened the overfitting surface without adding a row of training
data, against hyperparameters (`lambda_l2=580`) tuned for a 5000-name universe.

**What this does and does not establish.** It shows the transforms did not
help here. It does not show they are harmful: the gap between +0.0291 and
-0.0091 is 0.038, well inside the 0.031 window-to-window standard deviation
measured earlier. Both numbers are single splits, and single splits are
exactly what walk-forward showed to be unreliable.

The veto rule was set in advance — no improvement on the cheap single-split
run means no 7-hour walk-forward — and it fired.

Re-enabling is one environment variable, and may be worth trying on the broad
universe where the signal is real. Re-run the walk-forward before trusting any
result.

## If large-cap signal is wanted later

Two transforms need no new data, both reusing columns `us_qlib_handler.py`
already computes:

1. **Residual momentum** — Blitz, Huij & Martens (2011)
   ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=2319861)):
   residualize returns against the market before computing momentum; roughly 2x
   risk-adjusted improvement, mostly via reduced crash risk. `IDX_BETA60` and
   `IDX_RESIDSTD60` already residualize against SPY.
2. **Industry-relative normalization** — Asness, Porter & Stevens
   ([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=213872)): split
   each characteristic into within-industry and across-industry components; the
   within-industry version is more precisely estimated. `fetch_us_quote.py`
   already returns a `sector` field.

Requiring paid data, and therefore not attempted: options-implied signals
(volatility smirk, put-call parity deviations) and analyst earnings revisions.
These are large-cap-native edges, since they depend on liquid listed options
and analyst coverage.

**Do not sector-neutralize without checking.** Ehsani, Harvey & Li (2021)
([SSRN](https://papers.ssrn.com/sol3/papers.cfm?abstract_id=3959116)) find it
helps long-short portfolios in ~78% of trials but long-only in only ~20%.

## Reproducing

The weekly `QlibUS-DailyRebuild` task keeps both universes current
(`scripts/rebuild_qlib_data.ps1`). To rebuild by hand, or run the 2026-09-28
comparison:

```bash
powershell -File scripts/rebuild_qlib_data.ps1 -Force
python us_walk_forward.py --market broad --eval-market sp500     --first-train-end 2021-12-31 --last-test-end 2026-08-11     --step-months 6 --embargo-days 30 --output walkforward_bc.json
python us_walk_forward.py --market sp500     --first-train-end 2021-12-31 --last-test-end 2026-08-11     --step-months 6 --embargo-days 30 --output walkforward_a.json
```

At 60 trees the broad run took 87 minutes and the S&P 500 run 14 (measured
2026-09-28); dataset construction dominates. The August 1000-tree runs took
6-7 hours. `--fixed-trees 1000` reproduces those.

New hypotheses about the model go through docs/research-workflow.md, and the
conclusions above are in research_ledger.jsonl.
