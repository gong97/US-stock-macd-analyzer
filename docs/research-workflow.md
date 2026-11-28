# Research workflow: from an anomaly in the report to a conclusion you can cite

This is how a hypothesis gets tested here, and the ledger of what has already
been settled. It is adapted from the A-share repo (Macd-Qlib-Analyzer), which
paid for most of these rules with wrong conclusions first. Where a lesson was
measured there and not here, it says **(A-share)** -- treat those numbers as
warnings about the method, not as facts about US equities.

The one rule the rest exists to protect: **write the pass/fail criteria before
running the numbers.** A dataset can be reinterpreted until it says something;
criteria fixed in advance are the only defence against that.

---

## 1. The flow

```
Daily report --anomaly--> diagnose
                             |   which signal failed? wrong parameter? which regime?
                             v
                    register criteria        <- statistic, threshold, family, Holm
                             |                  committed BEFORE any numbers are run
                             v
               +-- new feature / signal --+
               +-- change how it's scored +   three kinds of output, not just
               +-- change how it's shown -+   "a new strategy" (section 6)
                             v
                  single-split veto -> walk-forward
                             v
                   +---------+---------+
                 passes             fails
                   |                   |
         wire in, off by default   record the negative result; the line is closed.
         until a forward review    Same idea with new parameters = new hypothesis
                   |                   |
                   +--> back to the daily report <--+
```

Two things this picture is easy to get wrong:

- **Validation is not the last step.** Registration is the gate *before* the
  backtest. Put it at the end and it reads "test first, keep it if it looks good".
- **Failing is an output, not a dead end.** Most lines get closed, and the
  negative results are an asset (section 5): they stop the same idea being run
  again under a new name.

---

## 2. Pre-registration template

Start a new hypothesis with the docstring, then the code. Copy this skeleton:

```
r"""<one sentence: what is being tested>

Why test this / what came before
--------------------------------
<the observation that prompted it, with date and the script it came from.
 If re-examining an old conclusion, say what might have been wrong last time>

Results already seen before writing these rules (not part of this test)
-----------------------------------------------------------------------
<every number looked at before the criteria were written: descriptive stats,
 smoke runs, correlations. This is the line between "before" and "after".>

Definitions
-----------
<universe, horizon, return definition, excess over what, how t is computed,
 which samples are excluded. Call out anything that differs from section 3>

Pre-registered criteria (written <date>, before <what had not been run>)
------------------------------------------------------------------------
<numbered conditions that must ALL hold to pass>

Reported but not used to decide
-------------------------------
<metrics that will be computed but cannot overturn the verdict>

Decided in advance
------------------
- pass -> <what happens, including what must be solved before it ships>
- fail -> <the line closes; what would count as a new hypothesis>
- <other outcomes -> what then>
"""
```

The two sections people skip are "already seen" and "decided in advance".
They are exactly the ones that stop self-deception.

---

## 3. Standard definitions

New tests use these unless the docstring says why not.

| Item | Default |
|---|---|
| Label | `close[t+10] / open[t+1] - 1`: enter at the next open, 10 sessions. Same as `us_qlib_handler.py` |
| Bad labels | \|return\| > 200% masked (retroactive split adjustments; `MaskExtremeLabel`) |
| Universes | Train on `broad` (top 3000 by median dollar volume, close >= $5). Score on `broad` and on `sp500`. Both are chosen with today's data (section 4.11) |
| Cross-sectional metric | Rank IC per day, grouped by the **named** `datetime` level |
| Walk-forward | `--first-train-end 2021-12-31 --step-months 6 --embargo-days 30`, 9 windows, 60 trees. Fix `--last-test-end` when comparing runs |
| t across windows | `mean / (std / sqrt(n))`; windows are embargoed and test segments do not overlap |
| Pass | t >= threshold **and** a stated n/m of windows improve -- both, always (section 4.2) |
| Excess return in event tests | Report mean-relative and median-relative; judge median-relative against its zero point (below) |

### Mean or median

**(A-share)** 10-day returns had a cross-sectional skew of 2.05, and the same
predictions scored -0.03% (t -0.05) by mean and +1.31% (t 2.45) by median --
opposite conclusions. A mean can be carried by a few lottery tickets.

US skew, measured 2026-09-28 (`scripts/median_zero_point.py`):

| universe | stock-days | skew (median day) | zero point of median-relative excess |
|---|---:|---:|---:|
| sp500 | 1,307,571 | +0.38 | +0.13% |
| broad | 7,123,587 | +1.70 | +0.31% |

So on the S&P 500 the mean is much less distorted than in A-shares, while
broad is closer to the A-share case. Either way, **median-relative excess is
positive for any random set of stock-days**, and a result has to beat that
zero point, not zero. Mean-relative excess has a zero point of exactly 0 by
construction; Rank IC is rank-based and unaffected.

Use the mean when the question is what holding the thing earns: an index,
or an equal-weighted basket you would actually hold.

---

## 4. Pitfalls that have produced wrong conclusions

Check a new design against each of these.

**1. Families and Holm.** Hypotheses registered together get Holm-adjusted
thresholds: sort by t descending, the i-th (from 0) needs `z(1 - a/(m-i))`,
one-sided a = 0.025, stop at the first failure. m=2 gives 2.24 / 1.96; m=7
puts the first at 2.69. **(A-share)** TERM_BETA60 at t=+2.18 with 6/7
windows would have passed alone (1.96) and failed as one of two (2.24). That
is the price of registering together -- it is the rule, not bad luck.

**2. Adding a column moves the IC by itself. (A-share)** Even a pure-noise
column changes LightGBM's column sampling and the trees grow differently.
Hence "t >= threshold" and ">= n/m windows improve" are always required
together. Three macro betas there had per-window deltas correlated +0.87 to
+0.94 with each other -- that was measuring "one more column", not the factor.

**3. The statistic can be biased on its own.** Section 3's zero point is the
US instance. **(A-share)** A technical signal at +0.82% (t 2.45) sat on a
zero point of +0.93%; it was found by permutation, where 3 of 3 shuffled runs
also cleared t 2.45. **Before using a new statistic, measure where it sits for
random samples.**

**4. A second look at the same data needs a half-split check.** Re-scoring an
old conclusion with a new statistic is a second chance. Add "both halves of
the period must agree in sign" -- a result carried by noise rarely holds in
both halves.

**5. Sweeping variants raises the bar, by an amount only permutation can
tell. (A-share)** 57 threshold variants: best observed t=+2.89, permutation
threshold 5.74, permutation *median* +2.31. Pure noise in that design
routinely produced t 2.3. Read at 1.96 it gave a string of "significant"
results and a monotone trend (+2.47 / +2.61 / +2.77) begging for a story.
**Monotonicity is not evidence**: neighbouring thresholds share most of their
events and must move smoothly.

**6. "Could not detect" comes in two kinds. (A-share)** Deleting the model's
top feature was *not detected* by the walk-forward A/B, and power calibration
showed 80% detection needs a Rank IC change of about 0.01; single features
contribute 0.001-0.003. So "no increment" there reads as "not detectable",
never "useless". **The US walk-forward has not been power-calibrated**: until
it is, every US "no increment" carries the same caveat.

**7. Measure the model that ships.** Walk-forward here grew 1000 trees per
window (no validation segment silently disables early stopping) while
production early-stopped at 23-39. The walk-forward was validating a
different model. Both now grow a fixed 60; see `fit_fixed_capacity`.

**8. A cheap veto can close a line but not prove harm.** Residual momentum and
industry-relative features lost on a single split (+0.0291 -> -0.0091) and
the pre-set veto skipped the walk-forward. Correct use -- but the 0.038 gap
was inside the 0.031 window-to-window std, so the ledger says "did not help",
not "hurts".

**9. Decomposition arguments need to replicate too.** The claim that the
S&P 500's wider spread matched sqrt(N) noise exactly (2.41 vs 2.46) became
1.01 at 60 trees, and compared one-day noise with six-month regime spread in
the first place. Retracted in favour of the paired t.

**10. Silent data failures.** Qlib's `ChangeInstrument` returns NaN, not an
error, when the referenced symbol is missing; LightGBM accepts NaN.
**(A-share)** the model's top feature ran permanently NaN for weeks. Training
now refuses a feature column that is entirely NaN (`check_feature_coverage`).
And `D.features` indexes `[instrument, datetime]` while predictions are
`[datetime, instrument]`: **(A-share)** `groupby(level=0)` once reversed a
conclusion. Always group by the level's name, and print `nunique()` of the
groups to check.

**11. The universe was chosen with data from after the test period.** `broad`
is today's listed stocks, ranked by their *last* 250 days of median dollar
volume and price, then projected back to 2015. That is two selections, not
one: survivorship (delisted names are gone) and **future liquidity** (a 2016
small cap is in only if it grew into today's top 3000, which mostly means it
went up). `sp500` is the same thing by construction: today's members. Both
favour names that did well after the date being tested, most for small caps
and early years, and the walk-forward's last windows overlap the very year
the ranking was taken from. Pointed out by an outside review 2026-10-05.
What it puts at risk: `ml-broad-signal` and `broad-vs-sp500-gap` most (the
signal lives exactly where the selection is strongest, which is also what a
genuine small-cap inefficiency would look like); `reversal-us-broad` (its
effect is larger in the earlier half, the pattern this bias predicts).
Event tests whose threshold comes from a **within-stock** permutation
(insider, skill4) are partly protected, since each stock is compared with
its own other dates, which carry the same selection. The point-in-time
re-test is registered as `pit-universe-retest`. Delisted names cannot be
added from yfinance, so even a point-in-time universe leaves survivorship:
**every US result here is an upper bound.**

### Tools that go with these

- **Permutation**: shift each event date by k sessions (|k| >= 30, drawn from
  +/-[30, 600], 200 draws), keeping event count, clustering and calendar
  distribution while breaking the link to later returns. This measures the
  false-positive rate *of the criteria*, not the signal again.
  **The minimum shift must exceed the signal's lookback plus the horizon.**
  When every stock is shifted by the same k, a backward shift that lands
  inside the stretch that formed the signal (chart patterns, lookback 120:
  k in about [-130, -30]) puts each shifted event right before the move that
  produced it, so the null sees the answer and the threshold inflates. Found
  2026-10-04 in `scripts/replicate_patterns.py`: thresholds 7.15 / 6.46 are
  4.27 / 3.47 leak-free, and the A-share pattern control's 3.86 is 3.06; no
  verdict changed. 30 sessions is enough for signals built from the last few
  days; longer lookbacks need a larger minimum.
  **Keep one common k when events cluster in time.** A separate k per stock
  (as `skill_eval.py` and `replicate_cross_section.py` do) dilutes the leak
  but breaks up event waves (insider buying in March 2020, earnings seasons),
  which narrows the null and lowers the threshold: found 2026-10-05 in
  `scripts/replicate_insider.py`, per-stock +0.62 against common +1.49 (no
  verdict changed). Prefer a common k with a large enough minimum.
  **Do not wrap a shift across walk-forward windows.** Circular shifting
  scores a list made by a later window's model on returns from before its
  training end, which that model was fitted to, so the null learns the
  answer. Found 2026-10-07 in `scripts/ml_put_horizon.py`: circular 97.5th
  percentile 5.91 (median 2.52), forward-only 4.02 (median 1.48), and it
  decided the verdict (observed 4.78 / 5.24 fail the first, clear the
  second). When the signal comes from models trained at different dates,
  shift forward only (list at week j - k, returns at week j).
- **Positive control**: remove a feature known to matter and check the A/B
  can see it. If it cannot, a negative result means nothing.

Neither is ported as a script yet; the A-share repo's
`scripts/tech_signal_permutation.py` and `scripts/ab_positive_control.py` are
the models.

---

## 5. The ledger

**Use it first**: when an idea comes up again, check here before anything
else. Re-testing a closed line needs a new reason, not new parameters.

```
python scripts/ledger.py check momentum     # a closed line exits non-zero
python scripts/ledger.py due                # forward reviews due or near
python scripts/ledger.py render --write     # regenerate the tables below
```

The source of truth is [research_ledger.jsonl](../research_ledger.jsonl), one
conclusion per line, in version control. The tables below are generated from
it; `tests/test_ledger.py` fails if they differ. **Edit the ledger, then
render -- never edit the tables by hand.**

When adding an entry, fill `aliases` generously. The title says "residual
momentum"; six months later the question is "did we try sector factors?". A
miss reads as "new idea" and the closed line gets run again.

<!-- ledger:begin (generated by scripts/ledger.py render --write) -->
### Closed lines (negative results)

| Hypothesis | Conclusion | Numbers | Source |
| --- | --- | --- | --- |
| ML overlay on the S&P 500 | No usable signal on large caps, trained either way; the overlay is off by default and warns when pointed at the S&P 500. Consistent with the literature on technical signals in large caps (see ml-findings). Retrying needs a large-cap-native input (options, analyst revisions), not another tuning pass. | broad-trained: +0.0071, t=+1.09, 5/9; S&P-trained: +0.0181, t=+1.77, 6/9 | [docs/ml-findings.md](../docs/ml-findings.md) |
| sqrt(N) noise decomposition as evidence for the broad vs S&P 500 gap | Retracted. The match did not replicate, and the test was unsound: sqrt(3000/497) describes one day's IC noise, while the spread of six-month window means is dominated by regime changes. The paired t is the evidence. | std ratio 2.41 with 1000 trees vs 2.46 predicted; 1.01 at 60 trees | [docs/ml-findings.md](../docs/ml-findings.md) |
| Residual momentum and industry-relative features added to Alpha158 | The veto set in advance (no single-split gain means no walk-forward) fired. Shows the features did not help; does not show harm: the 0.038 gap is inside the 0.031 window-to-window std. Standalone Rank IC (+0.0272 combined) misled because the information is already in Alpha158 (residual vs raw momentum rho 0.91). Off behind US_QLIB_EXTRA_TRANSFORMS. A retry on the broad universe is a new hypothesis and needs registering. | S&P 500-scored test Rank IC +0.0291 -> -0.0091 (single split, early-stopped model) | `b4b89cb` |
| Six-skill composite score as a buy signal on US large caps | Pre-registered; none of 6 bonus flags (skill1/2/5 scored, divergence, score >= 1, score >= 2) clears the permutation threshold, and none is significantly wrong-way. The score has no measurable edge on the S&P 500 (2016-2026). Per the registered handling this went to the user, who decided 2026-09-29: the report no longer sorts or labels by it (dab2fba); skill 4 danger kept. Other thresholds are a new hypothesis and must clear a sweep-wide permutation threshold. Includes the MACD test: B4, a bullish divergence in the last 60 bars (production detect_divergences, replayed day by day), t +0.16 on 113,345 events -- no edge. Bearish divergences and the buy/sell triggers were not tested. (Alias added 2026-10-06: a search for 'MACD' used to miss this entry.) | best of 6: skill5 scored t=+1.16; score >= 1 +0.22; Strong Buy (score >= 2) -2.07 with both halves negative | [scripts/skill_eval.py](../scripts/skill_eval.py) |
| Skill3 (danger) flags underperformance on US large caps | Not effective, but the override stays as registered: it only zeroes a score, and a null result is no reason to remove a guard. Recorded as unvalidated. | t=-0.38, 53% of quarters below, 9440 events | [scripts/skill_eval.py](../scripts/skill_eval.py) |
| Short-term reversal (A-share replication) on the S&P 500 | US large-cap winners do not lag at this horizon: the A-share large-cap reversal has no US counterpart. Reported only: S&P 500 bottom-20% losers rebound (+0.0094, 77% of quarters), an upper bound because delisted losers are missing. | 10-day percentile -0.0021; A-share large caps t 5.62; t=+0.93 (threshold 2.49); 60% of quarters, halves -0.0052 / +0.0011 | [scripts/replicate_cross_section.py](../scripts/replicate_cross_section.py) |
| High-level overheating rule A (A-share replication): high zone and 11.14% above MA20 | Leans negative but the permuted maxima centre at +3.15: flagged names underperform on random dates of their own too, so most of the effect is which stocks, not when. S&P 500 about zero. | 10-day percentile -0.0170 on broad; A-share t 6.24; t=+3.77 (threshold 4.87); 72% of quarters, halves -0.0258 / -0.0077 | [scripts/replicate_cross_section.py](../scripts/replicate_cross_section.py) |
| High-level overheating rule B (A-share replication): high zone, volume 2.953x normal, up 3.38% | Close to the bar and negative in both halves, but below the permutation threshold set by the volatile-name composition (null median +3.15). A cousin of skill4, which is effective on the S&P 500 (t 1.94). S&P 500 about zero. | 10-day percentile -0.0213 on broad; A-share t 6.60; t=+4.62 (threshold 4.87); 79% of quarters, halves -0.0219 / -0.0205 | [scripts/replicate_cross_section.py](../scripts/replicate_cross_section.py) |
| Market-wide cold rebound (A-share replication): four freeze indicators, then SPY/QQQ/IWM 20-day return | Family of 4 registered together (A breadth, B new lows, C drop, D dollar volume). Same shape as A-shares (best C +2.94%, t 2.37 vs 2.73): small positive, not significant. 2017-12 ~ 2026-10 only; survivors push towards it working, and it still does not. | spreads A +0.94% / B +0.54% / C +1.70% (t 0.75 / 0.51 / 1.00); D only 6 episodes, too few to judge; deeper drawdown while holding (-5.4% vs -3.1%); best C (index drop) halves +3.87% / -1.06%, episodes beating the mean 6/12 | [scripts/replicate_timing.py](../scripts/replicate_timing.py) |
| Holding-period risk rules (A-share replication): trend-200, 15% trailing stop, vol sizing x S&P 500 volatility terciles | Family of 9 registered together, same shared-threshold design as the A-share test (per-rule thresholds reported: R1 0.250, R2 0.036, R3 0.045 -- irrelevant, R3 is negative). Worse than A-shares, where vol sizing was slightly positive. Survivors (inflated buy-and-hold) and the 2017-2026 bull market both push towards just holding. | pooled dSharpe: trend-200 -0.165, stop-15% -0.109, vol sizing -0.049; trend and stop cut 2.3~6.0 points a year for 4~15 points less drawdown; all 9 cells negative; about 20% of stocks better than buy-and-hold | [scripts/replicate_timing.py](../scripts/replicate_timing.py) |
| 29 chart-pattern detectors (A-share replication): first appearance in the report, then 10-day direction | Family of 29 registered together (one item per detector). Same detector code (AST parity), replay and statistic as the A-share pattern_backtest.py; 300 random broad survivors, 2016-2026. Found after the run: the permutation leaks. A common shift k in about [-130, -30] puts events inside the stretch that formed the pattern, so the shifted events see the move that produced it (largest null draw +20.0 at k -40); leak-free shifts (\|k\| >= 130, diagnostic only) give +4.27. The best observed value is below the null median (+2.71) either way, so no verdict changes. Future common-shift nulls need \|k\| > lookback + horizon. | none effective and none reverse-effective (A-share: continuation gap reverse-effective, t -6.67); US continuation gap -0.0212, dir t -1.64, a quarter of the A-share size; 5 too few to judge; t=+2.49 (threshold 7.15); best MORNING_STAR 29/42 quarters, halves +0.0593 / +0.0078 | [scripts/replicate_patterns.py](../scripts/replicate_patterns.py) |
| Chart patterns beyond the prior move (A-share replication): residual after the past 5/20/60-day returns | Family of 3 registered together (bullish pooled, continuation gap, bearish pooled). The A-share 'bullish patterns underperform' barely shows in the US: a quarter of the A-share size before any control, although US bullish events follow larger prior gains (median 20-day rank 0.72 vs 0.51). Consistent with US reversal at a third of the A-share size and none among large caps. Listed only: S&P 500 members show no underperformance after bullish patterns (+0.0088, t +0.98). Same permutation leak as pattern-detectors-us (leak-free threshold 3.47); the A-share control's leak-free threshold is 3.06 against its observed 2.21, so its verdict stands. | residual: bullish pooled -0.0031, continuation gap -0.0069, bearish pooled -0.0007; raw -0.0055 (t -1.35) / -0.0212 (t -1.64) / -0.0022 vs A-share raw -0.0229 (t -4.64) / -0.0910 (t -6.67) / -0.0071; t=-0.92 (threshold 6.46); bullish pooled 22/43 quarters, halves -0.0020 / -0.0042 | [scripts/replicate_patterns.py](../scripts/replicate_patterns.py) |
| Management (directors and officers) open-market sells on Form 4 (A-share replication): 10-day underperformance | The A-share veto does not carry over as a whole. Listed only: outside the S&P 500 management sells are followed by underperformance (-0.0076, t -3.33, close to the A-share t -3.08), inside it by outperformance (+0.0158, t +3.77); testing the small-cap part would be a new hypothesis. Registered null was the wrong design: each stock got its own shift, which breaks up insider waves and narrows the null; the A-share scripts use one common shift. Diagnostics (not the verdict): common shift +1.49 / +1.79, common shift with \|k\| >= 130 +1.49 / +1.91 (selling / buying); every verdict is the same. | 10-day percentile -0.0003 (79,148 events); A-share management selling t -3.08, effective (the one that passed there); t=-0.13 (threshold 0.62); 51% of 45 quarters negative, halves +0.0014 / -0.0023 | [scripts/replicate_insider.py](../scripts/replicate_insider.py) |
| Post-earnings drift after a beat (A-share replication): SUE in the top 20%, 20 days from the open after the 8-K | Not effective by the registered rule, but likely real: Registered null was the wrong design for recurring events: a common shift lands each firm's events on its other quarters, whose windows contain announcement jumps and the drift of serial beaters (threshold 7.63, null median 1.93). Diagnostics, not the verdict: labels shuffled within the announcement quarter give a family threshold of 1.61; labels shuffled within each firm's own announcements give 2.45 (per-item null medians beat 0.93, miss 0.69), with beat beyond all 200 draws and miss beyond 199. Establishing it needs a new registration with the within-firm label null on unused data. The announcement window is monotone in SUE quintile (-0.0745 ... +0.1027), so the surprise is real. Listed only: S&P 500 +0.0405 (t 4.15), flattered because today's index is picked by past success. Follow-ups registered 2026-10-05: pead-us-forward (the confirmation, final review 2030-11) and pead-us-backfill (2011-2015, read asymmetrically by side). Closed 2026-10-06 by pead-us-backfill (2011-2015: +0.0290, dir t 2.48 vs 3.16). | 20-day percentile +0.0206 (16,750 events); 10-day +0.0161, 60-day +0.0209; A-share dir t -0.92; t=+3.47 (threshold 7.63); 72% of 46 quarters positive, halves +0.0256 / +0.0145 | [scripts/replicate_pead.py](../scripts/replicate_pead.py) |
| Post-earnings drift after a miss (A-share replication): SUE in the bottom 20%, 20 days from the open after the 8-K | Not effective by the registered rule and borderline under the within-firm diagnostic (2.38 vs 2.45). Registered null was the wrong design for recurring events: a common shift lands each firm's events on its other quarters, whose windows contain announcement jumps and the drift of serial beaters (threshold 7.63, null median 1.93). Diagnostics, not the verdict: labels shuffled within the announcement quarter give a family threshold of 1.61; labels shuffled within each firm's own announcements give 2.45 (per-item null medians beat 0.93, miss 0.69), with beat beyond all 200 draws and miss beyond 199. Establishing it needs a new registration with the within-firm label null on unused data. Listed only: all of it outside the S&P 500 (rest -0.0183, t -2.48; S&P 500 +0.0035); survivors hide delisted missers. Follow-ups registered 2026-10-05: pead-us-forward (the confirmation, final review 2030-11) and pead-us-backfill (2011-2015, read asymmetrically by side). | 20-day percentile -0.0157 (16,585 events); 10-day -0.0151, 60-day -0.0195; A-share dir t -0.27; t=-2.38 (threshold 7.63); 70% of 46 quarters negative, halves -0.0132 / -0.0188 | [scripts/replicate_pead.py](../scripts/replicate_pead.py) |
| Valuation portfolio (A-share replication): cheapest third of the 800 largest by EP / BP / SP, monthly, vs the pool's equal weight | Weaker than A-shares, where the factor's IC (+0.038) at least survived: in the US 2016-2026 the composite ranks nothing, and yearly excess swings between -8.9% (2020) and +11.6% (2021) with the value/growth cycle. Market caps from Yahoo split-adjusted closes: the qlib prices are dividend-adjusted with factor 1 and would have made high-yield stocks look cheap. Variants (no exclusion, cheapest fifth, drop the dearest 40%, S&P 500 members) all within +/-0.06% a month. | monthly excess +0.00% (annual -0.14% gross, -0.33% net); Rank IC +0.0046; A-share +0.13% a month, t +0.53; t=+0.03 (threshold 1.96); 47% of 128 months positive, halves -0.18% / +0.20% | [scripts/replicate_value.py](../scripts/replicate_value.py) |
| Dividend-spread timing for US utilities (A-share replication): yield minus 10-year yield, own 750-session percentile, next 120 sessions | Wrong sign, both halves non-positive. Listed only: the hold-above-0.2 rule earned 9.48% a year against 11.52% for holding, with the same -33.4% maximum drawdown (the A-share rule at least cut drawdown); NextEra alone slope +0.025 (t 0.62); 60 / 250 sessions and the raw spread all insignificant. Shift range +/-[42, 150] months per the workflow rule. | slope -0.0253 over 279 months (31 S&P 500 utilities, 2003-2026); A-share slope +0.073, t +1.10; t=-0.62 (threshold 1.71); halves -0.0541 / +0.0013; top third of months +4.57% vs bottom third +5.84% | [scripts/replicate_dividend_timing.py](../scripts/replicate_dividend_timing.py) |
| Backfill falsification: post-earnings drift after a beat / miss on 2011-2015, before the original test period | Why: data the original test did not use (it started 2015-04), available now instead of in four years. But it is survivors only and further from today's selection, so its bias is known in direction, and the verdict is read asymmetrically by side. Already seen: the same as pead-us-forward; nothing before 2015 has been computed. Definitions as scripts/replicate_pead.py (SUE, beat/miss cut from the previous calendar quarter, event day from the 8-K item 2.02, return close[T+20]/open[T+1]-1, within-day percentile minus 0.5, day mean -> quarter mean -> t across quarters), except where stated. Null: labels shuffled among the same firm's own announcements within the test period (firm and timing fixed), 200 draws, threshold = 97.5th percentile of the per-draw max directional t over beat and miss -- the design pead-us-beat found to be right for recurring events, fixed here before any of this data is looked at. Criteria per item, all must hold: (1) directional t >= that threshold; (2) >= 60% of quarters in the expected direction; (3) both halves of the test period in the expected direction. Backfill-specific: announcements 2011-01-01 ~ 2015-03-31, as far back as SUE allows (it needs the year-ago quarter and >= 4 previous changes, so early quarters are thin; quarters with < 5 event days are dropped as in the original). Needs XBRL and 8-K item 2.02 history before 2015 from scripts/sec_data.py and prices from 2010 for the universe. Universe: the point-in-time liquidity ranking defined in pit-universe-retest, restricted to today's listings (removes the future-liquidity selection; survivorship stays). Halves: 2011Q1 ~ 2013Q1 / 2013Q2 ~ 2015Q1. Decided in advance, by side: beat -- survivorship favours a pass (firms that beat and later failed are missing), so a fail closes the beat line and makes pead-us-forward's beat item moot; a pass only means 'not contradicted' and confirms nothing. Miss -- survivorship works against a pass (delisted missers are missing), so a pass is real support for the miss side; a fail is uninformative and closes nothing. Neither result changes the forward review's rules or replaces it as the confirmation. Ran 2026-10-06 (commit 2ecae87 before the run): neither side effective. As registered: the beat failed although survivorship favoured it, so the beat line closes and pead-us-forward's beat item is moot; the miss failed, which closes nothing. Context, not a reason to reopen: the beat failed on the t bar alone -- same direction, a size at least as large as 2015-2026, 71% of quarters, both halves positive -- with only 17 quarters. Built on SEC data for every current listing (cache/sec_all; cache/sec covers only today's broad and would have reintroduced the future-liquidity selection) and prices since 2009 (us_data_2009). | beat +0.0290 (3,512 events, dir t +2.48); miss +0.0010 (3,389, dir t -0.09); threshold 3.16 (within-firm null median 1.79); beat 71% of 17 quarters positive, halves +0.0146 / +0.0451; miss 53%, halves +0.0170 / -0.0171 | [scripts/pead_backfill.py](../scripts/pead_backfill.py) |
| MACD bearish divergence on the S&P 500 (the report's divergence list): 10-day underperformance | Clears the t threshold (2.00 vs 1.97) but fails the registered 60%-of-quarters rule (49%); the size is 0.7 percentile point. Replayed day by day with the production detector. With B4 (six-skill-bonus-us, bullish divergence t +0.16) no MACD divergence signal has an edge on US large caps. | within-day percentile -0.0068 (220,699 stock-days); median-relative +0.08%; t=-2.00 (threshold 1.97); 49% of quarters negative, halves -0.0020 / -0.0119 | [scripts/macd_trigger_eval.py](../scripts/macd_trigger_eval.py) |
| MACD sell triggers after a bearish divergence on the S&P 500: 10-day underperformance | Event = the day the report first shows a new sell trigger. Listed only, by type (directional t): break_sma5 -0.05, break_sma10 +0.29, macd_dead_cross +1.07, vol_price_bearish +0.35, upper_shadow +0.41, shrinking_new_high -0.49. None stands out. | within-day percentile -0.0041 (12,861 first-shown triggers); t=-0.76 (threshold 1.97); 44% of quarters negative, halves +0.0014 / -0.0099 | [scripts/macd_trigger_eval.py](../scripts/macd_trigger_eval.py) |
| MACD buy triggers after a bullish divergence on the S&P 500: 10-day outperformance | Event = the day the report first shows a buy trigger (logic after the 2026-10-05/06 fixes). Listed only: ma_cross -0.32 (1,588), candle_break +1.70 (192 events, +0.0515) -- small sample, below the bar; pursuing it is a new hypothesis needing its own registration and unused data. | within-day percentile -0.0062 (1,780 first-shown triggers); t=-0.47 (threshold 1.97); 51% of quarters positive, halves -0.0250 / +0.0135 | [scripts/macd_trigger_eval.py](../scripts/macd_trigger_eval.py) |
| ML bottom-10 small/mid caps over $10 at option horizons: lag over 21 sessions (put strike question) | Why: 2026-10-07 the user plans 30-60 day puts on a name from the ML bottom-10 list and asked for the strike that pays most; the model only ranks on a 10-session label. Already seen: 10-session bottom-10 on 2025-01 ~ 2026-08 (-0.183, t -9.32), Rank IC delay decay, walk-forward Rank IC on broad_pit (t 5.80, halves 0.0825 / 0.0400); nothing beyond 10 sessions, no put payoff. Definitions: predictions from the registered walk-forward (broad_pit, 9 windows, test 2022-01-30 ~ 2026-06-30), kept per window; weekly list on the last session of each week = us_ml_publish rules (broad_pit members outside today's S&P 500, raw close >= $5 ranked, 10 lowest over $10), raw close = adjusted close x yfinance split ratios dated later; r_H = close[d+H]/open[d+1]-1, \|r\| > 200% masked; statistic = mean within-week percentile of the listed names among the universe minus 0.5; t = Newey-West, lag ceil(H/5). Criteria (Holm on directional t, m=2: 2.24 / 1.96): mean < 0 and t over threshold; >= 60% of weeks negative; both halves negative. Reported only: H = 10 as positive control (must come near -0.183 on 2025-2026 before anything is read); put break-even implied-vol multiple of RV60 by moneyness 1.00-0.80, listed vs pool, block bootstrap; z quantiles. Decided in advance: a pass -> a strike screen (live chains, ask IV / RV vs historical break-even, best strike shown as historical, never a recommendation) plus a forward review of the passing horizon; both fail -> line closed, no strike tool. Amended 2026-10-07, before the real predictions existed: a dry run on within-day shuffled scores gave the random list -0.0145 / -0.0211 / -0.0116 (t -1.4 to -1.7), because the list comes from names over $10 while the percentile is among all names over $5. Statistic is now the list's mean percentile minus the mean percentile of the pool over $10 that week (zero point 0); criteria unchanged; the old minus-0.5 version is reported only and used for the positive control. Amended again 2026-10-07, before the real predictions: 20 shuffle seeds kept the zero point (about -0.003) but the NW t ran wider than normal (sd 1.09-1.25, one seed -3.75 at H = 42), so the threshold is now a common-shift permutation: each week's real list scored on the returns of the week k later, circular, one k for all weeks, every \|k\| >= 21 weeks (> 60-session feature lookback + 42-session horizon); threshold = 97.5th percentile of the max directional t over the two horizons, floor 2.24, applied to both items (replaces Holm). Result 2026-10-07 (docs/ml_put_horizon.json, 202 weekly lists 2022-01 ~ 2026-06): fails as registered, threshold 5.91 (common-shift null median 2.52). Found after the run: the registered null wraps circularly across walk-forward windows, so a list from a later model (trained on the earlier period's labels) is scored on returns that model was fitted to; that inflates the null. Shifting forward only (list from week j-k scored at week j, no wrap) gives median 1.48, 97.5th percentile 4.02, which both horizons clear -- a post-hoc threshold, so the verdict stays 'not confirmed' rather than 'no effect'. Even forward-only, k = 21 weeks gives 3.42: much of the lag persists for months, i.e. it is about what kind of stock is listed (median RV60 116% vs the pool's 36%), not only timing. Positive control: H = 10 with raw prices -0.0700 (t -4.46); 2025-2026 -0.061 against the -0.183 already seen. Explained: re-run with the adjusted-price $10 filter gives -0.187 on 2025-2026 (-0.171 whole period), so about two thirds of the earlier in-sample number came from collapsed names that later reverse-split and only look over $10 on adjusted prices. Part B (puts, decides nothing): break-even implied vol as a multiple of RV60 for the list, H = 21: 0.87-0.91 across moneyness 0.80-1.00 (CI about 0.79-1.06); H = 42: 0.82-0.83 (CI about 0.70-0.97); the pool of all small caps over $10: 0.88-0.95 / 0.80-0.91. Listed minus pool CIs include zero at every strike except 0.80 (slightly negative). So in volatility units the list falls no more than a random small cap: its lag is about -0.2 sigma, small next to a premium priced on 116% vol. No strike stands out. Live check 2026-10-07 on the 2026-10-02 list: ask IV / RV60 0.79-0.90 (OKLO, AAOI, AXTI, SRZN, RGTI near-month) to 1.0-1.3 (LUNR, FSLY, WOLF); GOSS / SPRB have no usable 30-60 day puts. At those prices a put is break-even to negative in expectation on this history. Bias: delisted collapses are missing, which understates put payoffs. Decided in advance: fail -> line closed, no strike tool. | list minus pool percentile -0.0995; mean return -3.3%, -3.6% vs median; t=-4.78 (threshold 5.91); 70% of weeks negative, halves -0.1079 / -0.0911 | [scripts/ml_put_horizon.py](../scripts/ml_put_horizon.py) |
| ML bottom-10 small/mid caps over $10 at option horizons: lag over 42 sessions (pair of ml-avoid-h21) (put strike question) | Registered with ml-avoid-h21; same definitions, criteria, amendments and result notes. See that entry. | list minus pool percentile -0.1149; mean return -3.8%, -5.0% vs median; t=-5.24 (threshold 5.91); 73% of weeks negative, halves -0.1152 / -0.1147 | [scripts/ml_put_horizon.py](../scripts/ml_put_horizon.py) |
| Cboe S&P 500 PutWrite index: alpha over its S&P 500 exposure (selling index puts) | Registered with spx-vrp; same definitions. The index variance premium is there (spx-vrp confirmed) but the monthly ATM PutWrite earned only its 0.6 beta; see spx-vrp for numbers. | alpha -0.08% a year, beta 0.60 (236 months 2007-02 ~ 2026-09); PUT Sharpe 0.56 vs ^SP500TR 0.66; t=-0.06 (threshold 1.96); alpha halves +0.00105 / -0.00097 a month | [scripts/spx_putwrite.py](../scripts/spx_putwrite.py) |
| Gap-fill edges as resistance / support (A-share replication): first touch of a down gap's upper edge or an up gap's lower edge, all gaps and gaps >= 4% and >= 1 ATR | Replicates the A-share gap_fill_resistance / gap_fill_large result: gap edges are neither resistance nor support; line closed in both markets, nothing added to the US report. 300 broad_pit names (point-in-time, incl. later delistings), tolerance 0.5%, gaps within 60 sessions, prior-move-controlled residual, two-sided common-shift permutation over the four items H1_all / H2_all / H1_large / H2_large (\|k\| 130~600; one ledger entry, like pattern-detectors-us). Reported only: raw numbers are not negative here (little short-term reversal to masquerade as resistance); rejected fills (the GigaDevice case) +0.0044; the A-share lead 'falling back into a fresh up gap underperforms' does not replicate (+0.0052, t +0.91). Descriptive: gaps >= 4% fill within 5 sessions more often than same-distance ordinary moves (down 23.7% vs 15.3%, up 27.4% vs 17.5%). | residual 10-day percentile: H1_all +0.0095 (t +1.65), H2_all +0.0079 (t +1.43), H1_large -0.0234 (t -1.33), H2_large -0.0135 (t -0.89); H1_all 57% of 42 quarters; H1_large 71% of 35 | [scripts/replicate_gap_fill.py](../scripts/replicate_gap_fill.py) |
| Support / resistance level methods (A-share replication): DSA's MA / 20-day-high, swing pivots, volume-at-price, long MAs, 52-week high/low, unfilled gaps, confluence -- do touches reverse price more often than random levels? | Replicates the A-share sr_levels_reaction result: none of 14 items (7 sources x support / resistance; Holm over 14, uplift >= 3 points, both halves positive) holds. Same 300 broad_pit names as gap-fill-us; 3 same-stock, same-ATR-distance random levels per event. Round numbers not testable (adjusted prices only). 52-week lows are broken more often than random levels (-3.0 points), as in A-shares (-5.8). The US report keeps showing no support / resistance; line closed in both markets. | reversal of 1 ATR within 5 sessions after a touch, real minus random: best 52-week resistance +1.7 points (t +2.89, Holm 2.91, below the 3-point floor); others -3.0 ~ +0.8; 40 quarters | [scripts/replicate_sr_levels.py](../scripts/replicate_sr_levels.py) |
| 2-year Treasury yield exposure (expected Fed path) as a model feature: walk-forward increment over a placebo column (A-share replication) | Registered 2026-10-17 before any beta or walk-forward of this design was run; full rules in the script docstring. Gate: mean daily Spearman with SEPA_MOM60/120/250, IDX_BETA60, IDX_RESIDSTD60 below 0.50 and >= 60% coverage on broad_pit 2016-01 ~ 2026-08. Increment: production walk-forward (broad_pit, 9 windows, 60 trees, last test 2026-08-11), one extra column per run, delta = candidate minus a placebo column (same expression on permuted 2-year changes), broad_pit Rank IC; pass needs t over Holm (2.24 / 1.96) and >= 6/9 windows improving. Feature = Ref(Cov(ret, dy, 60)/Var(dy, 60), 1), dy = FRED daily yield change. Why 2-year: the fed funds target is a step function (zero change on most days); the 2-year carries the expected Fed path daily. A-share analogue failed (term spread t 2.18 vs 2.24). Fail -> closed; other maturities, fed funds, FOMC dummies and rate levels not retested. Ran 2026-10-18 (registration 2feacc0, sort fix 04755b0 before the gate). Gate passed for both: max mean daily Spearman with controls +0.24 (2y) / +0.27 (10y), both with IDX_BETA60; coverage 100%; 2y vs 10y +0.82. Increment over the placebo failed for both: 2y +0.0038 (t 1.49 vs 1.96), 10y +0.0050 (t 1.50 vs 2.24), 5/9 windows each (needed 6). Reported only: mean broad_pit Rank IC base 0.0589 / placebo 0.0576 / 2y 0.0613 / 10y 0.0626; candidate minus base t 1.11 / 1.13; on sp500 nothing (2y minus placebo t 0.35, 10y 0.21); the two candidates' per-window deltas correlate +0.88, the A-share pattern of 'one more column'. The positive windows sit in 2022-01 ~ 2024-06 (the hiking cycle), the last three windows are negative -- a regime story told after the fact, not a reason to reopen. Line closed in both markets: switch US_QLIB_MACRO_BETAS kept, off. | broad_pit Rank IC minus placebo +0.0038; A-share best macro beta t 2.18 vs 2.24; t=+1.49 (threshold 1.96); 5/9 windows better than placebo | [scripts/rate_beta_us.py](../scripts/rate_beta_us.py) |
| 10-year Treasury yield exposure as a model feature: walk-forward increment over a placebo column (pair of rate2y-beta-us) | Registered with rate2y-beta-us; same rules and result note. See that entry. | broad_pit Rank IC minus placebo +0.0050; t=+1.50 (threshold 2.24); 5/9 windows better than placebo | [scripts/rate_beta_us.py](../scripts/rate_beta_us.py) |
| ML ranks better among high-volatility, liquid names than among the rest (A-share replication) | Registered 2026-10-18 before any subset IC; rules in the script docstring. Predictions: the registered broad_pit walk-forward (9 windows, test 2022-01-30 ~ 2026-06-30). S = predicted vol (mean of 5/20/60-day) in the day's top third AND 20-day dollar volume at or above the median; daily Spearman inside S and R, NW t lag 9; Holm 2.24 / 1.96; each item also >= 6/9 windows positive and both halves positive. A-share: V1 t 4.05, V2 t 9.03, both passed (ml-vol-liq-better / ml-vol-liq-rank). Ran 2026-10-18 (registration e764a7f), 954 test days, S about 425 of 3000 names a day. V2 passes: IC(S) +0.0534, NW t 5.21 (threshold 2.24), 9/9 windows, halves +0.067 / +0.040. V1 fails: IC(S) - IC(R) -0.0060, t -0.73 (threshold 1.96), 5/9 windows, halves -0.015 / +0.003; IC(R) +0.0594. So the model ranks inside the subset, no better than elsewhere -- the A-share pattern does not carry over. Reported only, and the reason: volatility helps as in A-shares (IC by volatility third 0.027 / 0.017 / 0.082) but liquidity runs the other way (liquid half 0.030, illiquid half 0.080; A-share 0.105 / 0.052) -- within today's top-3000 pool the model is best on the volatile, thinly traded names, which the liquidity condition removes. Inside S the lowest score quintile -0.035 (t -3.68), highest +0.012 (t 2.04). S&P 500 names: IC(S) +0.001, IC(R) +0.010. Adjusted close >= $5: V1 -0.0065 (t -0.76). Per the registered reading (only V2): a sentence in docs/ml-findings.md, no report tag. | IC(S) - IC(R) -0.0060; A-share +0.0758 (t 4.05); t=-0.73 (threshold 1.96); 5/9 windows, halves -0.015 / +0.003 | [scripts/ml_vol_liquidity_us.py](../scripts/ml_vol_liquidity_us.py) |
| Platform breakout then retest (A-share replication): 30-session base <= 15%, close 2% above the top, run 5% away, retest within 2% holding the top; buy next open, H10 / H20, broad_pit, two-sided | Registered 9349691. A-share platform-retest (Macd-Qlib-Analyzer ee044c8c) underperformed in both samples; the US shows no direction, so it is A-share-specific (like overheating and most of the reversal family). 12,548 retest events, 3,038 symbols. Listed: residual \|t\| < 0.4; failed breakouts slightly positive (t +0.9); breakout-day buy -0.007 (t -1.9 / -1.6); low-volume, top-third dollar volume, long platform all \|t\| < 0.8. S&P 500 today's list +0.024 / +0.033 (t +2.45 / +3.39) is survivorship-exposed (successful breakouts grew into the index) and not evidence. Nothing changes in either repo. | R1 -0.0040 (t -0.71), R2 -0.0028 (t -0.53); A-shares R1/R2 t -3.46/-4.70 (2007~2016), -7.02/-7.15 (2017~2026); R1 54% of 43 quarters, R2 56%; halves opposite signs | [scripts/replicate_platform_retest.py](../scripts/replicate_platform_retest.py) |
| Head-and-shoulders top (A-share replication): close 2% below the neckline within 20 sessions after the right shoulder is confirmed; buy next open, H10 / H20, broad_pit, two-sided | Registered 79ad294 (same family as head-shoulders-bottom-us). The A-share 'top lags after the neckline break' does not reach the bar here (T2 t -2.91 vs 3.00), so by the registered rule it is A-share-only; direction agrees. 3,875 events. Listed: residual t -1.32 / -2.20; neckline retest t -2.47 / -3.71; top third by dollar volume and S&P 500 no direction. Nothing changes; DSA already strips the A-share head-and-shoulders-top exception from US prompts. | T1 -0.0149 (t -1.74), T2 -0.0240 (t -2.91): negative, not significant; A-shares T1/T2 t -4.36/-4.41 (2007~2016), -3.53/-4.19 (2017~2026); T1 64% of 42 quarters, T2 64%; halves both negative but below the threshold | [scripts/replicate_head_shoulders.py](../scripts/replicate_head_shoulders.py) |
| Symmetrical triangle in an uptrend (A-share replication of pennant-triangle): first close 2% above the falling upper line from L2+5 to L2+20, before the apex; buy next open, H10 / H20, broad_pit, two-sided | Registered 2b0f71b, smoke 1036e11 (4,425 events, 42/44 quarters); detector ported unchanged, event-for-event identical to the A-share function on 400 random series. By the registered rule the A-share 'symmetrical-triangle breakout underperforms' is A-share-specific; direction agrees. Listed: residual t -1.75 / -1.69; top third by dollar volume no direction; S&P 500 (today's list) positive (survivorship-exposed). Nothing changes; DSA's US rule keeps 'patterns have no direction'. | C1 -0.0193 (t -2.96), C2 -0.0198 (t -3.05): negative, not significant (threshold 4.16, null median 2.05); about 40% of the A-share size (A-shares C1/C2 t -6.87/-5.48 in 2007~2016, -6.51/-7.86 in 2017~2026); C1 71% of 42 quarters, C2 62%; halves all negative but below the threshold | [scripts/replicate_triangles.py](../scripts/replicate_triangles.py) |
| Ascending (flat-top) triangle (A-share replication of flag-ascending-triangle): highs within 2%, L2 >= L1 x 1.02, first close 2% above the top from L2+5 to L2+20, before the apex; buy next open, H10 / H20, broad_pit, two-sided | Registered 2b0f71b with symmetrical-triangle-us (same family), 4,293 events, 42/43 quarters. A-share-specific by the registered rule. Listed: residual about 0 (t -0.41 / +0.19) -- the small lean is the prior run-up; top third by dollar volume no direction; S&P 500 (today's list) positive t +2.27 / +3.04 (survivorship-exposed, not evidence). Nothing changes. | A1 -0.0118 (t -1.86), A2 -0.0093 (t -1.40): no direction; about 20% of the A-share size (A-shares A1/A2 t -5.73/-6.10 in 2007~2016, -5.37/-7.19 in 2017~2026); A1 62% of 42 quarters, A2 64%; A2 halves -0.0214 / +0.0028 (opposite signs) | [scripts/replicate_triangles.py](../scripts/replicate_triangles.py) |
| New 52-week high (A-share replication of high52-breakout): close above the highest close of the prior 250 sessions, fresh, 20-session cooldown, buy next open, H20 / H60 with February holding windows dropped, broad_pit, two-sided | Registered bfd497a with weekly-double-bottom-us (same family), smoke 22b6cdd: 65,203 events (no-February H20 53,093 / H60 42,265), 43/43 quarters; prices loaded by symbol list so 99.3% of member-days have the 250-row history. A-share-specific by the registered rule. Null wide (median 2.91), probably because shifted new-high flags still mark trending names and US stocks trend (not checked). Listed: residual after 5/20/60-day returns leans positive (t +1.82 / +2.31; the textbook direction, opposite to A-shares); without the top 10% by 5-day return t +0.43 / +0.94; top third by dollar volume ~0; S&P 500 today's list +1.84 / +2.37 (survivorship-exposed). Nothing changes; DSA US does not tag new highs. | H1 -0.0041 (t -0.69), H2 +0.0027 (t +0.35): no direction (A-shares t -4.12 / -4.16 and -3.35 / -3.47 after the 2026-11-23 shift-range correction); H1 61% of 43 quarters, halves -0.0125 / +0.0047 (opposite signs); H2 56%, halves +0.0028 / +0.0025 | [scripts/replicate_high52_weekly.py](../scripts/replicate_high52_weekly.py) |
| Weekly double bottom (A-share replication of weekly-double-top-bottom B2): weekly +-2-week pivots, lows within 3%, neckline >= 10% above, 8~52 weeks apart, first weekly close 2% above the neckline within 12 weeks; buy next open, H60, broad_pit, two-sided | Same registration as high52-breakout-us. Only 935 events (A-shares 2,670), so power is low; the family null is wide (median 2.91), probably driven by the trending new-high flags (not checked). A-share-specific by the registered rule -- read as untestable here rather than absent. Listed: residual -0.0243 (t -1.73); H20 -0.0307 (t -1.90); top third by dollar volume +0.0551 (t +1.85, 19 quarters), so any lag is small / mid caps as with the US H&S and W bottoms. Nothing changes; DSA US keeps double bottoms under 'patterns have no direction'. | W2 -0.0433 (t -2.88): leans the A-share way with a similar size (A-shares -0.0724 / -0.0629, t -3.13 / -4.32) but far below the bar; no direction; W2 68% of 41 quarters, halves -0.0514 / -0.0356 | [scripts/replicate_high52_weekly.py](../scripts/replicate_high52_weekly.py) |

### Established

| Conclusion | Numbers | Source |
| --- | --- | --- |
| Qlib/Alpha158 model ranks the broad universe | mean Rank IC +0.0294, t=+4.57, 8/9 windows (60 trees; 1000 trees in August: +0.0240, t=+5.69, 9/9) | [docs/walkforward_60trees_broad_vs_sp500.json](../docs/walkforward_60trees_broad_vs_sp500.json) |
| The broad-trained model is weaker on the S&P 500 than on broad | paired Rank IC gap +0.0223, t=+4.15; S&P 500 keeps 24% of the broad Rank IC (August, 1000 trees: t=+2.08, 34%); 9 paired windows | [docs/walkforward_60trees_broad_vs_sp500.json](../docs/walkforward_60trees_broad_vs_sp500.json) |
| Fixed 60 trees in training and walk-forward | paired vs 1000 trees: broad +0.0054 (t=+0.93, 6/9), broad->S&P 500 -0.0011 (t=-0.12, 4/9) | [us_qlib_lgb_params.py](../us_qlib_lgb_params.py) |
| Median-relative excess has a positive zero point on US data | 10-session excess over the day's median, random stock-day: S&P 500 +0.13% (skew +0.38), broad +0.31% (skew +1.70) | [scripts/median_zero_point.py](../scripts/median_zero_point.py) |
| Skill4 (extreme danger) flags underperformance on US large caps | t=-1.94, 63% of quarters below, halves -0.0247 / -0.0048 percentile, 2329 events | [scripts/skill_eval.py](../scripts/skill_eval.py) |
| Short-term reversal (A-share replication): top-20% 5-day winners underperform on the broad universe | 10-day percentile -0.0089 (A-share -0.029, t 8.99 / 9.14): about a third of the A-share size, weaker in the second half; t=+4.65 (threshold 2.49); 72% of quarters, halves -0.0117 / -0.0059 | [scripts/replicate_cross_section.py](../scripts/replicate_cross_section.py) |
| Major holders' (10% owners') open-market sells on Form 4 (A-share replication): 10-day underperformance | 10-day percentile -0.0082 (8,314 events); A-share holder selling t -0.44, not effective; t=-1.70 (threshold 0.62); 69% of 45 quarters negative, halves -0.0027 / -0.0150 | [scripts/replicate_insider.py](../scripts/replicate_insider.py) |
| Major holders' (10% owners') open-market buys on Form 4 (A-share replication): 10-day outperformance | 10-day percentile +0.0275 (3,504 events); A-share holder buying t -0.57, not effective; t=+3.98 (threshold 0.87); 64% of 45 quarters positive, halves +0.0393 / +0.0127 | [scripts/replicate_insider.py](../scripts/replicate_insider.py) |
| Management (directors and officers) open-market buys on Form 4 (A-share replication): 10-day outperformance | 10-day percentile +0.0116 (22,641 events); A-share management buying t +0.00, not effective; t=+3.34 (threshold 0.87); 71% of 45 quarters positive, halves +0.0078 / +0.0163 | [scripts/replicate_insider.py](../scripts/replicate_insider.py) |
| S&P 500 variance risk premium: VIX squared above the next month's realised variance | mean VIX^2 - RV^2 = 0.0104 (440 months 1990-01 ~ 2026-08); about 4.1 vol points (median 4.7); t=+3.53 (threshold 2.24); 84% of months positive, halves 0.01457 / 0.00615 | [scripts/spx_putwrite.py](../scripts/spx_putwrite.py) |
| ML ranks inside the high-volatility, liquid subset (pair of ml-vol-liq-better-us) | IC(S) +0.0534 vs IC(R) +0.0594; A-share IC(S) +0.130 (t 9.03); t=+5.21 (threshold 2.24); 9/9 windows, halves +0.067 / +0.040 | [scripts/ml_vol_liquidity_us.py](../scripts/ml_vol_liquidity_us.py) |
| ML ranks better among high-volatility, thinly traded names than among the rest (2019-2021 confirmation) | IC(S) - IC(R) +0.0378 (S +0.066, R +0.029), 2019-2021 out of sample; t=+3.50 (threshold 1.96); 5/6 windows, halves +0.021 / +0.055 | [scripts/ml_vol_illiquid_us.py](../scripts/ml_vol_illiquid_us.py) |
| ML ranks inside the high-volatility, thinly traded subset (pair of ml-vol-thin-better-us) | IC(S) +0.0664; bottom score quintile inside S -0.055 percentile (t -6.32); t=+6.68 (threshold 2.24); 6/6 windows, halves +0.046 / +0.087 | [scripts/ml_vol_illiquid_us.py](../scripts/ml_vol_illiquid_us.py) |
| Shorting the ML bottom-10 small/mid caps for 10 sessions, IWM-hedged, pays after spread and borrow cost (mean) | mean 10-session net short P&L +1.67% per name at f = 5% (gross +2.19%, t 2.78); break-even borrow fee 48% a year (halves 66% / 30%); t=+2.12 (threshold 1.96); 61% of weeks positive; 72% of 18 quarters positive; halves +0.0239 / +0.0095 | [scripts/ml_short_cost.py](../scripts/ml_short_cost.py) |
| US next-day range: HAR (mean of 5/20/60-session ATR) forecasts the next day's true range better than ATR20, without worse calibration (replication of A-share atr-har) | QLIKE gain +0.0080 (7% of A20's 0.122); state-bucket breach gap +6.4% -> +1.3%, level-bucket +7.5% -> +6.8%; breach rate A20 25.7% -> HAR 24.7%; t=+12.12 (threshold 1.96); 39/40 quarters positive; halves +0.0099 / +0.0061; top-liquidity fifth t 10.64, 40/40 | [scripts/replicate_atr_har.py](../scripts/replicate_atr_har.py) |
| Head-and-shoulders bottom (A-share replication): close 2% above the neckline within 20 sessions after the right shoulder is confirmed; buy next open, H10 / H20, broad_pit, two-sided | B1 -0.0364 (t -4.56), B2 -0.0341 (t -3.87): underperforms; A-shares B1/B2 t -3.47/-4.51 (2007~2016), -7.52/-8.48 (2017~2026); B1 76% of 42 quarters, B2 69%; both halves negative | [scripts/replicate_head_shoulders.py](../scripts/replicate_head_shoulders.py) |
| User W bottom (A-share user-w-bottom replication): neckline = first rebound high after bottom 1, first close above it after a matching bottom 2; buy next open, H10 / H20, plus MACD-histogram-divergence subset; broad_pit, two-sided | W1 -0.0251 (t -3.47), W2 -0.0188 (t -2.84), D1 -0.0223 (t -2.82): underperform; D2 -0.0109 (t -1.72) no direction. A-shares W1 t -3.08 / -4.50; W1 67% of 43 quarters, W2 72%, D1 67%; all halves negative | [scripts/replicate_user_w_bottom.py](../scripts/replicate_user_w_bottom.py) |

### Forward reviews pending

| Item | Due | Rule |
| --- | --- | --- |
| Forward review: open-market insider buying at S&P 500 companies (daily report weak reference) | 2027-04-15 | [scripts/replicate_insider.py](../scripts/replicate_insider.py) |
| Forward confirmation: post-earnings drift after a beat / miss on data announced after registration | 2027-11-15 | [docs/forward_universe_broad_20261005.txt](../docs/forward_universe_broad_20261005.txt) |
| Forward review: skill4 extreme-danger label (in the daily report) on data after registration | 2028-11-15 | [docs/forward_universe_sp500_20261005.txt](../docs/forward_universe_sp500_20261005.txt) |
| Forward review: the weekly ML bottom-10 small/mid caps over $10 (daily report weak reference) | 2027-01-15 | [us_ml_publish.py](../us_ml_publish.py) |
| Forward review: the 'high vol, thin trading: ML more reliable' tag on the report's ML bottom-10 section | 2027-04-20 | [us_ml_publish.py](../us_ml_publish.py) |
| Forward review: US next-day range on HAR (QLIKE gain over ATR20 on the next day's true range) | 2027-05-20 | [scripts/replicate_atr_har.py](../scripts/replicate_atr_har.py) |
<!-- ledger:end -->

The US ledger starts 2026-09-28 with conclusions reached before this workflow
existed. Their thresholds were applied when the results were read, not
registered beforehand; the entries say so.

---

## 6. Three kinds of output

A diagnosis does not have to end in a new strategy. In the A-share repo the
second and third kinds were at least as common as the first.

**1. A new feature or signal.** Ship it wired in but **off by default** until a
forward review. Solve data availability before the production path: a guard
that stops output when its input goes stale, never a silent fallback.

**2. A change to how things are scored.** These affect every past conclusion;
say which ones need re-examining and which do not.

**3. A change to how the report reads.** Often the finding is not "add a
signal" but "this signal belongs on a different layer of the report". Here:
the ML model has no edge on the report's large caps, so it was taken off them
entirely (2026-10-06) and only feeds the small/mid-cap bottom-10 section,
which says so when its file is missing, stale or from an old model.

---

## 7. New-hypothesis checklist

- [ ] `python scripts/ledger.py check <words>`: already in the ledger? Then it needs a **new reason**, not new parameters
- [ ] Registered together with others? Family size, Holm thresholds
- [ ] Docstring: why / already seen / definitions / criteria / reported-only / what pass and fail each lead to
- [ ] Criteria require both a t threshold and n/m windows
- [ ] Re-examining an old conclusion? Add the half-split condition
- [ ] New statistic? Measure its zero point on random samples first
- [ ] Measuring the configuration that ships (trees, universe, label)?
- [ ] **Commit the docstring**, then run
- [ ] After: record the conclusion in the most relevant file's comments; first line of the commit message says pass / fail
- [ ] After: append to `research_ledger.jsonl` with full `aliases`, then `ledger.py render --write`
- [ ] Forward review? `status: pending` with a `review_date`, so `ledger.py due` remembers instead of you
