# US Stock MACD Analyzer

A pure-Python US equity technical analysis service. It computes MACD divergence,
buy/sell signals, broad-market trend, and per-ticker market correlation, then
emails a daily report. It also exposes a lightweight HTTP REST API and serves a
static web frontend.

## Features

- Ticker parsing from plain text input
- MACD, signal line, histogram, RSI, and SMA indicators
- Divergence detection with buy/sell trigger generation
- **Market trend panel** — daily + weekly MACD across SPY / QQQ / DIA / IWM,
  combined into one weighted verdict
- **Weekly confluence** — weekly-timeframe MACD per ticker, flagging whether a
  daily signal is confirmed by the weekly trend or runs counter to it
- **Chart patterns** — 29 detectors (flags, triangles, wedges, head-and-
  shoulders, double tops/bottoms, and more) behind an O(n) pre-screen
- **Fundamental valuation** — a Claude skill that values one company per
  weekday: DCF, comparables, 13F ownership, and a data-quality gate
- **Market correlation** — per-ticker beta, R-squared, and excess return vs SPY,
  plus a basket-level exposure summary
- **Recent insider buying** — S&P 500 companies whose directors, officers or 10%
  owners bought in the open market (SEC Form 4) in the last 10 EDGAR days; a weak
  reference, never scored (tested in `scripts/replicate_insider.py`, forward
  review due 2027-04). Needs `SEC_USER_AGENT` ("project contact@address")
- **Signal funnel diagnostics** — counts signals surviving each pipeline stage,
  so an absence of triggers can be attributed to a cause
- **Signal freshness window** — triggers older than 30 days are omitted, and the
  funnel reports how many were dropped
- Mobile-oriented HTML email with a plain-text alternative
- Per-ticker chart generation, merged into a PDF when there are several
- REST API for analysis and market status
- Static frontend in `webapp/index.html`
- Scheduled daily execution via GitHub Actions

## Requirements

- Python 3.12
- `pip install -r requirements.txt`

## Environment Variables

| Variable | Purpose | Default |
| --- | --- | --- |
| `PORT` | HTTP server port | `8000` |
| `SMTP_HOST` | SMTP server host | `smtp.gmail.com` |
| `SMTP_PORT` | SMTP server port | `587` |
| `SMTP_USER` | SMTP sender username/email | — |
| `SMTP_PASSWORD` | SMTP sender password or app password | — |
| `REPORT_EMAIL_TO` | Comma-separated recipient emails | — |
| `SIGNAL_FRESHNESS_DAYS` | Age limit for reported triggers | `30` |
| `MACD_DIVERGENCE_SOURCE` | `dif` or `histogram` | `dif` |
| `EARNINGS_WINDOW_DAYS` | Earnings proximity warning window | — |
| `DAILY_SCHEDULE_ENABLED` | `true`/`false` to enable the scheduler | `false` |
| `DAILY_SCHEDULE_TIME` | Scheduled time in `HH:MM` ET | `09:30` |
| `DAILY_SCHEDULE_TIMEZONE` | Timezone string | `America/New_York` |
| `DAILY_SCHEDULE_RUN_ON_START` | Run immediately on startup | `false` |
| `MPLCONFIGDIR` | matplotlib config directory | — |

Gmail requires an App Password, not the normal account password.

## Local Setup

```bash
python -m venv .venv
.venv/Scripts/Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

## Run Locally

```bash
python us_macd_webapp.py                    # serve on http://127.0.0.1:8000/
python us_macd_webapp.py --run-report-now   # send one report and exit
python -m pytest tests/ -q                  # run the test suite
```

Open `http://127.0.0.1:8000/` to use the frontend.

## REST API

| Endpoint | Purpose |
| --- | --- |
| `POST /api/analyze` | Run the analysis pipeline, return JSON results |
| `GET /api/default-tickers` | Return `tickers.txt` content |
| `GET /api/health` | Return status and current US market session state |
| `GET /runs/{run_id}/{file}` | Serve generated chart images |

## Reading the Report

**Market trend** combines daily and weekly MACD per index, weighting weekly 2:1
because it represents the intermediate-term trend. Divergences are surfaced
first: a bearish divergence on the weekly matters more than the MACD state
string that follows it.

**Excess return** is shown as `+9.3%(R2 18 b0.47)`. Read R-squared before beta.
R-squared 18 means the index explains under a fifth of that name's recent
variance, so the `+9.3%` is close to total return rather than clean alpha — and
a beta from so weak a fit should not be used to scale an index forecast.

**Weekly** on a ticker row reads `confirms` or `conflicts`. It answers whether
the daily signal is moving with the weekly trend or against it — the same daily
divergence is a continuation setup in the first case and a counter-trend bounce
in the second, and the daily scan alone cannot tell them apart.

**Signal funnel** distinguishes causes that look identical from the outside:
few divergences means the lookback is too narrow; many divergences but all
pending means the triggers are too strict; triggered-but-dropped means the
freshness window is too short. Without it the tempting fix is always to loosen
the trigger thresholds, which is wrong in two of the three cases.

## GitHub Actions

`.github/workflows/daily-report.yml` runs daily at `21:30 UTC` and via manual
dispatch. It installs Python 3.12, validates syntax, runs the test suite, and
then runs `python us_macd_webapp.py --run-report-now`.

GitHub cron is always UTC and does not follow DST, so this lands at 17:30 ET in
summer and 16:30 ET in winter — after the US close either way.

### Required secrets

- `SMTP_HOST`
- `SMTP_PORT`
- `SMTP_USER`
- `SMTP_PASSWORD`
- `REPORT_EMAIL_TO`
- `CLAUDE_CODE_OAUTH_TOKEN` — valuation workflow only

Run output under `web_runs/` is uploaded as a workflow artifact with 7-day
retention, so a surprising report can be inspected after the fact.

## Project Layout

| Path | Purpose |
| --- | --- |
| `us_macd_analyzer.py` | Core analysis pipeline and chart generation |
| `signal_detector.py` | Six-skill scoring and signal classification |
| `us_market_trend.py` | Broad-market index MACD, daily + weekly |
| `us_macd_weekly.py` | Weekly-timeframe MACD and daily/weekly confluence |
| `us_market_correlation.py` | Beta / R-squared / excess return vs SPY |
| `us_signal_funnel.py` | Funnel diagnostics and the freshness window |
| `us_insider.py` | Recent open-market insider buying at S&P 500 companies (SEC Form 4) |
| `us_email_render.py` | HTML email rendering |
| `us_macd_webapp.py` | HTTP server, scheduler, and email report runner |
| `pattern_recognition/` | 29 chart-pattern detectors with pre-screen and adjudication |
| `us-valuation-claude-agent/` | Valuation skill: SKILL.md, DCF model, data validator |
| `fetch_us_quote.py` | Live quote and fundamentals snapshot for the valuation prompt |
| `build_valuation_summary.py` | Collates archived reports into `reports/summary.md` |
| `save_valuation_report.py` / `send_valuation_email.py` | Valuation report archiving and email |
| `backtester.py` | Backtesting engine and report export |
| `tickers.txt` | MACD watchlist |
| `us_valuation_tickers.txt` | Valuation rotation list, one ticker valued per weekday |
| `webapp/` | Static frontend files |
| `tests/` | Unit, integration, and property-based tests |

### Weekly confluence

The daily scan cannot distinguish a bullish divergence that continues a weekly
uptrend from one that is a bounce inside a weekly downtrend — it reports both
as the same signal. `us_macd_weekly.py` resamples the same daily bars to weekly
and compares the two, marking each ticker `confirmed` (timeframes agree),
`conflicting` (counter-trend), or `neutral`.

### Chart patterns

`pattern_recognition/` detects 29 formations — bullish and bearish
continuations plus top and bottom reversals. An O(n) pre-screen skips detectors
whose preconditions cannot hold, so most tickers run only a handful. When
bullish and bearish patterns both fire, an adjudication layer keeps the
dominant side, or keeps everything when neither side has a clear edge.

Nine detectors with the strongest published completion rates are enabled by
default. Any detector can be toggled with an environment variable of the same
name, e.g. `DETECT_RISING_WEDGE=true`.

This package was ported from the A-share analyzer and its inline commentary is
still in Chinese; the strings it emits are English. See
`tests/test_repository_hygiene.py` for the rule that enforces the split.

### Fundamental valuation

A second workflow values **one company per weekday**, rotating through
`us_valuation_tickers.txt`. It runs the `us-equity-valuation` Claude skill,
which produces a DCF plus comparable-company analysis and writes a Markdown
report. Reports are archived under `reports/YYYY/MM/` and collated into
`reports/summary.md`, sorted most-undervalued first.

Two helper scripts do the arithmetic so the model does not have to:

```bash
python us-valuation-claude-agent/build_dcf_model.py --revenue-base 391000 \
    --ebit-margin-base 0.315 --wacc-base 0.085 --terminal-growth 0.025 \
    --diluted-shares 15400 --net-debt 46000

python us-valuation-claude-agent/validate_financial_data.py --input data.json \
    --wacc 0.085 --terminal-growth 0.025
```

Everything is in **USD millions**, including the share count, so per-share
value is a plain division with no unit conversion to get wrong.

The validator enforces checks specific to US filings that have no A-share
counterpart: stock-based compensation as a share of revenue and cash flow,
GAAP vs non-GAAP divergence, operating leases in net debt under ASC 842, and
non-December fiscal year ends. It refuses terminal growth above long-run
nominal GDP and any WACC that does not exceed it.

This workflow needs one secret beyond the SMTP set:
`CLAUDE_CODE_OAUTH_TOKEN`.

### Qlib US dataset

`us_qlib_data.py` builds a [Qlib](https://github.com/microsoft/qlib)-format
dataset of the S&P 500 from yfinance. Run it locally — it is not wired into CI.

```bash
pip install pyqlib
python us_qlib_data.py --steps all --start 2015-01-01     # ~3 min end to end
python us_qlib_data.py --steps verify                     # re-check an existing build
```

Measured on a full build: 503 symbols, 2015-2026, 2,916 trading days,
**37 MB** of Qlib binary from 138 MB of intermediate CSV. Alpha158 yields
1.3M rows x 159 features with 0.6% NaN.

It deliberately does **not** use Qlib's own `scripts/data_collector/yahoo`
collector. That collector discovers its universe through
`get_us_stock_symbols()`, which calls akshare/Eastmoney across 897 paginated
requests — measured at 631 seconds just to list symbols — and Eastmoney
geo-blocks the Azure ranges GitHub Actions runs on. Supplying a known universe
instead skips both problems; everything downstream of the CSVs is stock
`dump_bin.py`, so the format is unchanged.

Two things worth knowing before trusting a backtest over this data:

- **Survivorship bias.** `instruments/sp500.txt` is today's membership
  projected backwards, so companies that left the index are absent and results
  will look better than reality. Point-in-time membership needs a historical
  constituent source.
- **`broad` is chosen with future data too.** It ranks today's listings by
  their *last* year of dollar volume and keeps their whole history, so a 2016
  small cap is in only if it grew into today's top 3000. The ML signal has
  been re-tested on a point-in-time universe and holds (t +5.80); the other
  results on `broad` are upper bounds until `pit-universe-retest` finishes. See
  [docs/research-workflow.md](docs/research-workflow.md) section 4.11.
- **`$vwap` is a proxy.** yfinance provides no VWAP, and Alpha158 references
  it — without a substitute the VWAP0 feature is 100% NaN. The typical price
  `(H+L+C)/3` is written instead.

#### Scheduling the rebuild

```powershell
.\scripts\register_task.ps1                  # weekly, Saturday 09:00 local
.\scripts\register_task.ps1 -Daily           # every day instead
.\scripts\register_task.ps1 -DayOfWeek Sunday
.\scripts\register_task.ps1 -Unregister      # remove
```

**Weekly, not daily.** This dataset feeds only the Qlib training path, and the
ML overlay is disabled — the daily MACD report reads yfinance directly and
never touches the binary store. Daily rebuilds were two minutes of work per
weekday producing something nothing consumed. Weekly keeps the data close
enough to current that resuming the ML work costs one incremental run instead
of a full 22-minute rebuild.

Saturday captures Friday's session. A missed run is caught up whenever the
machine is next on (`StartWhenAvailable`), and a run with no new session is a
one-second no-op thanks to the `last_bar.txt` marker.

**The same task keeps the forward price archive** (`us_forward_archive.py`,
`~/.qlib/forward_archive/prices.parquet`, about 8 minutes). The forward
reviews in the research ledger score events after 2026-10-05 against frozen
lists (`docs/forward_universe_*_20261005.txt`), and the rebuilt store cannot
serve them: it drops names that delist or leave the top 3000. The archive
downloads the frozen lists by name, keeps dates Yahoo no longer returns, and
rescales older rows onto each new adjustment basis. One table, no dated
copies. Do not delete it: what it holds for delisted names cannot be
downloaded again.

Full rebuild each run, not an incremental append. At ~2 minutes the saving is
not worth the failure mode: yfinance applies split adjustments retroactively,
so a split rewrites all prior prices and an append-only store would end up
holding two adjustment bases at once, with nothing to signal it.

**Morning, not evening.** At 09:00 the regular session has not opened, so the
newest bar Yahoo serves is the previous session's — complete and settled. An
evening run would be marginally fresher but needs the machine on at a specific
hour; a morning run only needs it on sometime that day, because
`StartWhenAvailable` catches up a missed trigger.

The trigger fires daily and the script decides whether there is a new session
to capture, recording what it last built in `logs/last_bar.txt`. A redundant
run costs a second; a Saturday run still rescues Friday's bar if the machine
was off. Weekends and market holidays are skipped, Good Friday and observed
dates included. Logs land in `logs/`, pruned after 30 days.

Why the rebuild is daily rather than weekly: measured on this dataset, the
cross-sectional rank correlation of 20-day momentum against the current day
is 0.95 after one day but 0.68 after five. A week-old ranking is a
meaningfully different ranking.

SPY, QQQ and IWM are downloaded alongside the constituents but excluded from
`instruments/sp500.txt`. The relative-to-market features reference the
benchmark through `ChangeInstrument`, which resolves against the binary store
— if SPY is absent the expression still compiles and returns NaN for every
row, losing a whole feature block without an error.

### Model training

```bash
python us_train_qlib_model.py                       # monthly retrain
python us_train_qlib_model.py --train-start 2018-01-01 --pred-days 60
```

Trains LightGBM to rank the S&P 500 cross-section. Artifacts: `pred.pkl`
(test-window predictions), `model_us.pkl`, and `train.metrics.json` with
IC / Rank IC / ICIR per segment plus the config that produced them.

`us_qlib_handler.py` extends Alpha158 with 31 further features — SEPA trend
template, VCP volatility contraction, volume behaviour, and beta / residual
volatility against SPY. Ported from the A-share handler; the expressions are
pure OHLCV geometry, so only the benchmark changed.

**Read Rank IC, not IC.** `CSRankNorm` turns the label into a daily
cross-sectional rank, so the model outputs a rank score rather than a return.
As a rough convention for daily equity models: below 0.02 is noise, 0.03–0.05
is usable, above 0.05 is strong.

**Why the embargo gaps matter.** The label looks 10 sessions forward, so a
sample dated *t* depends on prices through roughly *t+14* calendar days.
Without a gap between segments, the last training samples are computed from
prices inside the validation window and every metric downstream is inflated —
silently, since nothing raises. `--embargo-days` defaults to 30.

Two A-share mechanisms were deliberately dropped: the limit-up entry mask and
the suspension-gap label filter. Both address market structure with no US
equivalent.

### Walk-forward evaluation

```bash
python us_walk_forward.py                                    # 3-month steps
python us_walk_forward.py --step-months 6 --max-windows 4    # quicker pass
```

A single train/test split cannot separate a real signal from a lucky quarter.
This cuts the timeline into successive windows, trains an independent model in
each, and evaluates only on subsequent unseen data — producing a Rank IC
series rather than one number.

Two readings, two decisions:

- **Across windows** — a downward trend means the market is changing and the
  feature-to-return relationship is drifting.
- **Within a window** — first half versus second half of the test segment
  bounds how long a trained model stays useful, which sets the retraining
  interval.

The report states a t-statistic alongside the mean, because "weak signal" and
"no evidence of signal" call for different responses and a mean alone cannot
tell them apart. Note that each window trains a full model, so a 3-month step
over several years takes hours; `--max-windows` bounds it.

Features, label, universe, LGB parameters and the IC computation are imported
from `us_train_qlib_model.py` rather than reimplemented, so the two cannot
drift apart.

### ML confirmation in the daily report

> **Off by default, and not validated for the S&P 500.** Walk-forward over nine
> windows, at the 60 trees production uses, measured Rank IC **+0.007 (t=1.09,
> 5/9 windows positive)** on the S&P 500 against **+0.029 (t=4.57, 8/9)** on the
> broad 3,000-name universe — the same nine models, differing only in which
> names were scored. The paired difference is significant (t=4.15). Enable it only if you are trading the
> broad universe. See [docs/ml-findings.md](docs/ml-findings.md).
> New hypotheses start with [docs/research-workflow.md](docs/research-workflow.md)
> and `python scripts/ledger.py check <words>`.

`us_qlib_predictor.py` reads the trained model's predictions and turns them
into cross-sectional percentile ranks; `apply_ml_confirmation` in
`signal_detector.py` lets that rank adjust a technical signal by one point:
top quintile confirms, bottom quintile downgrades, the middle 60% is left
alone.

> **Since 2026-09-29 the report shows only the rank.** The six-skill composite
> score that the model adjusts tested as having no edge on US large caps
> (`scripts/skill_eval.py`), so the report no longer sorts or labels by it, and
> the confirm/doubt verdicts built on it are not shown. Tickers appear in
> watchlist order; the one six-skill verdict kept is the skill-4 "Extreme
> Danger" flag, which tested effective.

Two rules bound what the model is allowed to do:

- **It cannot create a signal.** A composite score of 0 stays 0 no matter how
  highly ranked the name is. A cross-sectional rank always has a top quintile,
  including on days when nothing is worth buying — without this rule the
  report would surface five names every day regardless of the tape.
- **Danger overrides it.** High relative volume in a high zone blocks the
  trade, and a model that never saw that risk does not get to overrule it.

Ranks are computed over the model's full prediction universe, not just the
watchlist: the model was trained to rank 3,000 names, so a percentile taken
over 20 tickers is a different statistic than the one it learned.

**Enabling it requires setting `US_QLIB_PRED_PATH` explicitly.** It previously
defaulted to `pred_broad.pkl`, which meant a leftover file switched the overlay
on by itself — including on the S&P 500. An overlay that activates silently on
a universe where it does not work is worse than none, because the report looks
identical either way.

```bash
# refresh predictions (writes pred_broad.pkl and pred_broad.meta.json)
python us_train_qlib_model.py --market broad --eval-market sp500 \
    --output pred_broad.pkl

# enable the overlay for a run
US_QLIB_PRED_PATH=pred_broad.pkl python us_macd_webapp.py --run-report-now
```

Training writes a `.meta.json` sidecar recording the universe the model was
validated on; the predictor reads it and warns when the configuration did not
validate. Unset, or with a file older than `ML_MAX_PRED_AGE_DAYS` (30), the
report runs technical-only and reports `ml_unavailable` — the honest
description, not an error.

**Why large caps are harder, and why tuning will not fix it:** heavy
institutional participation means efficient pricing, which means less
extractable alpha — the opposite of the intuition that "more institutions =
more predictable". Hong, Lim & Stein (2000) show momentum profitability
"declines sharply with firm size"; Hou, Xue & Zhang (2020) find 96% of
trading-friction anomalies — the Alpha158 family — fail once microcaps are
controlled for. Realistic large-cap Rank IC is 0.010–0.025.

Deployment is GitHub Actions only — there is no container or PaaS
configuration, and `tests/test_repository_hygiene.py` asserts none reappears.

## Conventions

- Source, UI text, and report output are ASCII/English only, enforced by
  `tests/test_repository_hygiene.py`. The one exemption is inline commentary in
  `pattern_recognition/patterns/`, which keeps its original Chinese; the strings
  those detectors emit are still held to the English-only rule.
- Market data comes from yfinance; there is no akshare dependency (also
  enforced by the hygiene tests).
