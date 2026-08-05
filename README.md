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
- **Market correlation** — per-ticker beta, R-squared, and excess return vs SPY,
  plus a basket-level exposure summary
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

Run output under `web_runs/` is uploaded as a workflow artifact with 7-day
retention, so a surprising report can be inspected after the fact.

## Project Layout

| Path | Purpose |
| --- | --- |
| `us_macd_analyzer.py` | Core analysis pipeline and chart generation |
| `signal_detector.py` | Six-skill scoring and signal classification |
| `us_market_trend.py` | Broad-market index MACD, daily + weekly |
| `us_market_correlation.py` | Beta / R-squared / excess return vs SPY |
| `us_signal_funnel.py` | Funnel diagnostics and the freshness window |
| `us_email_render.py` | HTML email rendering |
| `us_macd_webapp.py` | HTTP server, scheduler, and email report runner |
| `backtester.py` | Backtesting engine and report export |
| `tickers.txt` | Default ticker list |
| `webapp/` | Static frontend files |
| `tests/` | Unit, integration, and property-based tests |

Deployment is GitHub Actions only — there is no container or PaaS
configuration, and `tests/test_repository_hygiene.py` asserts none reappears.

## Conventions

- Source, UI text, and report output are ASCII/English only, enforced by
  `tests/test_repository_hygiene.py`.
- Market data comes from yfinance; there is no akshare dependency (also
  enforced by the hygiene tests).
