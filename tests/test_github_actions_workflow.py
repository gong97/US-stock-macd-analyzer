from pathlib import Path


def test_daily_report_workflow_exists() -> None:
    # parents[1] is the repo root; parents[2] would look outside the repo.
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily-report.yml"
    content = workflow.read_text(encoding="utf-8")
    assert "cron: '30 21 * * 1-5'" in content
    assert "workflow_dispatch:" in content
    assert "actions/setup-python@v5" in content
    assert "--run-report-now" in content
    assert "actions/upload-artifact@v4" in content


def test_daily_valuation_workflow_exists() -> None:
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github" / "workflows" / "daily-valuation.yml"
    )
    content = workflow.read_text(encoding="utf-8")

    assert 'cron: "0 13 * * 1-5"' in content
    assert "workflow_dispatch:" in content
    assert "anthropics/claude-code-action@v1" in content
    assert "us-equity-valuation" in content
    assert "fetch_us_quote.py" in content
    assert "save_valuation_report.py" in content
    assert "send_valuation_email.py" in content


def test_valuation_workflow_needs_write_permission() -> None:
    """It commits the archived report back to main, so read-only would fail."""
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github" / "workflows" / "daily-valuation.yml"
    )
    content = workflow.read_text(encoding="utf-8")
    assert "contents: write" in content


def test_valuation_workflow_detects_false_success() -> None:
    """The action can report success without ever writing the report.

    Guarding on step outcome alone lets that slip through to the verify step,
    two stages away from the cause, with no tool trace to diagnose it.
    """
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github" / "workflows" / "daily-valuation.yml"
    )
    content = workflow.read_text(encoding="utf-8")
    assert "hashFiles('valuation_report.md') == ''" in content


def test_valuation_workflow_redacts_credentials_in_diagnostics() -> None:
    """The execution log is dumped on failure and can contain tokens."""
    workflow = (
        Path(__file__).resolve().parents[1]
        / ".github" / "workflows" / "daily-valuation.yml"
    )
    content = workflow.read_text(encoding="utf-8")
    assert "REDACTED" in content
    assert "sk-ant-" in content      # the pattern being scrubbed
    assert "oauth_" in content


def test_daily_report_attaches_the_smallmid_ranking_but_never_ranks_large_caps() -> None:
    """The ML weak reference is the small/mid-cap lookup only (2026-10-06):
    the report's tickers are all S&P 500, where the model has no edge."""
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily-report.yml"
    content = workflow.read_text(encoding="utf-8")
    assert "gh release download us-ml-latest" in content
    assert "US_ML_AVOID_PATH: ml/us_ml_smallmid.meta.json" in content
    assert "US_QLIB_PRED_PATH" not in content
