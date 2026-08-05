from pathlib import Path


def test_daily_report_workflow_exists() -> None:
    # parents[1] is the repo root; parents[2] would look outside the repo.
    workflow = Path(__file__).resolve().parents[1] / ".github" / "workflows" / "daily-report.yml"
    content = workflow.read_text(encoding="utf-8")
    assert "cron: '30 21 * * *'" in content
    assert "workflow_dispatch:" in content
    assert "actions/setup-python@v5" in content
    assert "--run-report-now" in content
    assert "actions/upload-artifact@v4" in content
