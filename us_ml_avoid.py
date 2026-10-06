"""The small/mid-cap ML ranking, read for the daily report's weak-reference section.

us_ml_publish.py runs on the local machine every week and uploads
us_ml_smallmid.csv / .meta.json to the release us-ml-latest; the daily-report
workflow downloads them and points US_ML_AVOID_PATH at the CSV. The report
attaches the ranking and says how many names sit in the avoid tail. It never
scores anything, and the report's own tickers (all S&P 500) are not in it:
the tail effect is a small/mid-cap one (docs/ml-findings.md).

Off unless US_ML_AVOID_PATH is set, like the ML rank before it: a file that
happens to be lying around must not switch a section on. When it is set but
the file is missing or older than MAX_AGE_DAYS, the section says so instead
of disappearing.
"""

from __future__ import annotations

import json
import os
from datetime import date
from pathlib import Path

# Published weekly; a little over a week of slack for a missed Saturday run.
MAX_AGE_DAYS = int(os.environ.get("US_ML_AVOID_MAX_AGE_DAYS", "10"))


def load_avoid(path: str | None = None, today: date | None = None) -> dict | None:
    """None when switched off; otherwise a status dict for the section."""
    path = (path if path is not None else os.environ.get("US_ML_AVOID_PATH", "")).strip()
    if not path:
        return None
    csv_path = Path(path)
    meta_path = csv_path.with_name(csv_path.stem + ".meta.json")
    if not csv_path.is_file() or not meta_path.is_file():
        return {"status": "missing", "detail": "no ranking was downloaded from us-ml-latest"}
    try:
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        as_of = date.fromisoformat(meta["as_of"])
    except (ValueError, KeyError, json.JSONDecodeError) as exc:
        return {"status": "missing", "detail": f"unreadable metadata ({exc})"}

    age = ((today or date.today()) - as_of).days
    info = {
        "as_of": meta["as_of"],
        "age_days": age,
        "names": meta.get("names"),
        "avoid": meta.get("avoid"),
        "avoid_share": meta.get("avoid_share", 0.10),
        "evidence": meta.get("evidence", ""),
        "csv_path": str(csv_path),
        "attachment_name": f"us_ml_smallmid_{meta['as_of']}.csv",
    }
    info["status"] = "stale" if age > MAX_AGE_DAYS else "ok"
    return info


def describe_avoid(info: dict) -> str:
    """One sentence for the section, shared by the HTML and plain-text versions."""
    if info["status"] == "missing":
        return f"Unavailable today ({info['detail']})."
    if info["status"] == "stale":
        return (f"Not attached: the ranking is from {info['as_of']}, {info['age_days']} days old "
                "(refreshed weekly by the local task, which may have missed a run).")
    return (f"Ranking as of {info['as_of']}: {info['names']} small and mid caps outside the S&P 500, "
            f"the bottom {info['avoid']} ({info['avoid_share']:.0%}) flagged avoid. "
            f"Full ranking attached ({info['attachment_name']}): look a small or mid cap up "
            "there before buying it. Large caps are not ranked; the model has no edge on them.")


def format_avoid_lines(info: dict | None) -> list[str]:
    """Plain-text version of the section."""
    if not info:
        return []
    lines = ["=== Small/Mid-Cap ML Avoid List (weak reference) ===", f"  {describe_avoid(info)}"]
    if info.get("evidence"):
        lines.append(f"  {info['evidence']}")
    lines.append("")
    return lines
