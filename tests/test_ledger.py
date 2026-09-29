"""Structure and consistency of the research ledger.

The ledger is only worth anything if lookups find things. It does not break
by crashing; it breaks by **quietly drifting from the doc** -- a closed line
never recorded, or recorded without the word someone will search for. The
second is the sneaky one: a miss reads as "new idea", and a closed line gets
run again.

So this checks three things: the format, that every cited source exists, and
that the doc's tables are exactly what the ledger renders.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parent.parent
LEDGER = REPO / "research_ledger.jsonl"
DOC = REPO / "docs" / "research-workflow.md"
VALID_STATUS = {"registered", "rejected", "confirmed", "pending"}

sys.path.insert(0, str(REPO / "scripts"))
import ledger  # noqa: E402


def entries() -> list[dict]:
    return [
        json.loads(line)
        for line in LEDGER.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]


def _run(*args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ, PYTHONIOENCODING="utf-8")
    return subprocess.run(
        [sys.executable, "scripts/ledger.py", *args],
        cwd=REPO, capture_output=True, text=True, encoding="utf-8", env=env,
    )


def test_every_line_is_valid_json() -> None:
    for i, line in enumerate(LEDGER.read_text(encoding="utf-8").splitlines(), 1):
        if line.strip():
            try:
                json.loads(line)
            except json.JSONDecodeError as exc:
                pytest.fail(f"research_ledger.jsonl:{i}: {exc}")


def test_required_fields_and_status() -> None:
    for e in entries():
        for field in ("id", "status", "title", "source"):
            assert e.get(field), f"{e.get('id')} is missing {field}"
        assert e["status"] in VALID_STATUS, f"{e['id']} has status {e['status']}"


def test_ids_are_unique() -> None:
    ids = [e["id"] for e in entries()]
    dupes = {i for i in ids if ids.count(i) > 1}
    assert not dupes, f"duplicate ids: {dupes}"


def test_family_members_exist_and_size_matches() -> None:
    """family_size sets the Holm threshold, so it must match the family listed."""
    ids = {e["id"] for e in entries()}
    for e in entries():
        family = e.get("family", [])
        if family:
            assert e["id"] in family, f"{e['id']} is not in its own family"
            assert e.get("family_size") == len(family), f"{e['id']}: family_size mismatch"
            assert set(family) <= ids, f"{e['id']}: family names unknown ids"


def test_pending_entries_carry_a_review_date_or_say_why_not() -> None:
    """A forward review with no due date was never really registered."""
    for e in entries():
        if e["status"] == "pending":
            assert e.get("review_date") or e.get("note"), \
                f"{e['id']} is pending with neither review_date nor a note"


def test_referenced_commits_exist() -> None:
    """A cited commit must be in the repo, or the ledger points at nothing."""
    for e in entries():
        m = re.match(r"commit ([0-9a-f]{7,40})$", str(e.get("source", "")))
        if not m:
            continue
        r = subprocess.run(
            ["git", "cat-file", "-t", m.group(1)],
            cwd=REPO, capture_output=True, text=True, encoding="utf-8",
        )
        assert r.returncode == 0 and r.stdout.strip() == "commit", \
            f"{e['id']} cites commit {m.group(1)}, which does not exist"


def test_referenced_paths_exist() -> None:
    for e in entries():
        src = str(e.get("source", ""))
        if src.startswith("commit ") or not src:
            continue
        path = REPO / src.split(":")[0]  # path:line is allowed
        assert path.exists(), f"{e['id']} cites {src}, which does not exist"


def test_doc_tables_match_the_ledger_exactly() -> None:
    """Edit the ledger, then `ledger.py render --write`. Never the tables by hand."""
    block = ledger.doc_block(DOC.read_text(encoding="utf-8"))
    assert block is not None, "docs/research-workflow.md lost its ledger markers"
    assert block == ledger.render(ledger.load()), (
        "docs/research-workflow.md is out of date with research_ledger.jsonl; "
        "run: python scripts/ledger.py render --write"
    )


@pytest.mark.parametrize("term,expect_id", [
    ("momentum", "residual-momentum-industry-relative"),
    ("sector", "residual-momentum-industry-relative"),
    ("large cap", "ml-sp500-signal"),
    ("overlay", "ml-sp500-signal"),
    ("early stopping", "fixed-60-trees"),
    ("median", "median-excess-zero-point"),
    ("skew", "median-excess-zero-point"),
    ("sqrt", "sqrt-n-decomposition"),
])
def test_check_finds_known_topics(term: str, expect_id: str) -> None:
    """How it is really used: someone remembers a word, it must find the line."""
    hits = [e["id"] for e in ledger.load() if term.lower() in ledger._haystack(e)]
    assert expect_id in hits, f"'{term}' does not find {expect_id}; add an alias"


def test_check_exits_nonzero_for_a_closed_line() -> None:
    """A non-zero exit is what lets it act as a guard."""
    assert _run("check", "momentum").returncode == 1


def test_check_exits_zero_for_a_new_idea() -> None:
    assert _run("check", "some idea nobody has raised xyz").returncode == 0


def test_render_does_not_repeat_the_t_value() -> None:
    """effect often quotes t already; appending it again prints it twice."""
    for line in ledger.render(ledger.load()).splitlines():
        for t in set(re.findall(r"t=[+-]?\d+\.\d\d", line)):
            assert line.count(t) == 1, f"{t} repeated in: {line}"


def test_render_write_is_idempotent(tmp_path: Path, monkeypatch) -> None:
    """Writing twice must not grow or change the doc."""
    doc = tmp_path / "doc.md"
    doc.write_text(
        f"intro\n{ledger.BEGIN_MARK}\nstale\n{ledger.END_MARK}\noutro\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(ledger, "DOC", doc)
    monkeypatch.setattr(ledger, "REPO", tmp_path)

    class Args:
        write = True

    ledger.cmd_render(Args())
    first = doc.read_text(encoding="utf-8")
    ledger.cmd_render(Args())
    assert doc.read_text(encoding="utf-8") == first
    assert first.startswith("intro\n") and first.endswith("outro\n")
    assert "stale" not in first
