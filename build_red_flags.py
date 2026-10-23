"""Extract each ticker's latest valuation-report quality flags and company risks into reports/red_flags.json.

daily_stock_analysis (a public repository) reads this file at run time with a read-only token and shows it
in its US daily report: the report's news only covers the last few days, while a valuation report can name
an accounting or cash-flow problem from months ago. The file is never copied into that repository.

Port of Macd-Qlib-Analyzer build_red_flags.py (the A-share version), adapted to this repo's English template
(us-valuation-claude-agent/SKILL.md):

- flags: in "2. Data Sources and Quality Checks" (and any heading naming red flags or warnings), list items
  and table rows marked with a red-flag emoji or naming a red flag, material weakness, going concern,
  restatement or auditor change -- unless the line says there is none. Missing data is an information gap,
  not a red flag, and is skipped.
- company_risks: the bullets under "**Company**" in "10. Key Risks", a fixed part of the template.
- Each item is cut to 200 characters; at most 6 flags and 4 risks. An empty list means nothing was written
  in a recognisable form, not that there is no risk.

Kinds (flag_kinds, one per flag; added 2026-10-23 together with the A-share version): DSA used to turn the
model's "✅ no major negatives" into ⚠️ whenever a report had any flag. The user agreed to narrow that but
keep a warning, so each flag is classified:
    major    restatement, material weakness, going concern, qualified/adverse opinion, auditor change,
             SEC/DOJ investigation, fraud, delisting, default -- these contradict "no major negatives" and
             DSA still flips the tick. Not backtested (too rare); treated as material by convention.
    other    everything else, e.g. receivables or inventory outgrowing revenue. DSA keeps the tick and adds
             a separate warning line. The A-share test of the cash-flow / inventory / receivables flags
             (Macd-Qlib earnings_quality_drawdown) was never replicated on US data, so there is no "tested"
             kind here and no test note is attached.
Negated phrases ("no goodwill, going-concern, or audit-opinion red flags surfaced") are dropped before
classifying, and lines whose only flag words are negated are not flags at all.

Usage:
    python build_red_flags.py
"""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone

from build_valuation_summary import OUTPUT_PATH as SUMMARY_PATH
from build_valuation_summary import REPORTS_DIR, parse_report

OUTPUT_PATH = REPORTS_DIR / "red_flags.json"
MAX_FLAGS = 6
MAX_RISKS = 4
MAX_CHARS = 200

HEADING_RE = re.compile(r"^(#{2,5})\s+(.*)$")
FLAG_SECTION_RE = re.compile(r"quality check|red flag|warning", re.I)
RISK_SECTION_RE = re.compile(r"key risks", re.I)
LIST_ITEM_RE = re.compile(r"^\s*(?:[-*]|\d+[.)])\s+")
SEPARATOR_ROW_RE = re.compile(r"^\|[\s:|-]+\|$")
FLAG_MARK_RE = re.compile("\U0001F6A9|⚠|❌")
FLAG_WORD_RE = re.compile(
    r"red flag|material weakness|going[- ]concern|restat|auditor (?:change|resign)|qualified opinion", re.I
)
NEGATED_RE = re.compile(
    r"\bno (?:material |significant )?(?:red flag|material weakness|going[- ]concern|restatement)|"
    # "No goodwill, going-concern, or audit-opinion red flags surfaced" (AMZN, 2026-10)
    r"\bno\b[^.;:]{0,80}\bred flags?\b|"
    r"\bnone\b|not (?:found|present|applicable)|\bclean (?:audit|opinion)|0 critical|✅",
    re.I,
)
MAJOR_RE = re.compile(
    r"restat|material weakness|going[- ]concern|qualified opinion|adverse opinion|disclaimer of opinion|"
    r"auditor (?:change|resign|dismiss)|\b(?:SEC|DOJ)\b[^.;]{0,30}(?:investigat|enforcement|subpoena|charge)|"
    r"wells notice|fraud|delist|(?:debt |payment |covenant )(?:default|breach)|bankrupt|chapter 11",
    re.I,
)
# "No material weakness and no restatement" must not count as major
NEGATED_MAJOR_RE = re.compile(
    r"\b(?:no|not|without|never)\b[^.;:]{0,40}?(?:restat\w*|material weakness(?:es)?|going[- ]concern|fraud|"
    r"qualified opinion|adverse opinion)",
    re.I,
)
KIND_NOTES = {
    "major": "Governance / accounting events (not backtested; treated as material by convention)",
    "other": "Untested financial note",
}


def classify_flag(text: str) -> str:
    return "major" if MAJOR_RE.search(NEGATED_MAJOR_RE.sub("", text)) else "other"
GAP_RE = re.compile(r"\bN/?A\b|not available|could not be (?:found|confirmed|retrieved)|unavailable", re.I)
BOLD_LABEL_RE = re.compile(r"^\*\*([^*]+)\*\*:?\s*$")


def _clean(text: str) -> str:
    text = LIST_ITEM_RE.sub("", text)
    text = text.replace("**", "").replace("`", "")
    text = re.sub(r"\s+", " ", text).strip(" |")
    return text[:MAX_CHARS].rstrip() + ("…" if len(text) > MAX_CHARS else "")


def _table_row_text(line: str) -> str:
    cells = [c.strip() for c in line.strip().strip("|").split("|")]
    return ": ".join(c for c in cells if c)


def _sections(lines: list[str], title_re: re.Pattern) -> list[list[str]]:
    """Bodies of the headings matching title_re, each up to the next heading of the same or higher level."""
    out = []
    i = 0
    while i < len(lines):
        m = HEADING_RE.match(lines[i])
        if m and title_re.search(m.group(2)):
            level = len(m.group(1))
            j = i + 1
            while j < len(lines):
                n = HEADING_RE.match(lines[j])
                if n and len(n.group(1)) <= level:
                    break
                j += 1
            out.append(lines[i + 1:j])
            i = j
            continue
        i += 1
    return out


def _dedupe(items: list[str], limit: int) -> list[str]:
    seen, out = set(), []
    for item in items:
        if item and item not in seen:
            seen.add(item)
            out.append(item)
    return out[:limit]


def _is_flag(text: str) -> bool:
    if not (FLAG_MARK_RE.search(text) or FLAG_WORD_RE.search(text)):
        return False
    if NEGATED_RE.search(text):
        return False
    return not (GAP_RE.search(text) and not FLAG_MARK_RE.search(text))


def extract_red_flags(text: str) -> list[str]:
    flags: list[str] = []
    for body in _sections(text.splitlines(), FLAG_SECTION_RE):
        for line in body:
            stripped = line.strip()
            if not stripped or SEPARATOR_ROW_RE.match(stripped):
                continue
            if stripped.startswith("|"):
                if _is_flag(stripped):
                    flags.append(_clean(_table_row_text(stripped)))
            elif (LIST_ITEM_RE.match(line) or FLAG_MARK_RE.match(stripped)) and _is_flag(stripped):
                flags.append(_clean(line))
    return _dedupe(flags, MAX_FLAGS)


def extract_company_risks(text: str) -> list[str]:
    risks: list[str] = []
    for body in _sections(text.splitlines(), RISK_SECTION_RE):
        in_company = False
        for line in body:
            stripped = line.strip()
            label = BOLD_LABEL_RE.match(stripped)
            if label:
                if in_company:
                    break
                in_company = label.group(1).strip().lower().startswith("company")
                continue
            if in_company and LIST_ITEM_RE.match(line):
                risks.append(_clean(line))
    return _dedupe(risks, MAX_RISKS)


def build() -> dict:
    latest: dict[str, dict] = {}
    for md_path in sorted(REPORTS_DIR.rglob("*.md")):
        if md_path == SUMMARY_PATH:
            continue
        parsed = parse_report(md_path)
        if not parsed:
            continue
        ticker = parsed["ticker"]
        if ticker in latest and latest[ticker]["report"] >= md_path.as_posix():
            continue
        text = md_path.read_text(encoding="utf-8")
        flags = extract_red_flags(text)
        latest[ticker] = {
            "date": parsed["valuation_date"],
            "name": parsed["name"],
            "confidence": parsed["confidence"],
            "report": md_path.relative_to(REPORTS_DIR.parent).as_posix(),
            "flags": flags,
            "flag_kinds": [classify_flag(f) for f in flags],
            "company_risks": extract_company_risks(text),
        }
    return {
        "generated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "source": "US-stock-macd-analyzer reports/ (Claude valuation reports: quality flags and company risks)",
        "kind_notes": KIND_NOTES,
        "stocks": dict(sorted(latest.items())),
    }


def main() -> None:
    payload = build()
    OUTPUT_PATH.write_text(json.dumps(payload, ensure_ascii=False, indent=1) + "\n", encoding="utf-8")
    stocks = payload["stocks"]
    print(f"Wrote {OUTPUT_PATH}: {len(stocks)} tickers, "
          f"{sum(1 for v in stocks.values() if v['flags'])} with flags, "
          f"{sum(1 for v in stocks.values() if v['company_risks'])} with company risks")


if __name__ == "__main__":
    main()
