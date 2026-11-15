"""Signal funnel diagnostics and the signal freshness window.

These two belong together: the funnel's most valuable single number is how many
triggered signals the freshness window discarded.

The funnel exists to answer "why have I not seen a single trigger in weeks?",
which has several very different causes that look identical from the outside:

  - few divergences detected      -> the lookback window is too narrow
  - many divergences, all pending -> the trigger conditions are too strict
  - triggered but filtered out    -> the freshness window is too short;
                                     the signal did fire, it was just reported late

Without the funnel these are indistinguishable, and the natural reaction is to
loosen the trigger thresholds, which is the wrong fix for two of the three.
"""

from __future__ import annotations

import re
from datetime import date, datetime, timedelta

from us_env import env_int

# Freshness window in calendar days. Signals older than this are omitted from
# the report.
#
# Keep this at least as large as the divergence lookback. A 7-day window against
# a 60-bar lookback was the real reason the A-share build appeared to "never
# generate signals": triggers were being found and then silently discarded for
# being older than a week.
SIGNAL_FRESHNESS_DAYS = env_int("SIGNAL_FRESHNESS_DAYS", 30)

# Trigger types that mean "no actual signal fired". Shared with the report
# builder so its "triggered" counts and this funnel never disagree.
NON_TRIGGER_TYPES = ("prereq_failed", "pending")

# Parenthetical detail inside a blocker reason, e.g. "poor position (near low)".
_PAREN_DETAIL_RE = re.compile(r"[（(].*?[)）]")


def freshness_cutoff(today: date | None = None) -> datetime:
    """Return the datetime before which signals are considered stale."""
    reference = today or date.today()
    return datetime(reference.year, reference.month, reference.day) - timedelta(
        days=SIGNAL_FRESHNESS_DAYS
    )


def signal_is_recent(signal: dict | None, cutoff: datetime) -> bool:
    """Return True if *signal* fired on or after *cutoff*.

    Signals that never fired (pending / prereq_failed) have no trigger date and
    are always kept: they describe current state, not a past event, so ageing
    them out would be meaningless.
    """
    if not signal:
        return False

    trigger_type = signal.get("trigger_type") or signal.get("type")
    if trigger_type in NON_TRIGGER_TYPES:
        return True

    trigger_date = signal.get("trigger_date")
    if not trigger_date:
        # A fired signal with no date cannot be aged; keep it rather than
        # dropping information silently.
        return True

    try:
        fired = datetime.fromisoformat(str(trigger_date)[:10])
    except ValueError:
        return True

    return fired >= cutoff


def filter_fresh_signals(results: list[dict], today: date | None = None) -> list[dict]:
    """Return a copy of *results* with stale triggered signals removed.

    The input list is not mutated: ``build_signal_funnel`` needs the unfiltered
    originals to compute how many signals the window dropped.
    """
    cutoff = freshness_cutoff(today)
    filtered: list[dict] = []

    for result in results:
        item = dict(result)
        buy = result.get("buy_signal")
        item["buy_signal"] = buy if signal_is_recent(buy, cutoff) else None
        item["sell_signals"] = [
            s for s in (result.get("sell_signals") or []) if signal_is_recent(s, cutoff)
        ]
        filtered.append(item)

    return filtered


def _count_signal(stats_side: dict, blockers: dict, signal: dict) -> None:
    """Tally one signal into its funnel stage, recording blockers if it failed."""
    trigger_type = signal.get("trigger_type") or signal.get("type")

    if trigger_type == "prereq_failed":
        stats_side["prereq_failed"] += 1
        # The reason reads like "poor position (near low) | RSI at new low".
        # Split and count each clause so it is clear which prerequisite is
        # actually blocking, rather than just that something did.
        for part in str(signal.get("reason", "")).split("|"):
            label = _PAREN_DETAIL_RE.sub("", part).strip()
            if label:
                blockers[label] = blockers.get(label, 0) + 1
    elif trigger_type == "pending":
        stats_side["pending"] += 1
    elif trigger_type:
        stats_side["triggered"] += 1


def build_signal_funnel(results: list[dict], filtered: list[dict]) -> dict:
    """Count how many signals survive each stage of the pipeline.

    The two arguments are not interchangeable:
      results  -- raw results, holding every signal before freshness filtering
      filtered -- post-filter results, i.e. what actually reaches the report

    Comparing the two is what isolates "the window is too short" from
    "the thresholds are too strict".
    """
    stats = {
        "total": len(results),
        "ok": sum(1 for item in results if not item.get("error")),
        "with_bullish_div": 0,
        "with_bearish_div": 0,
        "buy": {"prereq_failed": 0, "pending": 0, "triggered": 0},
        "sell": {"prereq_failed": 0, "pending": 0, "triggered": 0},
        "blockers": {},
        "stale_dropped": 0,
    }

    for result in results:
        if result.get("error"):
            continue

        if result.get("has_bullish_divergence"):
            stats["with_bullish_div"] += 1
        if result.get("has_bearish_divergence"):
            stats["with_bearish_div"] += 1

        buy = result.get("buy_signal")
        if buy:
            _count_signal(stats["buy"], stats["blockers"], buy)

        for sell in result.get("sell_signals") or []:
            _count_signal(stats["sell"], stats["blockers"], sell)

    # Triggered signals that never made it into the report. Non-zero here means
    # the signals did exist and were simply reported too late — a completely
    # different problem from never generating one.
    survived = 0
    for item in filtered:
        buy = item.get("buy_signal")
        if buy and (buy.get("trigger_type") or buy.get("type")) not in NON_TRIGGER_TYPES:
            survived += 1
        for sell in item.get("sell_signals") or []:
            if (sell.get("trigger_type") or sell.get("type")) not in NON_TRIGGER_TYPES:
                survived += 1

    stats["stale_dropped"] = max(
        0, stats["buy"]["triggered"] + stats["sell"]["triggered"] - survived
    )

    return stats


def format_signal_funnel_lines(funnel: dict) -> list[str]:
    """Render the funnel as plain-text diagnostic lines for the email body."""
    if not funnel or not funnel.get("ok"):
        return []

    buy = funnel["buy"]
    sell = funnel["sell"]

    lines = [
        "  [Signal funnel] Diagnoses why triggers may be absent. Counts are "
        "signals, not tickers (one ticker can contribute several):",
        f"    Scanned {funnel['total']} (ok {funnel['ok']})"
        f" -> bullish divergence {funnel['with_bullish_div']}"
        f" | bearish divergence {funnel['with_bearish_div']}",
        f"    Buy:  prereq failed {buy['prereq_failed']}"
        f" | pending {buy['pending']}"
        f" | triggered {buy['triggered']}",
        f"    Sell: prereq failed {sell['prereq_failed']}"
        f" | pending {sell['pending']}"
        f" | triggered {sell['triggered']}",
    ]

    if funnel["blockers"]:
        detail = " | ".join(
            f"{label} {count}"
            for label, count in sorted(
                funnel["blockers"].items(), key=lambda kv: kv[1], reverse=True
            )
        )
        lines.append(f"    Blocking prerequisites: {detail}")

    if funnel["stale_dropped"]:
        lines.append(
            f"    ! {funnel['stale_dropped']} triggered signal(s) were omitted "
            f"for exceeding the {SIGNAL_FRESHNESS_DAYS}-day freshness window "
            "— they did fire, just too long ago to report."
        )

    return lines
