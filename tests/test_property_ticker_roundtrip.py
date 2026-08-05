"""
test_property_ticker_roundtrip.py — Property-based tests for ticker file round-trip.

Tests Property 5: Ticker File Round-Trip.

For any list of (ticker, name) pairs, serializing them to ticker<TAB>name format
and parsing back SHALL produce the same list of tickers (deduplicated, comments
and empty lines excluded).

**Validates: Requirements 2.3, 2.4**
"""

from __future__ import annotations

import string

from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import parse_ticker_file

# ── Strategies ────────────────────────────────────────────────────────────────

# Strategy for valid ticker base: 1–5 uppercase letters
_ticker_base = st.text(
    alphabet=string.ascii_uppercase,
    min_size=1,
    max_size=5,
)

# Strategy for optional exchange suffix: -X or -XX
_ticker_suffix = st.one_of(
    st.just(""),
    st.builds(
        lambda s: f"-{s}",
        st.text(alphabet=string.ascii_uppercase, min_size=1, max_size=2),
    ),
)

# Strategy for a single valid ticker symbol
_valid_ticker = st.builds(
    lambda base, suffix: base + suffix,
    _ticker_base,
    _ticker_suffix,
)

# Strategy for a name string: printable text that does NOT contain tabs, newlines,
# or any other characters that str.splitlines() treats as line boundaries.
# str.splitlines() splits on: \n, \r, \r\n, \v (\x0b), \f (\x0c), \x1c, \x1d, \x1e,
# \x85 (NEL), \u2028 (LS), \u2029 (PS).  All of these must be excluded so the name
# round-trips cleanly through the tab-delimited format.
_LINE_SEPARATORS = "\t\n\r\x0b\x0c\x1c\x1d\x1e\x85\u2028\u2029"

_name_text = st.text(
    alphabet=st.characters(
        blacklist_categories=("Cs",),          # exclude surrogates
        blacklist_characters=_LINE_SEPARATORS, # no line-separator characters
    ),
    min_size=0,
    max_size=50,
).map(str.strip)  # strip leading/trailing whitespace (parser does the same)

# Strategy for a single (ticker, name) pair
_ticker_name_pair = st.tuples(_valid_ticker, _name_text)

# Strategy for a list of (ticker, name) pairs (0–30 entries)
_ticker_name_list = st.lists(_ticker_name_pair, min_size=0, max_size=30)


# ── Serialization helper ──────────────────────────────────────────────────────


def _serialize_to_ticker_file(pairs: list[tuple[str, str]]) -> str:
    """Serialize (ticker, name) pairs to ticker<TAB>name format, one per line.

    This mirrors the format described in Requirements 2.3 and the design's
    Ticker File Parsing section.  Lines with an empty name are written as
    ticker-only (no trailing tab) so the parser's fallback path is exercised.
    """
    lines: list[str] = []
    for ticker, name in pairs:
        if name:
            lines.append(f"{ticker}\t{name}")
        else:
            lines.append(ticker)
    return "\n".join(lines)


# ── Property 5: Ticker File Round-Trip ───────────────────────────────────────


@given(pairs=_ticker_name_list)
@settings(max_examples=200)
def test_ticker_file_roundtrip_tickers(pairs: list[tuple[str, str]]) -> None:
    """
    **Property 5: Ticker File Round-Trip**

    For any list of (ticker, name) pairs, serializing them to ticker<TAB>name
    format and parsing back SHALL produce the same ordered list of tickers
    (deduplicated, preserving first-occurrence order).

    Specifically:
    - The parsed tickers SHALL match the deduplicated tickers from the input.
    - The order SHALL be preserved (first occurrence wins on duplicates).
    - Comment lines and empty lines in the serialized form SHALL be excluded
      (none are generated here, but the property holds regardless).

    **Validates: Requirements 2.3, 2.4**
    """
    content = _serialize_to_ticker_file(pairs)
    parsed = parse_ticker_file(content)

    # Build the expected deduplicated ticker list (first-occurrence order)
    seen: set[str] = set()
    expected_tickers: list[str] = []
    for ticker, _name in pairs:
        if ticker not in seen:
            seen.add(ticker)
            expected_tickers.append(ticker)

    actual_tickers = [t for t, _n in parsed]

    assert actual_tickers == expected_tickers, (
        f"Round-trip ticker mismatch.\n"
        f"  Input pairs:       {pairs}\n"
        f"  Serialized:\n{content!r}\n"
        f"  Expected tickers:  {expected_tickers}\n"
        f"  Actual tickers:    {actual_tickers}"
    )


@given(pairs=_ticker_name_list)
@settings(max_examples=200)
def test_ticker_file_roundtrip_names(pairs: list[tuple[str, str]]) -> None:
    """
    **Property 5 (name side): Ticker File Round-Trip Preserves Names**

    For any list of (ticker, name) pairs, serializing and parsing back SHALL
    preserve the name associated with each ticker (first-occurrence name for
    duplicates).

    **Validates: Requirements 2.3, 2.4**
    """
    content = _serialize_to_ticker_file(pairs)
    parsed = parse_ticker_file(content)

    # Build expected (ticker, name) mapping — first occurrence wins
    seen: set[str] = set()
    expected: list[tuple[str, str]] = []
    for ticker, name in pairs:
        if ticker not in seen:
            seen.add(ticker)
            expected.append((ticker, name))

    assert parsed == expected, (
        f"Round-trip (ticker, name) mismatch.\n"
        f"  Input pairs:    {pairs}\n"
        f"  Serialized:\n{content!r}\n"
        f"  Expected:       {expected}\n"
        f"  Actual:         {parsed}"
    )


@given(pairs=_ticker_name_list)
@settings(max_examples=200)
def test_ticker_file_roundtrip_deduplication(pairs: list[tuple[str, str]]) -> None:
    """
    **Property 5 (deduplication): Round-Trip Result Contains No Duplicate Tickers**

    After parsing, each ticker SHALL appear at most once in the result list.

    **Validates: Requirements 2.4**
    """
    content = _serialize_to_ticker_file(pairs)
    parsed = parse_ticker_file(content)

    tickers = [t for t, _n in parsed]
    assert len(tickers) == len(set(tickers)), (
        f"Duplicate tickers found in parsed result: {tickers}"
    )


@given(pairs=_ticker_name_list)
@settings(max_examples=200)
def test_ticker_file_roundtrip_idempotent(pairs: list[tuple[str, str]]) -> None:
    """
    **Property 5 (idempotency): Parsing Is Idempotent**

    Parsing the serialized form once and then re-serializing and parsing again
    SHALL produce the same result as parsing once.  This confirms the parser
    is stable and does not accumulate state across calls.

    **Validates: Requirements 2.3, 2.4**
    """
    content = _serialize_to_ticker_file(pairs)
    parsed_once = parse_ticker_file(content)

    # Re-serialize the already-parsed result and parse again
    content2 = _serialize_to_ticker_file(parsed_once)
    parsed_twice = parse_ticker_file(content2)

    assert parsed_once == parsed_twice, (
        f"Parsing is not idempotent.\n"
        f"  First parse:   {parsed_once}\n"
        f"  Second parse:  {parsed_twice}"
    )
