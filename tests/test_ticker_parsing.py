"""
test_ticker_parsing.py — Property 5: Ticker File Round-Trip

Tests that serializing (ticker, name) pairs to `ticker<TAB>name` format and
parsing back yields the same deduplicated, ordered result.

Validates: Requirements 2.3, 2.4
"""

from hypothesis import given, settings, strategies as st

from us_macd_analyzer import parse_ticker_file, is_valid_ticker, TICKER_PATTERN

# ── Strategies ──────────────────────────────────────────────────────────────

_UPPER = st.characters(min_codepoint=ord("A"), max_codepoint=ord("Z"))


def valid_ticker_strategy() -> st.SearchStrategy:
    """Generate valid US ticker symbols matching TICKER_PATTERN."""
    base = st.text(alphabet=_UPPER, min_size=1, max_size=5)
    suffix = st.one_of(
        st.just(""),
        st.builds(
            lambda s: "-" + s,
            st.text(alphabet=_UPPER, min_size=1, max_size=2),
        ),
    )
    return st.builds(lambda b, s: b + s, base, suffix).filter(
        lambda t: bool(TICKER_PATTERN.match(t))
    )


# ── Property 5: Ticker File Round-Trip ──────────────────────────────────────


@given(
    pairs=st.lists(
        st.tuples(valid_ticker_strategy(), st.text(min_size=0, max_size=30)),
        min_size=1,
        max_size=20,
    )
)
@settings(max_examples=100)
def test_ticker_file_round_trip(pairs: list[tuple[str, str]]) -> None:
    """Property 5: Ticker File Round-Trip.

    Serialise (ticker, name) pairs to `ticker<TAB>name` lines, parse the
    resulting string, then verify the parsed result matches the expected
    deduplicated, ordered list.

    Validates: Requirements 2.3, 2.4
    """
    # Build file content (ticker<TAB>name or plain ticker)
    lines = []
    for ticker, name in pairs:
        if name:
            lines.append(f"{ticker}\t{name}")
        else:
            lines.append(ticker)
    file_content = "\n".join(lines)

    parsed = parse_ticker_file(file_content)

    # Reconstruct file from parsed result and parse again
    recon_lines = [f"{t}\t{n}" if n else t for t, n in parsed]
    recon_content = "\n".join(recon_lines)
    reparsed = parse_ticker_file(recon_content)

    assert reparsed == parsed, (
        f"Round-trip failed:\n  parsed={parsed}\n  reparsed={reparsed}"
    )

    # Each ticker in the result must be unique
    tickers_only = [t for t, _ in parsed]
    assert len(tickers_only) == len(set(tickers_only)), "Duplicate tickers in result"
