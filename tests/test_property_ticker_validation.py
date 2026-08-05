"""
test_property_ticker_validation.py — Property-based tests for ticker validation.

Tests Property 4: Ticker Validation Accepts Valid and Rejects Invalid Symbols.

For any string matching the pattern ^[A-Z]{1,5}(-[A-Z]{1,2})?$, is_valid_ticker()
SHALL accept it; for any string not matching this pattern, the validator SHALL reject it.

**Validates: Requirements 2.1**
"""

from __future__ import annotations

import re
import string

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from us_macd_analyzer import is_valid_ticker

# ── Reference pattern (mirrors TICKER_PATTERN in us_macd_analyzer.py) ─────────

_VALID_PATTERN = re.compile(r"^[A-Z]{1,5}(-[A-Z]{1,2})?$")

# ── Strategies ────────────────────────────────────────────────────────────────

# Strategy for valid ticker symbols: 1–5 uppercase letters, optional -X or -XX suffix
_uppercase_letters = st.text(
    alphabet=string.ascii_uppercase,
    min_size=1,
    max_size=5,
)

_valid_suffix = st.one_of(
    st.just(""),  # no suffix
    st.builds(
        lambda s: f"-{s}",
        st.text(alphabet=string.ascii_uppercase, min_size=1, max_size=2),
    ),
)

_valid_ticker_strategy = st.builds(
    lambda base, suffix: base + suffix,
    _uppercase_letters,
    _valid_suffix,
)

# Strategy for invalid ticker symbols — strings that do NOT match the pattern.
# We generate arbitrary text and filter out any accidental matches.
_invalid_ticker_strategy = st.one_of(
    # Empty string
    st.just(""),
    # Lowercase or mixed-case strings
    st.text(alphabet=string.ascii_lowercase, min_size=1, max_size=6),
    st.text(alphabet=string.ascii_letters, min_size=1, max_size=6).filter(
        lambda s: not _VALID_PATTERN.match(s)
    ),
    # Too long (6+ uppercase letters, no suffix)
    st.text(alphabet=string.ascii_uppercase, min_size=6, max_size=10),
    # Contains digits
    st.text(alphabet=string.ascii_uppercase + string.digits, min_size=1, max_size=6).filter(
        lambda s: any(c.isdigit() for c in s)
    ),
    # Contains special characters (not hyphen)
    st.text(
        alphabet=string.ascii_uppercase + string.punctuation,
        min_size=1,
        max_size=6,
    ).filter(lambda s: not _VALID_PATTERN.match(s)),
    # Strings with spaces
    st.text(alphabet=string.ascii_uppercase + " ", min_size=1, max_size=6).filter(
        lambda s: " " in s
    ),
    # Malformed suffix: double hyphen, trailing hyphen, too-long suffix
    st.builds(
        lambda base, suffix: base + suffix,
        st.text(alphabet=string.ascii_uppercase, min_size=1, max_size=5),
        st.one_of(
            st.just("-"),                                                    # trailing hyphen
            st.just("--"),                                                   # double hyphen
            st.builds(
                lambda s: f"-{s}",
                st.text(alphabet=string.ascii_uppercase, min_size=3, max_size=5),  # suffix too long
            ),
        ),
    ),
).filter(lambda s: not _VALID_PATTERN.match(s))


# ── Property 4a: Valid symbols are accepted ───────────────────────────────────


@given(ticker=_valid_ticker_strategy)
@settings(max_examples=200)
def test_valid_ticker_accepted(ticker: str) -> None:
    """
    **Property 4 (accept side): Ticker Validation Accepts Valid Symbols**

    For any string matching ^[A-Z]{1,5}(-[A-Z]{1,2})?$, is_valid_ticker() SHALL
    return True.

    **Validates: Requirements 2.1**
    """
    # Confirm the generated string actually matches the reference pattern
    assert _VALID_PATTERN.match(ticker), (
        f"Test generator produced a non-matching string: {ticker!r}"
    )
    assert is_valid_ticker(ticker), (
        f"is_valid_ticker({ticker!r}) returned False for a valid ticker"
    )


# ── Property 4b: Invalid symbols are rejected ─────────────────────────────────


@given(ticker=_invalid_ticker_strategy)
@settings(max_examples=200)
def test_invalid_ticker_rejected(ticker: str) -> None:
    """
    **Property 4 (reject side): Ticker Validation Rejects Invalid Symbols**

    For any string NOT matching ^[A-Z]{1,5}(-[A-Z]{1,2})?$, is_valid_ticker()
    SHALL return False.

    **Validates: Requirements 2.1**
    """
    # Confirm the generated string does not match the reference pattern
    assert not _VALID_PATTERN.match(ticker), (
        f"Test generator produced a matching string: {ticker!r}"
    )
    assert not is_valid_ticker(ticker), (
        f"is_valid_ticker({ticker!r}) returned True for an invalid ticker"
    )


# ── Property 4c: Validator agrees with reference pattern on arbitrary strings ──


@given(ticker=st.text(min_size=0, max_size=12))
@settings(max_examples=200)
def test_validator_matches_reference_pattern(ticker: str) -> None:
    """
    **Property 4 (equivalence): Validator Agrees with Reference Pattern**

    For any arbitrary string, is_valid_ticker() SHALL return the same boolean
    as bool(re.match(r'^[A-Z]{1,5}(-[A-Z]{1,2})?$', ticker)).

    This property subsumes the accept and reject sides and verifies the
    implementation is exactly equivalent to the specification pattern.

    **Validates: Requirements 2.1**
    """
    expected = bool(_VALID_PATTERN.match(ticker))
    actual = is_valid_ticker(ticker)
    assert actual == expected, (
        f"is_valid_ticker({ticker!r}) returned {actual}, "
        f"but reference pattern says {expected}"
    )
