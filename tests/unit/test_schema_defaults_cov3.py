# SPDX-License-Identifier: GPL-3.0-or-later
"""Single-condition tests for ``spyres.schema`` helpers."""

from __future__ import annotations

import pytest

from spyres.schema import defaults, namelist


def test_find_unquoted_char_without_bang_returns_none() -> None:
    """Line without unquoted target character returns None."""
    assert defaults.find_unquoted_char("alpha = 1.0", "!") is None


def test_find_unquoted_char_with_comment_bang_returns_index() -> None:
    """Unquoted bang returns exact byte/char index."""
    assert defaults.find_unquoted_char("alpha = 1.0 ! note", "!") == 12


def test_find_unquoted_char_ignores_bang_inside_single_quotes() -> None:
    """Bang enclosed in single quotes is skipped."""
    assert defaults.find_unquoted_char("msg = '!' ; x = 1", "!") is None


def test_find_unquoted_char_ignores_bang_inside_double_quotes() -> None:
    """Quoted bang is skipped and trailing unquoted bang is returned."""
    assert defaults.find_unquoted_char('msg = "a!b" ! trailing', "!") == 12


def test_find_unquoted_char_skips_quoted_equals_finds_first_unquoted() -> None:
    """First unquoted delimiter wins after quoted occurrences."""
    assert defaults.find_unquoted_char("s = 'a=b', y = 2", "=") == 2


def test_strip_fortran_comment_with_quoted_bang_preserves_code() -> None:
    """Quoted exclamation mark does not truncate Fortran assignment."""
    assert defaults.strip_fortran_comment("  x = 'hello!world'") == (
        "x = 'hello!world'",
        "",
    )


def test_strip_fortran_comment_with_trailing_comment_splits_both() -> None:
    """Unquoted exclamation splits trimmed code and trailing comment."""
    code, comment = defaults.strip_fortran_comment("  x = 1.0 ! units")
    assert code == "x = 1.0"
    assert comment == "units"


def test_parse_assignment_clause_integer_scalar_returns_int() -> None:
    """Integer scalar clause parses name, None subscript, and value."""
    name, sub, ctype, val = defaults.parse_assignment_clause(
        "initial_zfracs = 3", 1
    )
    assert name == "initial_zfracs"
    assert sub is None
    assert ctype == defaults.ControlType.INTEGER
    assert val == 3


def test_parse_assignment_clause_indexed_string_extracts_subscript() -> None:
    """Indexed array string clause extracts subscript and string value."""
    name, sub, ctype, val = defaults.parse_assignment_clause(
        "xa_lower_limit_species(2) = 'h1'", 2
    )
    assert name == "xa_lower_limit_species"
    assert sub == "2"
    assert ctype == defaults.ControlType.STRING
    assert val == "h1"


@pytest.mark.parametrize(
    "bad_clause",
    ["missing_equals", "= 1.0", "bad_sub(1 = 2.0", "empty_rhs ="],
)
def test_parse_assignment_clause_malformed_raises_value_error(
    bad_clause: str,
) -> None:
    """Malformed assignment clauses raise explicit ValueError."""
    with pytest.raises(ValueError):
        defaults.parse_assignment_clause(bad_clause, 10)


def test_parse_namelist_unclosed_block_raises_value_error() -> None:
    """Missing terminating slash raises ValueError."""
    with pytest.raises(ValueError):
        namelist.parse_namelist_text("&controls\n  mass_change = 1d-3\n")


def test_parse_namelist_statement_outside_block_raises_value_error() -> None:
    """Assignment outside &section raises ValueError."""
    with pytest.raises(ValueError):
        namelist.parse_namelist_text("unrecognized = 1\n")
