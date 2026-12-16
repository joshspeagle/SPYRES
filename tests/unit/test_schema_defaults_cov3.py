# SPDX-License-Identifier: GPL-3.0-or-later
"""Targeted branch and error-path tests for ``spyres.schema`` helpers."""

from __future__ import annotations

import pytest

from spyres.schema import defaults, namelist


def test_find_unquoted_char_edge_cases() -> None:
    """Verify fast paths, quote skipping, and missing targets."""
    assert defaults.find_unquoted_char("alpha = 1.0", "!") is None
    assert defaults.find_unquoted_char("alpha = 1.0 ! note", "!") == 12
    assert defaults.find_unquoted_char("msg = '!' ; x = 1", "!") is None
    assert defaults.find_unquoted_char('msg = "a!b" ! trailing', "!") == 12
    assert defaults.find_unquoted_char("s = 'a=b', y = 2", "=") == 2


def test_strip_fortran_comment_paths() -> None:
    """Verify comment splitting with and without unquoted bangs."""
    assert defaults.strip_fortran_comment("  x = 'hello!world'") == (
        "x = 'hello!world'",
        "",
    )
    code, comment = defaults.strip_fortran_comment("  x = 1.0 ! units")
    assert code == "x = 1.0"
    assert comment == "units"


def test_parse_assignment_clause_valid_and_malformed() -> None:
    """Exercise valid array clauses and malformed clause ValueErrors."""
    name, sub, ctype, val = defaults.parse_assignment_clause(
        "initial_zfracs = 3", 1
    )
    assert name == "initial_zfracs"
    assert sub is None
    assert ctype == defaults.ControlType.INTEGER
    assert val == 3

    name2, sub2, ctype2, val2 = defaults.parse_assignment_clause(
        "xa_lower_limit_species(2) = 'h1'", 2
    )
    assert name2 == "xa_lower_limit_species"
    assert sub2 == "2"
    assert ctype2 == defaults.ControlType.STRING
    assert val2 == "h1"

    for bad in (
        "missing_equals",
        "= 1.0",
        "bad_sub(1 = 2.0",
        "empty_rhs =",
    ):
        with pytest.raises(ValueError):
            defaults.parse_assignment_clause(bad, 10)


def test_parse_namelist_error_formatting() -> None:
    """Exercise namelist parser error paths from malformed Fortran text."""
    with pytest.raises(ValueError):
        namelist.parse_namelist_text("&controls\n  mass_change = 1d-3\n")
    with pytest.raises(ValueError):
        namelist.parse_namelist_text("unrecognized = 1\n")
