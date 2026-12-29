# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit, fixture, and CLI tests for ``spyres.testing.compare.mod``."""

from __future__ import annotations

import json
import math
import os
import pathlib
import re
import subprocess
import sys

import numpy as np
import pytest

from spyres import cli
from spyres.data import fetch
from spyres.testing.compare.mod import (
    cli as mod_cli,
)
from spyres.testing.compare.mod import (
    diff as mod_diff,
)
from spyres.testing.compare.mod import (
    parser as mod_parser,
)
from spyres.testing.compare.mod import (
    report as mod_report,
)
from spyres.testing.compare.mod import (
    types as mod_types,
)
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant


def _make_mod_text(
    *,
    file_type: int = 36,
    file_type_desc: str = "model for mesa/star, cgs units.",
    comments: tuple[str, ...] = ("! note: initial lines can contain comments",),
    extra_headers: tuple[str, ...] = (),
    columns: tuple[str, ...] = (
        "lnd",
        "lnT",
        "lnR",
        "L",
        "dq",
        "mlt_vc",
        "h1",
        "he4",
    ),
    rows: list[tuple[int, list[str]]] | None = None,
    n_shells: int | None = None,
    previous_block: str = "",
    use_d_exp: bool = True,
) -> str:
    """Build a synthetic MESA-style ASCII ``.mod`` payload."""
    sep = "D" if use_d_exp else "E"
    if rows is None:
        rows = [
            (
                1,
                [
                    f"-2.1000000000000000{sep}+01",
                    f"9.8000000000000000{sep}+00",
                    f"2.6000000000000000{sep}+01",
                    f"1.1000000000000000{sep}+37",
                    f"5.0000000000000000{sep}-01",
                    f"0.0000000000000000{sep}+00",
                    f"7.0000000000000000{sep}-01",
                    f"2.8000000000000000{sep}-01",
                ],
            ),
            (
                2,
                [
                    f"-1.9000000000000000{sep}+01",
                    f"1.0200000000000000{sep}+01",
                    f"2.5500000000000000{sep}+01",
                    f"1.2000000000000000{sep}+37",
                    f"5.0000000000000000{sep}-01",
                    f"1.2500000000000000{sep}+03",
                    f"7.0000000000000000{sep}-01",
                    f"2.8000000000000000{sep}-01",
                ],
            ),
        ]
    eff_nz = len(rows) if n_shells is None else n_shells
    lines: list[str] = list(comments)
    ft_tail = f" -- {file_type_desc}" if file_type_desc else ""
    lines.append(f"{file_type:14d}{ft_tail}")
    lines.append("")
    lines.extend(
        [
            "                  version_number   'r26.4.1'",
            f"                          M/Msun      1.0000000000000000{sep}+00",
            "                    model_number                            12",
            f"                        star_age      4.5000000000000000{sep}+09",
            f"                       initial_z      2.0000000000000000{sep}-02",
            f"                        n_shells      {eff_nz:26d}",
            "                        net_name   'basic.net'",
            "                         species                               2",
            *extra_headers,
            "",
        ]
    )
    lines.append("  ".join(columns))
    for k, vals in rows:
        lines.append(f"{k:5d}  " + "  ".join(vals))
    if previous_block:
        lines.append("")
        lines.append(previous_block)
    return "\n".join(lines) + "\n"


def test_byte_identical_vs_values_bit_identical_d_vs_e(
    tmp_path: pathlib.Path,
) -> None:
    """Distinguish byte-identical (exit 0) from D-vs-E text diffs (exit 2)."""
    prev_a = "\n".join(
        [
            "        previous model",
            "",
            "               previous n_shells                             2",
            "           previous mass (grams)      1.9884000000000000D+33",
            "              timestep (seconds)      3.1557600000000000D+10",
            "               dt_next (seconds)      6.3115200000000000D+10",
        ]
    )
    prev_b = prev_a.replace("D+", "E+")
    txt_a = _make_mod_text(
        comments=("! MESA original", "!"),
        previous_block=prev_a,
        use_d_exp=True,
    )
    txt_b = _make_mod_text(
        comments=("! SPYRES math_backend: strict",),
        previous_block=prev_b,
        use_d_exp=False,
    )
    mod_a = mod_parser.parse_mod(txt_a)
    mod_b = mod_parser.parse_mod(txt_b)

    same_cmp = mod_diff.compare_mods(mod_a, mod_a)
    assert same_cmp.byte_identical is True
    assert same_cmp.values_bit_identical is True
    assert mod_types.comparison_verdict(same_cmp) == "byte_identical"
    assert "byte-identical .mod files" in mod_report.format_report(same_cmp)

    cmp = mod_diff.compare_mods(mod_a, mod_b)
    assert cmp.byte_identical is False
    assert cmp.values_bit_identical is True
    assert cmp.zones_diff.first_diff is None
    assert cmp.text_differences.comments_differ is True
    assert cmp.text_differences.zone_format_diff_count > 0
    assert mod_types.comparison_verdict(cmp) == "values_bit_identical"
    report = mod_report.format_report(cmp)
    assert "values bit-identical, text/formatting differs" in report
    assert "zone_cell_format" in report

    pa = tmp_path / "d_exp.mod"
    pb = tmp_path / "e_exp.mod"
    pa.write_text(txt_a, encoding="utf-8")
    pb.write_text(txt_b, encoding="utf-8")
    assert cli.main(["diff", "mod", str(pa), str(pa)]) == 0
    assert cli.main(["diff", "mod", str(pa), str(pb)]) == 2


def test_text_only_and_duplicate_header_cases_are_caught() -> None:
    """Catch exponent spelling, quoting, header swap, desc, comments, dups."""
    base = _make_mod_text(
        extra_headers=("                     tau_factor      3.77D+02",)
    )
    mod_base = mod_parser.parse_mod(base)

    # 1) 3.77D+02 vs 377 (float vs int spelling, equal numeric value).
    txt_int = base.replace("3.77D+02", "377")
    cmp_int = mod_diff.compare_mods(mod_base, mod_parser.parse_mod(txt_int))
    assert cmp_int.values_bit_identical is True
    assert cmp_int.byte_identical is False
    assert any(
        e.kind == "scalar_format" and e.location == "header:tau_factor"
        for e in cmp_int.text_differences.entries
    )

    # 2) Unquoted vs quoted version_number.
    txt_unquoted = base.replace("'r26.4.1'", "r26.4.1")
    cmp_quote = mod_diff.compare_mods(
        mod_base, mod_parser.parse_mod(txt_unquoted)
    )
    assert cmp_quote.values_bit_identical is True
    assert cmp_quote.byte_identical is False
    assert any(
        e.kind == "quoting" and e.location == "header:version_number"
        for e in cmp_quote.text_differences.entries
    )

    # 3) Swapped header lines.
    swapped = base.replace(
        "                  version_number   'r26.4.1'\n"
        "                          M/Msun      1.0000000000000000D+00",
        "                          M/Msun      1.0000000000000000D+00\n"
        "                  version_number   'r26.4.1'",
    )
    cmp_swap = mod_diff.compare_mods(mod_base, mod_parser.parse_mod(swapped))
    assert cmp_swap.values_bit_identical is True
    assert cmp_swap.byte_identical is False
    assert cmp_swap.text_differences.header_order_differs is True

    # 4) file_type description difference.
    txt_desc = base.replace(
        "model for mesa/star, cgs units.", "custom description text."
    )
    cmp_desc = mod_diff.compare_mods(mod_base, mod_parser.parse_mod(txt_desc))
    assert cmp_desc.values_bit_identical is True
    assert cmp_desc.byte_identical is False
    assert cmp_desc.text_differences.file_type_description_differs is True

    # 5) Standalone comment line inside headers.
    txt_comment = base.replace(
        "                       initial_z",
        "! mid-header comment added\n                       initial_z",
    )
    cmp_comment = mod_diff.compare_mods(
        mod_base, mod_parser.parse_mod(txt_comment)
    )
    assert cmp_comment.values_bit_identical is True
    assert cmp_comment.byte_identical is False
    assert cmp_comment.text_differences.comments_differ is True

    # 6) Duplicate header key (same or conflicting value) must never pass.
    txt_dup = _make_mod_text(
        extra_headers=(
            "                     tau_factor      3.77D+02",
            "                     tau_factor      3.77D+02",
        )
    )
    cmp_dup = mod_diff.compare_mods(mod_base, mod_parser.parse_mod(txt_dup))
    assert cmp_dup.byte_identical is False
    assert cmp_dup.values_bit_identical is False
    assert cmp_dup.header_diff.duplicate_keys_b == ("tau_factor",)
    assert "duplicate keys in B: tau_factor" in mod_report.format_report(
        cmp_dup
    )


def test_inline_comment_core_values_are_compared() -> None:
    """Compare MESA computed values after ``!`` on core boundary lines."""
    m_core = 1.5824102532811282
    m_core_ulp = math.nextafter(m_core, math.inf)
    txt_a = _make_mod_text(
        extra_headers=(
            "   xmstar  2.02D+34  ! above core (g). core mass: Msun, grams:  "
            f"{m_core:.16E}  3.1464801671179972E+33",
            "   R_center  9.41D+09  ! radius of core (cm). R/Rsun, rho:  "
            "1.3535127555538154E-01  8.9967016892945878E+02",
            "   L_center  -5.84D+39  ! lum of core. L/Lsun, eps:  "
            "-1.5279924947613885E+06  -1.8589518952233219E+06",
            "   cumulative_error/total_energy     -4.0D-03  "
            "log_rel_run_E_err     -2.3D+00",
        ),
        rows=[
            (
                1,
                [
                    "-1.5000000000000000-102",
                    "9.8D+00",
                    "2.6D+01",
                    "1.1D+37",
                    "5.0D-01",
                    "2.5+101",
                    "7.0D-01",
                    "2.8D-01",
                ],
            )
        ],
    )
    txt_b = txt_a.replace(f"{m_core:.16E}", f"{m_core_ulp:.16E}")
    mod_a = mod_parser.parse_mod(txt_a)
    assert "xmstar!core_mass_msun" in mod_a.comment_properties
    assert "R_center!avg_core_density" in mod_a.comment_properties
    assert "L_center!avg_core_eps" in mod_a.comment_properties
    assert "cumulative_error/total_energy" in mod_a.properties
    assert "log_rel_run_E_err" in mod_a.properties
    assert mod_a.zones.values["lnd"][0] == -1.5e-102
    assert mod_a.zones.values["mlt_vc"][0] == 2.5e101

    cmp = mod_diff.compare_mods(mod_a, mod_parser.parse_mod(txt_b))
    assert cmp.byte_identical is False
    assert cmp.values_bit_identical is False
    diffs = cmp.comment_header_diff.value_diffs
    assert [d.key for d in diffs] == ["xmstar!core_mass_msun"]
    assert diffs[0].ulps == 1
    assert "xmstar!core_mass_msun" in mod_report.format_report(cmp)

    # Omitting MESA's computed core comment is also flagged.
    txt_no_comment = txt_a.split("\n")
    txt_no_comment_str = "\n".join(
        line.split("!", 1)[0]
        if "core mass: Msun" in line and not line.startswith("!")
        else line
        for line in txt_no_comment
    )
    cmp_missing = mod_diff.compare_mods(
        mod_a, mod_parser.parse_mod(txt_no_comment_str)
    )
    assert cmp_missing.values_bit_identical is False
    assert cmp_missing.comment_header_diff.only_in_a == (
        "xmstar!core_mass_msun",
        "xmstar!core_mass_grams",
    )


def test_deleted_cell_or_row_with_unchanged_n_shells_is_structural_diff(
    tmp_path: pathlib.Path,
) -> None:
    """Deleted zone row or cell value with ``n_shells`` kept exits 2."""
    txt_a = _make_mod_text(n_shells=2)
    lines_a = txt_a.splitlines()
    # Delete the trailing zone row while keeping n_shells = 2.
    txt_del_row = "\n".join(lines_a[:-1]) + "\n"
    cmp_row = mod_diff.compare_mods(
        mod_parser.parse_mod(txt_a), mod_parser.parse_mod(txt_del_row)
    )
    assert cmp_row.byte_identical is False
    assert cmp_row.values_bit_identical is False
    assert cmp_row.zones_diff.has_structural_diff is True
    assert (cmp_row.zones_diff.nz_a, cmp_row.zones_diff.nz_b) == (2, 1)
    assert cmp_row.zones_diff.structural_issues_b
    report_row = mod_report.format_report(cmp_row)
    assert "declared n_shells=2, but parsed 1 zone rows" in report_row

    # Delete a single cell token from row 2 while keeping n_shells = 2.
    last_tokens = lines_a[-1].split()
    lines_del_cell = [*lines_a[:-1], "  ".join(last_tokens[:-1])]
    txt_del_cell = "\n".join(lines_del_cell) + "\n"
    cmp_cell = mod_diff.compare_mods(
        mod_parser.parse_mod(txt_a), mod_parser.parse_mod(txt_del_cell)
    )
    assert cmp_cell.byte_identical is False
    assert cmp_cell.values_bit_identical is False
    assert cmp_cell.zones_diff.has_structural_diff is True
    assert cmp_cell.zones_diff.structural_issues_b

    # Verify CLI exits 2 (structural diff), not 1 (error).
    pa = tmp_path / "full.mod"
    pb = tmp_path / "del_row.mod"
    pc = tmp_path / "del_cell.mod"
    pa.write_text(txt_a, encoding="utf-8")
    pb.write_text(txt_del_row, encoding="utf-8")
    pc.write_text(txt_del_cell, encoding="utf-8")
    assert cli.main(["diff", "mod", str(pa), str(pb)]) == 2
    assert cli.main(["diff", "mod", str(pa), str(pc)]) == 2


def test_signed_zero_bit_diff_and_allow_signed_zero_waiver() -> None:
    """Catch ``-0.0`` vs ``+0.0``; opt-in waives values while bytes differ."""
    txt_pos = _make_mod_text(
        extra_headers=("   tau_factor      0.0000000000000000D+00",),
    )
    txt_neg = txt_pos.replace(
        "0.0000000000000000D+00", "-0.0000000000000000D+00"
    )

    ma = mod_parser.parse_mod(txt_pos)
    mb = mod_parser.parse_mod(txt_neg)

    strict_cmp = mod_diff.compare_mods(ma, mb, allow_signed_zero=False)
    assert strict_cmp.byte_identical is False
    assert strict_cmp.values_bit_identical is False
    assert len(strict_cmp.header_diff.value_diffs) == 1
    assert strict_cmp.header_diff.value_diffs[0].signed_zero_only is True
    assert strict_cmp.header_diff.value_diffs[0].ulps == 1
    fd = strict_cmp.zones_diff.first_diff
    assert fd is not None
    assert (fd.zone, fd.column, fd.ulps) == (1, "mlt_vc", 1)
    assert fd.bits_a == 0
    assert fd.bits_b == (1 << 63)

    waived_cmp = mod_diff.compare_mods(ma, mb, allow_signed_zero=True)
    assert waived_cmp.byte_identical is False
    assert waived_cmp.values_bit_identical is True
    assert waived_cmp.signed_zero_waived_total == 2
    assert "signed-zero waived" in mod_report.format_report(waived_cmp)


def test_nan_diff_reports_none_ulps_and_valid_json() -> None:
    """``NaN`` differences produce valid RFC-8259 JSON with ``ulps=None``."""
    txt_a = _make_mod_text()
    txt_b = txt_a.replace("1.2500000000000000D+03", "NaN")
    cmp = mod_diff.compare_mods(
        mod_parser.parse_mod(txt_a), mod_parser.parse_mod(txt_b)
    )
    assert cmp.byte_identical is False
    assert cmp.values_bit_identical is False
    fd = cmp.zones_diff.first_diff
    assert fd is not None
    assert (fd.zone, fd.column, fd.ulps) == (2, "mlt_vc", None)
    assert cmp.zones_diff.column_diffs[0].has_nan is True
    payload = mod_types.comparison_to_dict(cmp)
    encoded = json.dumps(payload, allow_nan=False)
    decoded = json.loads(encoded)
    assert decoded["verdict"] == "differs"
    assert decoded["zones"]["first_diff"]["b"] == "NaN"
    assert decoded["zones"]["first_diff"]["ulps"] is None
    mod_nan = mod_parser.parse_mod(txt_b)
    nan_same = mod_diff.compare_mods(mod_nan, mod_nan)
    assert nan_same.byte_identical is True
    assert nan_same.values_bit_identical is True


def test_one_ulp_localization_picks_earliest_zone_across_columns() -> None:
    """``first_diff`` selects the earliest differing 1-based zone row."""
    one = 9.8
    one_plus = math.nextafter(one, math.inf)
    two = -19.0
    two_plus = math.nextafter(two, math.inf)

    def _rows(z2_lnt: float, z3_lnd: float) -> list[tuple[int, list[str]]]:
        return [
            (
                1,
                [
                    f"{two:.16e}",
                    f"{one:.16e}",
                    "2.6e+01",
                    "1.1e+37",
                    "0.3",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
            (
                2,
                [
                    f"{two:.16e}",
                    f"{z2_lnt:.16e}",
                    "2.5e+01",
                    "1.1e+37",
                    "0.3",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
            (
                3,
                [
                    f"{z3_lnd:.16e}",
                    f"{one:.16e}",
                    "2.4e+01",
                    "1.1e+37",
                    "0.4",
                    "0.0",
                    "0.7",
                    "0.3",
                ],
            ),
        ]

    cmp = mod_diff.compare_mods(
        mod_parser.parse_mod(_make_mod_text(rows=_rows(one, two))),
        mod_parser.parse_mod(_make_mod_text(rows=_rows(one_plus, two_plus))),
    )
    fd = cmp.zones_diff.first_diff
    assert fd is not None
    assert (fd.zone, fd.column, fd.ulps) == (2, "lnT", 1)
    by_col = {cd.column: cd for cd in cmp.zones_diff.column_diffs}
    assert by_col["lnd"].first_zone == 3
    assert by_col["lnd"].max_ulps == 1
    assert by_col["lnT"].first_zone == 2


def test_non_lnd_leading_column_and_rsp_file_type_flags() -> None:
    """Parse models without leading ``lnd`` and decode ``file_type`` diffs."""
    txt_a = _make_mod_text(
        file_type=32776,
        columns=("rho", "T", "r", "et_RSP", "L", "dq", "h1", "he4"),
    )
    txt_b = _make_mod_text(
        file_type=32808,
        columns=("rho", "T", "r", "et_RSP", "L", "dq", "h1", "he4"),
    )
    mod_a = mod_parser.parse_mod(txt_a)
    assert mod_a.zones.columns[0] == "rho"
    assert mod_types.decode_file_type_bits(32776) == ("v", "RSP")
    cmp = mod_diff.compare_mods(mod_a, mod_parser.parse_mod(txt_b))
    assert cmp.byte_identical is False
    assert cmp.values_bit_identical is False
    assert cmp.file_type_flag_diffs == ("+mlt_vc",)


def test_column_swap_reports_both_column_orders_and_nz_mismatch() -> None:
    """Report both column orders when columns swap plus missing/extra cols."""
    txt_a = _make_mod_text(
        columns=("lnd", "lnT", "lnR", "L", "dq", "mlt_vc", "h1", "he4"),
        rows=[
            (1, ["1.0", "2.0", "3.0", "4.0", "0.5", "0.0", "0.7", "0.3"]),
            (2, ["1.1", "2.1", "3.1", "4.1", "0.5", "0.0", "0.7", "0.3"]),
        ],
    )
    txt_b = _make_mod_text(
        columns=("lnd", "lnR", "lnT", "L", "dq", "h1", "he4", "c12"),
        rows=[
            (1, ["1.0", "3.0", "2.5", "4.0", "0.5", "0.7", "0.3", "0.0"]),
        ],
    )
    cmp = mod_diff.compare_mods(
        mod_parser.parse_mod(txt_a), mod_parser.parse_mod(txt_b)
    )
    assert cmp.byte_identical is False
    assert cmp.values_bit_identical is False
    zd = cmp.zones_diff
    assert (zd.nz_a, zd.nz_b) == (2, 1)
    assert zd.columns_only_in_a == ("mlt_vc",)
    assert zd.columns_only_in_b == ("c12",)
    assert zd.columns_order_equal is False
    assert zd.first_diff is not None
    assert (zd.first_diff.zone, zd.first_diff.column) == (1, "lnT")
    report = mod_report.format_report(cmp)
    assert "main columns A: lnd lnT lnR L dq mlt_vc h1 he4" in report
    assert "main columns B: lnd lnR lnT L dq h1 he4 c12" in report


def test_structured_previous_model_properties_and_embedded_zones() -> None:
    """Compare structured ``previous model`` properties and zone tables."""
    prev_a = "\n".join(
        [
            "        previous model",
            "",
            "               previous n_shells                             2",
            "           previous mass (grams)      1.9884000000000000D+33",
            "              timestep (seconds)      1.0000000000000000D+10",
            "               dt_next (seconds)      2.0000000000000000D+10",
            "",
            "  lnd  lnT  h1",
            "    1  -1.7000000000000000E+01  8.5000000000000000E+00  7.0E-01",
            "    2  -1.6000000000000000E+01  8.6000000000000000E+00  7.0E-01",
        ]
    )
    prev_b = prev_a.replace(
        "1.0000000000000000D+10", "1.0000000000000002D+10"
    ).replace("-1.6000000000000000E+01", "-1.6000000000000004E+01")

    cmp = mod_diff.compare_mods(
        mod_parser.parse_mod(
            _make_mod_text(file_type=40, previous_block=prev_a)
        ),
        mod_parser.parse_mod(
            _make_mod_text(file_type=40, previous_block=prev_b)
        ),
    )
    assert cmp.values_bit_identical is False
    assert cmp.zones_diff.first_diff is None
    assert cmp.previous_diff.present_a and cmp.previous_diff.present_b
    assert cmp.previous_diff.has_zones_a and cmp.previous_diff.has_zones_b
    assert len(cmp.previous_diff.header_diff.value_diffs) == 1
    assert (
        cmp.previous_diff.header_diff.value_diffs[0].key == "timestep (seconds)"
    )
    pzd = cmp.previous_diff.zones_diff
    assert pzd is not None and pzd.first_diff is not None
    assert (
        pzd.first_diff.section,
        pzd.first_diff.zone,
        pzd.first_diff.column,
    ) == (
        "previous",
        2,
        "lnd",
    )


def test_header_key_and_string_diffs_are_reported() -> None:
    """Missing/extra header keys and quoted string diffs set exit 2."""
    txt_a = _make_mod_text(
        extra_headers=("   tau_factor      1.5000000000000000D+00",)
    )
    txt_b = _make_mod_text(
        extra_headers=("   opacity_factor  2.0000000000000000D+00",)
    ).replace("'basic.net'", "'approx21.net'")
    cmp = mod_diff.compare_mods(
        mod_parser.parse_mod(txt_a), mod_parser.parse_mod(txt_b)
    )
    assert cmp.values_bit_identical is False
    assert cmp.header_diff.only_in_a == ("tau_factor",)
    assert cmp.header_diff.only_in_b == ("opacity_factor",)
    assert [d.key for d in cmp.header_diff.value_diffs] == ["net_name"]


@pytest.mark.parametrize(
    "bad_text",
    [
        "",
        "not_an_int -- model for mesa/star",
        _make_mod_text().replace("lnd  lnT  lnR  L  dq  mlt_vc  h1  he4\n", ""),
        _make_mod_text(
            columns=("lnd", "lnd", "lnT", "L", "dq", "v", "h1", "he4")
        ),
        _make_mod_text().replace("1.2500000000000000D+03", "not_a_float"),
    ],
)
def test_malformed_mod_raises_parse_error(bad_text: str) -> None:
    """Reject empty, non-integer ``file_type``, dup-col, or bad floats."""
    with pytest.raises(mod_types.ModParseError):
        mod_parser.parse_mod(bad_text)


def test_cli_exit_codes_argparse_errors_and_json_out(
    tmp_path: pathlib.Path,
) -> None:
    """Verify exit ``0`` byte-eq, ``2`` differs, ``1`` usage/parse/I/O err."""
    a_path = tmp_path / "a.mod"
    b_path = tmp_path / "b.mod"
    e_path = tmp_path / "e_exp.mod"
    z_path = tmp_path / "neg_zero.mod"
    json_path = tmp_path / "report.json"

    txt_a = _make_mod_text()
    txt_e = txt_a.replace("D+", "E+").replace("D-", "E-")
    txt_z = txt_a.replace("0.0000000000000000D+00", "-0.0000000000000000D+00")
    txt_b = txt_a.replace("9.8000000000000000D+00", "9.8000000000000018D+00")

    a_path.write_text(txt_a, encoding="utf-8")
    e_path.write_text(txt_e, encoding="utf-8")
    z_path.write_text(txt_z, encoding="utf-8")
    b_path.write_text(txt_b, encoding="utf-8")

    assert cli.main(["diff", "mod", str(a_path), str(a_path)]) == 0
    assert cli.main(["diff", "mod", str(a_path), str(e_path)]) == 2
    assert (
        cli.main(
            [
                "diff",
                "mod",
                str(a_path),
                str(b_path),
                "--json-out",
                str(json_path),
            ]
        )
        == 2
    )
    payload = json.loads(json_path.read_text(encoding="utf-8"))
    assert payload["verdict"] == "differs"
    assert payload["byte_identical"] is False
    assert payload["values_bit_identical"] is False
    assert payload["zones"]["first_diff"]["column"] == "lnT"

    assert cli.main(["diff", "mod", str(a_path), str(z_path)]) == 2
    assert (
        cli.main(
            ["diff", "mod", str(a_path), str(z_path), "--allow-signed-zero"]
        )
        == 2
    )
    assert cli.main(["diff", "mod", str(a_path), str(tmp_path / "no.mod")]) == 1

    # Usage/argparse errors must exit 1 (never 2).
    assert cli.main(["diff"]) == 1
    with pytest.raises(SystemExit) as exc_info:
        cli.main(["diff", "mod"])
    assert exc_info.value.code == 1
    with pytest.raises(SystemExit) as exc_flag:
        cli.main(["diff", "mod", "--not-a-flag", str(a_path), str(b_path)])
    assert exc_flag.value.code == 1


def test_real_committed_mesa_mod_fixtures(tmp_path: pathlib.Path) -> None:
    """Compare real committed RSP and pre-CCSN MESA ``.mod`` files."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    init_mod = repo_root / "tests/fixtures/golden/rsp/rsp_BEP_init_26_4_1.mod"
    step1_mod = repo_root / "tests/fixtures/golden/rsp/rsp_BEP_step1_26_4_1.mod"
    si_burn = (
        repo_root
        / "benchmarks/history_harness/regenerated_inputs"
        / "star/make_pre_ccsn_13bvn/after_si_burn.mod"
    )
    for path in (init_mod, step1_mod, si_burn):
        assert path.is_file()
        assert cli.main(["diff", "mod", str(path), str(path)]) == 0

    json_out = tmp_path / "rsp_diff.json"
    assert (
        cli.main(
            [
                "diff",
                "mod",
                str(init_mod),
                str(step1_mod),
                "--json-out",
                str(json_out),
            ]
        )
        == 2
    )
    payload = json.loads(json_out.read_text(encoding="utf-8"))
    assert payload["byte_identical"] is False
    assert payload["values_bit_identical"] is False
    assert payload["zones"]["first_diff"] is not None


def test_real_mesa_bundle_mod_fixtures_and_perturbations(
    tmp_path: pathlib.Path,
) -> None:
    """Exercise ``compare.mod`` on real cached MESA 26.4.1 ``.mod`` files."""
    mesa_dir = fetch.resolve_mesa_test_inputs_dir()
    hb_mod = mesa_dir / "star/test_suite/hb_2M/hb_2M.mod"
    shock_mod = mesa_dir / "star/test_suite/ccsn_IIp/standard_shock_part2.mod"
    he_burn = (
        mesa_dir
        / "star/test_suite/12M_pre_ms_to_core_collapse"
        / "standard_after_core_he_burn.mod"
    )
    c_burn = (
        mesa_dir
        / "star/test_suite/12M_pre_ms_to_core_collapse"
        / "standard_after_core_c_burn.mod"
    )
    for fixture in (hb_mod, shock_mod, he_burn, c_burn):
        if not gap_markers.require_upstream_file(
            fixture, label=f"mesa-test-inputs {fixture.name}"
        ):
            return

    # 1) Real hb_2M with embedded previous zones: byte-identical vs E->D copy.
    parsed_hb = mod_parser.load_mod(hb_mod)
    assert parsed_hb.previous is not None
    assert parsed_hb.previous.zones is not None
    assert cli.main(["diff", "mod", str(hb_mod), str(hb_mod)]) == 0
    hb_raw = hb_mod.read_text(encoding="utf-8")
    hb_d_text = re.sub(r"(\d)[Ee]([+-]\d+)", r"\1D\2", hb_raw)
    assert hb_d_text != hb_raw
    hb_d_copy = tmp_path / "hb_2M_d.mod"
    hb_d_copy.write_text(hb_d_text, encoding="utf-8")
    rep_d, cmp_d = mod_cli.compare_files(hb_mod, hb_d_copy)
    assert cmp_d.byte_identical is False
    assert cmp_d.values_bit_identical is True
    assert cmp_d.text_differences.zone_format_diff_count > 0
    assert "values bit-identical, text/formatting differs" in rep_d
    assert cli.main(["diff", "mod", str(hb_mod), str(hb_d_copy)]) == 2

    # 2) Real ccsn_IIp model with inline ! core values, row delete, col swap.
    shock_parsed = mod_parser.load_mod(shock_mod)
    assert "xmstar!core_mass_msun" in shock_parsed.comment_properties
    assert "R_center!avg_core_density" in shock_parsed.comment_properties
    assert "L_center!avg_core_eps" in shock_parsed.comment_properties

    shock_lines = shock_mod.read_text(encoding="utf-8").splitlines()
    # Perturb the core mass in the xmstar ! comment by 1 ULP.
    xm_orig = shock_parsed.comment_properties["xmstar!core_mass_msun"]
    assert xm_orig.float_val is not None
    xm_pert = f"{math.nextafter(xm_orig.float_val, math.inf):.16E}".replace(
        "E", "D"
    )
    shock_core_mod = tmp_path / "shock_core_diff.mod"
    shock_core_mod.write_text(
        "\n".join(
            line.replace(xm_orig.raw, xm_pert) if "xmstar" in line else line
            for line in shock_lines
        )
        + "\n",
        encoding="utf-8",
    )
    _, cmp_core = mod_cli.compare_files(shock_mod, shock_core_mod)
    assert cmp_core.values_bit_identical is False
    assert cmp_core.comment_header_diff.value_diffs[0].ulps == 1

    # Delete the final zone row leaving n_shells unchanged -> structural exit 2.
    last_zone_idx = next(
        i for i, ln in enumerate(shock_lines) if ln.lstrip().startswith("1164 ")
    )
    del_lines = [ln for i, ln in enumerate(shock_lines) if i != last_zone_idx]
    shock_del = tmp_path / "shock_del_row.mod"
    shock_del.write_text("\n".join(del_lines) + "\n", encoding="utf-8")
    _, cmp_del = mod_cli.compare_files(shock_mod, shock_del)
    assert cmp_del.zones_diff.has_structural_diff is True
    assert cmp_del.zones_diff.nz_b == 1163
    assert cli.main(["diff", "mod", str(shock_mod), str(shock_del)]) == 2

    # Swap lnd/lnT header columns in-place -> both orders reported, exit 2.
    col_hdr_idx = next(
        i for i, ln in enumerate(shock_lines) if ln.lstrip().startswith("lnd")
    )
    swapped_lines = list(shock_lines)
    swapped_lines[col_hdr_idx] = (
        swapped_lines[col_hdr_idx]
        .replace("lnd", "__TMP__", 1)
        .replace("lnT", "lnd", 1)
        .replace("__TMP__", "lnT", 1)
    )
    assert swapped_lines != shock_lines
    shock_col_swap = tmp_path / "shock_col_swap.mod"
    shock_col_swap.write_text("\n".join(swapped_lines) + "\n", encoding="utf-8")
    rep_col, cmp_col = mod_cli.compare_files(shock_mod, shock_col_swap)
    assert cmp_col.zones_diff.columns_order_equal is False
    assert "main columns A:" in rep_col
    assert "main columns B:" in rep_col
    assert cli.main(["diff", "mod", str(shock_mod), str(shock_col_swap)]) == 2

    # 3) Multi-pair headers on 12M core He burn vs core C burn -> JSON clean.
    rep_12m, cmp_12m = mod_cli.compare_files(he_burn, c_burn)
    assert cmp_12m.byte_identical is False
    assert cmp_12m.values_bit_identical is False
    assert "log_rel_run_E_err" in rep_12m
    json.dumps(mod_types.comparison_to_dict(cmp_12m), allow_nan=False)


def test_module_entrypoint_runs_without_runtime_warning(
    tmp_path: pathlib.Path,
) -> None:
    """Check ``python -m spyres.testing.compare.mod`` runs cleanly."""
    a_path = tmp_path / "a.mod"
    a_path.write_text(_make_mod_text(), encoding="utf-8")
    env = os.environ.copy()
    env["SPYRES_WORKER_RUST_ONLY"] = "1"
    repo_src = str(pathlib.Path(__file__).resolve().parents[2] / "src")
    env["PYTHONPATH"] = (
        f"{repo_src}{os.pathsep}{env['PYTHONPATH']}"
        if env.get("PYTHONPATH")
        else repo_src
    )
    proc = subprocess.run(
        [
            sys.executable,
            "-W",
            "error",
            "-m",
            "spyres.testing.compare.mod",
            str(a_path),
            str(a_path),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
    assert "byte-identical .mod files" in proc.stdout


def test_vectorized_ulp_matches_scalar_ulp_on_edge_patterns() -> None:
    """Vectorized ``uint64`` ULP math matches scalar :func:`ulp_distance`."""
    vals = [
        0.0,
        -0.0,
        5e-324,
        -5e-324,
        1.0,
        math.nextafter(1.0, math.inf),
        -1.0,
        sys.float_info.max,
        -sys.float_info.max,
        math.inf,
        -math.inf,
        math.nan,
    ]
    bits = [mod_types.float_to_bits(v) for v in vals]
    a_values: list[int] = []
    b_values: list[int] = []
    for ba in bits:
        for bb in bits:
            a_values.append(ba)
            b_values.append(bb)
    pairs_a = np.array(a_values, dtype=np.uint64)
    pairs_b = np.array(b_values, dtype=np.uint64)
    vec_ulps, nan_mask = mod_diff._vectorized_ulp_distances(pairs_a, pairs_b)
    for idx, (pair_a, pair_b) in enumerate(zip(pairs_a, pairs_b, strict=True)):
        expected = mod_types.ulp_distance(int(pair_a), int(pair_b))
        actual = None if bool(nan_mask[idx]) else int(vec_ulps[idx])
        assert actual == expected
