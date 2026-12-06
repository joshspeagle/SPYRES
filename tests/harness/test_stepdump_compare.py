# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the step-dump first-divergence comparison (#372)."""

from __future__ import annotations

import struct

from spyres.testing.compare import stepdump_compare as sc


def _h(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016X}"


def _dump(
    lnd_zone2: float = 1.0,
    slope: float = 0.0,
    extra: str = "",
    dm_zone1: float = 2.0e30,
) -> str:
    return "\n".join(
        [
            "# case: star/synthetic",
            "RUN",
            "NAMES 1 3 2 1 2 lnd lnT h1",
            "EQNAMES 1 3 dlnd_dt dlnE_dt equ_h1",
            f"CALL 1 5 {_h(10.0)} {_h(1e-3)} {_h(2e-3)} 2 1",
            f"STATE 1 5 1 {_h(0.5)} {_h(2.0)} {_h(0.7)}",
            f"DM 1 5 1 {_h(dm_zone1)}",
            f"EQU 1 5 1 {_h(1e-4)} {_h(2e-4)} {_h(0.0)}",
            f"STATE 1 5 2 {_h(lnd_zone2)} {_h(2.5)} {_h(0.7)}",
            f"EQU 1 5 2 {_h(1e-4)} {_h(2e-4)} {_h(0.0)}",
            f"CORR 1 5 1 {_h(1e-2)} {_h(-3e-2)} 1 2",
            f"NEWTON 1 5 1 {_h(1.0)} {_h(1.0)} {_h(slope)}",
            f"FOLD 1 5 1 {_h(0.0)}",
            extra,
            f"RESID 1 5 1 {_h(1.0)} {_h(1e-5)} {_h(2e-5)} 2 1",
            "DONE",
        ]
    )


def test_identical_dumps_report_no_divergence() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump())
    assert sc.first_divergence(a, b) is None
    assert "bit-identical" in sc.format_report(a, b, None)


def test_zone_state_difference_names_zone_and_mesa_column() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump(lnd_zone2=float.fromhex("0x1.0000000000001p+0")))
    div = sc.first_divergence(a, b)
    assert div is not None
    assert (div.kind, div.record, div.zone, div.field) == (
        "zone",
        "STATE",
        2,
        "lnd",
    )
    assert div.ulps == 1


def test_solver_value_difference_reports_record_field_and_position() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump(slope=-1e-9))
    div = sc.first_divergence(a, b)
    assert div is not None
    assert (div.kind, div.record, div.field, div.position) == (
        "value",
        "NEWTON",
        "slope",
        2,
    )


def test_extra_record_on_one_side_is_a_control_flow_divergence() -> None:
    try_line = f"TRY 1 5 1 1 {_h(1.0)} {_h(1.0)} {_h(3.0)} {_h(2.0)}"
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump(extra=try_line))
    div = sc.first_divergence(a, b)
    assert div is not None
    assert (div.kind, div.record, div.position) == ("control", "RESID", 4)


def test_models_align_by_order_when_model_numbers_are_offset() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump().replace(" 1 5 ", " 1 4 "))
    assert sc.first_divergence(a, b) is None


def test_ulp_distance_counts_across_zero() -> None:
    pos = struct.unpack("<Q", struct.pack("<d", 5e-324))[0]
    neg = struct.unpack("<Q", struct.pack("<d", -5e-324))[0]
    assert sc.ulp_distance(pos, neg) == 2


def test_cell_mass_difference_is_reported_as_dm_zone_record() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump(dm_zone1=float.fromhex("0x1.9406e7a5f0d3fp+100")))
    div = sc.first_divergence(a, b)
    assert div is not None
    assert (div.kind, div.record, div.zone, div.field) == (
        "zone",
        "DM",
        1,
        "dm",
    )


def test_ignoring_a_differing_column_reveals_the_next_divergence() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(
        _dump(lnd_zone2=float.fromhex("0x1.0000000000001p+0"), slope=-1e-9)
    )
    div = sc.first_divergence(a, b, frozenset({"lnd"}))
    assert div is not None
    assert (div.kind, div.record, div.field) == ("value", "NEWTON", "slope")


def test_ignoring_a_record_type_skips_it_in_solver_order() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump(slope=-1e-9))
    assert sc.first_divergence(a, b, frozenset({"NEWTON"})) is None


def test_only_the_first_run_segment_with_records_is_compared() -> None:
    later = f"RUN\nCALL 1 9 {_h(1.0)} {_h(1.0)} {_h(1.0)} 1 1\n"
    a = sc.parse_dump(_dump() + "\n" + later)
    b = sc.parse_dump(_dump())
    assert [blk.model for blk in a.blocks[1]] == [5]
    assert sc.first_divergence(a, b) is None


def test_a_star_written_only_by_spyres_is_reported() -> None:
    extra = f"CALL 2 5 {_h(10.0)} {_h(1e-3)} {_h(2e-3)} 2 1"
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(_dump(extra=extra))
    div = sc.first_divergence(a, b)
    assert div is not None
    assert (div.kind, div.record, div.star) == ("missing", "star", 2)


def test_ignore_xa_also_skips_species_residual_columns() -> None:
    a = sc.parse_dump(_dump())
    b = sc.parse_dump(
        _dump().replace(
            f"EQU 1 5 1 {_h(1e-4)} {_h(2e-4)} {_h(0.0)}",
            f"EQU 1 5 1 {_h(1e-4)} {_h(2e-4)} {_h(1e-9)}",
        )
    )
    assert sc.first_divergence(a, b) is not None
    assert sc.first_divergence(a, b, frozenset({"xa"})) is None


def test_unknown_record_types_are_skipped_and_counted() -> None:
    xtra = f"XTRA 1 5 1 {_h(1.0)}\nXTRA2 1 5 1 {_h(2.0)}\nXTRA 1 5 2 {_h(3.0)}"
    mesa = sc.parse_dump(_dump(extra=xtra))
    flex = sc.parse_dump(_dump())
    assert mesa.skipped == {"XTRA": 2, "XTRA2": 1}
    assert flex.skipped == {}
    assert sc.first_divergence(mesa, flex) is None
    report = sc.format_report(mesa, flex, None)
    assert "skipped unknown record types: XTRA x2, XTRA2 x1" in report


def test_trace_only_star_inconclusive_and_checks_matched_stars() -> None:
    extra = f"CALL 2 5 {_h(10.0)} {_h(1e-3)} {_h(2e-3)} 2 1"
    mesa = sc.parse_dump(_dump())
    flex_match = sc.parse_dump(_dump(extra=extra))
    div_match = sc.first_divergence(mesa, flex_match)
    assert div_match is not None
    assert (div_match.star, div_match.kind, div_match.record) == (
        2,
        "missing",
        "star",
    )
    assert sc.compare_zones(mesa, flex_match, 2, 0) == []
    rep_match = sc.format_report(mesa, flex_match, div_match)
    assert "star 2: trace only (inconclusive)" in rep_match
    assert "matched stars (1): no difference in 1 model(s): bit-identical" in (
        rep_match
    )

    flex_diff = sc.parse_dump(
        _dump(lnd_zone2=float.fromhex("0x1.0000000000001p+0"), extra=extra)
    )
    div_diff = sc.first_divergence(mesa, flex_diff)
    assert div_diff is not None
    assert (div_diff.star, div_diff.kind, div_diff.record, div_diff.field) == (
        1,
        "zone",
        "STATE",
        "lnd",
    )
    rep_diff = sc.format_report(mesa, flex_diff, div_diff)
    assert "star 2: trace only (inconclusive)" in rep_diff


def test_ref_only_star_inconclusive_and_checks_matched_stars() -> None:
    extra = f"CALL 2 5 {_h(10.0)} {_h(1e-3)} {_h(2e-3)} 2 1"
    mesa_match = sc.parse_dump(_dump(extra=extra))
    flex = sc.parse_dump(_dump())
    div_match = sc.first_divergence(mesa_match, flex)
    assert div_match is not None
    assert (div_match.star, div_match.kind, div_match.record) == (
        2,
        "missing",
        "star",
    )
    assert sc.compare_zones(mesa_match, flex, 2, 0) == []
    rep_match = sc.format_report(mesa_match, flex, div_match)
    assert "star 2: reference only (inconclusive)" in rep_match
    assert "matched stars (1): no difference in 1 model(s): bit-identical" in (
        rep_match
    )

    mesa_diff = sc.parse_dump(_dump(slope=-1e-9, extra=extra))
    div_diff = sc.first_divergence(mesa_diff, flex)
    assert div_diff is not None
    assert (div_diff.star, div_diff.kind, div_diff.record, div_diff.field) == (
        1,
        "value",
        "NEWTON",
        "slope",
    )
    rep_diff = sc.format_report(mesa_diff, flex, div_diff)
    assert "star 2: reference only (inconclusive)" in rep_diff


def test_format_report_handles_extra_spyres_model_without_index_error() -> None:
    extra_model = "\n".join(
        [
            f"CALL 1 6 {_h(10.0)} {_h(1e-3)} {_h(2e-3)} 2 1",
            f"STATE 1 6 1 {_h(0.5)} {_h(2.0)} {_h(0.7)}",
            f"DM 1 6 1 {_h(2.0e30)}",
            f"EQU 1 6 1 {_h(1e-4)} {_h(2e-4)} {_h(0.0)}",
            f"CORR 1 6 1 {_h(1e-2)} {_h(-3e-2)} 1 2",
            f"NEWTON 1 6 1 {_h(1.0)} {_h(1.0)} {_h(0.0)}",
            f"FOLD 1 6 1 {_h(0.0)}",
            f"RESID 1 6 1 {_h(1.0)} {_h(1e-5)} {_h(2e-5)} 2 1",
            "DONE",
        ]
    )
    mesa = sc.parse_dump(_dump())
    flex = sc.parse_dump(_dump().replace("\nDONE", "\n" + extra_model))
    div = sc.first_divergence(mesa, flex)
    assert div is not None
    assert (div.star, div.model_index, div.kind, div.record) == (
        1,
        1,
        "missing",
        "model",
    )
    assert sc.compare_zones(mesa, flex, 1, 1) == []
    report = sc.format_report(mesa, flex, div)
    assert "missing in model" in report
