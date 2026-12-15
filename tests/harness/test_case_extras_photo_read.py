# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for `other_photo_read` and `extra_iwork` restart handlers."""

from __future__ import annotations

import math
import pathlib
import re
import shutil
import struct
from typing import Any

import pytest

from spyres import _rust
from spyres.testing.harness import harness_runner, runner_paths
from tests.case_extras import (
    star_agb_hb,
    star_burn_flame,
    star_ns_wd_simplex,
)


def _roundtrip_state(part: int | None) -> dict[str, Any]:
    if part is None:
        return {}
    state: dict[str, Any] = {"x_integer_ctrl": [part]}
    if part == 4:
        state["surface_c12"] = 1.2e-3
    return state


def test_upstream_routines_photo_read_and_unpack_mappings() -> None:
    """Every target handler declares its upstream photo-read/unpack slot."""
    photo_only_controls: tuple[type[Any], ...] = (
        star_agb_hb.C13PocketStarExtras,
        star_agb_hb.Hb2MStarExtras,
        star_burn_flame.CburnInwardStarExtras,
        star_burn_flame.CarbonKhStarExtras,
        star_ns_wd_simplex.WdNovaBurstStarExtras,
    )
    own_controls: tuple[type[Any], ...] = (
        star_burn_flame.ConductiveFlameStarExtras,
        star_burn_flame.PisnStarExtras,
    )
    for cls in photo_only_controls:
        assert cls.upstream_routines["extras_photo_read"] == "other_photo_read"
        assert cls.upstream_routines["extras_controls"] == "other_photo_read"
    for cls in own_controls:
        assert cls.upstream_routines["extras_photo_read"] == "other_photo_read"
        assert cls.upstream_routines["extras_controls"] == "extras_controls"

    cepheid_cls = star_burn_flame.CepheidBlueLoopStarExtras
    assert cepheid_cls.supports_photo_xtra is True
    assert cepheid_cls().supports_photo_xtra is True
    assert cepheid_cls.upstream_routines["unpack_extra_info"] == (
        "extras_startup"
    )
    assert cepheid_cls.upstream_routines["alloc_extra_info"] == "extra_iwork"


@pytest.mark.parametrize(
    ("cls", "part", "attrs", "expected_sizes", "reset_defaults"),
    [
        (
            star_agb_hb.C13PocketStarExtras,
            1,
            {
                "ms_t0": 1.25e8,
                "cheb_t0": 2.50e8,
                "ms_t1": 1.75e8,
                "cheb_t1": 3.00e8,
                "m_1dup": 0.48,
                "mcore_tacheb": 0.52,
            },
            [48],
            {
                "ms_t0": 0.0,
                "cheb_t0": 0.0,
                "ms_t1": 0.0,
                "cheb_t1": 0.0,
                "m_1dup": 1.0e99,
                "mcore_tacheb": 0.0,
            },
        ),
        (
            star_agb_hb.C13PocketStarExtras,
            2,
            {
                "mcore_at_tp": 0.561,
                "age_at_tp": 1.23e9,
                "mcore_min_after_tp": 0.558,
                "mcore_1tp": 0.560,
                "age_1tp": 1.22e9,
                "tp_count": 4,
                "in_lhe_peak": True,
                "mcore_2tp_with_3dup": 0.572,
                "age_2tp_with_3dup": 1.24e9,
                "tp_with_3dup": 2,
            },
            [68],
            {
                "mcore_at_tp": 0.0,
                "mcore_min_after_tp": 0.0,
                "mcore_1tp": 0.0,
                "age_1tp": 0.0,
                "tp_count": 0,
                "in_lhe_peak": False,
                "mcore_2tp_with_3dup": 0.0,
                "age_2tp_with_3dup": 0.0,
                "tp_with_3dup": 0,
            },
        ),
        (
            star_agb_hb.C13PocketStarExtras,
            2,
            {
                "mcore_at_tp": 0.562,
                "age_at_tp": 1.25e9,
                "mcore_min_after_tp": 0.559,
                "mcore_1tp": 0.561,
                "age_1tp": 1.23e9,
                "tp_count": 1,
                "in_lhe_peak": False,
                "mcore_2tp_with_3dup": 0.563,
                "age_2tp_with_3dup": 1.26e9,
                "tp_with_3dup": 0,
            },
            [68],
            {"tp_count": 0, "in_lhe_peak": False},
        ),
        (
            star_agb_hb.C13PocketStarExtras,
            3,
            {"tp_count": 7, "in_lhe_peak": True},
            [],
            {},
        ),
        (
            star_agb_hb.C13PocketStarExtras,
            4,
            {
                "tp_count": 9,
                "in_lhe_peak": True,
                "initial_surface_c12": 3.4e-3,
            },
            [16],
            {
                "tp_count": 0,
                "in_lhe_peak": False,
                "initial_surface_c12": 1.2e-3,
            },
        ),
        (
            star_agb_hb.Hb2MStarExtras,
            3,
            {"_mass_conv_core_y050": 0.245},
            [8],
            {"_mass_conv_core_y050": -1.0},
        ),
        (
            star_agb_hb.Hb2MStarExtras,
            1,
            {"_mass_conv_core_y050": 0.245},
            [],
            {"_mass_conv_core_y050": -1.0},
        ),
        (
            star_burn_flame.CburnInwardStarExtras,
            2,
            {
                "_ign_mass": 0.42,
                "_ign_density": 1.25e6,
                "_ign_co_core_mass": 1.08,
                "_flame_mass": 0.31,
            },
            [32],
            {
                "_ign_mass": -1.0,
                "_ign_density": -1.0,
                "_ign_co_core_mass": -1.0,
                "_flame_mass": -1.0,
            },
        ),
        (
            star_burn_flame.CburnInwardStarExtras,
            1,
            {"_ign_mass": 0.42},
            [],
            {"_ign_mass": -1.0},
        ),
        (
            star_burn_flame.ConductiveFlameStarExtras,
            None,
            {
                "constant_ln_p": 35.2,
                "constant_ln_t": 18.7,
                "_flame_r0": 1.2e8,
                "_flame_t0": 2.4e6,
            },
            [32],
            {"_flame_r0": -1.0, "_flame_t0": -1.0},
        ),
        (
            star_burn_flame.CarbonKhStarExtras,
            None,
            {
                "_e_res_err_step": 1.25e-4,
                "_e_res_err_run": 2.50e-3,
                "_e_eos_err_step": -3.75e-4,
                "_e_eos_err_run": 4.50e-2,
                "_e_eos_err_step_blend": 5.25e-5,
                "_e_eos_err_run_blend": -6.50e-3,
            },
            [48],
            {
                "_e_res_err_step": 0.0,
                "_e_res_err_run": 0.0,
                "_e_eos_err_step": 0.0,
                "_e_eos_err_run": 0.0,
                "_e_eos_err_step_blend": 0.0,
                "_e_eos_err_run_blend": 0.0,
            },
        ),
        (
            star_burn_flame.PisnStarExtras,
            7,
            {"_gamma1_cntr_pulse_start": 1.321},
            [8],
            {},
        ),
        (
            star_burn_flame.PisnStarExtras,
            1,
            {"_gamma1_cntr_pulse_start": 1.321},
            [],
            {},
        ),
        (
            star_ns_wd_simplex.WdNovaBurstStarExtras,
            None,
            {"num_bursts": 3, "waiting_for_burst": False},
            [8],
            {"num_bursts": 0, "waiting_for_burst": True},
        ),
        (
            star_ns_wd_simplex.WdNovaBurstStarExtras,
            None,
            {"num_bursts": 1, "waiting_for_burst": True},
            [8],
            {"num_bursts": 0, "waiting_for_burst": True},
        ),
    ],
)
def test_other_photo_write_read_startup_roundtrip_all_cases(
    cls: type[Any],
    part: int | None,
    attrs: dict[str, Any],
    expected_sizes: list[int],
    reset_defaults: dict[str, Any],
) -> None:
    """Photo state round-trips across write, read, and `extras_startup`."""
    state = _roundtrip_state(part)
    writer = cls()
    for name, value in attrs.items():
        setattr(writer, name, value)

    records = writer.other_photo_write(state)
    assert [len(rec) for rec in records] == expected_sizes

    reader = cls()
    if not expected_sizes:
        for name, value in attrs.items():
            setattr(reader, name, value)
    assert reader.other_photo_read(state, records) is None
    reader.extras_startup(state, True)
    for name, expected in attrs.items():
        actual = getattr(reader, name)
        if isinstance(expected, float):
            assert math.isclose(actual, expected, rel_tol=0.0, abs_tol=0.0)
        else:
            assert actual == expected

    assert reader.other_photo_write(state) == records

    reader.extras_startup(state, False)
    for name, expected_reset in reset_defaults.items():
        actual = getattr(reader, name)
        if isinstance(expected_reset, float):
            assert math.isclose(
                actual, expected_reset, rel_tol=0.0, abs_tol=0.0
            )
        else:
            assert actual == expected_reset


def test_other_photo_read_accepts_non_unit_fortran_logical_ints() -> None:
    """Any nonzero 4-byte integer in a Fortran logical slot decodes `True`."""
    c13 = star_agb_hb.C13PocketStarExtras()
    rec_p4 = struct.pack("<2id", 5, -1, 2.5e-3)
    assert c13.other_photo_read({"x_integer_ctrl": [4]}, [rec_p4]) is None
    assert (c13.tp_count, c13.in_lhe_peak) == (5, True)
    assert math.isclose(c13.initial_surface_c12, 2.5e-3, rel_tol=0.0)

    rec_p2 = struct.pack(
        "<5d2i2di",
        0.55,
        1.0e9,
        0.54,
        0.545,
        9.9e8,
        4,
        42,
        0.56,
        1.01e9,
        1,
    )
    assert c13.other_photo_read({"x_integer_ctrl": [2]}, [rec_p2]) is None
    assert (c13.tp_count, c13.in_lhe_peak, c13.tp_with_3dup) == (4, True, 1)

    nova = star_ns_wd_simplex.WdNovaBurstStarExtras()
    assert nova.other_photo_read({}, [struct.pack("<2i", 2, 7)]) is None
    assert (nova.num_bursts, nova.waiting_for_burst) == (2, True)


@pytest.mark.parametrize(
    ("cls", "part", "expected_size"),
    [
        (star_agb_hb.C13PocketStarExtras, 1, 48),
        (star_agb_hb.C13PocketStarExtras, 2, 68),
        (star_agb_hb.C13PocketStarExtras, 3, None),
        (star_agb_hb.C13PocketStarExtras, 4, 16),
        (star_agb_hb.Hb2MStarExtras, 3, 8),
        (star_agb_hb.Hb2MStarExtras, 1, None),
        (star_burn_flame.CburnInwardStarExtras, 2, 32),
        (star_burn_flame.CburnInwardStarExtras, 1, None),
        (star_burn_flame.ConductiveFlameStarExtras, None, 32),
        (star_burn_flame.CarbonKhStarExtras, None, 48),
        (star_burn_flame.PisnStarExtras, 7, 8),
        (star_burn_flame.PisnStarExtras, 1, None),
        (star_ns_wd_simplex.WdNovaBurstStarExtras, None, 8),
    ],
)
def test_other_photo_read_rejects_malformed_records(
    cls: type[Any],
    part: int | None,
    expected_size: int | None,
) -> None:
    """Wrong record counts or byte lengths raise `ValueError`."""
    state = _roundtrip_state(part)
    handler = cls()
    if expected_size is None:
        with pytest.raises(ValueError, match="expected 0 photo records"):
            handler.other_photo_read(state, [b"\x00" * 8])
        return

    with pytest.raises(ValueError, match="expected 1 photo record"):
        handler.other_photo_read(state, [])
    valid = b"\x00" * expected_size
    with pytest.raises(ValueError, match="expected 1 photo record"):
        handler.other_photo_read(state, [valid, valid])
    with pytest.raises(ValueError, match=f"expected {expected_size}-byte"):
        handler.other_photo_read(state, [b""])
    with pytest.raises(ValueError, match=f"expected {expected_size}-byte"):
        handler.other_photo_read(state, [b"\x00" * (expected_size - 1)])
    with pytest.raises(ValueError, match=f"expected {expected_size}-byte"):
        handler.other_photo_read(state, [b"\x00" * (expected_size + 1)])


def test_cepheid_blue_loop_extra_iwork_restart_and_validation() -> None:
    """`CepheidBlueLoopStarExtras` unpacks `extra_iwork` on restart."""
    handler = star_burn_flame.CepheidBlueLoopStarExtras()

    with pytest.raises(KeyError):
        handler.extras_startup({}, restart=True)
    for short in ([], [1]):
        with pytest.raises(ValueError, match="extra_iwork"):
            handler.extras_startup({"extra_iwork": short}, restart=True)

    for raw, expected in (
        ([0, 0], [0, 0]),
        ([1, 0], [1, 0]),
        ([0, 1], [0, 1]),
        ([1, 1], [1, 1]),
        ([2, -3, 99], [2, -3]),
    ):
        handler.extras_startup({"extra_iwork": raw}, restart=True)
        assert handler.extra_iwork({}) == expected
        assert handler._have_crossed_red_edge is (expected[0] != 0)
        assert handler._have_crossed_blue_edge is (expected[1] != 0)

    handler.extras_startup({}, restart=False)
    assert handler._have_crossed_red_edge is False
    assert handler._have_crossed_blue_edge is False
    with pytest.raises(RuntimeError, match="store_extra_info"):
        handler.extra_iwork({})


class _SeedCepheidExtras(star_burn_flame.CepheidBlueLoopStarExtras):
    """Test helper that records crossed-red-edge `extra_iwork` state."""

    def extras_finish_step(self, _state: dict[str, Any]) -> str:
        """Persist `[1, 0]` into `extra_iwork` at step end."""
        self._have_crossed_red_edge = True
        self._have_crossed_blue_edge = False
        self._stored_iwork = [1, 0]
        return "keep_going"


def test_live_cepheid_photo_restart_preserves_extra_iwork(
    tmp_path: pathlib.Path,
) -> None:
    """Live photo restart unpacks `extra_iwork` via `supports_photo_xtra`."""
    case_dir = pathlib.Path(
        shutil.copytree(
            runner_paths.resolve_case_dir("star", "5M_cepheid_blue_loop"),
            tmp_path / "cepheid_photo",
        )
    )
    inlist = case_dir / "inlist_cepheid_blue_loop"
    inlist.write_text(
        re.sub(
            r"(&controls\b.*?)(^/)",
            r"\1   photo_interval = 1\n   photo_directory = 'photos'\n\2",
            inlist.read_text(encoding="utf-8"),
            count=1,
            flags=re.DOTALL | re.MULTILINE,
        ),
        encoding="utf-8",
    )
    harness_runner.run_trace_inprocess(
        "star",
        case_dir,
        tmp_path / "trace_out",
        max_steps=2,
        allow_unsupported_controls=True,
        extras=_SeedCepheidExtras(),
    )
    photos = sorted((case_dir / "photos").glob("*"))
    assert photos

    restarted = star_burn_flame.CepheidBlueLoopStarExtras()
    rep = harness_runner.run_photo_restart_inprocess(
        "star",
        case_dir,
        photos[-1],
        tmp_path / "restart_out",
        max_steps=1,
        allow_unsupported_controls=True,
        extras=restarted,
    )
    assert rep["total_steps"] == 1
    assert restarted.extra_iwork({}) == [1, 0]
    assert restarted._have_crossed_red_edge is True
    assert restarted._have_crossed_blue_edge is False


def _prepare_photo_case(
    case_name: str, inlists: tuple[str, ...], dst: pathlib.Path
) -> pathlib.Path:
    case_dir = pathlib.Path(
        shutil.copytree(runner_paths.resolve_case_dir("star", case_name), dst)
    )
    for name in inlists:
        path = case_dir / name
        txt = path.read_text(encoding="utf-8")
        if "photo_interval" in txt:
            updated = re.sub(
                r"photo_interval\s*=\s*-?\d+",
                "photo_interval = 1\n   photo_directory = 'photos'",
                txt,
            )
        else:
            updated = re.sub(
                r"(&controls\b.*?)(^\s*/)",
                r"\1   photo_interval = 1\n   photo_directory = 'photos'\n\2",
                txt,
                count=1,
                flags=re.DOTALL | re.MULTILINE,
            )
        path.write_text(updated, encoding="utf-8")
    return case_dir


def _make_photo_roundtrip_pair(
    cls: type[Any],
    seed_attrs: dict[str, Any],
    watch_attrs: tuple[str, ...],
) -> tuple[Any, Any, list[dict[str, Any]], dict[str, dict[str, Any]]]:
    written: list[dict[str, Any]] = []
    restored: dict[str, dict[str, Any]] = {}

    class _SeedWriter(cls):  # type: ignore[misc]
        def extras_startup(self, state: dict[str, Any], restart: bool) -> None:
            super().extras_startup(state, restart)
            if not restart:
                for key, val in seed_attrs.items():
                    setattr(self, key, val)

        def other_photo_write(self, state: dict[str, Any]) -> list[bytes]:
            written.append({key: getattr(self, key) for key in watch_attrs})
            return list(super().other_photo_write(state))

    class _InspectReader(cls):  # type: ignore[misc]
        def other_photo_read(
            self, state: dict[str, Any], records: list[bytes]
        ) -> dict[str, Any] | None:
            out = super().other_photo_read(state, records)
            restored["after_read"] = {
                key: getattr(self, key) for key in watch_attrs
            }
            return dict(out) if isinstance(out, dict) else None

        def extras_startup(self, state: dict[str, Any], restart: bool) -> None:
            super().extras_startup(state, restart)
            if restart:
                restored["after_startup"] = {
                    key: getattr(self, key) for key in watch_attrs
                }

    return _SeedWriter(), _InspectReader(), written, restored


@pytest.mark.parametrize(
    (
        "case_name",
        "inlists",
        "cls",
        "max_trace_steps",
        "seed_attrs",
        "watch_attrs",
        "expected_restart_term",
    ),
    [
        (
            "carbon_kh",
            ("inlist_carbon_kh",),
            star_burn_flame.CarbonKhStarExtras,
            2,
            {},
            (
                "_e_res_err_step",
                "_e_res_err_run",
                "_e_eos_err_step",
                "_e_eos_err_run",
                "_e_eos_err_step_blend",
                "_e_eos_err_run_blend",
            ),
            "max_steps_cap",
        ),
        (
            "cburn_inward",
            ("inlist_cburn_inward",),
            star_burn_flame.CburnInwardStarExtras,
            2,
            {
                "_ign_mass": 0.42,
                "_ign_density": 1.2e6,
                "_ign_co_core_mass": 1.05,
                "_flame_mass": 0.28,
            },
            ("_ign_mass", "_ign_density", "_ign_co_core_mass", "_flame_mass"),
            "max_steps_cap",
        ),
        (
            "hb_2M",
            ("inlist_hb_2M",),
            star_agb_hb.Hb2MStarExtras,
            2,
            {"_mass_conv_core_y050": 0.245},
            ("_mass_conv_core_y050",),
            "max_steps_cap",
        ),
        (
            "c13_pocket",
            ("inlist_c13_pocket",),
            star_agb_hb.C13PocketStarExtras,
            2,
            {
                "tp_count": 3,
                "in_lhe_peak": True,
                "initial_surface_c12": 2.5e-3,
            },
            ("tp_count", "in_lhe_peak", "initial_surface_c12"),
            "max_steps_cap",
        ),
        (
            "conductive_flame",
            ("inlist_conductive_flame",),
            star_burn_flame.ConductiveFlameStarExtras,
            2,
            {"_flame_r0": 1.2e8, "_flame_t0": 2.4e6},
            ("constant_ln_p", "constant_ln_t", "_flame_r0", "_flame_t0"),
            "max_steps_cap",
        ),
        (
            "pisn",
            ("inlist_finish",),
            star_burn_flame.PisnStarExtras,
            2,
            {"_gamma1_cntr_pulse_start": 1.321},
            ("_gamma1_cntr_pulse_start",),
            "max_steps_cap",
        ),
        (
            "wd_nova_burst",
            ("inlist_setup", "inlist_wd_nova_burst"),
            star_ns_wd_simplex.WdNovaBurstStarExtras,
            3,
            {
                "num_bursts": 2,
                "waiting_for_burst": False,
                "l_between": -1.0,
            },
            ("num_bursts", "waiting_for_burst"),
            "extras_check_model",
        ),
    ],
)
def test_live_other_photo_read_handlers_roundtrip_via_adapter(
    tmp_path: pathlib.Path,
    case_name: str,
    inlists: tuple[str, ...],
    cls: type[Any],
    max_trace_steps: int,
    seed_attrs: dict[str, Any],
    watch_attrs: tuple[str, ...],
    expected_restart_term: str,
) -> None:
    """All 7 `other_photo_read` handlers round-trip live via Rust `.photo`."""
    case_dir = _prepare_photo_case(case_name, inlists, tmp_path / case_name)
    writer, reader, written, restored = _make_photo_roundtrip_pair(
        cls, seed_attrs, watch_attrs
    )
    _rust.trace_star_case(
        str(case_dir),
        str(tmp_path / "trace_out"),
        max_steps_per_stage=max_trace_steps,
        allow_unsupported_controls=True,
        extras=writer,
    )
    photos = sorted((case_dir / "photos").glob("*"))
    assert photos
    expected = written[-1]

    rep = harness_runner.run_photo_restart_inprocess(
        "star",
        case_dir,
        photos[-1],
        tmp_path / "restart_out",
        max_steps=1,
        allow_unsupported_controls=True,
        extras=reader,
    )
    assert rep["total_steps"] == 1
    assert rep["termination_code"] == expected_restart_term
    for stage in ("after_read", "after_startup"):
        for key, want in expected.items():
            got = restored[stage][key]
            if isinstance(want, float):
                assert math.isclose(got, want, rel_tol=0.0, abs_tol=0.0)
            else:
                assert got == want
