# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for the RSP step-dump Fortran patch and comparator records (#963)."""

from __future__ import annotations

import importlib.util
import pathlib
import re
import struct
import subprocess
import sys
from types import ModuleType

import pytest

from spyres.testing.compare import stepdump_compare as sc
from spyres.testing.harness import _bisect_windows

REPO = pathlib.Path(__file__).resolve().parents[2]
STEPDUMPS = REPO / "benchmarks" / "fortran_mesa" / "stepdumps"


def _load(name: str, path: pathlib.Path) -> ModuleType:
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sdp = _load("stepdump_patch", STEPDUMPS / "stepdump_patch.py")
rsd = _load("run_stepdumps", STEPDUMPS / "run_stepdumps.py")
build = _load(
    "build_mesa_stepdump_windows",
    REPO / "scripts" / "data" / "build_mesa_stepdump_windows.py",
)


def _h(x: float) -> str:
    return f"{struct.unpack('<Q', struct.pack('<d', x))[0]:016X}"


def _rsp_source() -> str:
    """Synthetic ``rsp_step.f90`` holding every RSP patch anchor once."""
    parts = [anchor for anchor, _, _ in sdp.RSP_EDITS[:-1]]
    parts.append(sdp.RSP_EDITS[-1][0])
    parts.append(sdp.RSP_END_ANCHOR)
    return "".join(parts)


def _star_source_with_public() -> str:
    """Synthetic ``star_solver.f90`` with ``public :: solver`` and anchors."""
    parts = ["      public :: solver\n", sdp.EDITS[0][0], sdp.EDITS[1][0]]
    parts.append("            s% solver_iter = iter\n")
    for anchor, _, _ in sdp.EDITS[2:]:
        parts.append(anchor)
    parts.append(sdp.END_ANCHOR)
    return "".join(parts)


def _rsp_dump(
    *,
    hp_face_z2: float = 1.5e9,
    p_surf: float = 2.0e3,
    dx_max: float = -4.0e2,
    ezh: float = 0.75,
    kt_max: int = 2,
    conv: int = 1,
    extra: str = "",
) -> str:
    rspaux_vals_z1 = " ".join(_h(float(idx + 1)) for idx in range(19))
    rspaux_z2 = [float(idx + 1) for idx in range(19)]
    rspaux_z2[8] = hp_face_z2  # Hp_face is index 8 in RSPAUX_COLUMNS
    rspaux_vals_z2 = " ".join(_h(v) for v in rspaux_z2)
    return "\n".join(
        [
            "# case: star/rsp_Cepheid",
            "RUN",
            "NAMES 1 6 6 0 2 T RSP_w erad Fr r v",
            "EQNAMES 1 5 equ_T equ_w equ_erad equ_Fr equ_r",
            f"CALL 1 1 {_h(50.0)} {_h(1e-2)} {_h(2e-2)} 1 3",
            (
                f"STATE 1 1 1 {_h(6000.0)} {_h(1e4)} {_h(1e12)} "
                f"{_h(1e10)} {_h(3e12)} {_h(1e5)}"
            ),
            f"DM 1 1 1 {_h(1e26)}",
            f"RSPAUX 1 1 1 {rspaux_vals_z1}",
            (f"EQU 1 1 1 {_h(0.1)} {_h(0.2)} {_h(-0.3)} {_h(0.4)} {_h(-0.5)}"),
            (
                f"STATE 1 1 2 {_h(7000.0)} {_h(2e4)} {_h(2e12)} "
                f"{_h(1e10)} {_h(2.9e12)} {_h(9e4)}"
            ),
            f"DM 1 1 2 {_h(2e26)}",
            f"RSPAUX 1 1 2 {rspaux_vals_z2}",
            (f"EQU 1 1 2 {_h(-0.1)} {_h(0.2)} {_h(0.3)} {_h(-0.4)} {_h(0.5)}"),
            f"RSP_TRY 1 1 1 {_h(50.0)} {_h(1e11)} {_h(p_surf)}",
            f"RSP_SOLVE 1 1 1 1 {_h(10.0)} {_h(dx_max)} 1 1",
            (
                f"RSP_CORR 1 1 1 1 {_h(ezh)} {_h(1e-2)} {_h(2e-2)} "
                f"{_h(3e-2)} {_h(4e-2)} {kt_max} 1 2 1"
            ),
            f"RSP_RESID 1 1 1 2 0 {_h(1e-4)} {_h(2e-4)} 2 5",
            f"RSP_SOLVE 1 1 1 2 {_h(1.0)} {_h(5.0)} 2 2",
            (
                f"RSP_CORR 1 1 1 2 {_h(1.0)} {_h(1e-8)} {_h(1e-8)} "
                f"{_h(1e-8)} {_h(1e-8)} 1 1 1 1"
            ),
            f"RSP_RESID 1 1 1 3 {conv} {_h(1e-9)} {_h(2e-9)} 1 1",
            extra,
            "DONE",
        ]
    )


def test_stepdump_patch_adds_nstars_gating_to_star_solver() -> None:
    out = sdp.patch_text(_star_source_with_public())
    assert "SPYRES_STEPDUMP_NSTARS" in out
    assert "nstars < 1 .or. nstars > max_ids" in out
    assert "error stop 'SPYRES_STEPDUMP_NSTARS:" in out
    assert "if (st /= 0) nstars = 1" not in out
    assert "all(nseen(1:nstars) >= nmax)" in out
    assert "finished(max_ids) = .false." in out


def test_patch_rsp_text_inserts_output_only_and_exports_unit() -> None:
    ss_out = sdp.patch_text(_star_source_with_public())
    assert "      public :: solver, stepdump_unit\n" in ss_out
    assert "logical, intent(in), optional :: write_names" in ss_out

    src = _rsp_source()
    out = sdp.patch_rsp_text(src)
    assert out.count("use star_solver, only: stepdump_unit") == 1
    assert out.count("subroutine stepdump_rsp_stats(") == 1
    for tag in (
        "'NAMES'",
        "'EQNAMES'",
        "'CALL'",
        "'STATE'",
        "'DM'",
        "'RSPAUX'",
        "'EQU'",
        "'RSP_TRY'",
        "'RSP_RESID'",
        "'RSP_SOLVE'",
        "'RSP_CORR'",
    ):
        assert tag in out, tag

    added = [x for x in out.splitlines() if x not in src.splitlines()]
    assert added
    assert all(len(line) <= 100 for line in added)
    assert not [x for x in added if re.match(r"^\s*s%\s*\w+.*=[^=]", x)]
    assert not [
        x for x in added if re.match(r"^\s*call (?!stepdump_rsp_stats)", x)
    ]


def test_patch_rsp_text_refuses_missing_anchor_or_repatch() -> None:
    with pytest.raises(ValueError, match="found 0 times"):
        sdp.patch_rsp_text("nothing here\n")
    once = sdp.patch_rsp_text(_rsp_source())
    with pytest.raises(ValueError, match="already patched"):
        sdp.patch_rsp_text(once)


def test_identical_rsp_dumps_match_and_pinpoint_rspx_and_solver_diffs() -> None:
    base = sc.parse_dump(_rsp_dump())
    assert sc.first_divergence(base, sc.parse_dump(_rsp_dump())) is None

    # RSPAUX column difference identifies Hp_face in zone 2 cleanly.
    other_aux = sc.parse_dump(
        _rsp_dump(hp_face_z2=float.fromhex("0x1.65a0bc0000001p+30"))
    )
    div_aux = sc.first_divergence(base, other_aux)
    assert div_aux is not None
    assert (div_aux.kind, div_aux.record, div_aux.zone, div_aux.field) == (
        "zone",
        "RSPAUX",
        2,
        "Hp_face",
    )

    # RSP_TRY P_surf divergence.
    div_try = sc.first_divergence(
        base, sc.parse_dump(_rsp_dump(p_surf=2.001e3))
    )
    assert div_try is not None
    assert (div_try.kind, div_try.record, div_try.field) == (
        "value",
        "RSP_TRY",
        "P_surf",
    )

    # RSP_SOLVE max_dx divergence.
    div_solve = sc.first_divergence(
        base, sc.parse_dump(_rsp_dump(dx_max=-4.01e2))
    )
    assert div_solve is not None
    assert (div_solve.kind, div_solve.record, div_solve.field) == (
        "value",
        "RSP_SOLVE",
        "max_dx",
    )

    # RSP_CORR ezh and 4-zone argmax tail divergence.
    div_ezh = sc.first_divergence(base, sc.parse_dump(_rsp_dump(ezh=0.5)))
    assert div_ezh is not None
    assert (div_ezh.kind, div_ezh.record, div_ezh.field) == (
        "value",
        "RSP_CORR",
        "ezh",
    )
    div_loc = sc.first_divergence(base, sc.parse_dump(_rsp_dump(kt_max=1)))
    assert div_loc is not None
    assert (div_loc.kind, div_loc.record, div_loc.field) == (
        "location",
        "RSP_CORR",
        "argmax zones (T, w, erad, Fr)",
    )

    # RSP_RESID convergence flag difference is a control divergence.
    div_conv = sc.first_divergence(base, sc.parse_dump(_rsp_dump(conv=0)))
    assert div_conv is not None
    assert (div_conv.kind, div_conv.record, div_conv.field) == (
        "control",
        "RSP_RESID",
        "record",
    )


def test_window_tools_and_normalizer_preserve_rsp_records(
    tmp_path: pathlib.Path,
) -> None:
    raw = _rsp_dump(extra=f"XTRA 1 1 1 {_h(1.0)}")
    kept = build.normalized(raw, stage=1, occurrence=1).decode()
    tags = [
        line.split()[0] for line in kept.splitlines() if line and line[0] != "#"
    ]
    for rsp_tag in ("RSPAUX", "RSP_TRY", "RSP_SOLVE", "RSP_CORR", "RSP_RESID"):
        assert rsp_tag in tags
    assert "XTRA" not in tags

    mesa_p = tmp_path / "mesa.stepdump"
    flex_p = tmp_path / "flex.stepdump"
    mesa_p.write_text(_rsp_dump(), encoding="utf-8")
    flex_p.write_text(_rsp_dump(), encoding="utf-8")
    assert _bisect_windows.dump_models(mesa_p) == (1, 1)
    probe = _bisect_windows.probe_of("s1_k1_m0_n1", mesa_p, flex_p, frozenset())
    assert probe.div_model is None
    assert "bit-identical" in probe.report


def test_run_stepdumps_sdk_env_pins_omp_num_threads(
    monkeypatch: pytest.MonkeyPatch, tmp_path: pathlib.Path
) -> None:
    def fake_run(
        cmd: list[str],
        *,
        env: dict[str, str],
        capture_output: bool,
        check: bool,
    ) -> subprocess.CompletedProcess[bytes]:
        return subprocess.CompletedProcess(
            cmd, 0, stdout=b"PATH=/usr/bin\0", stderr=b""
        )

    monkeypatch.setattr(subprocess, "run", fake_run)
    mesa_dir = tmp_path / "mesa"
    sdk_dir = tmp_path / "sdk"

    monkeypatch.delenv("OMP_NUM_THREADS", raising=False)
    pinned = rsd.sdk_env(sdk_dir, mesa_dir)
    assert pinned["OMP_NUM_THREADS"] == "4"
    assert pinned["MESA_DIR"] == str(mesa_dir)

    monkeypatch.setenv("OMP_NUM_THREADS", "4")
    assert rsd.sdk_env(sdk_dir, mesa_dir)["OMP_NUM_THREADS"] == "4"

    monkeypatch.setenv("OMP_NUM_THREADS", "2")
    with pytest.raises(SystemExit, match="OMP_NUM_THREADS"):
        rsd.sdk_env(sdk_dir, mesa_dir)
