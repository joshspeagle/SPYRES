# SPDX-License-Identifier: GPL-3.0-or-later
"""The recycled-``omega`` reads of `binary/double_bh` (`#796`).

Runs ``benchmarks/fortran_mesa/recycled_omega/compare_omega_reads.py`` on the
committed MESA ``26.4.1`` tap and SPYRES tap and checks the counts that
``#796`` cites. The SPYRES tap is a recorded measurement at commit
``df0a589b``; this test does not rerun either engine.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "benchmarks/fortran_mesa/recycled_omega"
MESA_TAP = DATA_DIR / "double_bh_omega_reads_mesa_26_4_1.txt"
SPYRES_TAP = (
    DATA_DIR / "flexmesa" / "double_bh_omega_reads_flexmesa_df0a589b.txt"
)


def _load() -> ModuleType:
    path = DATA_DIR / "compare_omega_reads.py"
    spec = importlib.util.spec_from_file_location("compare_omega_reads", path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules["compare_omega_reads"] = mod
    spec.loader.exec_module(mod)
    return mod


cor = _load()
MESA = cor.read_mesa(MESA_TAP)
SPYRES = cor.read_spyres(SPYRES_TAP)


def test_mesa_header_records_release_compiler_and_sdk() -> None:
    header = [
        line
        for line in MESA_TAP.read_text(encoding="utf-8").splitlines()
        if line.startswith("#")
    ]
    assert "# mesa_version: r26.4.1" in header
    assert "# compiler: gfortran 15.2.0" in header
    assert "# mesa_sdk_version: x86_64-linux-26.6.1" in header


def test_through_model_145_spyres_reads_all_413_stale_faces_bit_equal() -> None:
    result = cor.compare(MESA, SPYRES, 145)
    counts = result.counts
    assert counts["mesa_events"] == 112
    assert counts["mesa_faces"] == 413
    assert counts["fm_events"] == 112
    assert counts["fm_faces"] == 413
    assert counts["events_matched"] == 112
    assert counts["events_mismatched"] == 0
    assert counts["faces_bit_equal"] == 413
    assert counts["faces_mismatched"] == 0
    assert counts["fm_none_reads"] == 0
    assert result.first_mismatch is None
    m_star, f_star = zip(*result.hooked_remeshes_per_star.values(), strict=True)
    assert m_star == f_star


def test_whole_run_mesa_reads_4157_stale_faces_in_876_remeshes() -> None:
    result = cor.compare(MESA, SPYRES, None)
    assert result.counts["mesa_events"] == 876
    assert result.counts["mesa_faces"] == 4157
    assert result.counts["fm_none_reads"] == 0


def test_first_stale_read_is_star_1_model_7_faces_464_to_466() -> None:
    first = next(ev for ev in MESA[1] if ev.reads)
    assert (first.model, sorted(first.reads)) == (7, [464, 465, 466])
    assert first.reads[465] == "3ED5D50E28784C57"


def test_mesa_storage_is_never_reallocated_once_the_hook_is_attached() -> None:
    hooked_realloc = []
    for line in MESA_TAP.read_text(encoding="utf-8").splitlines():
        parts = line.split()
        if parts and parts[0] == "RESIZE" and parts[7] == "T":
            if parts[5] != "0":
                hooked_realloc.append(line)
    assert hooked_realloc == []


def test_mesa_tap_patch_adds_only_tap_state_and_writes() -> None:
    patch = (DATA_DIR / "mesa_omega_tap.patch").read_text(encoding="utf-8")
    lines = patch.splitlines()
    removed = [
        x for x in lines if x.startswith("-") and not x.startswith("---")
    ]
    assert removed == ["-         use mesh_adjust, only: do_mesh_adjust"]
    allowed = (
        "use mesh_adjust, only: do_mesh_adjust, omtap_",
        "integer, public :: omtap_",
        "integer :: uu",
        "omtap_",
        "if (",
        "else",
        "end ",
        "block",
        "open(newunit=uu, file='omega_reads_tap.txt'",
        "write(uu,",
        "close(uu)",
        "!$omp critical (omtap_buf)",
        "!$omp end critical (omtap_buf)",
    )
    for line in lines:
        if line.startswith("+") and not line.startswith("+++"):
            assert line[1:].strip().startswith(allowed), line
