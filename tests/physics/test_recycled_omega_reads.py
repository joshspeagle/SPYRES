# SPDX-License-Identifier: GPL-3.0-or-later
"""The recycled-``omega`` reads of `binary/double_bh` (`#796`).

Runs ``benchmarks/fortran_mesa/recycled_omega/compare_omega_reads.py`` on the
committed MESA ``26.4.1`` tap and SPYRES tap and checks the counts that
``#796`` cites. The SPYRES tap is a recorded measurement at commit
``df0a589b``; this test does not rerun either engine.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import re
import sys
from types import ModuleType
from typing import Any, cast

REPO = pathlib.Path(__file__).resolve().parents[2]
DATA_DIR = REPO / "benchmarks/fortran_mesa/recycled_omega"
MESA_TAP = DATA_DIR / "double_bh_omega_reads_mesa_26_4_1.txt"
SPYRES_TAP = (
    DATA_DIR / "flexmesa" / "double_bh_omega_reads_flexmesa_df0a589b.txt"
)
PERTURB_JSON = DATA_DIR / "double_bh_x700_perturb_26_4_1.json"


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


def test_double_bh_x700_perturb_evidence_schema_and_zero_diffs() -> None:
    expected_final_sha = (
        "63058a13b65d8f66b622a0b8454225e6b2b183007ce4cd5f113523ff88dfbd1a"
    )
    payload = cast(
        dict[str, Any], json.loads(PERTURB_JSON.read_text(encoding="utf-8"))
    )
    assert payload["schema_version"] == "1.0"
    assert payload["case"] == "binary/double_bh"
    assert payload["issue"] == 796
    assert payload["restart_photo"] == "x700"
    assert payload["outcome"] == "A"

    toolchain = cast(dict[str, Any], payload["toolchain"])
    assert toolchain["mesa_version"] == "26.4.1"
    assert toolchain["mesa_dir"] == "$MESA_DIR"
    assert toolchain["mesasdk_root"] == "$MESASDK_ROOT"
    assert toolchain["mesasdk_version"] == "x86_64-linux-26.6.1"
    assert toolchain["compiler"] == "gfortran 15.2.0"
    assert toolchain["mesa_skip_optional"] == "t"
    recipes = cast(dict[str, list[str]], toolchain["recipe_commands"])
    assert any("$MESA_DIR" in cmd for cmd in recipes["continuous"])
    assert len(recipes["restart_x700"]) >= 4

    cached_final = cast(
        dict[str, Any],
        payload["cached_reference_verification"]["final.mod"],
    )
    assert cached_final["byte_identical"] is True
    assert cached_final["continuous_sha256"] == expected_final_sha
    assert cached_final["cached_sha256"] == expected_final_sha

    runs = cast(dict[str, Any], payload["runs"])
    expected_rows = {
        "continuous": {"binary_history": 205, "LOGS1": 887, "LOGS2": 1022},
        "unperturbed": {"binary_history": 65, "LOGS1": 187, "LOGS2": 322},
        "perturb90": {"binary_history": 65, "LOGS1": 187, "LOGS2": 322},
        "perturb170": {"binary_history": 65, "LOGS1": 187, "LOGS2": 322},
    }
    expected_perturb = {
        "continuous": None,
        "unperturbed": None,
        "perturb90": 90,
        "perturb170": 170,
    }
    for run_name, row_spec in expected_rows.items():
        run = cast(dict[str, Any], runs[run_name])
        assert run["malloc_perturb"] == expected_perturb[run_name]
        assert run["terminated_helium_depletion"] is True
        assert run["timing"]["exit_status"] == 0
        assert run["stderr_bytes"] == 0
        assert run["files"]["final.mod"]["sha256"] == expected_final_sha
        counts = cast(dict[str, Any], run["history_counts"])
        for hist_key, rows in row_spec.items():
            assert counts[hist_key]["rows"] == rows

    comparisons = cast(dict[str, Any], payload["comparisons"])
    assert all(comparisons["three_restarts_whole_file_sha256_equal"].values())
    assert comparisons["all_four_whole_file_sha256_equal"]["final.mod"] is True

    history_files = (
        "binary_history.data",
        "LOGS1/history.data",
        "LOGS2/history.data",
    )
    vs_continuous = cast(
        dict[str, Any], comparisons["restarts_vs_continuous_models_ge_701"]
    )
    for run_name in ("unperturbed", "perturb90", "perturb170"):
        for hist_file in history_files:
            entry = cast(dict[str, Any], vs_continuous[run_name][hist_file])
            assert entry["row_count_equal"] is True
            assert entry["raw_diff_rows"] == 0
            assert entry["total_cell_diffs"] == 0
            assert entry["first_diff"] is None

    vs_unperturbed = cast(
        dict[str, Any], comparisons["perturbed_vs_unperturbed_models_ge_701"]
    )
    for run_name in ("perturb90", "perturb170"):
        for hist_file in history_files:
            entry = cast(dict[str, Any], vs_unperturbed[run_name][hist_file])
            assert entry["row_count_equal"] is True
            assert entry["raw_diff_rows"] == 0
            assert entry["total_cell_diffs"] == 0
            assert entry["first_diff"] is None

    probe = cast(dict[str, Any], payload["diagnostic_overlay_tap_probe"])
    for key, hex_fill in (
        ("unset", None),
        ("90", "A5A5A5A5A5A5A5A5"),
        ("170", "5555555555555555"),
    ):
        trace = cast(dict[str, Any], probe[key])
        assert len(trace["resize_lines"]) == 4
        assert len(trace["unset_lines"]) == 8
        assert len(trace["star2_k1_model700_701_set1_lines"]) == 25
        k586 = cast(list[str], trace["star2_k586_model700_701_set1_lines"])
        assert len(k586) == 21
        if hex_fill is not None:
            assert all(hex_fill in line for line in trace["unset_lines"])
            assert hex_fill in k586[0]
        assert "3F29199CC8F0F7C9" in k586[13]
        assert "3F29199CC8EE17B1" in k586[-1]


def test_double_bh_x700_perturb_evidence_contains_no_forbidden_paths() -> None:
    forbidden = re.compile(
        "/"
        + "tmp/"
        + "|/"
        + "mnt/"
        + "|/"
        + "home/"
        + r"|\.coord"
        + "ination"
        + "|claude"
        + "-a"
        + "|gem"
        + "ini"
        + "|mesa"
        + "1",
        re.IGNORECASE,
    )
    for path in (PERTURB_JSON, DATA_DIR / "README.md"):
        text = path.read_text(encoding="utf-8")
        match = forbidden.search(text)
        assert match is None, (
            f"Forbidden string {match.group(0)!r} in {path.name}"
        )
