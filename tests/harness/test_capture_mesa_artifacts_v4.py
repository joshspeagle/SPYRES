# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the mesa-histories-v4 check of MESA artifact captures (#1024)."""

from __future__ import annotations

import importlib.util
import os
import pathlib
import subprocess
import sys
import types

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _load() -> types.ModuleType:
    path = (
        REPO_ROOT / "scripts" / "mesa_reference" / "capture_mesa_artifacts.py"
    )
    spec = importlib.util.spec_from_file_location(
        "capture_mesa_artifacts", path
    )
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules["capture_mesa_artifacts"] = module
    spec.loader.exec_module(module)
    return module


cma = _load()

_HISTORY_REF = (
    "  1  2  3\n"
    "  version_number  date  initial_mass\n"
    '  "r26.4.1"  "20261115"  1.0\n'
    "\n"
    "  1  2\n"
    "  model_number  star_age\n"
    "  1  1.5E-02\n"
)


def _identity(raw: bytes) -> bytes:
    return raw


def _write(root: pathlib.Path, rel: str, text: str) -> None:
    path = root / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(text, encoding="utf-8")


def _pair(
    tmp_path: pathlib.Path,
) -> tuple[pathlib.Path, pathlib.Path]:
    v4 = tmp_path / "v4"
    run = tmp_path / "run"
    for root in (v4, run):
        _write(root, "final.mod", "model 1\n")
        _write(root, "LOGS/history.data", _HISTORY_REF)
    for name in ("out.txt", "mk.log", "testhub.yml", "command.txt"):
        _write(v4, name, "reference run record\n")
    _write(v4, "inlists/inlist", "&star_job /\n")
    _write(v4, "pulse_tap/models/x.mod", "instrumented\n")
    _write(v4, "stage_logs/stages.tsv", "part\n")
    return v4, run


def test_identical_outputs_pass_and_v4_metadata_is_not_compared(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    assert cma.check_against_v4(run, v4, _identity) == (2, [])


def test_history_differing_only_in_date_header_passes(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(
        run, "LOGS/history.data", _HISTORY_REF.replace("20261115", "20261210")
    )
    assert cma.check_against_v4(run, v4, _identity) == (2, [])


def test_history_with_different_header_scalar_fails(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(run, "LOGS/history.data", _HISTORY_REF.replace("  1.0\n", "  1.1\n"))
    assert cma.check_against_v4(run, v4, _identity) == (
        2,
        ["differs LOGS/history.data"],
    )


def test_mod_with_one_different_value_fails(tmp_path: pathlib.Path) -> None:
    v4, run = _pair(tmp_path)
    _write(run, "final.mod", "model 2\n")
    assert cma.check_against_v4(run, v4, _identity) == (
        2,
        ["differs final.mod"],
    )


def test_output_missing_from_the_run_fails(tmp_path: pathlib.Path) -> None:
    v4, run = _pair(tmp_path)
    (run / "final.mod").unlink()
    assert cma.check_against_v4(run, v4, _identity) == (
        2,
        ["missing final.mod"],
    )


def test_run_text_is_sanitized_before_comparison(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(run, "final.mod", "model 1 HOSTPATH\n")
    _write(v4, "final.mod", "model 1 <path>\n")

    def scrub(raw: bytes) -> bytes:
        return raw.replace(b"HOSTPATH", b"<path>")

    assert cma.check_against_v4(run, v4, scrub) == (2, [])


def test_astero_output_differing_only_in_provenance_values_passes(
    tmp_path: pathlib.Path,
) -> None:
    """Any file in the profile layout gets the provenance skip, not only
    history.data (astero outputs/sample_NNNN.profile, *_results.data)."""
    v4, run = _pair(tmp_path)
    _write(v4, "outputs/sample_0001.profile", _HISTORY_REF)
    _write(
        run,
        "outputs/sample_0001.profile",
        _HISTORY_REF.replace("20261115", "20261210"),
    )
    assert cma.check_against_v4(run, v4, _identity) == (3, [])


def test_astero_search_tracks_from_the_tap_are_not_compared(
    tmp_path: pathlib.Path,
) -> None:
    v4, run = _pair(tmp_path)
    _write(v4, "tracks/track_0001.data", _HISTORY_REF)
    _write(v4, "tracks/tracks.tsv", "track\n")
    assert cma.check_against_v4(run, v4, _identity) == (2, [])


def _run_helper_stages(
    tmp_path: pathlib.Path, stages: list[tuple[str, str, str]]
) -> pathlib.Path:
    """Run fake ``do_one`` stages through the capture's stage helper."""
    work = tmp_path / "case"
    work.mkdir()
    (work / "test_suite_helpers").write_text(
        "function do_one {\n"
        '  local logs="${3:-LOGS}"\n'
        '  mkdir -p "$logs"\n'
        '  echo "$1" > "$logs/history.data"\n'
        '  echo "$1" > "$logs/profile1.data"\n'
        "}\n",
        encoding="utf-8",
    )
    (work / ".stage_artifacts_helper.sh").write_text(
        cma._STAGE_ARTIFACT_HELPER, encoding="utf-8"
    )
    calls = "".join(f"do_one {a} {b} {c}\n" for a, b, c in stages)
    (work / "rn").write_text(
        "source ./test_suite_helpers\n"
        "source ./.stage_artifacts_helper.sh\n" + calls,
        encoding="utf-8",
    )
    subprocess.run(["bash", "rn"], cwd=work, check=True)
    return work


def test_capture_skips_stage_logs_when_every_stage_has_its_own_logs_dir(
    tmp_path: pathlib.Path,
) -> None:
    """Distinct per-stage LOGS dirs need no snapshot, as in the harness."""
    work = _run_helper_stages(
        tmp_path,
        [("inlist_a", "a.mod", "LOGS_a"), ("inlist_b", "b.mod", "LOGS_b/")],
    )
    record = (work / "stage_logs" / ".stage_logs_dirs.tsv").read_text(
        encoding="utf-8"
    )
    assert record.splitlines() == [
        "stage_logs/part_01_inlist_a\tLOGS_a",
        "stage_logs/part_02_inlist_b\tLOGS_b/",
    ]
    assert not cma.stage_logs_needed(work)


def test_capture_keeps_stage_logs_when_stages_share_a_logs_dir(
    tmp_path: pathlib.Path,
) -> None:
    """Stages writing the same LOGS dir keep their per-stage snapshots."""
    work = _run_helper_stages(
        tmp_path,
        [("inlist_a", "a.mod", ""), ("inlist_b", "b.mod", "")],
    )
    part_2 = work / "stage_logs" / "part_02_inlist_b"
    assert (part_2 / "profile1.data").read_text(encoding="utf-8") == (
        "inlist_b\n"
    )
    assert cma.stage_logs_needed(work)


def test_capture_skips_stage_logs_for_a_single_stage(
    tmp_path: pathlib.Path,
) -> None:
    """One executed stage leaves nothing to snapshot."""
    work = _run_helper_stages(tmp_path, [("inlist_a", "a.mod", "")])
    assert not cma.stage_logs_needed(work)


def test_should_skip_capture_rel_skips_stage_logs_dirs_record() -> None:
    """`.stage_logs_dirs.tsv` is skipped even when `keep_stage_logs=True`."""
    assert cma.should_skip_capture_rel(
        pathlib.PurePosixPath(cma._STAGE_LOGS_DIRS_RECORD),
        keep_stage_logs=True,
    )
    assert not cma.should_skip_capture_rel(
        pathlib.PurePosixPath("stage_logs/part_01_inlist/profile1.data"),
        keep_stage_logs=True,
    )
    assert cma.should_skip_capture_rel(
        pathlib.PurePosixPath("stage_logs/part_01_inlist/profile1.data"),
        keep_stage_logs=False,
    )


def _write_do1(mesa_dir: pathlib.Path, suite: str, text: str) -> None:
    p = mesa_dir / suite / "test_suite" / "do1_test_source"
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text, encoding="utf-8")


def _touch_mtime(path: pathlib.Path, sec: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"photo")
    os.utime(path, ns=(10**9 * sec, 10**9 * sec))


def test_resolve_upstream_restart_photo_records_star_binary_and_skip(
    tmp_path: pathlib.Path,
) -> None:
    mesa = tmp_path / "mesa"
    _write_do1(
        mesa,
        "star",
        'do_one auto_case "ok" "final.mod" auto\n'
        'do_one explicit_case "ok" "final.mod" x150\n'
        'do_one skip_case "ok" "final.mod" skip\n',
    )
    _write_do1(mesa, "binary", 'do_one bin_auto "ok" "final.mod" auto\n')

    w_auto = tmp_path / "w_auto"
    for idx, name in enumerate(["x020", "x050", "x090", "x120"]):
        _touch_mtime(w_auto / "photos" / name, 100 + idx)
    assert (
        cma.resolve_upstream_restart_photo(
            "star", "auto_case", mesa_dir=mesa, work_case=w_auto
        )
        == "x050"
    )
    assert (
        cma.resolve_upstream_restart_photo(
            "star", "explicit_case", mesa_dir=mesa, work_case=w_auto
        )
        == "x150"
    )
    assert (
        cma.resolve_upstream_restart_photo(
            "star", "skip_case", mesa_dir=mesa, work_case=w_auto
        )
        is None
    )
    assert (
        cma.resolve_upstream_restart_photo(
            "star", "unlisted", mesa_dir=mesa, work_case=w_auto
        )
        is None
    )

    w_bin = tmp_path / "w_bin"
    for idx, name in enumerate(["b_x100", "b_x200", "b_x300", "b_x400"]):
        _touch_mtime(w_bin / "photos" / name, 200 + idx)
    _touch_mtime(w_bin / "photos" / "1_x400", 205)
    assert (
        cma.resolve_upstream_restart_photo(
            "binary", "bin_auto", mesa_dir=mesa, work_case=w_bin
        )
        == "x200"
    )

    # Explicit restart_photo in testhub.yml overrides fallback computation.
    (w_auto / "testhub.yml").write_text(
        "retries: 0\nrestart_photo: x090\n", encoding="utf-8"
    )
    assert (
        cma.resolve_upstream_restart_photo(
            "star", "auto_case", mesa_dir=mesa, work_case=w_auto
        )
        == "x090"
    )


def test_capture_ccsn_iip_multistage_records_zero_stage_logs(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multi-stage cases with distinct LOGS dirs emit zero stage_logs."""
    stages = [
        ("inlist_infall_header", "finished_infall.mod", "LOGS_infall"),
        ("inlist_end_infall_header", "ready_for_edep.mod", "LOGS_end_infall"),
        ("inlist_edep_header", "done_with_edep.mod", "LOGS_edep"),
        ("inlist_shock_part1_header", "shock_part1.mod", "LOGS_part1"),
        ("inlist_shock_part2_header", "shock_part2.mod", "LOGS_part2"),
        ("inlist_shock_part3_header", "shock_part3.mod", "LOGS_part3"),
        ("inlist_shock_part4_header", "shock_part4.mod", "LOGS_part4"),
        ("inlist_shock_part5_header", "shock_part5.mod", "LOGS_part5"),
        ("inlist_stella", "stella.mod", "LOGS_stella"),
    ]
    mesa_dir = tmp_path / "mesa"
    ts_dir = mesa_dir / "star" / "test_suite"
    case_dir = ts_dir / "ccsn_IIp"
    case_dir.mkdir(parents=True)
    (ts_dir / "test_suite_helpers").write_text(
        "function do_one {\n"
        '  local logs="${3:-LOGS}"\n'
        '  mkdir -p "$logs"\n'
        '  : > "$2"\n'
        '  echo "$1" > "$logs/history.data"\n'
        '  echo "$1" > "$logs/profile1.data"\n'
        "}\n",
        encoding="utf-8",
    )
    (case_dir / "Makefile").write_text("all:\n\t@true\n", encoding="utf-8")
    rn_body = [
        'source "${MESA_DIR}/star/test_suite/test_suite_helpers"',
        *(f"do_one {inlist} {mod} {logs}" for inlist, mod, logs in stages),
    ]
    (case_dir / "rn").write_text("\n".join(rn_body) + "\n", encoding="utf-8")

    v4_runs = tmp_path / "v4_runs"
    v4_case = v4_runs / "star" / "ccsn_IIp"
    for inlist, mod, logs in stages:
        _write(v4_case, mod, "")
        _write(v4_case, f"{logs}/history.data", f"{inlist}\n")
        _write(v4_case, f"{logs}/profile1.data", f"{inlist}\n")

    monkeypatch.setattr(
        cma.run_gcov_cases,
        "parse_mesa_telemetry",
        lambda _out, suite: {
            "stage_steps": [1] * len(stages),
            "stage_codes": ["ok"] * len(stages),
        },
    )
    monkeypatch.setattr(
        cma.run_gcov_cases,
        "check_reference_match",
        lambda *_a, **_k: (True, ""),
    )

    out_root = tmp_path / "out"
    work_root = tmp_path / "work"
    caches_dir = tmp_path / "caches"
    sdk_root = tmp_path / "sdk"
    sdk_root.mkdir()
    ref = cma.CaseReference(
        terminations={"expected": "ok"}, stage_steps=[1] * len(stages)
    )

    record = cma.capture_one_case(
        suite="star",
        case="ccsn_IIp",
        mesa_dir=mesa_dir,
        mesasdk_root=sdk_root,
        out_root=out_root,
        work_root=work_root,
        caches_dir=caches_dir,
        threads=1,
        timeout_sec=30,
        max_rss_gb=1.0,
        skip_existing=False,
        cleanup_work=False,
        reference=ref,
        v4_runs_dir=v4_runs,
    )

    work_case = work_root / "star__ccsn_IIp"
    tsv = (work_case / "stage_logs" / ".stage_logs_dirs.tsv").read_text(
        encoding="utf-8"
    )
    recorded_dirs = [line.split("\t", 1)[1] for line in tsv.splitlines()]
    assert recorded_dirs == [logs for _, _, logs in stages]
    assert cma.stage_logs_needed(work_case) is False
    assert record["status"] == "ok"
    assert not record["v4_mismatches"]
    assert not any(k.startswith("stage_logs/") for k in record["files"])
    assert not (out_root / "runs" / "star" / "ccsn_IIp" / "stage_logs").exists()
    assert "LOGS_part1/profile1.data" in record["files"]
