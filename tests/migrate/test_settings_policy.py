# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for settings-contract policy flags, acknowledge, and run records."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
import tomllib
from pathlib import Path
from typing import Any

import pytest

from spyres import cli as root_cli
from spyres.migrate import conflict_rules, policy, resolver
from spyres.testing.harness import gap_markers

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "tests" / "fixtures" / "settings_conflict_corpus"

_S5_BLOCKED_CASES: tuple[str, ...] = ()

_RTW_PROVENANCE_CASES: tuple[str, ...] = (
    "cfg_incon_003_competing_rotation_targets",
    "cfg_rtw_001_star_job_set_irradiation",
    "cfg_rtw_002_extras_and_override_control",
    "cfg_rtw_002_extras_hook",
    "cfg_rtw_003_mesa_internal_max_timestep",
)


def _load_corpus_manifest_map() -> dict[str, dict[str, Any]]:
    manifest = tomllib.loads(
        (CORPUS_DIR / "manifest.toml").read_text(encoding="utf-8")
    )
    return {str(item["id"]): dict(item) for item in manifest["cases"]}


_CORPUS_MANIFEST = _load_corpus_manifest_map()
_ACTIVE_CORPUS_CASES: tuple[str, ...] = tuple(
    sorted(set(_CORPUS_MANIFEST.keys()) - set(_S5_BLOCKED_CASES))
)


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    return path


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def _assert_corpus_case_matches_expected(
    case_id: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    item = _CORPUS_MANIFEST[case_id]
    cdir = CORPUS_DIR / str(item["path"])
    exp = tomllib.loads(
        (CORPUS_DIR / str(item["expected_file"])).read_text(encoding="utf-8")
    )
    rec_path = tmp_path / f"{case_id}.run_record.json"
    argv = [
        "map",
        "resolve",
        str(cdir),
        "--run-record",
        str(rec_path),
        "--quiet",
    ]
    if mesa_dir is not None:
        argv.extend(["--mesa-dir", str(mesa_dir)])
    if exp["strict_config"]:
        argv.append("--strict-config")

    rc = root_cli.main(argv)
    capsys.readouterr()
    assert rc == exp["expected_exit_code"], f"{case_id}: rc={rc}"

    rec = _load_json(rec_path)
    assert rec["schema"] == "spyres-run-record/1"
    assert "acknowledged_warnings" not in rec
    expected_ids = {
        f"{e['id']}:{e['subject']}" for e in exp.get("expected_warnings", [])
    }
    actual_ids = {w["id"] for w in rec["triggered_warnings"]}
    if mesa_dir is None and case_id in (
        "cfg_stage_001_control_change_across_stages",
        "cfg_stage_002_stage_model_handoff_ambiguity",
    ):
        expected_ids |= {
            "CFG-STAGE-001:stage_1->stage_2:controls.initial_mass",
            "CFG-STAGE-001:stage_1->stage_2:controls.initial_z",
        }
    assert actual_ids == expected_ids, (
        f"{case_id} ({mesa_dir=}): exp={sorted(expected_ids)} "
        f"act={sorted(actual_ids)}"
    )


def test_corpus_manifest_partitions_into_22_active_and_0_s5_cases() -> None:
    """Manifest has all 22 corpus cases active after V2-S5a lifts 4 xfails."""
    active_set = set(_ACTIVE_CORPUS_CASES)
    s5_set = set(_S5_BLOCKED_CASES)
    assert active_set.isdisjoint(s5_set)
    assert len(active_set) == 22
    assert len(s5_set) == 0
    assert (active_set | s5_set) == set(_CORPUS_MANIFEST.keys())
    assert len(_CORPUS_MANIFEST) == 22


@pytest.mark.parametrize("case_id", _ACTIVE_CORPUS_CASES)
def test_active_corpus_case_matches_expected_exit_code_and_warning_ids(
    case_id: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Every corpus case matches exit code and exact warning ID set."""
    _assert_corpus_case_matches_expected(case_id, tmp_path, capsys)


@pytest.mark.parametrize("case_id", _RTW_PROVENANCE_CASES)
def test_runtime_write_cases_match_details_and_provenance(
    case_id: str,
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Verify severities, actors, site IDs, values, and provenance writes."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    item = _CORPUS_MANIFEST[case_id]
    cdir = CORPUS_DIR / str(item["path"])
    exp = tomllib.loads(
        (CORPUS_DIR / str(item["expected_file"])).read_text(encoding="utf-8")
    )
    rec_path = tmp_path / f"{case_id}.rtw.run_record.json"
    argv = [
        "map",
        "resolve",
        str(cdir),
        "--run-record",
        str(rec_path),
        "--quiet",
    ]
    if mesa_dir is not None:
        argv.extend(["--mesa-dir", str(mesa_dir)])
    if exp["strict_config"]:
        argv.append("--strict-config")

    rc = root_cli.main(argv)
    capsys.readouterr()
    assert rc == exp["expected_exit_code"], f"{case_id}: rc={rc}"
    rec = _load_json(rec_path)

    by_id = {w["id"]: w for w in rec["triggered_warnings"]}
    for exp_w in exp["expected_warnings"]:
        wid = f"{exp_w['id']}:{exp_w['subject']}"
        assert wid in by_id, f"{case_id}: missing {wid}"
        got = by_id[wid]
        assert got["severity"] == exp_w["severity"]
        details = got["details"]
        if "actor" in exp_w:
            assert details["actor"] == exp_w["actor"]
        if "site_id" in exp_w:
            assert details["site_id"] == exp_w["site_id"]
        if "reason" in exp_w:
            assert details["reason"] == exp_w["reason"]
        if "effective_value" in exp_w:
            assert details["effective_value"] == exp_w["effective_value"]
        if "prior_value" in exp_w:
            assert details["prior_value"] == exp_w["prior_value"]
        if "model_number" in exp_w:
            assert details["model_number"] == exp_w["model_number"]

    rt_ids = {w["id"] for w in rec["runtime_overrides"]}
    note_ids = {w["id"] for w in rec["internal_write_notes"]}
    exp_rt = {
        f"{e['id']}:{e['subject']}"
        for e in exp["expected_warnings"]
        if e["id"] in ("CFG-RTW-001", "CFG-RTW-002")
    }
    exp_notes = {
        f"{e['id']}:{e['subject']}"
        for e in exp["expected_warnings"]
        if e["id"] == "CFG-RTW-003"
    }
    assert rt_ids == exp_rt
    assert note_ids == exp_notes

    for exp_prov in exp.get("expected_provenance", []):
        pkey = exp_prov["key"]
        assert pkey in rec["provenance"], f"{case_id}: missing {pkey}"
        got_prov = rec["provenance"][pkey]
        assert got_prov["effective_value"] == exp_prov["effective_value"]
        got_hist = got_prov["history"]
        exp_writes = exp_prov["writes"]
        assert len(got_hist) == len(exp_writes), (
            f"{case_id}:{pkey} hist={got_hist}"
        )
        prev_seq = 0
        for g_ev, e_ev in zip(got_hist, exp_writes, strict=True):
            assert g_ev["seq"] > prev_seq
            prev_seq = g_ev["seq"]
            assert g_ev["stage_id"] == e_ev["stage_id"]
            assert g_ev["kind"] == e_ev["kind"]
            assert g_ev["value"] == e_ev["value"]
            assert g_ev["file"] == e_ev["file"]
            assert g_ev["line"] == e_ev["line"]


def test_load_extras_overrides_fails_closed_on_blank_reason_or_actor(
    tmp_path: Path,
) -> None:
    """ExplicitOverride requires non-empty actor and reason; ExtrasHook not."""
    bad_reason = _write(
        tmp_path / "bad_reason.toml",
        """
        schema = "spyres-extras-runtime-spec/1"
        api = "override_control"

        [[calls]]
        kind = "ExplicitOverride"
        model_number = 5
        stage_id = "stage_1"
        namelist = "controls"
        key = "varcontrol_target"
        new_value = 5.0e-5
        actor = "notebook:cell_1"
        reason = "   "
        """,
    )
    with pytest.raises(ValueError, match="actor and reason"):
        conflict_rules.load_extras_overrides(bad_reason, base_dir=tmp_path)

    bad_actor = _write(
        tmp_path / "bad_actor.toml",
        """
        schema = "spyres-extras-runtime-spec/1"
        api = "override_control"

        [[calls]]
        kind = "ExplicitOverride"
        model_number = 5
        stage_id = "stage_1"
        namelist = "controls"
        key = "varcontrol_target"
        new_value = 5.0e-5
        actor = ""
        reason = "tighten step"
        """,
    )
    with pytest.raises(ValueError, match="actor and reason"):
        conflict_rules.load_extras_overrides(bad_actor, base_dir=tmp_path)

    ok_hook = _write(
        tmp_path / "ok_hook.toml",
        """
        schema = "spyres-extras-runtime-spec/1"
        api = "star_apply_extras_updates"

        [[calls]]
        kind = "ExtrasHook"
        model_number = 5
        stage_id = "stage_1"
        namelist = "controls"
        key = "varcontrol_target"
        new_value = 5.0e-5
        actor = "extras:extras_check_model"
        reason = ""
        """,
    )
    calls = conflict_rules.load_extras_overrides(ok_hook, base_dir=tmp_path)
    assert len(calls) == 1
    assert calls[0].kind == "ExtrasHook"


def test_stale_ack_fails_strict_and_passes_when_overridden_to_warn(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """clean_strict_pass exits 0; stale_ack exits 1 strict and 0 warn."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    clean_rec_path = tmp_path / "clean_run_record.json"
    rc_clean = root_cli.main(
        [
            "map",
            "resolve",
            str(CORPUS_DIR / "clean_strict_pass"),
            "--run-record",
            str(clean_rec_path),
            "--quiet",
        ]
    )
    assert rc_clean == 0
    clean_rec = _load_json(clean_rec_path)
    assert clean_rec["schema"] == "spyres-run-record/1"
    assert "acknowledged_warnings" not in clean_rec
    assert clean_rec["policy"] == {
        "mode": "strict",
        "strict_config": True,
        "strict_notes": False,
        "acknowledged_ids": [],
        "config_path": "spyres.toml",
    }
    assert clean_rec["triggered_warnings"] == []
    assert clean_rec["warnings_emitted"] == []
    assert clean_rec["warnings_acknowledged"] == []
    assert clean_rec["stale_acknowledgements"] == []
    assert clean_rec["runtime_overrides"] == []
    assert clean_rec["internal_write_notes"] == []
    assert clean_rec["errors"] == []

    stale_rec_path = tmp_path / "stale_run_record.json"
    rc_stale = root_cli.main(
        [
            "map",
            "resolve",
            str(CORPUS_DIR / "stale_ack"),
            "--run-record",
            str(stale_rec_path),
            "--quiet",
        ]
    )
    assert rc_stale == 1
    stale_rec = _load_json(stale_rec_path)
    assert stale_rec["stale_acknowledgements"] == [
        "CFG-OVR-002:controls.mesh_delta_coeff"
    ]
    expected_stale_id = {"CFG-POLICY-001:CFG-OVR-002:controls.mesh_delta_coeff"}
    assert {w["id"] for w in stale_rec["warnings_emitted"]} == expected_stale_id
    assert {
        w["id"] for w in stale_rec["triggered_warnings"]
    } == expected_stale_id
    assert stale_rec["warnings_acknowledged"] == []

    warn_cfg = _write(
        tmp_path / "warn_override.toml",
        """
        schema = "spyres-config/1"
        mesa_release = "26.4.1"

        [policy]
        mode = "warn"
        acknowledge = ["CFG-OVR-002:controls.mesh_delta_coeff"]
        """,
    )
    warn_rec_path = tmp_path / "stale_warn_record.json"
    rc_warn = root_cli.main(
        [
            "map",
            "resolve",
            str(CORPUS_DIR / "stale_ack"),
            "--config",
            str(warn_cfg),
            "--run-record",
            str(warn_rec_path),
            "--quiet",
        ]
    )
    assert rc_warn == 0
    warn_rec = _load_json(warn_rec_path)
    assert warn_rec["policy"]["mode"] == "warn"
    assert {w["id"] for w in warn_rec["warnings_emitted"]} == expected_stale_id
    capsys.readouterr()


def test_partial_ack_fails_strict_and_full_ack_passes_with_disclosure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Partial ack exits 1 strict; full ack exits 0; all warns disclosed."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    case_dir = tmp_path / "two_warns"
    _write(
        case_dir / "inlist",
        """
        &kap
          use_Type2_opacities = .false.
          kap_CO_prefix = 'a09_co'
          Zbase = 0.02d0
        /
        """,
    )
    wid_co = "CFG-INERT-001:kap.kap_CO_prefix"
    wid_zb = "CFG-INERT-001:kap.Zbase"

    rec_def = tmp_path / "default.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(case_dir),
                "--run-record",
                str(rec_def),
                "--quiet",
            ]
        )
        == 0
    )
    d_rec = _load_json(rec_def)
    assert {w["id"] for w in d_rec["triggered_warnings"]} == {wid_co, wid_zb}
    assert {w["id"] for w in d_rec["warnings_emitted"]} == {wid_co, wid_zb}
    assert d_rec["warnings_acknowledged"] == []

    partial_cfg = _write(
        tmp_path / "partial.toml",
        f"""
        schema = "spyres-config/1"
        mesa_release = "26.4.1"

        [policy]
        mode = "strict"
        acknowledge = ["{wid_co}"]
        """,
    )
    rec_part = tmp_path / "partial.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(case_dir),
                "--config",
                str(partial_cfg),
                "--run-record",
                str(rec_part),
                "--quiet",
            ]
        )
        == 1
    )
    p_rec = _load_json(rec_part)
    assert "acknowledged_warnings" not in p_rec
    assert {w["id"] for w in p_rec["triggered_warnings"]} == {wid_co, wid_zb}
    assert {w["id"] for w in p_rec["warnings_emitted"]} == {wid_zb}
    assert {w["id"] for w in p_rec["warnings_acknowledged"]} == {wid_co}
    trig_by_id = {w["id"]: w for w in p_rec["triggered_warnings"]}
    assert trig_by_id[wid_co]["acknowledged"] is True
    assert trig_by_id[wid_zb]["acknowledged"] is False

    rec_full = tmp_path / "full.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(case_dir),
                "--config",
                str(partial_cfg),
                "--acknowledge",
                wid_zb,
                "--run-record",
                str(rec_full),
                "--quiet",
            ]
        )
        == 0
    )
    f_rec = _load_json(rec_full)
    assert {w["id"] for w in f_rec["triggered_warnings"]} == {wid_co, wid_zb}
    assert f_rec["warnings_emitted"] == []
    assert {w["id"] for w in f_rec["warnings_acknowledged"]} == {wid_co, wid_zb}
    capsys.readouterr()


def test_incon_001_ack_records_full_payload_and_error_never_silenced(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Acked CFG-INCON-001 matches exact record; error tier always exits 1."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    incon1_dir = CORPUS_DIR / "cfg_incon_001_initial_z_vs_zbase"
    wid_incon1 = "CFG-INCON-001:controls.initial_z+kap.Zbase"
    assert root_cli.main(["map", "resolve", str(incon1_dir), "--quiet"]) == 0
    assert (
        root_cli.main(
            ["map", "resolve", str(incon1_dir), "--strict-config", "--quiet"]
        )
        == 1
    )
    rec_i1_a = tmp_path / "incon1_ack_a.json"
    rec_i1_b = tmp_path / "incon1_ack_b.json"
    argv_i1 = [
        "map",
        "resolve",
        str(incon1_dir),
        "--strict-config",
        "--acknowledge",
        wid_incon1,
        "--quiet",
    ]
    assert root_cli.main([*argv_i1, "--run-record", str(rec_i1_a)]) == 0
    assert root_cli.main([*argv_i1, "--run-record", str(rec_i1_b)]) == 0
    raw_a = rec_i1_a.read_text(encoding="utf-8")
    raw_b = rec_i1_b.read_text(encoding="utf-8")
    assert raw_a == raw_b

    i1_data = _load_json(rec_i1_a)
    expected_keys = {
        "schema",
        "spyres_version",
        "mesa_release",
        "strict_numerics",
        "config_digest_sha256",
        "policy",
        "inputs",
        "triggered_warnings",
        "warnings_emitted",
        "warnings_acknowledged",
        "stale_acknowledgements",
        "runtime_overrides",
        "internal_write_notes",
        "errors",
        "provenance",
    }
    assert set(i1_data.keys()) == expected_keys
    assert i1_data["schema"] == "spyres-run-record/1"
    assert i1_data["policy"] == {
        "mode": "strict",
        "strict_config": True,
        "strict_notes": False,
        "acknowledged_ids": [wid_incon1],
        "config_path": None,
    }
    assert i1_data["warnings_emitted"] == []
    assert i1_data["stale_acknowledgements"] == []
    assert i1_data["runtime_overrides"] == []
    assert i1_data["internal_write_notes"] == []
    assert i1_data["errors"] == []
    assert i1_data["warnings_acknowledged"] == [
        {
            "acknowledged_by": wid_incon1,
            "class": "inconsistent",
            "id": wid_incon1,
            "rule": "CFG-INCON-001",
            "severity": "warn",
        }
    ]
    assert i1_data["triggered_warnings"] == [
        {
            "acknowledged": True,
            "class": "inconsistent",
            "details": {
                "effective_value": {
                    "controls.initial_z": 0.02,
                    "kap.Zbase": 0.014,
                },
                "upstream_ref": (
                    "star/private/init.f90:892,1152-1155; "
                    "kap/private/kap_eval.f90:518,565-566,631-634"
                ),
            },
            "id": wid_incon1,
            "message": (
                "controls.initial_z (0.02) disagrees with kap.Zbase (0.014) "
                "beyond 1e-03 relative tolerance."
            ),
            "rule": "CFG-INCON-001",
            "severity": "warn",
            "sources": [
                {"file": "inlist", "line": 12, "namelist": "controls"},
                {"file": "inlist", "line": 8, "namelist": "kap"},
            ],
            "stage": "stage_1",
            "subject": "controls.initial_z+kap.Zbase",
        }
    ]

    # CFG-INCON-005 inverted blend (error): always exits 1 even if acked.
    err_dir = CORPUS_DIR / "cfg_incon_005_inverted_blend_bounds"
    wid_err = "CFG-INCON-005:kap.kap_Type2_full_off_X+kap.kap_Type2_full_on_X"
    rec_err = tmp_path / "incon5_err.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(err_dir),
                "--acknowledge",
                wid_err,
                "--run-record",
                str(rec_err),
                "--quiet",
            ]
        )
        == 1
    )
    err_data = _load_json(rec_err)
    assert err_data["warnings_acknowledged"] == []
    assert {w["id"] for w in err_data["warnings_emitted"]} == {
        wid_err,
        f"CFG-POLICY-001:{wid_err}",
    }
    assert err_data["stale_acknowledgements"] == [wid_err]
    capsys.readouterr()


def test_bare_rule_ack_matches_and_stage_separator_not_aliased(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Bare rule code suppresses matching rule; + does not alias ->."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    stage_dir = CORPUS_DIR / "cfg_stage_001_control_change_across_stages"
    plus_ack = "CFG-STAGE-001:stage_1+stage_2:controls.mesh_delta_coeff"
    arrow_ack = "CFG-STAGE-001:stage_1->stage_2:controls.mesh_delta_coeff"
    rec_plus = tmp_path / "stage_plus.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(stage_dir),
                "--strict-config",
                "--acknowledge",
                plus_ack,
                "--run-record",
                str(rec_plus),
                "--quiet",
            ]
        )
        == 1
    )
    plus_data = _load_json(rec_plus)
    assert plus_data["stale_acknowledgements"] == [plus_ack]
    assert plus_data["warnings_acknowledged"] == []

    # Exact canonical '->' subject matches, and bare rule code clears all.
    rec_arrow = tmp_path / "stage_arrow.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(stage_dir),
                "--strict-config",
                "--acknowledge",
                arrow_ack,
                "--run-record",
                str(rec_arrow),
                "--quiet",
            ]
        )
        == 1
    )
    arrow_data = _load_json(rec_arrow)
    assert {w["id"] for w in arrow_data["warnings_acknowledged"]} == {arrow_ack}
    assert arrow_data["stale_acknowledgements"] == []

    rec_bare = tmp_path / "stage_bare.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(stage_dir),
                "--strict-config",
                "--acknowledge",
                "CFG-STAGE-001",
                "--run-record",
                str(rec_bare),
                "--quiet",
            ]
        )
        == 0
    )
    bare_data = _load_json(rec_bare)
    assert bare_data["warnings_emitted"] == []
    assert bare_data["stale_acknowledgements"] == []
    assert bare_data["warnings_acknowledged"]
    assert all(
        w["acknowledged_by"] == "CFG-STAGE-001"
        for w in bare_data["warnings_acknowledged"]
    )
    capsys.readouterr()


def test_note_severity_passes_strict_config_and_fails_strict_notes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notes pass --strict-config and fail --strict-notes / strict_notes."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    note_warn = resolver.ConflictWarning(
        warning_id="CFG-RTW-003:controls.max_timestep@evolve_hi_t_limit",
        rule="CFG-RTW-003",
        subject="controls.max_timestep@evolve_hi_t_limit",
        warning_class="runtime_write",
        severity="note",
        stage_id="stage_1",
        message="internal write note",
    )
    ev_strict = policy.evaluate_resolution_policy(
        [note_warn], strict_config=True, strict_notes=False
    )
    assert ev_strict.exit_code == 0
    assert len(ev_strict.internal_write_notes) == 1
    assert ev_strict.blocking_warnings == ()

    ev_notes = policy.evaluate_resolution_policy(
        [note_warn], strict_config=False, strict_notes=True
    )
    assert ev_notes.exit_code == 1
    assert len(ev_notes.blocking_warnings) == 1

    ev_acked = policy.evaluate_resolution_policy(
        [note_warn],
        strict_config=True,
        strict_notes=True,
        acknowledged=[note_warn.warning_id],
    )
    assert ev_acked.exit_code == 0
    assert ev_acked.internal_write_notes == ()
    assert len(ev_acked.warnings_acknowledged) == 1
    assert len(ev_acked.triggered_warnings) == 1

    note_dir = tmp_path / "note_case"
    _write(
        note_dir / "inlist",
        """
        &controls
          relax_use_gold_tolerances = .false.
        /
        """,
    )
    _write(
        note_dir / "src" / "run_star_extras.f90",
        """
        subroutine extras_start_step(id, ierr)
          call star_relax_uniform_omega(id, 1, 0.2d0, 10, 1d0, ierr)
        end subroutine
        """,
    )
    wid_note = "CFG-INERT-001:controls.relax_use_gold_tolerances"
    rec_path = tmp_path / "note_rec.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(note_dir),
                "--strict-config",
                "--run-record",
                str(rec_path),
                "--quiet",
            ]
        )
        == 0
    )
    n_rec = _load_json(rec_path)
    assert [w["id"] for w in n_rec["internal_write_notes"]] == [wid_note]

    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(note_dir),
                "--strict-notes",
                "--quiet",
            ]
        )
        == 1
    )
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(note_dir),
                "--strict-notes",
                "--acknowledge",
                wid_note,
                "--quiet",
            ]
        )
        == 0
    )

    cfg_notes = _write(
        tmp_path / "strict_notes.toml",
        """
        schema = "spyres-config/1"
        mesa_release = "26.4.1"

        [policy]
        mode = "warn"
        strict_notes = true
        """,
    )
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(note_dir),
                "--config",
                str(cfg_notes),
                "--quiet",
            ]
        )
        == 1
    )
    capsys.readouterr()


def test_invalid_policy_configs_and_wildcards_fail_closed_with_cfg_policy_002(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing/malformed --config and invalid acknowledge tokens fail."""
    monkeypatch.delenv("MESA_DIR", raising=False)
    clean_dir = CORPUS_DIR / "clean_strict_pass"

    missing_cfg = tmp_path / "does_not_exist.toml"
    with pytest.raises(policy.PolicyConfigError):
        policy.load_policy_config(missing_cfg)
    assert (
        root_cli.main(
            ["map", "resolve", str(clean_dir), "--config", str(missing_cfg)]
        )
        == 1
    )
    capsys.readouterr()

    bad_configs = {
        "bad_toml": "[policy\nmode = 'strict'\n",
        "bad_mode": '[policy]\nmode = "ignore"\n',
        "unknown_key": '[policy]\nmode = "warn"\nbogus = true\n',
        "legacy_key": "[policy]\nstrict_internal_writes = true\n",
        "bad_ack_type": '[policy]\nacknowledge = "CFG-OVR-001:a.b"\n',
        "bad_bool": '[policy]\nstrict_notes = "yes"\n',
        "wildcard_star": '[policy]\nacknowledge = ["*"]\n',
        "wildcard_cfg": '[policy]\nacknowledge = ["CFG-*"]\n',
        "wildcard_rule": '[policy]\nacknowledge = ["CFG-OVR-*"]\n',
        "wildcard_subj": '[policy]\nacknowledge = ["CFG-OVR-002:*"]\n',
        "bare_class_prefix": '[policy]\nacknowledge = ["CFG-OVR"]\n',
        "empty_subj": '[policy]\nacknowledge = ["CFG-OVR-002:"]\n',
        "malformed_token": '[policy]\nacknowledge = ["NOT-A-RULE"]\n',
    }
    for name, body in bad_configs.items():
        cfg_file = _write(tmp_path / f"{name}.toml", body)
        with pytest.raises(
            (
                policy.PolicyConfigError,
                conflict_rules.AcknowledgementValidationError,
            )
        ):
            policy.load_policy_config(cfg_file)
        assert (
            root_cli.main(
                [
                    "map",
                    "resolve",
                    str(clean_dir),
                    "--config",
                    str(cfg_file),
                    "--json",
                ]
            )
            == 1
        )
        payload = json.loads(capsys.readouterr().out)
        assert payload["errors"][0]["id"] == "CFG-POLICY-002"


def test_policy_and_run_record_builder_run_without_rust_extension() -> None:
    """Policy evaluation and run-record builder work with _rust blocked."""
    cdir = str(CORPUS_DIR / "stale_ack")
    code = (
        "import sys; sys.modules['spyres._rust'] = None; "
        "from pathlib import Path; "
        "from spyres.migrate import "
        "build_run_record, resolve_case, resolve_effective_policy; "
        f"res = resolve_case(Path({cdir!r})); "
        "_cfg, ev = resolve_effective_policy(res); "
        "rec = build_run_record(res, ev); "
        "assert ev.exit_code == 1; "
        "assert rec['schema'] == 'spyres-run-record/1'; "
        "assert rec['stale_acknowledgements']"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=True,
    )
    assert proc.returncode == 0
