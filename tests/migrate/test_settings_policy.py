# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for settings-contract policy flags, acknowledge, and run records."""

from __future__ import annotations

import json
import subprocess
import sys
import textwrap
from pathlib import Path
from typing import Any

import pytest

from spyres import cli as root_cli
from spyres.migrate import conflict_rules, policy, resolver

REPO_ROOT = Path(__file__).resolve().parents[2]
CORPUS_DIR = REPO_ROOT / "tests" / "fixtures" / "settings_conflict_corpus"


def _write(path: Path, text: str) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(textwrap.dedent(text).lstrip(), encoding="utf-8")
    return path


def _load_json(path: Path) -> dict[str, Any]:
    data = json.loads(path.read_text(encoding="utf-8"))
    assert isinstance(data, dict)
    return data


def test_corpus_clean_and_stale_ack_policies(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify V2-S2 clean_strict_pass and stale_ack corpus policy behavior."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # clean_strict_pass exits 0 and writes an empty warning record.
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
    assert clean_rec["policy"]["mode"] == "strict"
    assert clean_rec["policy"]["strict_config"] is True
    assert clean_rec["triggered_warnings"] == []
    assert clean_rec["warnings_emitted"] == []
    assert clean_rec["warnings_acknowledged"] == []
    assert clean_rec["acknowledged_warnings"] == []
    assert clean_rec["stale_acknowledgements"] == []

    # stale_ack fails under its strict workspace spyres.toml via CFG-POLICY-001.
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
    assert {w["rule"] for w in stale_rec["warnings_emitted"]} == {
        "CFG-POLICY-001"
    }
    assert {w["rule"] for w in stale_rec["triggered_warnings"]} == {
        "CFG-POLICY-001"
    }
    assert stale_rec["warnings_acknowledged"] == []

    # Explicit --config with mode = "warn" overrides strict workspace policy.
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
    assert {w["rule"] for w in warn_rec["warnings_emitted"]} == {
        "CFG-POLICY-001"
    }
    capsys.readouterr()


def test_partial_and_full_acknowledge_preserve_full_disclosure(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify partial/full acknowledge and triggered+acknowledged records."""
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

    # Default warn mode exits 0 and emits both warnings.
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

    # Partial acknowledgement still fails --strict-config while disclosing both.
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
    assert {w["id"] for w in p_rec["triggered_warnings"]} == {wid_co, wid_zb}
    assert {w["id"] for w in p_rec["warnings_emitted"]} == {wid_zb}
    assert {w["id"] for w in p_rec["warnings_acknowledged"]} == {wid_co}
    assert p_rec["acknowledged_warnings"] == p_rec["warnings_acknowledged"]
    trig_by_id = {w["id"]: w for w in p_rec["triggered_warnings"]}
    assert trig_by_id[wid_co]["acknowledged"] is True
    assert trig_by_id[wid_zb]["acknowledged"] is False

    # Adding the second ID via CLI --acknowledge clears --strict-config.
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
    assert f_rec["acknowledged_warnings"] == f_rec["warnings_acknowledged"]
    capsys.readouterr()


def test_corpus_warn_and_error_cases_under_strict_and_ack(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify V2-S2 warn vs error corpus entries cannot bypass error tier."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # CFG-INCON-001 (warn): 0 default, 1 strict, 0 when acknowledged.
    incon1_dir = CORPUS_DIR / "cfg_incon_001_initial_z_vs_zbase"
    wid_incon1 = "CFG-INCON-001:controls.initial_z+kap.Zbase"
    assert root_cli.main(["map", "resolve", str(incon1_dir), "--quiet"]) == 0
    assert (
        root_cli.main(
            ["map", "resolve", str(incon1_dir), "--strict-config", "--quiet"]
        )
        == 1
    )
    rec_i1 = tmp_path / "incon1_ack.json"
    assert (
        root_cli.main(
            [
                "map",
                "resolve",
                str(incon1_dir),
                "--strict-config",
                "--acknowledge",
                wid_incon1,
                "--run-record",
                str(rec_i1),
                "--quiet",
            ]
        )
        == 0
    )
    i1_data = _load_json(rec_i1)
    assert {w["id"] for w in i1_data["acknowledged_warnings"]} == {wid_incon1}
    assert {w["id"] for w in i1_data["triggered_warnings"]} == {wid_incon1}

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
    assert err_data["acknowledged_warnings"] == []
    emitted_ids = {w["id"] for w in err_data["warnings_emitted"]}
    assert wid_err in emitted_ids
    assert f"CFG-POLICY-001:{wid_err}" in emitted_ids
    assert err_data["stale_acknowledgements"] == [wid_err]
    capsys.readouterr()


def test_note_severity_and_strict_internal_writes(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Notes pass --strict-config and fail --strict-internal-writes."""
    monkeypatch.delenv("MESA_DIR", raising=False)

    # Unit check using CFG-RTW-003 (severity='note').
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
        [note_warn], strict_config=True, strict_internal_writes=False
    )
    assert ev_strict.exit_code == 0
    assert len(ev_strict.internal_write_notes) == 1
    assert ev_strict.blocking_warnings == ()

    ev_notes = policy.evaluate_resolution_policy(
        [note_warn], strict_config=False, strict_internal_writes=True
    )
    assert ev_notes.exit_code == 1
    assert len(ev_notes.blocking_warnings) == 1

    ev_acked = policy.evaluate_resolution_policy(
        [note_warn],
        strict_config=True,
        strict_internal_writes=True,
        acknowledged=[note_warn.warning_id],
    )
    assert ev_acked.exit_code == 0
    assert ev_acked.internal_write_notes == ()
    assert len(ev_acked.warnings_acknowledged) == 1
    assert len(ev_acked.triggered_warnings) == 1

    # CLI check using note-demoted relax_use_gold_tolerances case.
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
                "--strict-internal-writes",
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
                "--strict-internal-writes",
                "--acknowledge",
                wid_note,
                "--quiet",
            ]
        )
        == 0
    )

    # strict_notes = true inside spyres.toml also enforces notes.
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


def test_invalid_policy_configs_and_acknowledge_patterns(
    tmp_path: Path,
    capsys: pytest.CaptureFixture[str],
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Missing/malformed --config and invalid acknowledge patterns fail."""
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
        "bad_ack_type": '[policy]\nacknowledge = "CFG-OVR-001:a.b"\n',
        "bad_bool": '[policy]\nstrict_notes = "yes"\n',
        "wildcard_ack": '[policy]\nacknowledge = ["CFG-*"]\n',
        "bare_rule_ack": '[policy]\nacknowledge = ["CFG-OVR-002"]\n',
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


def test_policy_module_runs_pure_python_without_rust() -> None:
    """Verify policy and run-record builder run with spyres._rust blocked."""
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
