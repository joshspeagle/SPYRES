# SPDX-License-Identifier: GPL-3.0-or-later
"""Pure-Python tests for `spyres.testing.harness.run_record_gate` (#1815)."""

from __future__ import annotations

import hashlib
import json
import pathlib
import re
from typing import Any

import pytest

from spyres.testing.harness import run_record_gate, stage_resets

_SHA256_HEX_RE = re.compile(r"^[0-9a-f]{64}$")


def _canonical_digest(provenance: dict[str, Any]) -> str:
    raw = json.dumps(provenance, indent=2, sort_keys=True).encode("utf-8")
    return hashlib.sha256(raw).hexdigest()


def _make_finding(
    *,
    rule: str,
    severity: str,
    subject: str,
    stage: str = "stage_1",
    site_id: str | None = None,
    key: str | None = None,
    count: int | None = None,
    first_model: int | None = None,
    last_model: int | None = None,
) -> dict[str, Any]:
    details: dict[str, Any] = {}
    if site_id is not None:
        details["site_id"] = site_id
    if key is not None:
        details["key"] = key
    if count is not None:
        details["count"] = count
    if first_model is not None:
        details["first_model"] = first_model
    if last_model is not None:
        details["last_model"] = last_model
    fid = f"{rule}:{subject}"
    return {
        "acknowledged": False,
        "class": "runtime_write",
        "details": details,
        "id": fid,
        "message": f"synthetic {fid}",
        "rule": rule,
        "severity": severity,
        "sources": [
            {"file": "synthetic:test", "line": None, "namelist": "controls"}
        ],
        "stage": stage,
        "subject": subject,
    }


def _make_valid_record(
    suite: str = "star",
    case: str = "case_01",
    *,
    with_override: bool = False,
    internal_count: int = 0,
    stage: str = "stage_1",
) -> dict[str, Any]:
    provenance: dict[str, Any] = {}
    triggered: list[dict[str, Any]] = []
    overrides: list[dict[str, Any]] = []
    notes: list[dict[str, Any]] = []
    seq = 1

    if with_override:
        qkey = "controls.irradiation_flux"
        provenance[qkey] = {
            "effective_value": 1.0e8,
            "history": [
                {
                    "actor": "star_job:set_irradiation",
                    "file": "spyres:test",
                    "kind": "StarJobAction",
                    "line": None,
                    "model_number": 0,
                    "namelist": "controls",
                    "raw_token": "1e8",
                    "reason": "set_irradiation",
                    "seq": seq,
                    "stage_id": stage,
                    "value": 1.0e8,
                    "value_bits": "0x4197d78400000000",
                }
            ],
        }
        seq += 1
        ov = _make_finding(
            rule="CFG-RTW-001",
            severity="warn",
            subject=qkey,
            stage=stage,
        )
        triggered.append(ov)
        overrides.append(ov)

    if internal_count > 0:
        qkey = "controls.max_timestep"
        hist = [
            {
                "file": "star/private/evolve.f90:710",
                "kind": "MesaInternalWrite",
                "line": None,
                "model_number": idx + 1,
                "namelist": "controls",
                "raw_token": "1e7",
                "seq": seq + idx,
                "site_id": "evolve:relax_dt",
                "stage_id": stage,
                "value": 1.0e7,
                "value_bits": "0x416312d000000000",
            }
            for idx in range(internal_count)
        ]
        provenance[qkey] = {
            "effective_value": 1.0e7,
            "history": hist,
        }
        note = _make_finding(
            rule="CFG-RTW-003",
            severity="note",
            subject=f"{qkey}@evolve:relax_dt",
            stage=stage,
            site_id="evolve:relax_dt",
            key=qkey,
            count=internal_count,
            first_model=1,
            last_model=internal_count,
        )
        triggered.append(note)
        notes.append(note)

    return {
        "config_digest_sha256": _canonical_digest(provenance),
        "errors": [],
        "inputs": [
            {
                "kind": f"{suite}_case",
                "path": case,
                "stage": stage,
            }
        ],
        "internal_write_notes": notes,
        "mesa_release": "26.4.1",
        "policy": {
            "acknowledged_ids": [],
            "config_path": None,
            "mode": "warn",
            "strict_config": False,
            "strict_notes": False,
        },
        "provenance": provenance,
        "runtime_overrides": overrides,
        "schema": run_record_gate.RUN_RECORD_SCHEMA,
        "spyres_version": "0.2.0",
        "stale_acknowledgements": [],
        "strict_numerics": True,
        "triggered_warnings": list(triggered),
        "warnings_acknowledged": [],
        "warnings_emitted": list(triggered),
    }


def _write_case_record(
    shards_dir: pathlib.Path,
    shard_name: str,
    suite: str,
    case: str,
    payload: dict[str, Any],
) -> pathlib.Path:
    dest = shards_dir / shard_name / "logs" / suite / case / "run_record.json"
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    return dest


def _write_harness_table(
    path: pathlib.Path,
    cases: list[tuple[str, str]],
    *,
    missing_shards: list[int] | None = None,
    untested_cases: list[str] | None = None,
) -> None:
    payload = {
        "run": {
            "missing_shards": missing_shards or [],
            "untested_cases": untested_cases or [],
        },
        "cases": [
            {"suite": s, "case": c, "executed": True, "verdict": "pass"}
            for s, c in cases
        ],
    }
    path.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _build_106_cases() -> list[tuple[str, str]]:
    return (
        [("star", f"star_{i:02d}") for i in range(90)]
        + [("binary", f"bin_{i:02d}") for i in range(8)]
        + [("astero", f"ast_{i:02d}") for i in range(8)]
    )


def test_106_case_gate_passes_with_summary_counts(
    tmp_path: pathlib.Path,
) -> None:
    """All 106 valid records pass CLI with exact summary accounting."""
    shards_dir = tmp_path / "shards"
    cases = _build_106_cases()
    for idx, (suite, case) in enumerate(cases):
        shard_num = (idx % 16) + 1
        rec = _make_valid_record(
            suite,
            case,
            with_override=(idx % 10 == 0),
            internal_count=2 if idx % 5 == 0 else 0,
        )
        _write_case_record(
            shards_dir,
            f"campaign-history-harness-shard-{shard_num}-attempt-1",
            suite,
            case,
            rec,
        )
    table_path = tmp_path / "case_table.json"
    md_out = tmp_path / "run_record_gate.md"
    json_out = tmp_path / "run_record_gate.json"
    _write_harness_table(table_path, cases)

    rc = run_record_gate.main(
        [
            "--shards-dir",
            str(shards_dir),
            "--harness-json",
            str(table_path),
            "--require-all-measured",
            "--expected-cases",
            "106",
            "--markdown-out",
            str(md_out),
            "--json-out",
            str(json_out),
        ]
    )
    assert rc == 0
    out = json.loads(json_out.read_text(encoding="utf-8"))
    assert out["ok"] is True
    assert out["measured_cases"] == 106
    assert out["validated_cases"] == 106
    ps = out["provenance_summary"]
    assert ps["runtime_overrides"] == 11
    assert ps["internal_write_notes"] == 22
    assert ps["internal_write_events"] == 44
    assert ps["by_suite"]["star"]["cases"] == 90
    assert ps["by_suite"]["binary"]["cases"] == 8
    assert ps["by_suite"]["astero"]["cases"] == 8
    assert "Run-Record Gate: PASS" in md_out.read_text(encoding="utf-8")


def test_expected_cases_floor_fails_full_and_defers_partial(
    tmp_path: pathlib.Path,
) -> None:
    """Short full run fails --expected-cases; partial shard run defers it."""
    shards_dir = tmp_path / "shards"
    cases = _build_106_cases()[:105]
    for suite, case in cases:
        _write_case_record(
            shards_dir,
            "campaign-history-harness-shard-1-attempt-1",
            suite,
            case,
            _make_valid_record(suite, case),
        )
    full_table = tmp_path / "full.json"
    _write_harness_table(full_table, cases)
    res_full = run_record_gate.verify_run_record_gate(
        shards_dir, full_table, expected_cases=106
    )
    assert res_full.ok is False
    assert any("105" in err for err in res_full.expected_count_errors)

    partial_table = tmp_path / "partial.json"
    _write_harness_table(
        partial_table,
        cases,
        missing_shards=[16],
        untested_cases=["astero/ast_07"],
    )
    res_partial = run_record_gate.verify_run_record_gate(
        shards_dir, partial_table, expected_cases=106
    )
    assert res_partial.ok is True
    assert res_partial.partial_shards is True
    assert res_partial.validated_cases == 105


def test_missing_run_record_fails_gate(tmp_path: pathlib.Path) -> None:
    """Missing run_record.json for a measured case fails the gate."""
    shards_dir = tmp_path / "shards"
    _write_case_record(
        shards_dir,
        "train-canary-shard-1",
        "star",
        "present",
        _make_valid_record("star", "present"),
    )
    table = tmp_path / "case_table.json"
    _write_harness_table(table, [("star", "present"), ("star", "missing")])
    res = run_record_gate.verify_run_record_gate(
        shards_dir, table, require_all_measured=True
    )
    assert res.ok is False
    assert res.missing_records == ("star/missing: missing run_record.json",)


def test_bad_schema_digest_and_extra_keys_fail_validation() -> None:
    """Schema mismatch, bad SHA-256 digest, and wrong key count all fail."""
    rec = _make_valid_record()
    rec["schema"] = "spyres-run-record/99"
    rec["config_digest_sha256"] = "ABCDEF"
    rec["extra_key"] = 1
    errs, _stats = run_record_gate.validate_run_record(rec, label="star/bad")
    assert any("unexpected top-level key" in e for e in errs)
    assert any("expected schema" in e for e in errs)
    assert any("config_digest_sha256" in e for e in errs)

    missing_rec = _make_valid_record()
    del missing_rec["provenance"]
    errs2, _ = run_record_gate.validate_run_record(missing_rec)
    assert any("missing top-level key" in e for e in errs2)


def test_non_empty_errors_fails_validation() -> None:
    """Any non-empty errors entry fails run-record validation."""
    rec = _make_valid_record()
    rec["errors"] = ["boom"]
    errs, _ = run_record_gate.validate_run_record(rec, label="binary/err")
    assert any("contains 1 error(s)" in e for e in errs)


def test_inconsistent_provenance_and_warning_counts_fail_validation() -> None:
    """Tampered override, note count, or warning buckets fail consistency."""
    rec_ov = _make_valid_record(with_override=True)
    rec_ov["runtime_overrides"] = []
    errs_ov, _ = run_record_gate.validate_run_record(rec_ov)
    assert any("triggered CFG-RTW-001/002" in e for e in errs_ov)
    assert any("provenance override events" in e for e in errs_ov)

    rec_note = _make_valid_record(internal_count=3)
    rec_note["internal_write_notes"][0]["details"]["count"] = 2
    errs_note, _ = run_record_gate.validate_run_record(rec_note)
    assert any("provenance internal write events" in e for e in errs_note)

    rec_warn = _make_valid_record(with_override=True)
    rec_warn["warnings_emitted"] = []
    errs_warn, _ = run_record_gate.validate_run_record(rec_warn)
    assert any("triggered_warnings (1) !=" in e for e in errs_warn)

    rec_zero = _make_valid_record(internal_count=1)
    rec_zero["internal_write_notes"][0]["details"]["count"] = 0
    errs_zero, _ = run_record_gate.validate_run_record(rec_zero)
    assert any("must be a positive int" in e for e in errs_zero)

    rec_rule = _make_valid_record(with_override=True)
    rec_rule["runtime_overrides"][0]["rule"] = "CFG-BAD-999"
    errs_rule, _ = run_record_gate.validate_run_record(rec_rule)
    assert any("unexpected rule" in e for e in errs_rule)

    rec_sev = _make_valid_record(internal_count=1)
    rec_sev["internal_write_notes"][0]["severity"] = "warn"
    errs_sev, _ = run_record_gate.validate_run_record(rec_sev)
    assert any("expected 'note'" in e for e in errs_sev)


def test_attempt_2_retry_precedence_and_same_attempt_duplicate(
    tmp_path: pathlib.Path,
) -> None:
    """attempt-2 overrides attempt-1; equal-attempt duplicates fail."""
    shards_dir = tmp_path / "shards"
    bad_rec = _make_valid_record("star", "retried")
    bad_rec["schema"] = "bad"
    _write_case_record(
        shards_dir,
        "campaign-history-harness-shard-4-attempt-1",
        "star",
        "retried",
        bad_rec,
    )
    _write_case_record(
        shards_dir,
        "campaign-history-harness-shard-4-attempt-2",
        "star",
        "retried",
        _make_valid_record("star", "retried", with_override=True),
    )
    table = tmp_path / "case_table.json"
    _write_harness_table(table, [("star", "retried")])
    res = run_record_gate.verify_run_record_gate(shards_dir, table)
    assert res.ok is True
    assert res.retried_cases == ("star/retried (attempt-2)",)

    _write_case_record(
        shards_dir,
        "campaign-history-harness-shard-9-attempt-2",
        "star",
        "retried",
        _make_valid_record("star", "retried"),
    )
    res_dup = run_record_gate.verify_run_record_gate(shards_dir, table)
    assert res_dup.ok is False
    assert len(res_dup.duplicate_records) == 1


def _fixed_default(
    nl: str, key: str, sub: str | None
) -> stage_resets.DefaultValue:
    """A ``.defaults`` lookup that needs no MESA test inputs."""
    return stage_resets.DefaultValue(0.0, f"{nl}.defaults", 1)


def test_merge_stage_run_records_retags_stages_and_dedups_notes() -> None:
    """Multi-stage merge preserves 15 keys, re-tags stages, and recomputes."""
    stage1 = _make_valid_record(
        "star", "part_one", with_override=True, internal_count=2
    )
    dup_note = _make_finding(
        rule="CFG-RTW-003",
        severity="note",
        subject="controls.max_timestep@evolve:relax_dt",
        stage="stage_1",
        site_id="evolve:relax_dt",
        key="controls.max_timestep",
        count=1,
        first_model=3,
        last_model=3,
    )
    stage1["internal_write_notes"].append(dup_note)
    stage1["triggered_warnings"].append(dup_note)
    stage1["warnings_emitted"].append(dup_note)
    stage1["provenance"]["controls.max_timestep"]["history"].append(
        {
            "file": "star/private/evolve.f90:710",
            "kind": "MesaInternalWrite",
            "line": None,
            "model_number": 3,
            "namelist": "controls",
            "raw_token": "1e7",
            "seq": 4,
            "site_id": "evolve:relax_dt",
            "stage_id": "stage_1",
            "value": 1.0e7,
            "value_bits": "0x416312d000000000",
        }
    )
    stage1["stale_acknowledgements"] = ["CFG-RTW-002:old"]

    stage2 = _make_valid_record(
        "star", "part_two", with_override=False, internal_count=2
    )
    stage2["policy"]["mode"] = "strict"
    stage2["policy"]["strict_config"] = True
    stage2["policy"]["acknowledged_ids"] = ["CFG-RTW-001:controls.x"]
    stage2["stale_acknowledgements"] = ["CFG-RTW-002:old", "CFG-RTW-001:b"]

    merged = run_record_gate.merge_stage_run_records(
        [("part_01_inlist_a", stage1), ("part_02_inlist_b", stage2)],
        defaults_lookup=_fixed_default,
    )
    assert set(merged.keys()) == run_record_gate.RUN_RECORD_KEYS
    assert list(merged.keys()) == sorted(merged.keys())
    assert _SHA256_HEX_RE.match(merged["config_digest_sha256"])
    assert merged["config_digest_sha256"] == _canonical_digest(
        merged["provenance"]
    )
    assert [i["stage"] for i in merged["inputs"]] == ["stage_1", "stage_2"]
    assert [n["stage"] for n in merged["internal_write_notes"]] == [
        "stage_1",
        "stage_2",
    ]
    assert merged["internal_write_notes"][0]["details"]["count"] == 3
    assert merged["internal_write_notes"][0]["details"]["first_model"] == 1
    assert merged["internal_write_notes"][0]["details"]["last_model"] == 3
    assert merged["internal_write_notes"][1]["details"]["count"] == 2
    assert merged["policy"]["mode"] == "strict"
    assert merged["policy"]["strict_config"] is True
    assert merged["policy"]["acknowledged_ids"] == ["CFG-RTW-001:controls.x"]
    assert merged["stale_acknowledgements"] == [
        "CFG-RTW-001:b",
        "CFG-RTW-002:old",
    ]
    seqs = [
        ev["seq"]
        for entry in merged["provenance"].values()
        for ev in entry["history"]
    ]
    assert sorted(seqs) == list(range(1, len(seqs) + 1))

    errs, stats = run_record_gate.validate_run_record(merged, label="merged")
    assert errs == []
    assert stats["internal_write_events"] == 5

    stage1_err = _make_valid_record()
    stage1_err["errors"] = ["bad control", {"message": "fatal"}]
    merged_err = run_record_gate.merge_stage_run_records([("p1", stage1_err)])
    assert merged_err["errors"] == [
        "stage_1: bad control",
        {"message": "fatal", "stage": "stage_1"},
    ]

    with pytest.raises(ValueError, match="no stage run records"):
        run_record_gate.merge_stage_run_records([])


def _seed_clean_fake_crates(root: pathlib.Path) -> pathlib.Path:
    prov = root / "crates" / "spyres-schema" / "src" / "provenance.rs"
    prov.parent.mkdir(parents=True)
    prov.write_text(
        "pub struct FrozenControls<T> { inner: T }\n"
        "impl<T> Deref for FrozenControls<T> {\n"
        "    type Target = T;\n"
        "    fn deref(&self) -> &T { &self.inner }\n"
        "}\n"
        "impl<T> FrozenControls<T> {\n"
        "    pub fn apply_override(&mut self) {}\n"
        "    #[cfg(test)]\n"
        "    pub fn inner_mut_for_test(&mut self) -> &mut T {\n"
        "        &mut self.inner\n"
        "    }\n"
        "}\n"
        "// impl<T> DerefMut for FrozenControls<T> ignored in comment\n"
        'const NOTE: &str = "inner_mut_for_test()";\n'
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    fn t(f: &mut FrozenControls<i32>) {\n"
        "        *f.inner_mut_for_test() = 1;\n"
        "    }\n"
        "}\n",
        encoding="utf-8",
    )
    star_lib = root / "crates" / "spyres-star" / "src" / "lib.rs"
    star_lib.parent.mkdir(parents=True)
    star_lib.write_text("pub fn read_only() {}\n", encoding="utf-8")
    return star_lib


def test_live_repo_zero_unrecorded_writes_passes() -> None:
    """Real repository passes static FrozenControls write audit cleanly."""
    repo_root = pathlib.Path(__file__).resolve().parents[2]
    assert run_record_gate.check_zero_unrecorded_writes(repo_root) == []


def test_static_check_rejects_deref_mut(tmp_path: pathlib.Path) -> None:
    """Planted DerefMut impl on FrozenControls fails static audit."""
    star_lib = _seed_clean_fake_crates(tmp_path)
    star_lib.write_text(
        "impl<T> DerefMut for FrozenControls<T> {\n"
        "    fn deref_mut(&mut self) -> &mut T { unimplemented!() }\n"
        "}\n",
        encoding="utf-8",
    )
    viols = run_record_gate.check_zero_unrecorded_writes(tmp_path)
    assert any("DerefMut" in v for v in viols)


def test_static_check_rejects_inner_mut_for_test_leak(
    tmp_path: pathlib.Path,
) -> None:
    """Planted inner_mut_for_test call outside test code fails static audit."""
    star_lib = _seed_clean_fake_crates(tmp_path)
    star_lib.write_text(
        "pub fn bypass(f: &mut FrozenControls<i32>) {\n"
        "    *f.inner_mut_for_test() = 42;\n"
        "}\n",
        encoding="utf-8",
    )
    viols = run_record_gate.check_zero_unrecorded_writes(tmp_path)
    assert any("inner_mut_for_test" in v for v in viols)


def test_static_check_rejects_escaping_mut_accessor_and_external_impl(
    tmp_path: pathlib.Path,
) -> None:
    """Raw &mut controls accessor and external FrozenControls impl fail."""
    star_lib = _seed_clean_fake_crates(tmp_path)
    star_lib.write_text(
        "pub fn leak(&mut self) -> &mut StarControls { unimplemented!() }\n"
        "impl<T> FrozenControls<T> { pub fn backdoor(&mut self) {} }\n"
        "pub fn apply_override(&mut self) {}\n",
        encoding="utf-8",
    )
    viols = run_record_gate.check_zero_unrecorded_writes(tmp_path)
    assert any("raw &mut controls accessor" in v for v in viols)
    assert any("impl FrozenControls outside" in v for v in viols)
    assert any("mutator definition outside" in v for v in viols)


def test_static_check_rejects_missing_deref_impl(
    tmp_path: pathlib.Path,
) -> None:
    """Missing Deref impl in provenance.rs fails static audit."""
    _seed_clean_fake_crates(tmp_path)
    prov = tmp_path / "crates" / "spyres-schema" / "src" / "provenance.rs"
    prov.write_text("pub struct FrozenControls<T>(T);\n", encoding="utf-8")
    viols = run_record_gate.check_zero_unrecorded_writes(tmp_path)
    assert any("missing Deref impl" in v for v in viols)


def test_static_check_rejects_interior_mutability_in_control_structs(
    tmp_path: pathlib.Path,
) -> None:
    """Interior mutability in control structs and sub-structs fails audit."""
    _seed_clean_fake_crates(tmp_path)
    ctrl_mod = tmp_path / "crates" / "spyres-star" / "src" / "controls"
    ctrl_mod.mkdir(parents=True)
    ctrl_rs = ctrl_mod / "mod.rs"
    ctrl_rs.write_text(
        "pub struct StarControls {\n"
        "    pub mass: f64,\n"
        "    pub hidden: std::cell::Cell<bool>,\n"
        "    pub nested: SubCache,\n"
        "}\n"
        "pub struct SubCtrl {\n"
        "    pub flag: std::sync::atomic::AtomicBool,\n"
        "}\n"
        "// pub struct CommentedCtrl { pub x: RefCell<i32> }\n"
        'const DOC: &str = "Mutex<f64>";\n'
        "#[cfg(test)]\n"
        "pub struct TestOnlyCtrl { pub lock: std::sync::Mutex<u8> }\n",
        encoding="utf-8",
    )
    sub_rs = tmp_path / "crates" / "spyres-star" / "src" / "sub_cache.rs"
    sub_rs.write_text(
        "pub struct SubCache(std::sync::OnceLock<f64>);\n",
        encoding="utf-8",
    )
    viols = run_record_gate.check_zero_unrecorded_writes(tmp_path)
    assert any("StarControls" in v and "Cell" in v for v in viols)
    assert any("SubCtrl" in v and "AtomicBool" in v for v in viols)
    assert any("SubCache" in v and "OnceLock" in v for v in viols)
    assert not any("CommentedCtrl" in v for v in viols)
    assert not any("TestOnlyCtrl" in v for v in viols)
    assert not any("Mutex" in v for v in viols)


def test_static_check_allows_clean_control_struct(
    tmp_path: pathlib.Path,
) -> None:
    """Plain control structs and non-control runtime locks pass audit."""
    _seed_clean_fake_crates(tmp_path)
    ctrl_mod = tmp_path / "crates" / "spyres-star" / "src" / "controls"
    ctrl_mod.mkdir(parents=True)
    (ctrl_mod / "mod.rs").write_text(
        "pub struct StarControls {\n"
        "    pub mass: f64,\n"
        "    // Mentions Cell and RefCell in comment only.\n"
        "}\n"
        "#[cfg(test)]\n"
        "mod tests {\n"
        "    struct Scratch { lock: std::sync::RwLock<i32> }\n"
        "}\n",
        encoding="utf-8",
    )
    rt_rs = tmp_path / "crates" / "spyres-star" / "src" / "runtime_cache.rs"
    rt_rs.write_text(
        "pub struct TableCache { pub data: std::sync::Mutex<Vec<f64>> }\n",
        encoding="utf-8",
    )
    assert run_record_gate.check_zero_unrecorded_writes(tmp_path) == []


def test_static_check_rejects_public_frozen_constructors_outside_provenance(
    tmp_path: pathlib.Path,
) -> None:
    """Unapproved FrozenControls constructors, rebuilders, and returns fail."""
    star_lib = _seed_clean_fake_crates(tmp_path)
    star_lib.write_text(
        "pub fn rebuild(&mut self, c: i32) {\n"
        '    let _ = FrozenControls::freeze_default(c, "stage_1");\n'
        "}\n"
        "pub fn rebuild_initial(&mut self, c: i32) {\n"
        '    let _ = FrozenControls::freeze_initial(c, "s", "controls", "x");\n'
        "}\n"
        "pub fn wrap(c: i32) -> FrozenControls<i32> {\n"
        "    unimplemented!()\n"
        "}\n"
        "pub fn fresh_ok(c: i32) {\n"
        '    let _ = FrozenControls::freeze_initial(c, "s", "controls", "x");\n'
        "}\n"
        "pub fn restore_controls_snapshot(&mut self, c: i32) {\n"
        "    let _ = FrozenControls::restore_snapshot(\n"
        '        c, "s", "controls", "p"\n'
        "    );\n"
        "}\n"
        "pub fn old_helper(&mut self) { self.replace_controls_pre_freeze(); }\n"
        "fn private_helper(c: i32) {\n"
        "    let _ = FrozenControls::freeze(c, ());\n"
        "}\n"
        "fn private_default(c: i32) {\n"
        '    let _ = FrozenControls::freeze_default(c, "s");\n'
        "}\n"
        "#[cfg(test)]\n"
        "pub fn test_only(c: i32) -> FrozenControls<i32> {\n"
        '    FrozenControls::freeze_default(c, "test")\n'
        "}\n",
        encoding="utf-8",
    )
    viols = run_record_gate.check_zero_unrecorded_writes(tmp_path)
    assert any("freeze_default" in v and ":2:" in v for v in viols)
    assert any("freeze_default" in v and ":23:" in v for v in viols)
    assert any(
        "`rebuild_initial`" in v and "freeze_initial" in v for v in viols
    )
    assert any("`wrap`" in v and "returns FrozenControls" in v for v in viols)
    assert any("replace_controls_pre_freeze" in v for v in viols)
    assert not any("fresh_ok" in v for v in viols)
    assert not any("restore_controls_snapshot" in v for v in viols)
    assert not any("private_helper" in v for v in viols)
    assert not any("test_only" in v for v in viols)


def test_extras_block_validation_merge_and_rust_extras_gate(
    tmp_path: pathlib.Path,
) -> None:
    """Validate optional extras provenance, merge checks, and gate rules."""
    for block in (
        {"language": "rust", "handler": "examples_extras::star::rsp_BEP"},
        {"language": "python", "handler": "tests.case_extras.rsp_extras:X"},
        {"language": "none", "handler": None},
    ):
        rec = _make_valid_record()
        rec["extras"] = block
        errs, _ = run_record_gate.validate_run_record(rec, label="star/ok")
        assert errs == []

    bad_blocks: list[Any] = [
        "rust",
        {"language": "rust"},
        {"language": "rust", "handler": "a", "extra": 1},
        {"language": "julia", "handler": "j"},
        {"language": "none", "handler": "should_be_null"},
        {"language": "rust", "handler": None},
        {"language": "rust", "handler": "   "},
        {"language": "python", "handler": ""},
    ]
    for bad in bad_blocks:
        rec = _make_valid_record()
        rec["extras"] = bad
        errs, _ = run_record_gate.validate_run_record(rec, label="star/bad")
        assert errs, f"expected rejection for {bad!r}"

    # Merge preserves matching extras in sorted key order.
    s1 = _make_valid_record("star", "p1")
    s2 = _make_valid_record("star", "p2")
    s1["extras"] = {"language": "rust", "handler": "examples_extras::star::x"}
    s2["extras"] = {"language": "rust", "handler": "examples_extras::star::x"}
    merged = run_record_gate.merge_stage_run_records(
        [("p1", s1), ("p2", s2)], defaults_lookup=_fixed_default
    )
    assert merged["extras"] == s1["extras"]
    assert list(merged.keys()) == sorted(merged.keys())
    assert (
        set(merged.keys())
        == run_record_gate.RUN_RECORD_KEYS
        | run_record_gate.OPTIONAL_RUN_RECORD_KEYS
    )

    # Disagreeing or mixed presence across stages fails loudly.
    s2_diff = dict(
        s2, extras={"language": "rust", "handler": "examples_extras::star::y"}
    )
    with pytest.raises(ValueError, match="disagrees"):
        run_record_gate.merge_stage_run_records([("p1", s1), ("p2", s2_diff)])
    s2_miss = {k: v for k, v in s2.items() if k != "extras"}
    with pytest.raises(ValueError, match="omits 'extras'"):
        run_record_gate.merge_stage_run_records([("p1", s1), ("p2", s2_miss)])
    with pytest.raises(ValueError, match="sets 'extras'"):
        run_record_gate.merge_stage_run_records([("p1", s2_miss), ("p2", s1)])

    # Gate checks under run.rust_extras = True.
    shards = tmp_path / "shards"
    rr_missing = _make_valid_record("star", "no_extras")
    rr_python = _make_valid_record("star", "py_extras")
    rr_python["extras"] = {
        "language": "python",
        "handler": "tests.case_extras:Foo",
    }
    rr_mismatch = _make_valid_record("star", "mismatch")
    rr_mismatch["extras"] = {
        "language": "rust",
        "handler": "examples_extras::star::rsp_BEP",
    }
    rr_good = _make_valid_record("star", "good")
    rr_good["extras"] = {
        "language": "rust",
        "handler": "examples_extras::star::rsp_Cepheid",
    }
    for case_name, payload in (
        ("no_extras", rr_missing),
        ("py_extras", rr_python),
        ("mismatch", rr_mismatch),
        ("good", rr_good),
    ):
        _write_case_record(shards, "shard-1", "star", case_name, payload)

    table_path = tmp_path / "case_table.json"
    table_path.write_text(
        json.dumps(
            {
                "run": {
                    "rust_extras": True,
                    "missing_shards": [],
                    "untested_cases": [],
                },
                "cases": [
                    {"suite": "star", "case": "no_extras", "executed": True},
                    {"suite": "star", "case": "py_extras", "executed": True},
                    {
                        "suite": "star",
                        "case": "mismatch",
                        "executed": True,
                        "extras": {"language": "none", "handler": None},
                    },
                    {
                        "suite": "star",
                        "case": "good",
                        "executed": True,
                        "extras": {
                            "language": "rust",
                            "handler": "examples_extras::star::rsp_Cepheid",
                        },
                    },
                ],
            }
        ),
        encoding="utf-8",
    )
    res = run_record_gate.verify_run_record_gate(
        shards, table_path, require_all_measured=True
    )
    assert not res.ok
    assert res.validated_cases == 1
    joined = "\n".join(res.invalid_records)
    assert "star/no_extras: missing required 'extras'" in joined
    assert "star/py_extras: rust_extras run forbids" in joined
    assert "star/mismatch: run_record extras" in joined


def _prov_event(kind: str, value: Any, **extra: Any) -> dict[str, Any]:
    return {
        "file": "inlist",
        "kind": kind,
        "line": 1,
        "namelist": "controls",
        "raw_token": str(value),
        "seq": 1,
        "stage_id": "stage_1",
        "value": value,
        **extra,
    }


def _stage_record(prov: dict[str, list[dict[str, Any]]]) -> dict[str, Any]:
    rec = _make_valid_record("star", "part", with_override=False)
    rec["internal_write_notes"] = []
    rec["triggered_warnings"] = []
    rec["warnings_emitted"] = []
    rec["provenance"] = {
        key: {"effective_value": evs[-1]["value"], "history": evs}
        for key, evs in prov.items()
    }
    return rec


def test_merge_stage_run_records_resets_unloaded_controls_to_defaults() -> None:
    """A control written in stage k-1 and not loaded in stage k returns to
    its ``.defaults`` value, as each MESA ``do_one`` part re-reads the
    defaults before its inlist (#2234)."""
    defaults = {
        ("controls", "mesh_delta_coeff", None): 1.0,
        ("controls", "max_model_number", None): -1,
        ("controls", "x_ctrl", "2"): 0.0,
    }

    def lookup(
        nl: str, key: str, sub: str | None
    ) -> stage_resets.DefaultValue | None:
        val = defaults.get((nl, key, sub))
        if val is None:
            return None
        return stage_resets.DefaultValue(val, "controls.defaults", 7)

    stage1 = _stage_record(
        {
            "controls.max_model_number": [
                _prov_event("InlistAssignment", 1000),
                _prov_event(
                    "MesaInternalWrite",
                    1234,
                    model_number=3,
                    site_id="relax:max_model_number",
                ),
            ],
            "controls.mesh_delta_coeff": [_prov_event("InlistAssignment", 0.8)],
            "controls.x_ctrl(2)": [_prov_event("InlistAssignment", 5.0)],
        }
    )
    note = _make_finding(
        rule="CFG-RTW-003",
        severity="note",
        subject="controls.max_model_number@relax:max_model_number",
        site_id="relax:max_model_number",
        key="controls.max_model_number",
        count=1,
        first_model=3,
        last_model=3,
    )
    for field in (
        "internal_write_notes",
        "triggered_warnings",
        "warnings_emitted",
    ):
        stage1[field] = [note]
    stage2 = _stage_record(
        {"controls.max_model_number": [_prov_event("InlistAssignment", 5000)]}
    )
    stage3 = _stage_record(
        {"controls.max_model_number": [_prov_event("InlistAssignment", 6000)]}
    )
    merged = run_record_gate.merge_stage_run_records(
        [("p1", stage1), ("p2", stage2), ("p3", stage3)],
        defaults_lookup=lookup,
    )
    prov = merged["provenance"]
    assert prov["controls.max_model_number"]["effective_value"] == 6000
    assert prov["controls.mesh_delta_coeff"]["effective_value"] == 1.0
    assert prov["controls.x_ctrl(2)"]["effective_value"] == 0.0
    reset = prov["controls.mesh_delta_coeff"]["history"][-1]
    assert reset["kind"] == "MesaDefault"
    assert reset["stage_id"] == "stage_2"
    assert reset["actor"] == stage_resets.STAGE_RESET_ACTOR
    assert reset["value_bits"] == "0x3ff0000000000000"
    # Reset once, at stage 2; stage 3 resets only what stage 2 wrote.
    resets = sorted(
        (key, ev["stage_id"])
        for key, entry in prov.items()
        for ev in entry["history"]
        if ev.get("actor") == stage_resets.STAGE_RESET_ACTOR
    )
    assert resets == [
        ("controls.mesh_delta_coeff", "stage_2"),
        ("controls.x_ctrl(2)", "stage_2"),
    ]
    assert merged["errors"] == []
    errs, _ = run_record_gate.validate_run_record(merged, label="merged")
    assert errs == []

    # A reset with no known default is an error, not a silent stale value.
    merged_err = run_record_gate.merge_stage_run_records(
        [("p1", stage1), ("p2", stage2)],
        defaults_lookup=lambda nl, key, sub: None,
    )
    assert [e["id"] for e in merged_err["errors"]] == [
        "CFG-ERR-PROV-001:controls.mesh_delta_coeff",
        "CFG-ERR-PROV-001:controls.x_ctrl(2)",
    ]


def test_merge_skips_engine_state_and_floats_int_defaults() -> None:
    """A key a stage only writes while running with no ``.defaults`` entry
    is engine state outside the namelists (``s% do_burn``) and is not reset;
    an integer default literal of a real control is recorded as a float."""

    def lookup(
        nl: str, key: str, sub: str | None
    ) -> stage_resets.DefaultValue | None:
        if key == "dxdt_nuc_factor":
            return stage_resets.DefaultValue(1, "controls.defaults", 9)
        return None

    stage1 = _stage_record(
        {
            "controls.do_burn": [
                _prov_event("MesaInternalWrite", False, model_number=1)
            ],
            "controls.dxdt_nuc_factor": [_prov_event("InlistAssignment", 0.5)],
        }
    )
    stage2 = _stage_record({})
    merged = run_record_gate.merge_stage_run_records(
        [("p1", stage1), ("p2", stage2)], defaults_lookup=lookup
    )
    assert merged["errors"] == []
    prov = merged["provenance"]
    assert prov["controls.do_burn"]["effective_value"] is False
    dxdt = prov["controls.dxdt_nuc_factor"]
    assert dxdt["effective_value"] == 1.0
    assert isinstance(dxdt["effective_value"], float)
    assert dxdt["history"][-1]["value_bits"] == "0x3ff0000000000000"


def test_merge_treats_x_and_x1_of_an_array_as_one_slot() -> None:
    """A stage that writes ``x`` and a later one that writes ``x(1)`` of an
    array control write one slot: no reset, one key (#2234)."""

    def lookup(
        nl: str, key: str, sub: str | None
    ) -> stage_resets.DefaultValue | None:
        if key == "required_termination_code_string":
            return stage_resets.DefaultValue(
                "", "star_job.defaults", 250, array_slot="1"
            )
        return None

    def rec(key: str, value: str) -> dict[str, Any]:
        ev = _prov_event("InlistAssignment", value, namelist="star_job")
        return _stage_record({f"star_job.{key}": [ev]})

    merged = run_record_gate.merge_stage_run_records(
        [
            ("p1", rec("required_termination_code_string", "max_age")),
            ("p2", rec("required_termination_code_string(1)", "xa_lim")),
        ],
        defaults_lookup=lookup,
    )
    prov = merged["provenance"]
    key = "star_job.required_termination_code_string(1)"
    assert [k for k in prov if "termination" in k] == [key]
    assert [ev["value"] for ev in prov[key]["history"]] == ["max_age", "xa_lim"]
    assert prov[key]["effective_value"] == "xa_lim"
    assert merged["errors"] == []
