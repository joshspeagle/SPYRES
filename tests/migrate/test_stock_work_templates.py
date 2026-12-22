# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for stock MESA 26.4.1 work template oracles and CI wiring (#2005)."""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import pathlib
import re
import subprocess
import sys
import tomllib
import types

import pytest
import yaml

from spyres.data import fetch
from spyres.migrate import convert
from spyres.testing.harness import run_record_gate

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
ORACLE_DIR = REPO_ROOT / "benchmarks" / "fortran_mesa" / "stock_work_oracles"
MANIFEST_PATH = ORACLE_DIR / "mesa_26_4_1_stock_work_manifest.tsv"
RECIPE_PATH = (
    REPO_ROOT
    / "benchmarks"
    / "fortran_mesa"
    / "recipes"
    / "stock_work_oracles.toml"
)
PROV_KEYS = frozenset(
    {"compiler", "build", "MESA_SDK_version", "math_backend", "date"}
)


def _expected_committed() -> set[tuple[str, str]]:
    out: set[tuple[str, str]] = set()
    for scen in ("star_work", "binary_work_1000", "astero_work"):
        sdir = ORACLE_DIR / scen
        for p in sdir.rglob("*"):
            if p.is_file() and p.name != "run_record.json":
                out.add((scen, p.relative_to(sdir).as_posix()))
    return out


EXPECTED_COMMITTED = _expected_committed()
EXPECTED_RUN_RECORDS = {
    "star_work/run_record.json",
    "binary_work_1000/run_record.json",
    "astero_work/run_record.json",
}
_HOST_PATH_RE = re.compile(r"/(?:home|tmp|mnt|Users)/")


def _load_script(name: str, relpath: str) -> types.ModuleType:
    path = REPO_ROOT / relpath
    spec = importlib.util.spec_from_file_location(name, path)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _masked_table_bytes(raw: bytes) -> bytes:
    lines = raw.splitlines(keepends=True)
    if len(lines) < 3:
        return raw
    hdr_cols = lines[1].decode("utf-8").split()
    hdr_vals = lines[2].decode("utf-8").split()
    if len(hdr_cols) != len(hdr_vals):
        return raw
    text = lines[2].decode("utf-8")
    out: list[str] = []
    pos = 0
    for col, val in zip(hdr_cols, hdr_vals, strict=True):
        idx = text.find(val, pos)
        if idx < 0:
            return raw
        out.append(text[pos:idx])
        out.append("<PROVENANCE>" if col in PROV_KEYS else val)
        pos = idx + len(val)
    out.append(text[pos:])
    lines[2] = "".join(out).encode("utf-8")
    return b"".join(lines)


def _is_mesa_table(name: str) -> bool:
    return name in ("history.data", "binary_history.data") or (
        name.startswith("profile") and name.endswith(".data")
    )


def _parse_manifest() -> tuple[dict[str, str], list[dict[str, str]]]:
    headers: dict[str, str] = {}
    rows: list[dict[str, str]] = []
    for line in MANIFEST_PATH.read_text(encoding="utf-8").splitlines():
        if line.startswith("# "):
            body = line[2:]
            if "\t" in body:
                continue
            key, sep, val = body.partition(": ")
            if sep:
                headers[key] = val
        elif line.strip():
            scen, rel, committed, size_s, sha, msha = line.split("\t")
            rows.append(
                {
                    "scenario": scen,
                    "relpath": rel,
                    "committed": committed,
                    "size_bytes": size_s,
                    "sha256": sha,
                    "masked_sha256": msha,
                }
            )
    return headers, rows


def test_stock_work_manifest_headers_and_checksums() -> None:
    """Manifest records provenance, cap note, and exact SHA-256 digests."""
    headers, rows = _parse_manifest()
    assert headers["mesa_version"] == "r26.4.1"
    assert headers["compiler"] == "gfortran 15.2.0"
    assert headers["sdk_version"] == "x86_64-linux-26.6.1"
    assert headers["math_backend"] == "CRMATH"
    assert headers["omp_num_threads"] == "1"
    assert headers["recipe"] == (
        "benchmarks/fortran_mesa/recipes/stock_work_oracles.toml"
    )
    assert headers["cap_note_binary_work_1000"] == (
        "capped at 1000 binary models: stock template sets no termination"
    )
    assert "star_work steps=207" in headers["status_notes"]
    assert "binary_work_1000 steps=1000" in headers["status_notes"]
    assert "astero_work steps=676" in headers["status_notes"]

    committed = {
        (r["scenario"], r["relpath"]) for r in rows if r["committed"] == "yes"
    }
    uncommitted = [r for r in rows if r["committed"] == "no"]
    assert committed == EXPECTED_COMMITTED
    assert len(committed) == 109
    assert len(uncommitted) == 0

    for row in rows:
        if row["committed"] != "yes":
            continue
        path = ORACLE_DIR / row["scenario"] / row["relpath"]
        assert path.is_file(), path
        raw = path.read_bytes()
        assert str(len(raw)) == row["size_bytes"], path
        assert hashlib.sha256(raw).hexdigest() == row["sha256"], path
        expected_msha = (
            hashlib.sha256(_masked_table_bytes(raw)).hexdigest()
            if _is_mesa_table(path.name)
            else row["sha256"]
        )
        assert expected_msha == row["masked_sha256"], path


def test_stock_work_oracle_files_not_ignored_and_listed() -> None:
    """Gitignore negations expose all stock work LOGS and reference files."""
    expected_rels = {
        "benchmarks/fortran_mesa/stock_work_oracles/README.md",
        "benchmarks/fortran_mesa/stock_work_oracles/comparison_summary.json",
        "benchmarks/fortran_mesa/stock_work_oracles/run_stock_work_oracles.sh",
        "benchmarks/fortran_mesa/stock_work_oracles/"
        "mesa_26_4_1_stock_work_manifest.tsv",
        *(
            f"benchmarks/fortran_mesa/stock_work_oracles/{rel}"
            for rel in EXPECTED_RUN_RECORDS
        ),
        *(
            f"benchmarks/fortran_mesa/stock_work_oracles/{scen}/{rel}"
            for scen, rel in EXPECTED_COMMITTED
        ),
    }
    proc = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
            "benchmarks/fortran_mesa/stock_work_oracles",
        ],
        capture_output=True,
        text=True,
        check=True,
    )
    listed = {line for line in proc.stdout.splitlines() if line.strip()}
    assert listed == expected_rels

    ign = subprocess.run(
        [
            "git",
            "-C",
            str(REPO_ROOT),
            "check-ignore",
            *sorted(expected_rels),
        ],
        capture_output=True,
        text=True,
        check=False,
    )
    assert ign.returncode == 1, ign.stdout


def test_stock_work_recipe_matches_manifest_outputs() -> None:
    """Declarative recipe lists every committed oracle output file."""
    recipe = tomllib.loads(RECIPE_PATH.read_text(encoding="utf-8"))["recipe"]
    assert recipe["id"] == "stock_work_oracles"
    assert recipe["modules"] == ["star", "binary", "astero"]
    expected_outputs = sorted(
        [
            "benchmarks/fortran_mesa/stock_work_oracles/"
            "mesa_26_4_1_stock_work_manifest.tsv",
            *(
                f"benchmarks/fortran_mesa/stock_work_oracles/{scen}/{rel}"
                for scen, rel in EXPECTED_COMMITTED
            ),
        ]
    )
    assert sorted(recipe["outputs"]) == expected_outputs


def test_stock_work_comparison_summary_and_run_records() -> None:
    """Comparison summary and redacted run records pass gate with no paths."""
    summary_path = ORACLE_DIR / "comparison_summary.json"
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    assert summary["schema"] == "spyres-stock-work-comparison/1"
    assert summary["numerics_mode"] == "strict"
    assert "Single-machine" in summary["timing_note"]

    expected = {
        "star_work": (207, False, "Lnuc_div_L_zams_limit", 13),
        "binary_work_1000": (1000, True, "max_model_number", 64),
        "astero_work": (676, False, "term=limit_num_chi2_too_big", 32),
    }
    for scen, (steps, capped, term_tok, total_files) in expected.items():
        entry = summary["scenarios"][scen]
        assert entry["steps"] == steps
        assert entry["capped"] is capped
        assert term_tok in entry["spyres_termination"]
        comp = entry["comparison"]
        assert comp["status"] == "ok"
        assert comp["identical_files"] == total_files
        assert comp["total_ref_files"] == total_files
        assert len(comp["compared_files"]) == total_files
        assert {c["relpath"] for c in comp["compared_files"]} == {
            rel for s, rel in EXPECTED_COMMITTED if s == scen
        }
        assert len(comp["excluded_files"]) >= 1
        assert entry["extras"] == {"handler": None, "language": "none"}
        rec_path = ORACLE_DIR / entry["run_record_file"]
        rec_text = rec_path.read_text(encoding="utf-8")
        assert _HOST_PATH_RE.search(rec_text) is None, rec_path
        rec_payload = json.loads(rec_text)
        errs, stats = run_record_gate.validate_run_record(
            rec_payload, label=scen
        )
        assert errs == [], errs
        assert stats == entry["run_record_gate"]["stats"]
        assert entry["run_record_gate"]["errors"] == []

    bin_entry = summary["scenarios"]["binary_work_1000"]
    assert bin_entry["cap_note"] == (
        "capped at 1000 binary models: stock template sets no termination"
    )
    ast_entry = summary["scenarios"]["astero_work"]
    assert ast_entry["best_model"] == 620
    assert ast_entry["best_chi2_spectro"] == 0.7745880264

    for rel in (
        "README.md",
        "comparison_summary.json",
        "mesa_26_4_1_stock_work_manifest.tsv",
        "run_stock_work_oracles.sh",
    ):
        txt = (ORACLE_DIR / rel).read_text(encoding="utf-8")
        assert _HOST_PATH_RE.search(txt) is None, rel


def test_case_run_inputs_and_workflow_support_stock_work_only() -> None:
    """``case-run.yml`` accepts stock work only with ``spyres_run=true``."""
    cri = _load_script("case_run_inputs_k5", "scripts/ci/case_run_inputs.py")
    manifest = cri.manifest_keys(REPO_ROOT)
    for key in (("star", "work"), ("binary", "work"), ("astero", "work")):
        assert key not in manifest

    out = cri.plan(
        {
            "CASES": "star/work binary/work astero/work",
            "MODE": "harness",
            "WINDOW": "",
            "TIMEOUT_SEC": "",
            "MAX_RSS_GB": "5.5",
            "SPYRES_RUN": "true",
        },
        REPO_ROOT,
    )
    assert out["spyres_run"] == "true"
    assert out["stock_work_only"] == "true"
    rows = json.loads(out["matrix"])["include"]
    assert [(r["suite"], r["case"]) for r in rows] == [
        ("star", "work"),
        ("binary", "work"),
        ("astero", "work"),
    ]
    assert [r["timeout_sec"] for r in rows] == [600, 3600, 1800]

    for bad_env in (
        {
            "CASES": "star/work",
            "MODE": "harness",
            "WINDOW": "",
            "TIMEOUT_SEC": "",
            "MAX_RSS_GB": "5.5",
            "SPYRES_RUN": "false",
        },
        {
            "CASES": "star/work",
            "MODE": "trace",
            "WINDOW": "",
            "TIMEOUT_SEC": "",
            "MAX_RSS_GB": "5.5",
            "SPYRES_RUN": "true",
        },
        {
            "CASES": "star/work star/1.3M_ms_high_Z",
            "MODE": "harness",
            "WINDOW": "",
            "TIMEOUT_SEC": "",
            "MAX_RSS_GB": "5.5",
            "SPYRES_RUN": "true",
        },
        {
            "CASES": "star/work",
            "MODE": "harness",
            "WINDOW": "",
            "TIMEOUT_SEC": "",
            "MAX_RSS_GB": "5.5",
            "SPYRES_RUN": "true",
            "ARTIFACTS_RUN_ID": "12345",
        },
    ):
        with pytest.raises(cri.InputError):
            cri.plan(bad_env, REPO_ROOT)

    wf_path = REPO_ROOT / ".github" / "workflows" / "case-run.yml"
    wf = yaml.safe_load(wf_path.read_text(encoding="utf-8"))
    plan_outputs = wf["jobs"]["plan"]["outputs"]
    assert (
        plan_outputs["stock_work_only"]
        == "${{ steps.plan.outputs.stock_work_only }}"
    )
    bundle_step = next(
        s
        for s in wf["jobs"]["case"]["steps"]
        if s.get("name") == "Fetch the on-demand data bundles of the case"
    )
    assert bundle_step["if"] == "needs.plan.outputs.stock_work_only != 'true'"


def test_stock_work_comparator_masks_provenance_and_catches_drift(
    tmp_path: pathlib.Path,
) -> None:
    """Comparator allows header provenance differences and fails on drift."""
    cri = _load_script("case_run_inputs_k5b", "scripts/ci/case_run_inputs.py")
    chk = _load_script(
        "check_spyres_run_case_k5", "scripts/ci/check_spyres_run_case.py"
    )

    bin_ref = ORACLE_DIR / "binary_work_1000"
    bin_run = tmp_path / "bin_ok"
    for p in bin_ref.rglob("*"):
        if not p.is_file() or p.name == "run_record.json":
            continue
        dst = bin_run / p.relative_to(bin_ref)
        dst.parent.mkdir(parents=True, exist_ok=True)
        if p.name == "binary_history.data":
            lines = p.read_text(encoding="utf-8").splitlines()
            lines[0] = lines[0] + "   9"
            lines[1] = lines[1].replace("date", "math_backend   date")
            lines[2] = lines[2].replace('"20261222"', '"strict"   "20261223"')
            dst.write_text("\n".join(lines) + "\n", encoding="utf-8")
        else:
            dst.write_bytes(p.read_bytes())

    spec_bin = chk.STOCK_WORK_SPECS[("binary", "work")]
    ok_res = chk.compare_stock_work_outputs(
        bin_ref, bin_run, spec_bin, repo_root=REPO_ROOT
    )
    assert ok_res["status"] == "ok", ok_res
    assert ok_res["total_ref_files"] == 64
    assert len(ok_res["compared_files"]) == 64

    bad_bh = bin_run / "binary_history.data"
    body = bad_bh.read_text(encoding="utf-8").splitlines()
    body[-1] = body[-1].replace("1", "9", 1)
    bad_bh.write_text("\n".join(body) + "\n", encoding="utf-8")
    bad_res = chk.compare_stock_work_outputs(
        bin_ref, bin_run, spec_bin, repo_root=REPO_ROOT
    )
    assert bad_res["status"] == "mismatch"
    assert bad_res["differing_files"] == 1

    # Restore binary_history and corrupt a photo byte outside masks.
    bad_bh.write_bytes((bin_ref / "binary_history.data").read_bytes())
    b_photo = bin_run / "photos" / "b_1000"
    b_bytes = bytearray(b_photo.read_bytes())
    b_bytes[36] ^= 0x01
    b_photo.write_bytes(bytes(b_bytes))
    bad_photo_res = chk.compare_stock_work_outputs(
        bin_ref, bin_run, spec_bin, repo_root=REPO_ROOT
    )
    assert bad_photo_res["status"] == "mismatch"
    assert bad_photo_res["differing"][0]["file"] == "photos/b_1000"

    ast_ref = ORACLE_DIR / "astero_work"
    ast_run = tmp_path / "ast_missing_track"
    for p in ast_ref.rglob("*"):
        if p.is_file() and p.name != "run_record.json":
            dst = ast_run / p.relative_to(ast_ref)
            dst.parent.mkdir(parents=True, exist_ok=True)
            dst.write_bytes(p.read_bytes())
    spec_ast = chk.STOCK_WORK_SPECS[("astero", "work")]
    miss_res = chk.compare_stock_work_outputs(
        ast_ref, ast_run, spec_ast, repo_root=REPO_ROOT
    )
    assert miss_res["status"] == "mismatch"
    assert "tracks/sample_0001_history.data" in miss_res["missing"]

    track = ast_run / "tracks" / "sample_0001_history.data"
    track.parent.mkdir(parents=True, exist_ok=True)
    track.write_bytes((ast_run / "LOGS" / "history.data").read_bytes())
    ast_ok = chk.compare_stock_work_outputs(
        ast_ref, ast_run, spec_ast, repo_root=REPO_ROOT
    )
    assert ast_ok["status"] == "ok", ast_ok
    assert ast_ok["total_ref_files"] == 32

    table_path = tmp_path / "case_table.json"
    table_path.write_text(
        json.dumps(
            {
                "cases": [
                    {
                        "suite": "astero",
                        "case": "work",
                        "verdict": "pass",
                        "steps": 676,
                        "steps_pair": "676/676",
                        "artifacts_comparison": ast_ok,
                    }
                ]
            }
        ),
        encoding="utf-8",
    )
    verdict_ok, lines = cri.check_verdict(table_path, allow_history_only=False)
    assert verdict_ok is True
    assert "astero/work: verdict=pass | steps=676/676" in lines[0]


@pytest.mark.parametrize("suite", ["star", "binary", "astero"])
def test_stock_work_templates_convert_with_zero_unclassified(
    suite: str,
) -> None:
    """All three stock MESA 26.4.1 work templates convert cleanly."""
    raw = os.environ.get("MESA_DIR", "").strip()
    mesa_dir = (
        pathlib.Path(raw).expanduser().resolve()
        if raw
        else fetch.resolve_mesa_test_inputs_dir().resolve()
    )
    work_dir = mesa_dir / suite / "work"
    assert work_dir.is_dir(), f"MESA root missing {suite}/work: {mesa_dir}"
    res = convert.convert_case(
        work_dir,
        mesa_dir=mesa_dir,
        suite=suite,
        repo_root=REPO_ROOT,
        validate=True,
    )
    assert res.unclassified_count == 0
    assert not res.extras_refusals
    assert not res.validation_errors
    assert res.parsed_config["extras"] == {"language": "none"}
