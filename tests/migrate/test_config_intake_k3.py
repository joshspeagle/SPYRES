# SPDX-License-Identifier: GPL-3.0-or-later
"""Driver converting all 106 manifest cases for the Rust K3 digest check."""

from __future__ import annotations

import hashlib
import json
import os
import pathlib
import subprocess
import tomllib

import pytest

from spyres.data import fetch
from spyres.migrate.convert import convert_case

REPO_ROOT: pathlib.Path = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_PATH: pathlib.Path = (
    REPO_ROOT / "benchmarks/history_harness/case_manifest.toml"
)
RUN_RECORD_KEYS: frozenset[str] = frozenset(
    {
        "config_digest_sha256",
        "errors",
        "inputs",
        "internal_write_notes",
        "mesa_release",
        "policy",
        "provenance",
        "runtime_overrides",
        "schema",
        "spyres_version",
        "stale_acknowledgements",
        "strict_numerics",
        "triggered_warnings",
        "warnings_acknowledged",
        "warnings_emitted",
    }
)
STATIC_KINDS: frozenset[str] = frozenset(
    {"MesaDefault", "InlistAssignment", "StageDefault"}
)
RUNTIME_KINDS: frozenset[str] = frozenset(
    {"StarJobAction", "ExplicitOverride", "ExtrasHook", "MesaInternalWrite"}
)


def _write_stub_config(src_toml: pathlib.Path, dst_toml: pathlib.Path) -> None:
    """Copy a converted TOML with an unmigrated Fortran extras stub block."""
    text = src_toml.read_text(encoding="utf-8")
    stub_block = (
        "\n[extras]\n"
        'language = "rust"\n'
        'status = "unported_fortran_stub"\n'
        'fortran_source = "src/run_extras.f90"\n'
        'detected_hooks = ["other_wind"]\n'
    )
    if "[extras]" in text:
        head, tail = text.split("[extras]", 1)
        lines = tail.splitlines(keepends=True)
        cut = 1
        while cut < len(lines) and not lines[cut].startswith("["):
            cut += 1
        text = head + stub_block.lstrip("\n") + "".join(lines[cut:])
    else:
        text = text + stub_block
    dst_toml.write_text(text, encoding="utf-8")


def _validate_run_records(
    live_out: pathlib.Path,
    suite: str,
    cfg_path: pathlib.Path,
) -> tuple[int, int]:
    """Check 15-key run_record.json payloads for both inlist and config runs."""
    in_rec = json.loads(
        (live_out / f"{suite}_inlist" / "run_record.json").read_text(
            encoding="utf-8"
        )
    )
    cfg_rec = json.loads(
        (live_out / f"{suite}_config" / "run_record.json").read_text(
            encoding="utf-8"
        )
    )
    assert set(in_rec.keys()) == RUN_RECORD_KEYS
    assert set(cfg_rec.keys()) == RUN_RECORD_KEYS
    assert len(cfg_rec["inputs"]) == 1
    inp = cfg_rec["inputs"][0]
    assert inp["kind"] == "spyres_config_v1"
    expected_sha = hashlib.sha256(cfg_path.read_bytes()).hexdigest()
    assert inp["sha256"] == expected_sha
    assert len(expected_sha) == 64

    kinds: list[str] = []
    for entry in cfg_rec["provenance"].values():
        for ev in entry["history"]:
            kinds.append(str(ev["kind"]))
    static_count = sum(1 for k in kinds if k in STATIC_KINDS)
    runtime_count = sum(1 for k in kinds if k in RUNTIME_KINDS)
    assert static_count > 0, f"{suite}: expected static load provenance events"
    assert runtime_count > 0, f"{suite}: expected runtime provenance events"
    return static_count, runtime_count


def _resolve_mesa_dir() -> pathlib.Path:
    """Resolve MESA_DIR or cached mesa_test_inputs; fail loudly if absent."""
    raw = os.environ.get("MESA_DIR", "").strip()
    candidate = (
        pathlib.Path(raw).expanduser().resolve()
        if raw
        else fetch.resolve_mesa_test_inputs_dir().resolve()
    )
    if not (candidate / "star" / "test_suite").is_dir():
        pytest.fail(f"MESA_DIR missing star/test_suite: {candidate}")
    return candidate


def test_k3_106_case_config_digest_matches_direct_inlist(
    tmp_path: pathlib.Path,
) -> None:
    """Convert all 106 manifest cases and run K3 digest + live 3-suite check."""
    mesa_dir = _resolve_mesa_dir()

    manifest = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))
    cases = manifest["cases"]
    assert len(cases) == 106

    cfg_root = tmp_path / "converted_k3"
    cfg_root.mkdir(parents=True, exist_ok=True)
    clean_by_suite: dict[str, list[tuple[str, pathlib.Path, pathlib.Path]]] = {
        "star": [],
        "binary": [],
        "astero": [],
    }
    for entry in cases:
        suite = str(entry["suite"])
        case_name = str(entry["case"])
        case_dir = mesa_dir / suite / "test_suite" / case_name
        res = convert_case(case_dir, mesa_dir=mesa_dir, repo_root=REPO_ROOT)
        dest = cfg_root / f"{suite}__{case_name}"
        dest.mkdir(parents=True, exist_ok=True)
        cfg_path = dest / "spyres.toml"
        cfg_path.write_text(res.config_toml, encoding="utf-8")
        if res.provenance_toml:
            (dest / "spyres.provenance.toml").write_text(
                res.provenance_toml, encoding="utf-8"
            )
        parsed = tomllib.loads(res.config_toml)
        if parsed.get("extras", {}).get("status") != "unported_fortran_stub":
            clean_by_suite[suite].append((case_name, case_dir, cfg_path))

    for suite in ("star", "binary", "astero"):
        assert clean_by_suite[suite], f"no clean non-stub {suite} case found"

    live_out = tmp_path / "live_k3"
    stub_dir = tmp_path / "stub_k3"
    stub_dir.mkdir(parents=True, exist_ok=True)
    picked: dict[str, tuple[str, pathlib.Path, pathlib.Path]] = {}
    env = dict(os.environ)
    env["SPYRES_K3_CONFIG_DIR"] = str(cfg_root)
    env["SPYRES_K3_LIVE_OUT_DIR"] = str(live_out)
    env["MESA_DIR"] = str(mesa_dir)
    for suite in ("star", "binary", "astero"):
        chosen = clean_by_suite[suite][0]
        picked[suite] = chosen
        _, case_dir, cfg_path = chosen
        stub_cfg = stub_dir / f"{suite}_stub.toml"
        _write_stub_config(cfg_path, stub_cfg)
        upper = suite.upper()
        env[f"SPYRES_K3_LIVE_{upper}_CASE_DIR"] = str(case_dir)
        env[f"SPYRES_K3_LIVE_{upper}_CONFIG"] = str(cfg_path)
        env[f"SPYRES_K3_LIVE_{upper}_STUB_CONFIG"] = str(stub_cfg)

    target_dir = os.environ.get("CARGO_TARGET_DIR")
    if target_dir:
        env["CARGO_TARGET_DIR"] = target_dir

    cmd = [
        "cargo",
        "run",
        "-p",
        "spyres-runner",
        "--example",
        "config_intake_k3",
        "--profile",
        "ci",
        "-j",
        "4",
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        env=env,
        check=False,
        capture_output=True,
        text=True,
    )
    for line in proc.stderr.splitlines():
        if "K3 digest summary:" in line or "K3 live " in line:
            print(line)
    assert proc.returncode == 0, (
        f"config_intake_k3 example failed (rc={proc.returncode}):\n"
        f"STDOUT:\n{proc.stdout}\nSTDERR:\n{proc.stderr}"
    )

    for suite in ("star", "binary", "astero"):
        case_name, _, cfg_path = picked[suite]
        static_n, runtime_n = _validate_run_records(live_out, suite, cfg_path)
        print(
            f"K3 run_record {suite} ({case_name}): "
            f"keys=15, static_events={static_n}, runtime_events={runtime_n}"
        )
