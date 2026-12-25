# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for full-chain bundles and harness ``--full-stages`` (#2210)."""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import pathlib
import sys
import tarfile
from typing import Any

import pytest

from spyres.testing.harness import (
    _case_verdict,
    _trace_types,
    case_manifest,
)
from spyres.testing.harness.cli import harness as cli_harness

REPO = pathlib.Path(__file__).resolve().parents[2]


def _load_builder() -> Any:
    script = REPO / "scripts" / "data" / "build_mesa_full_chain.py"
    spec = importlib.util.spec_from_file_location(
        "build_mesa_full_chain", script
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _mesa_hist(
    model_numbers: list[int],
    star_ages: list[float],
    log_l: list[float],
) -> bytes:
    lines = [
        " 1 2 3 4 5",
        " version_number compiler build MESA_SDK_version math_backend",
        ' "r26.4.1" "gfortran" "15.2.0" "x86_64-linux-26.6.1" "CRMATH"',
        "",
        " 1 2 3 4 5 6 7 8",
        (
            " model_number star_age log_L log_Teff log_R "
            "log_center_T log_center_Rho num_retries"
        ),
    ]
    for m, age, ll in zip(model_numbers, star_ages, log_l, strict=True):
        lines.append(
            f" {m} {age:.16E} {ll:.16E} 3.8000000000000000E+00 "
            "1.0000000000000000E+00 7.5000000000000000E+00 "
            "2.0000000000000000E+00 0"
        )
    return ("\n".join(lines) + "\n").encode("utf-8")


def _extract_tar_zst(path: pathlib.Path) -> dict[str, bytes]:
    try:
        from compression import zstd as std_zstd

        raw = std_zstd.decompress(path.read_bytes())
    except ImportError:
        import zstandard

        with zstandard.ZstdDecompressor().stream_reader(
            io.BytesIO(path.read_bytes())
        ) as reader:
            raw = reader.read()
    out: dict[str, bytes] = {}
    with tarfile.open(fileobj=io.BytesIO(raw), mode="r:") as tf:
        for info in tf.getmembers():
            fh = tf.extractfile(info)
            assert fh is not None
            out[info.name] = fh.read()
    return out


def test_build_mesa_full_chain_multi_stage_scrubs_and_is_deterministic(
    tmp_path: pathlib.Path,
) -> None:
    builder = _load_builder()
    run_dir = tmp_path / "case_run"
    logs_root = tmp_path / "run_logs"
    (run_dir / "LOGS").mkdir(parents=True)
    logs_root.mkdir(parents=True)

    p1 = run_dir / "stage_logs" / "part_01_inlist_p1"
    p2 = run_dir / "stage_logs" / "part_02_inlist_p2"
    p1.mkdir(parents=True)
    p2.mkdir(parents=True)

    h1 = _mesa_hist([1, 2], [1.0, 2.0], [0.1, 0.2])
    h2 = _mesa_hist([3, 4], [3.0, 4.0], [0.3, 0.4])
    (p1 / "history.data").write_bytes(h1)
    (p2 / "history.data").write_bytes(h2)
    (run_dir / "LOGS" / "history.data").write_bytes(h2)
    (run_dir / "LOGS" / "profile1.data").write_text("prof1\n", encoding="utf-8")
    (run_dir / "LOGS" / "profiles.index").write_text(
        "1 1 1\n", encoding="utf-8"
    )
    # Duplicate profile inside part_01 must not be packed twice.
    (p1 / "profile1.data").write_text("prof1\n", encoding="utf-8")
    (run_dir / "part1.mod").write_text("mod1\n", encoding="utf-8")
    (run_dir / "final.mod").write_text("mod2\n", encoding="utf-8")
    (run_dir / "standard_part1.mod").write_text("skip\n", encoding="utf-8")

    bphoto_dir = run_dir / "stage_logs" / "photos_boundary" / "pre_part2"
    bphoto_dir.mkdir(parents=True)
    # Binary bytes containing a forbidden substring must remain verbatim.
    bphoto_bytes = b"\x00\xff\x01/tmp/raw-binary-photo\xfe\x80"
    (bphoto_dir / "x00000002").write_bytes(bphoto_bytes)

    (run_dir / "stage_logs" / "stages.raw.tsv").write_text(
        "1\tinlist_p1\tLOGS\tpart1.mod\tstage_logs/part_01_inlist_p1\t10\n"
        "2\tinlist_p2\tLOGS\tfinal.mod\tstage_logs/part_02_inlist_p2\t20\n",
        encoding="utf-8",
    )
    (run_dir / "testhub.yml").write_text(
        "    - inlist: inlist_p1\n"
        "      model_number: 2\n"
        "      steps: 2\n"
        "    - inlist: inlist_p2\n"
        "      model_number: 4\n"
        "      steps: 2\n",
        encoding="utf-8",
    )
    (logs_root / "out.txt").write_text(
        "from /home/alice/mesa-26.04.1\n"
        "termination code: max_age\n"
        "termination code: fe_core_infall_limit\n",
        encoding="utf-8",
    )
    (logs_root / "mk.log").write_text(
        "gfortran -I/home/alice/mesa-26.04.1/include\n", encoding="utf-8"
    )
    (logs_root / "time.txt").write_text(
        "Elapsed (wall clock) time: 0:30\n", encoding="utf-8"
    )

    out1 = tmp_path / "mesa-toy-full-chain-v1.tar.zst"
    (tmp_path / "copy").mkdir()
    out2 = tmp_path / "copy" / "mesa-toy-full-chain-v1.tar.zst"
    man1 = tmp_path / "manifest.tsv"
    res1 = builder.build_bundle(
        run_dir=run_dir,
        logs_dir=logs_root,
        case="toy_case",
        multi_stage=True,
        out=out1,
        manifest_out=man1,
    )
    res2 = builder.build_bundle(
        run_dir=run_dir,
        logs_dir=logs_root,
        case="toy_case",
        multi_stage=True,
        out=out2,
    )
    assert res1["archive_sha256"] == res2["archive_sha256"]

    members = _extract_tar_zst(out1)
    root = "mesa_toy_full_chain"
    assert f"{root}/PROVENANCE.json" in members
    assert f"{root}/LOGS/history.data" in members
    assert f"{root}/LOGS/profile1.data" in members
    assert f"{root}/stage_logs/part_01_inlist_p1/profile1.data" not in members
    assert f"{root}/standard_part1.mod" not in members
    assert f"{root}/photos_boundary/pre_part2/x00000002" in members
    assert (
        members[f"{root}/photos_boundary/pre_part2/x00000002"] == bphoto_bytes
    )

    prov = json.loads(members[f"{root}/PROVENANCE.json"].decode("utf-8"))
    assert prov["run_env_reconstructed"] is True
    run_env_lines = members[f"{root}/run.env"].decode("utf-8").splitlines()
    assert run_env_lines[0] == (
        "# reconstructed by build_mesa_full_chain.py; not recorded at run time"
    )
    assert "history.data header" in members[f"{root}/run.env"].decode("utf-8")
    assert "OMP_NUM_THREADS" in members[f"{root}/run.env"].decode("utf-8")
    assert "part6_difference_note" in prov
    assert prov["mesa_release"] == "26.4.1"
    assert len(prov["parts"]) == 2
    assert prov["parts"][0]["rows"] == 2
    assert prov["parts"][0]["termination_code"] == "max_age"
    assert prov["parts"][1]["last_model"] == 4
    assert (
        prov["boundary_photos"][0]["sha256"]
        == hashlib.sha256(bphoto_bytes).hexdigest()
    )
    for name, payload in members.items():
        if name.startswith(f"{root}/photos_boundary/"):
            continue
        assert b"/home/" not in payload
        assert b"/tmp/" not in payload
        assert b"/mnt/" not in payload
    assert man1.is_file()

    # When run.env exists in run_dir, preserve it and flag reconstructed=False.
    recorded_env = "MESASDK_VERSION=x86_64-linux-26.6.1\nOMP_NUM_THREADS=2\n"
    (run_dir / "run.env").write_text(recorded_env, encoding="utf-8")
    out_rec = tmp_path / "mesa-toy-full-chain-v1.tar.zst"
    res_rec = builder.build_bundle(
        run_dir=run_dir,
        logs_dir=logs_root,
        case="toy_case",
        multi_stage=True,
        out=out_rec,
    )
    assert res_rec["provenance"]["run_env_reconstructed"] is False
    assert res_rec["provenance"]["omp_num_threads"] == "2"
    rec_members = _extract_tar_zst(out_rec)
    assert rec_members[f"{root}/run.env"].decode("utf-8") == recorded_env


def test_case_manifest_declares_12m_full_chain_bundle() -> None:
    manifest = case_manifest.load_case_manifest()
    entry = manifest.by_key()[("star", "12M_pre_ms_to_core_collapse")]
    assert entry.full_chain_bundle == "mesa_12m_full_chain"


def test_evaluate_case_record_full_stages_uses_bundle_and_fails_loudly(
    tmp_path: pathlib.Path,
) -> None:
    manifest = case_manifest.load_case_manifest()
    entry = manifest.by_key()[("star", "12M_pre_ms_to_core_collapse")]

    # Build a synthetic 6-part unpacked full-chain bundle and a matching v4 ref.
    bundle_dir = tmp_path / "mesa_12m_full_chain"
    v4_dir = tmp_path / "runs" / "star" / "12M_pre_ms_to_core_collapse" / "LOGS"
    run_dir = tmp_path / "run_ok"
    v4_dir.mkdir(parents=True)

    part_data = [
        (f"part_{i:02d}_inlist_p{i}", _mesa_hist([i], [float(i)], [0.1 * i]))
        for i in range(1, 7)
    ]
    for pdir, payload in part_data:
        (bundle_dir / "stage_logs" / pdir).mkdir(parents=True)
        (bundle_dir / "stage_logs" / pdir / "history.data").write_bytes(payload)
        (run_dir / "stage_logs" / pdir).mkdir(parents=True)
        (run_dir / "stage_logs" / pdir / "history.data").write_bytes(payload)
    (bundle_dir / "LOGS").mkdir(parents=True)
    (bundle_dir / "LOGS" / "history.data").write_bytes(part_data[-1][1])
    (run_dir / "LOGS").mkdir(parents=True)
    (run_dir / "LOGS" / "history.data").write_bytes(part_data[-1][1])
    # Distinct v4 history proves full_stages=False reads mesa-histories-v4.
    v4_payload = _mesa_hist([999], [999.0], [1.9])
    (v4_dir / "history.data").write_bytes(v4_payload)

    def _outcome(
        rdir: pathlib.Path,
        *,
        stages: int = 6,
    ) -> _trace_types.TraceRunOutcome:
        return _trace_types.TraceRunOutcome(
            suite="star",
            case="12M_pre_ms_to_core_collapse",
            status="ok",
            termination_code="fe_core_infall_limit",
            steps=6,
            retries=0,
            wall_time_sec=1.0,
            peak_rss_gb=0.1,
            history_path=rdir / "LOGS" / "history.data",
            stage_steps=(1,) * stages,
            stages_total=stages,
            stage_reached=stages,
            numerics_mode="strict",
        )

    # (a) Matching 6-part run against full-chain bundle passes bit-identically.
    rec_ok = _case_verdict.evaluate_case_record(
        entry,
        {},
        _outcome(run_dir),
        root_dir=tmp_path,
        full_stages=True,
    )
    assert rec_ok.full_comparison is not None
    assert rec_ok.full_comparison.status == "bit_identical"
    assert len(rec_ok.full_comparison.parts) == 7

    # (b) Mismatching early part fails loudly.
    bad_run = tmp_path / "run_bad"
    for pdir, payload in part_data:
        (bad_run / "stage_logs" / pdir).mkdir(parents=True)
        bad_bytes = (
            _mesa_hist([1], [1.0], [0.99])
            if pdir.startswith("part_01")
            else payload
        )
        (bad_run / "stage_logs" / pdir / "history.data").write_bytes(bad_bytes)
    (bad_run / "LOGS").mkdir(parents=True)
    (bad_run / "LOGS" / "history.data").write_bytes(part_data[-1][1])
    rec_bad = _case_verdict.evaluate_case_record(
        entry,
        {},
        _outcome(bad_run),
        root_dir=tmp_path,
        full_stages=True,
    )
    assert rec_bad.full_comparison is not None
    assert rec_bad.full_comparison.status != "bit_identical"
    assert rec_bad.full_comparison.first_diff is not None
    assert rec_bad.full_comparison.first_diff.part.startswith(
        "stage_logs/part_01"
    )
    assert rec_bad.verdict.startswith("fail (")
    assert rec_bad.is_undeclared_failure is True

    # (c) Missing bundle raises FileNotFoundError directing fetch (no fallback).
    empty_root = tmp_path / "no_bundle"
    empty_root.mkdir()
    with pytest.raises(
        FileNotFoundError,
        match="spyres data fetch --bundle mesa_12m_full_chain",
    ):
        _case_verdict.evaluate_case_record(
            entry,
            {},
            _outcome(run_dir),
            root_dir=empty_root,
            full_stages=True,
        )

    # (d) full_stages=False still reads mesa-histories-v4 untouched.
    v4_run = tmp_path / "run_v4"
    (v4_run / "LOGS").mkdir(parents=True)
    (v4_run / "LOGS" / "history.data").write_bytes(v4_payload)
    rec_v4 = _case_verdict.evaluate_case_record(
        entry,
        {},
        _outcome(v4_run, stages=1),
        root_dir=tmp_path,
        full_stages=False,
    )
    assert rec_v4.full_comparison is not None
    assert rec_v4.full_comparison.status == "bit_identical"
    assert len(rec_v4.full_comparison.parts) == 1


def test_list_bundles_includes_full_chain_only_with_full_stages(
    capsys: pytest.CaptureFixture[str],
) -> None:
    rc_default = cli_harness.harness_main(
        [
            "run",
            "--list-bundles",
            "--cases",
            "star/12M_pre_ms_to_core_collapse",
        ]
    )
    assert rc_default == 0
    assert capsys.readouterr().out.strip() == ""

    rc_full = cli_harness.harness_main(
        [
            "run",
            "--list-bundles",
            "--full-stages",
            "--cases",
            "star/12M_pre_ms_to_core_collapse",
        ]
    )
    assert rc_full == 0
    assert capsys.readouterr().out.strip() == "mesa_12m_full_chain"
