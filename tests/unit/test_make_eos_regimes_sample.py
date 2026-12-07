# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the deterministic EOS replay fixture selector (#1505)."""

from __future__ import annotations

import importlib.util
import pathlib
import random
import struct
import sys
from types import ModuleType

import pytest

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
SCRIPT_PATH = (
    REPO_ROOT
    / "benchmarks"
    / "fortran_mesa"
    / "replay"
    / "make_eos_regimes_sample.py"
)
COMMITTED_FIXTURE = (
    REPO_ROOT
    / "crates"
    / "spyres-replay"
    / "tests"
    / "data"
    / "eos_regimes_sample.replay"
)

# Split path tokens so literal hygiene scans never trigger on this test.
FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "/" + "tmp/",
    "/" + "home/",
    "/" + "mnt/",
)


def _load_selector() -> ModuleType:
    mod_name = "make_eos_regimes_sample"
    if mod_name in sys.modules:
        return sys.modules[mod_name]
    spec = importlib.util.spec_from_file_location(mod_name, SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[mod_name] = mod
    spec.loader.exec_module(mod)
    return mod


def _f64_hex(val: float) -> str:
    return struct.pack(">d", val).hex().upper()


def _fake_eos_row(
    k: int,
    frac_idx: int,
    *,
    model: int = 1,
    solver_iter: int = 0,
    site: int = 6,
) -> str:
    res = [_f64_hex(0.0)] * 26
    res[19 + frac_idx] = _f64_hex(1.0)
    vec26 = ",".join(res)
    zeros = _f64_hex(0.0)
    dxa = f"{zeros},{zeros},{zeros},{zeros}"
    return (
        f"EOS {site} 1 {model} {solver_iter} {k} 1,2"
        f" {_f64_hex(0.7)},{_f64_hex(0.3)}"
        f" {_f64_hex(1.0)} {zeros} {_f64_hex(1.0e6)} {_f64_hex(6.0)}"
        f" {vec26} {vec26} {vec26} {dxa} 0"
    )


def _write_synthetic_capture(
    root: pathlib.Path,
    case_id: str,
    frac_indices: tuple[int, ...],
    *,
    meta_overrides: dict[str, str] | None = None,
    omit_meta: set[str] | None = None,
    shuffle_rng: random.Random | None = None,
    extra_header: list[str] | None = None,
) -> None:
    path = root / f"{case_id}.replay"
    path.parent.mkdir(parents=True, exist_ok=True)
    meta = {
        "mesa_version": "r26.4.1",
        "compiler": "gfortran 15.2.0",
        "mesa_sdk_version": "x86_64-linux-26.6.1",
        "omp_num_threads": "4",
        "models_per_star": "2",
        "first_model": "first of run",
    }
    if meta_overrides:
        meta.update(meta_overrides)
    if omit_meta:
        for k in omit_meta:
            meta.pop(k, None)

    short = case_id.split("/", 1)[-1]
    lines = [f"# case: {case_id}"]
    for k, v in meta.items():
        lines.append(f"# {k}: {v}")
    lines.append(f"# inlist_sha256: inlist_{short} deadbeef0000")
    if extra_header:
        lines.extend(extra_header)
    lines.extend(
        [
            "RUN",
            "SCHEMA EOS site:i id:i model:i solver_iter:i k:i chem_id:s xa:v"
            " Rho:r logRho:r T:r logT:r out_res:v out_d_dlnd:v out_d_dlnT:v"
            " out_d_dxa:v out_ierr:i",
            f"CONFIG EOS Z_all_HELM={_f64_hex(0.2)} use_PC=F",
        ]
    )
    rows: list[str] = []
    zone = 1
    for frac_idx in frac_indices:
        for m in (1, 2):
            for _ in range(12):
                rows.append(_fake_eos_row(zone, frac_idx, model=m))
                zone += 1
    if shuffle_rng is not None:
        shuffle_rng.shuffle(rows)
    lines.extend(rows)
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_sample_is_order_independent_under_row_shuffling(
    tmp_path: pathlib.Path,
) -> None:
    """Shuffled OpenMP write order emits identical bytes and clean headers."""
    selector = _load_selector()
    cap_ord = tmp_path / "ordered"
    cap_shuf = tmp_path / "shuffled"
    rng = random.Random(2641)
    for idx, (case_id, _) in enumerate(selector.SOURCES):
        masks = (idx % 5, (idx + 1) % 5)
        _write_synthetic_capture(cap_ord, case_id, masks)
        _write_synthetic_capture(cap_shuf, case_id, masks, shuffle_rng=rng)

    out_ord = tmp_path / "out_ord.replay"
    out_shuf = tmp_path / "out_shuf.replay"
    count_ord = selector.build_sample([cap_ord], out_ord)
    count_shuf = selector.build_sample([cap_shuf], out_shuf)

    assert count_ord == count_shuf
    assert out_ord.read_bytes() == out_shuf.read_bytes()

    lines = out_ord.read_text(encoding="utf-8").splitlines()
    for line in lines:
        for token in FORBIDDEN_PATH_TOKENS:
            assert token not in line

    cfg_indices = [
        i for i, line in enumerate(lines) if line.startswith("CONFIG EOS ")
    ]
    assert len(cfg_indices) == len(selector.SOURCES)
    for (case_id, _), idx in zip(selector.SOURCES, cfg_indices, strict=True):
        assert idx > 0
        assert lines[idx - 1] == f"# case: {case_id}"
        assert any(
            line.startswith(f"# inlist_sha256: {case_id} ") for line in lines
        )
    assert any(line.startswith(f"# sample: {count_ord} EOS") for line in lines)


def test_build_sample_rejects_missing_or_inconsistent_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """Missing required header metadata or cross-case mismatches fail."""
    selector = _load_selector()

    for req_key in (
        "mesa_version",
        "compiler",
        "mesa_sdk_version",
        "omp_num_threads",
    ):
        cap_dir = tmp_path / f"missing_{req_key}"
        for idx, (case_id, _) in enumerate(selector.SOURCES):
            omit = {req_key} if idx == 0 else None
            _write_synthetic_capture(cap_dir, case_id, (0,), omit_meta=omit)
        with pytest.raises(ValueError, match=req_key):
            selector.build_sample([cap_dir], tmp_path / f"o_{req_key}.replay")

    cap_mismatch = tmp_path / "mismatch"
    for idx, (case_id, _) in enumerate(selector.SOURCES):
        ovr = {"omp_num_threads": "1"} if idx == 2 else None
        _write_synthetic_capture(
            cap_mismatch, case_id, (0,), meta_overrides=ovr
        )
    with pytest.raises(ValueError, match="omp_num_threads"):
        selector.build_sample([cap_mismatch], tmp_path / "o_mis.replay")

    cap_path = tmp_path / "bad_path"
    for idx, (case_id, _) in enumerate(selector.SOURCES):
        extra = (
            [f"# host: {FORBIDDEN_PATH_TOKENS[0]}leak"] if idx == 0 else None
        )
        _write_synthetic_capture(cap_path, case_id, (0,), extra_header=extra)
    with pytest.raises(ValueError, match="forbidden path"):
        selector.build_sample([cap_path], tmp_path / "o_path.replay")


def test_committed_eos_regimes_sample_provenance_and_structure() -> None:
    """Committed fixture has dynamic provenance headers and site-6 records."""
    selector = _load_selector()
    text = COMMITTED_FIXTURE.read_text(encoding="utf-8")
    for token in FORBIDDEN_PATH_TOKENS:
        assert token not in text

    lines = text.splitlines()
    eos_rows = [line for line in lines if line.startswith("EOS ")]
    cfg_indices = [
        i for i, line in enumerate(lines) if line.startswith("CONFIG EOS ")
    ]
    assert len(cfg_indices) == len(selector.SOURCES)
    seen_cases = []
    for idx in cfg_indices:
        assert idx > 0
        assert lines[idx - 1].startswith("# case: star/")
        seen_cases.append(lines[idx - 1].removeprefix("# case: "))
    assert seen_cases == [c for c, _ in selector.SOURCES]

    for case_id, _ in selector.SOURCES:
        assert any(
            line.startswith(f"# inlist_sha256: {case_id} ") for line in lines
        )
    assert any(
        line.startswith(f"# sample: {len(eos_rows)} EOS records ")
        for line in lines
    )
    assert {row.split(" ")[1] for row in eos_rows} == {"6"}
