# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the deterministic EOS replay fixture selector (#1505)."""

from __future__ import annotations

import importlib.util
import pathlib
import struct
import sys
from types import ModuleType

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
    site: int = 6,
) -> str:
    res = [_f64_hex(0.0)] * 26
    res[19 + frac_idx] = _f64_hex(1.0)
    vec26 = ",".join(res)
    zeros = _f64_hex(0.0)
    dxa = f"{zeros},{zeros},{zeros},{zeros}"
    return (
        f"EOS {site} 1 1 0 {k} 1,2 {_f64_hex(0.7)},{_f64_hex(0.3)}"
        f" {_f64_hex(1.0)} {zeros} {_f64_hex(1.0e6)} {_f64_hex(6.0)}"
        f" {vec26} {vec26} {vec26} {dxa} 0"
    )


def _write_synthetic_capture(
    root: pathlib.Path,
    case_id: str,
    frac_indices: tuple[int, ...],
) -> None:
    path = root / f"{case_id}.replay"
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [
        f"# case: {case_id}",
        "RUN",
        "SCHEMA EOS site:i id:i model:i solver_iter:i k:i chem_id:s xa:v"
        " Rho:r logRho:r T:r logT:r out_res:v out_d_dlnd:v out_d_dlnT:v"
        " out_d_dxa:v out_ierr:i",
        f"CONFIG EOS Z_all_HELM={_f64_hex(0.2)} use_PC=F",
    ]
    k = 1
    for frac_idx in frac_indices:
        for _ in range(25):
            lines.append(_fake_eos_row(k, frac_idx))
            k += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def test_build_sample_is_deterministic_and_marks_case_headers(
    tmp_path: pathlib.Path,
) -> None:
    """Two runs on identical captures emit byte-identical output."""
    selector = _load_selector()
    cap_dir = tmp_path / "captures"
    for idx, (case_id, _) in enumerate(selector.SOURCES):
        _write_synthetic_capture(cap_dir, case_id, (idx % 5, (idx + 1) % 5))

    out_a = tmp_path / "out_a.replay"
    out_b = tmp_path / "out_b.replay"
    count_a = selector.build_sample([cap_dir], out_a)
    count_b = selector.build_sample([cap_dir], out_b)

    assert count_a == count_b
    bytes_a = out_a.read_bytes()
    assert bytes_a == out_b.read_bytes()

    lines = out_a.read_text(encoding="utf-8").splitlines()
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


def test_committed_eos_regimes_sample_has_clean_headers_and_site6_only() -> (
    None
):
    """Committed fixture places `# case` before `CONFIG EOS` without paths."""
    text = COMMITTED_FIXTURE.read_text(encoding="utf-8")
    for token in FORBIDDEN_PATH_TOKENS:
        assert token not in text

    lines = text.splitlines()
    cfg_indices = [
        i for i, line in enumerate(lines) if line.startswith("CONFIG EOS ")
    ]
    assert len(cfg_indices) == 5
    for idx in cfg_indices:
        assert idx > 0
        assert lines[idx - 1].startswith("# case: star/")

    eos_sites = {
        line.split(" ")[1] for line in lines if line.startswith("EOS ")
    }
    assert eos_sites == {"6"}
