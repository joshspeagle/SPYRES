# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for deterministic selection in ``select_kap_sample.py``."""

from __future__ import annotations

import importlib.util
import pathlib
import struct
import sys
from types import ModuleType

import pytest

REPLAY = (
    pathlib.Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "fortran_mesa"
    / "replay"
)


def _load(name: str) -> ModuleType:
    if str(REPLAY) not in sys.path:
        sys.path.insert(0, str(REPLAY))
    spec = importlib.util.spec_from_file_location(name, REPLAY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


sk = _load("select_kap_sample")


def _fhex(x: float) -> str:
    return struct.pack("!d", x).hex().upper()


def _kap_line(
    *,
    site: int = 7,
    model: int = 1,
    zone: int = 1,
    log_rho: float = -4.0,
    log_t: float = 5.0,
    x_h: float = 0.7,
    fracs: tuple[float, float, float, float] = (0.0, 1.0, 0.0, 0.0),
    ierr: int = 0,
) -> str:
    f0 = _fhex(0.0)
    xa = f"{_fhex(x_h)},{_fhex(max(0.0, 1.0 - x_h - 0.02))},{_fhex(0.02)}"
    fstr = ",".join(_fhex(f) for f in fracs)
    return (
        f"KAP {site} 1 {model} 0 {zone} 2,7,40 {xa} "
        f"{_fhex(log_rho)} {_fhex(log_t)} {f0} {f0} {f0} {f0} {f0} {f0} "
        f"{fstr} {_fhex(1.0)} {f0} {f0} {f0},{f0},{f0} {ierr}"
    )


def _kap_ec_line(zone: int = 1) -> str:
    f0 = _fhex(0.0)
    return (
        f"KAP_EC 10 1 2 0 {zone} {_fhex(1.1)} {_fhex(-3.0)} {_fhex(4.5)} "
        f"{_fhex(1.0)} {f0} {f0} 0"
    )


def _write_synthetic_captures(cap_dir: pathlib.Path) -> None:
    cfg_kap = (
        "CONFIG KAP Zbase=3F947AE147AE147B "
        f"logT_Compton_blend_hi={_fhex(8.69)} "
        f"logR_Compton_blend_lo={_fhex(-7.98)}"
    )
    cfg_ec = "CONFIG KAP_EC use_blouin_conductive_opacities=T"
    schema_kap = (
        "SCHEMA KAP site:i id:i model:i solver_iter:i k:i chem_id:iv xa:v "
        "logRho:r logT:r lnfree_e:r d_lnfree_e_dlnRho:r d_lnfree_e_dlnT:r "
        "eta:r d_eta_dlnRho:r d_eta_dlnT:r out_kap_fracs:v out_kap:r "
        "out_dlnkap_dlnRho:r out_dlnkap_dlnT:r out_dlnkap_dxa:v out_ierr:i"
    )
    schema_ec = (
        "SCHEMA KAP_EC site:i id:i model:i solver_iter:i k:i zbar:r "
        "logRho:r logT:r out_kap:r out_dlnkap_dlnRho:r out_dlnkap_dlnT:r "
        "out_ierr:i"
    )
    rows = [
        _kap_line(site=7, zone=1, log_t=3.1, fracs=(1.0, 0.0, 0.0, 0.0)),
        _kap_line(site=7, zone=2, log_t=3.9, fracs=(0.5, 0.5, 0.0, 0.0)),
        _kap_line(
            site=7, zone=3, log_t=6.5, x_h=0.7, fracs=(0.0, 1.0, 0.0, 0.0)
        ),
        _kap_line(
            site=7, zone=4, log_t=6.7, x_h=0.0, fracs=(0.0, 1.0, 0.25, 0.0)
        ),
        _kap_line(
            site=7,
            zone=5,
            log_rho=2.0,
            log_t=6.7,
            x_h=0.0,
            fracs=(0.0, 1.0, 1.0, 0.0),
        ),
        _kap_line(
            site=7, zone=6, log_t=6.7, x_h=5.0e-4, fracs=(0.0, 1.0, 0.1, 0.0)
        ),
        _kap_line(
            site=7, zone=7, log_t=6.7, x_h=1.0e-4, fracs=(0.0, 1.0, 0.7, 0.0)
        ),
        _kap_line(site=8, zone=0, log_t=3.7, fracs=(1.0, 0.0, 0.0, 0.0)),
        _kap_line(site=8, zone=0, log_t=3.9, fracs=(0.4, 0.6, 0.0, 0.0)),
        _kap_line(site=8, zone=0, log_t=5.5, fracs=(0.0, 1.0, 0.0, 0.0)),
        _kap_line(site=9, zone=0, log_t=3.7, fracs=(1.0, 0.0, 0.0, 0.0)),
        _kap_line(site=9, zone=0, log_t=3.9, fracs=(0.4, 0.6, 0.0, 0.0)),
        _kap_line(
            site=9, zone=1, log_t=5.5, x_h=0.7, fracs=(0.0, 1.0, 0.0, 0.0)
        ),
        _kap_line(
            site=9, zone=2, log_t=6.2, x_h=0.0, fracs=(0.0, 1.0, 1.0, 0.0)
        ),
        _kap_line(
            site=7,
            zone=8,
            log_rho=1.0,
            log_t=8.8,
            x_h=0.0,
            fracs=(0.0, 0.0, 0.0, 1.0),
        ),
        _kap_line(
            site=7,
            zone=9,
            log_rho=-8.0,
            log_t=6.0,
            x_h=0.0,
            fracs=(0.0, 0.0, 0.0, 1.0),
        ),
        _kap_line(
            site=7,
            zone=10,
            log_rho=1.0,
            log_t=8.4,
            x_h=0.0,
            fracs=(0.0, 0.5, 0.5, 0.5),
        ),
        _kap_line(
            site=7,
            zone=11,
            log_rho=-8.0,
            log_t=8.4,
            x_h=0.0,
            fracs=(0.0, 0.5, 0.5, 0.25),
        ),
        _kap_line(site=7, zone=12, log_t=3.1, ierr=-1),
        _kap_line(site=7, zone=13, log_t=3.2, ierr=-1),
        _kap_line(site=7, zone=14, log_rho=2.0, log_t=6.5, x_h=0.0),
    ]
    ec_rows = [_kap_ec_line(zone=z) for z in range(1, 7)]
    header = [
        "# mesa_version: r26.4.1",
        "# compiler: gfortran 15.2.0",
        "# mesa_sdk_version: x86_64-linux-26.6.1",
        "# omp_num_threads: 4",
        "# mesa_caches: isolated (default)",
        "RUN",
        schema_kap,
        schema_ec,
        cfg_kap,
        *rows,
        cfg_ec,
        *ec_rows,
    ]
    for ident, _, _ in sk.CASE_SELECTORS:
        suite, case = ident.split("/", 1)
        p = cap_dir / suite / f"{case}.replay"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text("\n".join(header) + "\n", encoding="utf-8")


def test_select_kap_sample_is_deterministic_with_case_comments(
    tmp_path: pathlib.Path,
) -> None:
    cap_dir = tmp_path / "captures"
    _write_synthetic_captures(cap_dir)

    text_a, n_kap_a, n_ec_a = sk.build_kap_sample_text(cap_dir)
    text_b, n_kap_b, n_ec_b = sk.build_kap_sample_text(cap_dir)
    assert text_a == text_b
    assert (n_kap_a, n_ec_a) == (n_kap_b, n_ec_b)
    assert n_ec_a == 5
    assert f"# counts: {n_kap_a} KAP and {n_ec_a} KAP_EC rows" in text_a

    lines = text_a.splitlines()
    for tok in sk.FORBIDDEN_HOST_TOKENS:
        assert tok not in text_a
    cfg_indices = [i for i, ln in enumerate(lines) if ln.startswith("CONFIG ")]
    assert len(cfg_indices) == len(sk.CASE_SELECTORS) + 1
    for idx in cfg_indices:
        assert idx > 0 and lines[idx - 1].startswith("# case: ")


def test_select_kap_sample_rejects_forbidden_path_in_header(
    tmp_path: pathlib.Path,
) -> None:
    cap_dir = tmp_path / "captures"
    _write_synthetic_captures(cap_dir)
    bad_val = f"# mesa_caches: {'/'.join(('', 'tmp', 'bad_cache_path'))}"
    for ident, _, _ in sk.CASE_SELECTORS:
        suite, case = ident.split("/", 1)
        p = cap_dir / suite / f"{case}.replay"
        p.write_text(
            p.read_text(encoding="utf-8").replace(
                "# mesa_caches: isolated (default)",
                bad_val,
            ),
            encoding="utf-8",
        )
    with pytest.raises(ValueError, match="forbidden host path token"):
        sk.build_kap_sample_text(cap_dir)


def test_select_kap_sample_rejects_missing_required_metadata(
    tmp_path: pathlib.Path,
) -> None:
    cap_dir = tmp_path / "captures"
    _write_synthetic_captures(cap_dir)
    first = cap_dir / "star" / "1M_thermohaline.replay"
    lines = [
        ln
        for ln in first.read_text(encoding="utf-8").splitlines()
        if not ln.startswith("# mesa_caches:")
    ]
    first.write_text("\n".join(lines) + "\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing required header metadata"):
        sk.build_kap_sample_text(cap_dir)


def test_select_kap_sample_rejects_inconsistent_metadata(
    tmp_path: pathlib.Path,
) -> None:
    cap_dir = tmp_path / "captures"
    _write_synthetic_captures(cap_dir)
    second = cap_dir / "star" / "make_metals.replay"
    second.write_text(
        second.read_text(encoding="utf-8").replace(
            "# omp_num_threads: 4",
            "# omp_num_threads: 2",
        ),
        encoding="utf-8",
    )
    with pytest.raises(ValueError, match="metadata mismatch"):
        sk.build_kap_sample_text(cap_dir)
