#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministically selects ``kap_regimes_sample.replay`` from MESA captures.

Reads the named MESA 26.4.1 capture ``.replay`` files produced by
``benchmarks/fortran_mesa/recipes/replay_capture.toml`` under ``--capture-dir``,
picks the first matching row for each regime selector in a fixed case order,
and emits a compact, deterministic multi-regime ``.replay`` fixture with
``# case: <suite>/<case>`` immediately preceding each ``CONFIG`` block.
"""

from __future__ import annotations

import argparse
import pathlib
import struct
from collections.abc import Callable
from dataclasses import dataclass

FORBIDDEN_HOST_TOKENS: tuple[str, ...] = tuple(
    f"/{root}/" for root in ("tmp", "home", "mnt")
)

_KAP_REQUIRED_META: tuple[str, ...] = (
    "mesa_version",
    "compiler",
    "mesa_sdk_version",
    "omp_num_threads",
    "mesa_caches",
)


def _hex_to_f64(tok: str) -> float:
    """Decodes an uppercase 16-hex-digit IEEE-754 binary64 token."""
    (val,) = struct.unpack("!d", bytes.fromhex(tok))
    return float(val)


def _parse_kv_tokens(tokens: list[str]) -> dict[str, str]:
    out: dict[str, str] = {}
    for tok in tokens:
        k, v = tok.split("=", 1)
        out[k] = v
    return out


@dataclass(frozen=True)
class KapRow:
    """Parsed metadata of one captured ``KAP`` record."""

    raw: str
    config_line: str
    site: int
    model: int
    zone: int
    log_rho: float
    log_t: float
    log_r: float
    x_h: float
    frac_low_t: float
    frac_high_t: float
    frac_type2: float
    frac_compton: float
    ierr: int
    log_t_compton_hi: float
    log_r_compton_lo: float


@dataclass(frozen=True)
class KapEcRow:
    """Parsed metadata of one captured ``KAP_EC`` record."""

    raw: str
    config_line: str
    site: int
    model: int
    zbar: float
    log_rho: float
    log_t: float
    ierr: int


@dataclass(frozen=True)
class CaseCapture:
    """Header metadata and parsed records from one case ``.replay`` file."""

    ident: str
    meta: dict[str, str]
    schema_kap: str
    schema_kap_ec: str
    kap_rows: tuple[KapRow, ...]
    kap_ec_rows: tuple[KapEcRow, ...]


@dataclass(frozen=True)
class KapRule:
    """Named deterministic selector over ``KapRow`` records."""

    name: str
    predicate: Callable[[KapRow], bool]
    index: int = 0


def _parse_kap_row(raw: str, config_line: str, cfg: dict[str, str]) -> KapRow:
    toks = raw.split()
    cids = [int(x) for x in toks[6].split(",")]
    xa = [_hex_to_f64(x) for x in toks[7].split(",")]
    log_rho = _hex_to_f64(toks[8])
    log_t = _hex_to_f64(toks[9])
    fracs = [_hex_to_f64(x) for x in toks[16].split(",")]
    return KapRow(
        raw=raw,
        config_line=config_line,
        site=int(toks[1]),
        model=int(toks[3]),
        zone=int(toks[5]),
        log_rho=log_rho,
        log_t=log_t,
        log_r=log_rho - 3.0 * log_t + 18.0,
        x_h=sum(v for cid, v in zip(cids, xa, strict=True) if cid in (2, 3)),
        frac_low_t=fracs[0],
        frac_high_t=fracs[1],
        frac_type2=fracs[2],
        frac_compton=fracs[3],
        ierr=int(toks[21]),
        log_t_compton_hi=_hex_to_f64(cfg["logT_Compton_blend_hi"]),
        log_r_compton_lo=_hex_to_f64(cfg["logR_Compton_blend_lo"]),
    )


def _parse_kap_ec_row(raw: str, config_line: str) -> KapEcRow:
    toks = raw.split()
    return KapEcRow(
        raw=raw,
        config_line=config_line,
        site=int(toks[1]),
        model=int(toks[3]),
        zbar=_hex_to_f64(toks[6]),
        log_rho=_hex_to_f64(toks[7]),
        log_t=_hex_to_f64(toks[8]),
        ierr=int(toks[12]),
    )


def load_case_capture(path: pathlib.Path, ident: str) -> CaseCapture:
    """Loads one case capture file into typed ``KAP`` and ``KAP_EC`` rows."""
    meta: dict[str, str] = {}
    schema_kap = ""
    schema_kap_ec = ""
    kap_cfg_line = ""
    kap_cfg_map: dict[str, str] = {}
    kap_ec_cfg_line = ""
    kap_rows: list[KapRow] = []
    kap_ec_rows: list[KapEcRow] = []

    with path.open(encoding="utf-8") as fh:
        for raw_line in fh:
            line = raw_line.rstrip("\n")
            if not line or line == "RUN":
                continue
            if line.startswith("# "):
                key, _, val = line[2:].partition(":")
                if key in _KAP_REQUIRED_META:
                    meta[key] = val.strip()
                continue
            if line.startswith("SCHEMA KAP "):
                schema_kap = line
            elif line.startswith("SCHEMA KAP_EC "):
                schema_kap_ec = line
            elif line.startswith("CONFIG KAP "):
                kap_cfg_line = line
                kap_cfg_map = _parse_kv_tokens(line.split()[2:])
            elif line.startswith("CONFIG KAP_EC "):
                kap_ec_cfg_line = line
            elif line.startswith("KAP "):
                if not kap_cfg_line:
                    raise ValueError(f"{path}: KAP before CONFIG KAP")
                kap_rows.append(_parse_kap_row(line, kap_cfg_line, kap_cfg_map))
            elif line.startswith("KAP_EC "):
                if not kap_ec_cfg_line:
                    raise ValueError(f"{path}: KAP_EC before CONFIG KAP_EC")
                kap_ec_rows.append(_parse_kap_ec_row(line, kap_ec_cfg_line))

    if not schema_kap or not schema_kap_ec:
        raise ValueError(f"{path}: missing SCHEMA KAP or SCHEMA KAP_EC")
    missing_meta = [k for k in _KAP_REQUIRED_META if not meta.get(k)]
    if missing_meta:
        raise ValueError(
            f"{path}: missing required header metadata: "
            f"{', '.join(missing_meta)}"
        )
    return CaseCapture(
        ident=ident,
        meta=meta,
        schema_kap=schema_kap,
        schema_kap_ec=schema_kap_ec,
        kap_rows=tuple(kap_rows),
        kap_ec_rows=tuple(kap_ec_rows),
    )


CASE_SELECTORS: tuple[tuple[str, tuple[KapRule, ...], int], ...] = (
    (
        "star/1M_thermohaline",
        (
            KapRule(
                "site7_lowt",
                lambda r: r.site == 7 and r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "site7_blend",
                lambda r: (
                    r.site == 7 and 0.0 < r.frac_low_t < 1.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "site7_hight_t1",
                lambda r: (
                    r.site == 7
                    and r.frac_high_t == 1.0
                    and r.frac_type2 == 0.0
                    and r.frac_compton == 0.0
                    and r.ierr == 0
                ),
            ),
            KapRule(
                "site7_hight_hot",
                lambda r: (
                    r.site == 7
                    and r.frac_high_t == 1.0
                    and r.log_t > 6.4
                    and r.ierr == 0
                ),
            ),
        ),
        5,
    ),
    (
        "star/make_metals",
        (
            KapRule(
                "site8_lowt",
                lambda r: r.site == 8 and r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "site8_blend",
                lambda r: (
                    r.site == 8 and 0.0 < r.frac_low_t < 1.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "site8_hight",
                lambda r: r.site == 8 and r.frac_high_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "site7_lowt",
                lambda r: r.site == 7 and r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "site7_hight",
                lambda r: r.site == 7 and r.frac_high_t == 1.0 and r.ierr == 0,
            ),
        ),
        0,
    ),
    (
        "star/rsp_Delta_Scuti",
        (
            KapRule(
                "site9_lowt",
                lambda r: r.site == 9 and r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "site9_blend",
                lambda r: (
                    r.site == 9 and 0.0 < r.frac_low_t < 1.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "site9_hight_t1",
                lambda r: (
                    r.site == 9
                    and r.frac_high_t == 1.0
                    and r.frac_type2 == 0.0
                    and r.ierr == 0
                ),
            ),
            KapRule(
                "site9_hight_t2",
                lambda r: r.site == 9 and r.frac_high_t == 1.0 and r.ierr == 0,
                index=1,
            ),
            KapRule(
                "site7_hight",
                lambda r: r.site == 7 and r.frac_high_t == 1.0 and r.ierr == 0,
            ),
        ),
        0,
    ),
    (
        "star/make_sdb",
        (
            KapRule("op_lowt", lambda r: r.frac_low_t == 1.0 and r.ierr == 0),
            KapRule(
                "op_blend", lambda r: 0.0 < r.frac_low_t < 1.0 and r.ierr == 0
            ),
            KapRule(
                "op_t2_blend",
                lambda r: 0.0 < r.frac_type2 < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "op_t2_full", lambda r: r.frac_type2 == 1.0 and r.ierr == 0
            ),
            KapRule(
                "op_hight_t1",
                lambda r: (
                    r.frac_high_t == 1.0 and r.frac_type2 == 0.0 and r.ierr == 0
                ),
            ),
        ),
        0,
    ),
    (
        "star/simplex_solar_calibration",
        (
            KapRule(
                "op_not2_lowt", lambda r: r.frac_low_t == 1.0 and r.ierr == 0
            ),
            KapRule(
                "op_not2_blend",
                lambda r: 0.0 < r.frac_low_t < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "op_not2_hight_outer",
                lambda r: r.frac_high_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "op_not2_hight_inner",
                lambda r: (
                    r.frac_high_t == 1.0 and r.log_t > 6.0 and r.ierr == 0
                ),
            ),
        ),
        0,
    ),
    (
        "star/make_brown_dwarf",
        (
            KapRule(
                "freedman_lowt_outer",
                lambda r: r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "freedman_lowt_inner",
                lambda r: r.frac_low_t == 1.0 and r.log_t > 3.6 and r.ierr == 0,
            ),
            KapRule(
                "freedman_blend",
                lambda r: 0.0 < r.frac_low_t < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "freedman_hight",
                lambda r: r.frac_high_t == 1.0 and r.ierr == 0,
            ),
        ),
        0,
    ),
    (
        "star/irradiated_planet",
        (
            KapRule(
                "freedman_cond_lt325",
                lambda r: r.log_t < 3.25 and r.ierr == 0,
            ),
            KapRule(
                "freedman_not2_lowt",
                lambda r: (
                    r.frac_low_t == 1.0 and r.log_t >= 3.25 and r.ierr == 0
                ),
            ),
            KapRule(
                "freedman_not2_blend",
                lambda r: 0.0 < r.frac_low_t < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "freedman_not2_hight",
                lambda r: r.frac_high_t == 1.0 and r.ierr == 0,
            ),
        ),
        0,
    ),
    (
        "star/c13_pocket",
        (
            KapRule("aesopus_ierr1_first", lambda r: r.ierr != 0, index=0),
            KapRule("aesopus_ierr1_second", lambda r: r.ierr != 0, index=1),
            KapRule(
                "aesopus_blend",
                lambda r: 0.0 < r.frac_low_t < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "aesopus_pure",
                lambda r: r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "t2_dz_blend",
                lambda r: (
                    0.0 < r.frac_type2 < 1.0 and r.x_h <= 1.0e-6 and r.ierr == 0
                ),
            ),
            KapRule(
                "t2_x_ramp_lo",
                lambda r: (
                    1.0e-6 < r.x_h < 1.0e-3
                    and 0.0 < r.frac_type2 < 0.5
                    and r.ierr == 0
                ),
            ),
            KapRule(
                "t2_x_ramp_hi",
                lambda r: (
                    1.0e-6 < r.x_h < 1.0e-3
                    and 0.5 <= r.frac_type2 < 1.0
                    and r.ierr == 0
                ),
            ),
            KapRule(
                "t2_full",
                lambda r: (
                    r.frac_type2 == 1.0 and r.x_h <= 1.0e-6 and r.ierr == 0
                ),
            ),
        ),
        0,
    ),
    (
        "star/ns_c",
        (
            KapRule(
                "compton_t_hi",
                lambda r: (
                    r.log_t >= r.log_t_compton_hi
                    and r.frac_compton == 1.0
                    and r.ierr == 0
                ),
            ),
            KapRule(
                "compton_blend_lo",
                lambda r: 0.0 < r.frac_compton < 0.5 and r.ierr == 0,
            ),
            KapRule(
                "compton_blend_hi",
                lambda r: 0.5 <= r.frac_compton < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "t2_crich",
                lambda r: (
                    r.frac_type2 == 1.0
                    and r.frac_compton == 0.0
                    and r.ierr == 0
                ),
            ),
        ),
        0,
    ),
    (
        "star/wd_cool_0.6M",
        (
            KapRule(
                "wd_h_env",
                lambda r: (
                    r.frac_high_t == 1.0 and r.frac_type2 == 0.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "wd_t2_blend",
                lambda r: 0.0 < r.frac_type2 < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "wd_t2_full",
                lambda r: (
                    r.frac_type2 == 1.0 and r.log_rho > 0.0 and r.ierr == 0
                ),
            ),
        ),
        0,
    ),
    (
        "star/wd_he_shell_ignition",
        (
            KapRule(
                "wd_he_compton_pure",
                lambda r: r.frac_compton == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "wd_he_compton_blend",
                lambda r: 0.0 < r.frac_compton < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "wd_he_t2_blend",
                lambda r: (
                    0.0 < r.frac_type2 < 1.0
                    and r.frac_compton == 0.0
                    and r.ierr == 0
                ),
            ),
            KapRule(
                "wd_he_t2_full",
                lambda r: (
                    r.frac_type2 == 1.0
                    and r.frac_compton == 0.0
                    and r.ierr == 0
                ),
            ),
        ),
        0,
    ),
    (
        "star/wd_stable_h_burn",
        (
            KapRule(
                "zbase_false_h",
                lambda r: (
                    r.frac_high_t == 1.0 and r.frac_type2 == 0.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "zbase_false_t2_blend",
                lambda r: 0.0 < r.frac_type2 < 1.0 and r.ierr == 0,
            ),
            KapRule(
                "zbase_false_t2_full",
                lambda r: r.frac_type2 == 1.0 and r.ierr == 0,
            ),
        ),
        0,
    ),
    (
        "star/high_z",
        (
            KapRule("highz_cool", lambda r: r.log_t < 5.0 and r.ierr == 0),
            KapRule("highz_hot", lambda r: r.log_t >= 6.0 and r.ierr == 0),
        ),
        0,
    ),
    (
        "astero/example_astero",
        (
            KapRule(
                "astero_site8_lowt",
                lambda r: r.site == 8 and r.frac_low_t == 1.0 and r.ierr == 0,
            ),
            KapRule(
                "astero_site8_blend",
                lambda r: (
                    r.site == 8 and 0.0 < r.frac_low_t < 1.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "astero_site7_blend",
                lambda r: (
                    r.site == 7 and 0.0 < r.frac_low_t < 1.0 and r.ierr == 0
                ),
            ),
            KapRule(
                "astero_site7_hight",
                lambda r: r.site == 7 and r.frac_high_t == 1.0 and r.ierr == 0,
            ),
        ),
        0,
    ),
)


def _select_rule_row(
    rows: tuple[KapRow, ...], rule: KapRule, ident: str
) -> KapRow:
    matched = 0
    for row in rows:
        if rule.predicate(row):
            if matched == rule.index:
                return row
            matched += 1
    raise ValueError(
        f"{ident}: selector `{rule.name}` (idx={rule.index}) found 0 hits"
    )


def build_kap_sample_text(capture_dir: pathlib.Path) -> tuple[str, int, int]:
    """Selects deterministic ``KAP``/``KAP_EC`` records and formats sample text.

    Args:
        capture_dir: Root directory containing ``<suite>/<case>.replay`` files.

    Returns:
        Tuple ``(text, n_kap, n_kap_ec)``.

    Raises:
        ValueError: If any required case file or selector predicate fails, or
            if a forbidden machine-path token appears in the emitted text.
    """
    captures: list[CaseCapture] = []
    for ident, _, _ in CASE_SELECTORS:
        suite, case = ident.split("/", 1)
        case_path = capture_dir / suite / f"{case}.replay"
        if not case_path.is_file():
            raise ValueError(f"missing captured replay file for {ident}")
        captures.append(load_case_capture(case_path, ident))

    first = captures[0]
    for cap in captures[1:]:
        if cap.schema_kap != first.schema_kap:
            raise ValueError(f"{cap.ident}: SCHEMA KAP mismatch")
        if cap.schema_kap_ec != first.schema_kap_ec:
            raise ValueError(f"{cap.ident}: SCHEMA KAP_EC mismatch")
        for key in _KAP_REQUIRED_META:
            if cap.meta[key] != first.meta[key]:
                raise ValueError(f"{cap.ident}: metadata mismatch for {key}")

    body_lines: list[str] = []
    n_kap = 0
    n_kap_ec = 0

    for cap, (_, kap_rules, n_ec_want) in zip(
        captures, CASE_SELECTORS, strict=True
    ):
        seen_kap: set[str] = set()
        picked_kap: list[KapRow] = []
        for rule in kap_rules:
            row = _select_rule_row(cap.kap_rows, rule, cap.ident)
            if row.raw not in seen_kap:
                seen_kap.add(row.raw)
                picked_kap.append(row)

        if picked_kap:
            cfg_line = picked_kap[0].config_line
            body_lines.append(f"# case: {cap.ident}")
            body_lines.append(cfg_line)
            for row in picked_kap:
                if row.config_line != cfg_line:
                    cfg_line = row.config_line
                    body_lines.append(f"# case: {cap.ident}")
                    body_lines.append(cfg_line)
                body_lines.append(row.raw)
                n_kap += 1

        if n_ec_want > 0:
            picked_ec = [r for r in cap.kap_ec_rows if r.ierr == 0][:n_ec_want]
            if len(picked_ec) < n_ec_want:
                raise ValueError(
                    f"{cap.ident}: expected {n_ec_want} KAP_EC rows, "
                    f"got {len(picked_ec)}"
                )
            ec_cfg_line = picked_ec[0].config_line
            body_lines.append(f"# case: {cap.ident}")
            body_lines.append(ec_cfg_line)
            for ec_row in picked_ec:
                if ec_row.config_line != ec_cfg_line:
                    ec_cfg_line = ec_row.config_line
                    body_lines.append(f"# case: {cap.ident}")
                    body_lines.append(ec_cfg_line)
                body_lines.append(ec_row.raw)
                n_kap_ec += 1

    header = [
        "# case: multi-case MESA 26.4.1 KAP/KAP_EC regime sample (#1506)",
        f"# mesa_version: {first.meta['mesa_version']}",
        f"# compiler: {first.meta['compiler']}",
        f"# mesa_sdk_version: {first.meta['mesa_sdk_version']}",
        f"# omp_num_threads: {first.meta['omp_num_threads']}",
        f"# mesa_caches: {first.meta['mesa_caches']}",
        "# produced by: benchmarks/fortran_mesa/replay/select_kap_sample.py "
        "(deterministic selector over replay_capture.toml cases); "
        "values are IEEE-754 binary64 bit patterns in hexadecimal",
        f"# counts: {n_kap} KAP and {n_kap_ec} KAP_EC rows across "
        f"{len(CASE_SELECTORS)} cases",
        "RUN",
        first.schema_kap,
        first.schema_kap_ec,
    ]
    text = "\n".join([*header, *body_lines]) + "\n"
    for tok in FORBIDDEN_HOST_TOKENS:
        if tok in text:
            raise ValueError(f"forbidden host path token {tok!r} in output")
    return text, n_kap, n_kap_ec


def main(argv: list[str] | None = None) -> int:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture-dir",
        type=pathlib.Path,
        required=True,
        help="Directory holding captured <suite>/<case>.replay files.",
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        required=True,
        help="Output path for the selected multi-case .replay sample.",
    )
    args = parser.parse_args(argv)
    text, n_kap, n_kap_ec = build_kap_sample_text(args.capture_dir.resolve())
    out_path = args.out
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(text, encoding="utf-8")
    print(
        f"wrote {out_path} ({n_kap} KAP, {n_kap_ec} KAP_EC, "
        f"{len(CASE_SELECTORS)} cases, {len(text.encode('utf-8'))} bytes)"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
