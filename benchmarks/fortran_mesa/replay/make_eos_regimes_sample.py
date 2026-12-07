#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministically builds ``eos_regimes_sample.replay`` from MESA captures.

Selects representative ``EOS`` records across five MESA 26.4.1 capture files
covering regimes omitted from existing sample fixtures:

- ``star/carbon_kh``: 16 pure-``HELM`` records with ``use_FreeEOS = F``.
- ``star/wd_c_core_ignition``: 20 records spanning ``HELM+FreeEOS``,
  ``FreeEOS``, ``FreeEOS+Skye``, and ``Skye`` (5 per bucket).
- ``star/irradiated_planet``: 16 cool planetary-envelope ``OPAL/SCVH`` and
  ``OPAL/SCVH+FreeEOS`` records (``logT >= 3.13``, 8 per bucket).
- ``star/make_env``: 12 records spanning ``HELM+FreeEOS``, ``FreeEOS``,
  ``FreeEOS+Skye``, and ``Skye`` (3 per bucket).
- ``star/ns_c``: 15 neutron-star carbon crust records spanning ``FreeEOS``,
  ``FreeEOS+Skye``, and ``Skye`` (5 per bucket).

Buckets are formed by ``(config_line, site, active_component_mask)``, sorted
deterministically by ``(site, active_component_mask)``, and sampled at even
stride within each bucket. Each block places ``# case: <suite>/<case>``
immediately before its ``CONFIG EOS`` line.

Usage::

    python make_eos_regimes_sample.py \\
        --capture-dirs <dir1> [<dir2> ...] \\
        --output crates/spyres-replay/tests/data/eos_regimes_sample.replay
"""

from __future__ import annotations

import argparse
import pathlib
import struct

SOURCES: tuple[tuple[str, int], ...] = (
    ("star/carbon_kh", 16),
    ("star/wd_c_core_ignition", 20),
    ("star/irradiated_planet", 16),
    ("star/make_env", 12),
    ("star/ns_c", 15),
)

HEADER_LINES: tuple[str, ...] = (
    "# case: multi-case EOS regimes sample (carbon_kh, wd_c_core_ignition,"
    " irradiated_planet, make_env, ns_c)",
    "# mesa_version: r26.4.1",
    "# compiler: gfortran 15.2.0",
    "# mesa_sdk_version: x86_64-linux-26.6.1",
    "# omp_num_threads: 4",
    "# models_per_star: 2",
    "# first_model: first of run",
    "# produced by: benchmarks/fortran_mesa/replay/run_capture.py (capture"
    " calls only, MESA_SKIP_OPTIONAL=t) and"
    " benchmarks/fortran_mesa/replay/make_eos_regimes_sample.py; values are"
    " IEEE-754 binary64 bit patterns in hexadecimal",
    "# sample: 79 EOS records across 5 site-6 MESA 26.4.1 runs (16 HELM,"
    " 8 HELM+FreeEOS, 13 FreeEOS, 13 FreeEOS+Skye, 13 Skye, 8 OPAL_SCVH,"
    " 8 OPAL_SCVH+FreeEOS) covering use_FreeEOS=F, cool OPAL/SCVH"
    " (irradiated_planet), extended envelope, WD ignition, and NS C crust"
    " via committed probes.toml (#1505)",
    "RUN",
    "SCHEMA EOS site:i id:i model:i solver_iter:i k:i chem_id:s xa:v Rho:r"
    " logRho:r T:r logT:r out_res:v out_d_dlnd:v out_d_dlnT:v out_d_dxa:v"
    " out_ierr:i",
)


def _hex_to_f64(hex_bits: str) -> float:
    """Decode big-endian IEEE-754 binary64 hex into a float."""
    val: float = struct.unpack(">d", bytes.fromhex(hex_bits))[0]
    return val


def _pick_evenly(items: list[str], count: int) -> list[str]:
    """Select up to ``count`` evenly spaced items preserving file order."""
    if len(items) <= count:
        return list(items)
    step = len(items) / count
    return [items[int(i * step)] for i in range(count)]


def _find_capture(
    capture_dirs: list[pathlib.Path], case_id: str
) -> pathlib.Path:
    """Locate ``<case_id>.replay`` across ordered capture root directories."""
    rel = f"{case_id}.replay"
    for root in capture_dirs:
        cand = root / rel
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Missing capture {rel!r} in {[str(d) for d in capture_dirs]}"
    )


def _select_case_blocks(
    capture_path: pathlib.Path, target_n: int
) -> list[tuple[str, list[str]]]:
    """Select up to ``target_n`` EOS records grouped by ``CONFIG EOS``."""
    buckets: dict[tuple[str, str, tuple[int, ...]], list[str]] = {}
    cur_cfg: str | None = None
    with capture_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            if line.startswith("CONFIG EOS "):
                cur_cfg = line
            elif line.startswith("EOS "):
                if cur_cfg is None:
                    raise ValueError(
                        f"{capture_path}: EOS record before CONFIG EOS"
                    )
                toks = line.split(" ")
                site = toks[1]
                res = toks[12].split(",")
                active = tuple(
                    idx for idx in range(7) if _hex_to_f64(res[19 + idx]) > 0.0
                )
                buckets.setdefault((cur_cfg, site, active), []).append(line)

    if not buckets:
        raise ValueError(f"{capture_path}: no EOS records found")
    per_bucket = max(1, target_n // len(buckets))
    by_cfg: dict[str, list[str]] = {}
    for (cfg_line, _, _), rows in sorted(
        buckets.items(), key=lambda item: (item[0][1], item[0][2])
    ):
        by_cfg.setdefault(cfg_line, []).extend(_pick_evenly(rows, per_bucket))

    blocks: list[tuple[str, list[str]]] = []
    remaining = target_n
    for cfg_line, rows in by_cfg.items():
        if remaining <= 0:
            break
        take = rows[:remaining]
        if take:
            blocks.append((cfg_line, take))
            remaining -= len(take)
    return blocks


def build_sample(
    capture_dirs: list[pathlib.Path], output_path: pathlib.Path
) -> int:
    """Write deterministic EOS regimes sample and return record count."""
    out_lines = list(HEADER_LINES)
    total = 0
    for case_id, target_n in SOURCES:
        cap_path = _find_capture(capture_dirs, case_id)
        for cfg_line, rows in _select_case_blocks(cap_path, target_n):
            out_lines.append(f"# case: {case_id}")
            out_lines.append(cfg_line)
            out_lines.extend(rows)
            total += len(rows)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
    return total


def main() -> None:
    """CLI entry point."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--capture-dirs",
        type=pathlib.Path,
        nargs="+",
        required=True,
        help="Capture output directories containing star/<case>.replay files.",
    )
    parser.add_argument(
        "--output",
        type=pathlib.Path,
        default=pathlib.Path(
            "crates/spyres-replay/tests/data/eos_regimes_sample.replay"
        ),
    )
    args = parser.parse_args()
    total = build_sample(list(args.capture_dirs), args.output)
    size = args.output.stat().st_size
    print(f"{args.output}: {total} EOS records, {size} bytes")


if __name__ == "__main__":
    main()
