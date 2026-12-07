#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Deterministically builds ``eos_regimes_sample.replay`` from MESA captures.

Selects representative ``EOS`` records across five MESA 26.4.1 site-6 capture
files covering regimes omitted from existing sample fixtures:

- ``star/carbon_kh``: 16 pure-``HELM`` records with ``use_FreeEOS = F``.
- ``star/wd_c_core_ignition``: 20 records spanning ``HELM+FreeEOS``,
  ``FreeEOS``, ``FreeEOS+Skye``, and ``Skye`` (5 per bucket).
- ``star/irradiated_planet``: 16 cool planetary-envelope ``OPAL/SCVH`` and
  ``OPAL/SCVH+FreeEOS`` records (``logT >= 3.13``, 8 per bucket).
- ``star/make_env``: 12 records spanning ``HELM+FreeEOS``, ``FreeEOS``,
  ``FreeEOS+Skye``, and ``Skye`` (3 per bucket).
- ``star/ns_c``: 15 neutron-star carbon crust records spanning ``FreeEOS``,
  ``FreeEOS+Skye``, and ``Skye`` (5 per bucket).

Buckets are keyed by ``(config_line, site, active_component_mask)``, rows within
each bucket are sorted by ``(model, solver_iter, k, raw_line)`` before evenly
spaced selection so output is strictly invariant to OpenMP thread write order,
and header provenance/counts are derived directly from the input captures.

Usage::

    python make_eos_regimes_sample.py \\
        --capture-dirs <dir1> [<dir2> ...] \\
        --output crates/spyres-replay/tests/data/eos_regimes_sample.replay
"""

from __future__ import annotations

import argparse
import pathlib
import struct
from collections import Counter

SOURCES: tuple[tuple[str, int], ...] = (
    ("star/carbon_kh", 16),
    ("star/wd_c_core_ignition", 20),
    ("star/irradiated_planet", 16),
    ("star/make_env", 12),
    ("star/ns_c", 15),
)

_REQUIRED_META: tuple[str, ...] = (
    "mesa_version",
    "compiler",
    "mesa_sdk_version",
    "omp_num_threads",
)
_OPTIONAL_CONSISTENT_META: tuple[str, ...] = (
    "models_per_star",
    "first_model",
)
_COMP_NAMES: tuple[str, ...] = (
    "HELM",
    "OPAL_SCVH",
    "FreeEOS",
    "PC",
    "Skye",
    "CMS",
    "ideal",
)
_FORBIDDEN_PATH_TOKENS: tuple[str, ...] = (
    "/" + "tmp/",
    "/" + "home/",
    "/" + "mnt/",
)


def _hex_to_f64(hex_bits: str) -> float:
    """Decode big-endian IEEE-754 binary64 hex into a float."""
    val: float = struct.unpack(">d", bytes.fromhex(hex_bits))[0]
    return val


def _check_no_forbidden_paths(text: str, *, context: str) -> None:
    """Reject any host filesystem path prefix in emitted capture text."""
    for token in _FORBIDDEN_PATH_TOKENS:
        if token in text:
            raise ValueError(
                f"{context}: contains forbidden path token {token!r}"
            )


def _pick_evenly(items: list[str], count: int) -> list[str]:
    """Select up to ``count`` evenly spaced items preserving sorted order."""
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


def _row_sort_key(line: str) -> tuple[int, int, int, str]:
    """Return OpenMP-order-independent key ``(model, solver_iter, k, line)``."""
    toks = line.split(" ")
    if len(toks) < 17 or toks[0] != "EOS":
        raise ValueError(f"Malformed EOS record line: {line!r}")
    return (int(toks[3]), int(toks[4]), int(toks[5]), line)


def _parse_capture(
    capture_path: pathlib.Path,
) -> tuple[dict[str, str], list[str], str, list[tuple[str, int, str]]]:
    """Parse required metadata, inlists, schema line, and EOS records."""
    meta: dict[str, str] = {}
    inlists: list[str] = []
    schema_line: str | None = None
    cur_cfg: str | None = None
    records: list[tuple[str, int, str]] = []
    seen_run = False

    with capture_path.open("r", encoding="utf-8") as handle:
        for raw_line in handle:
            line = raw_line.rstrip("\n")
            _check_no_forbidden_paths(line, context=str(capture_path))
            if not line:
                continue
            if line.startswith("# "):
                body = line[2:]
                if ":" not in body:
                    continue
                key, val = body.split(":", 1)
                k_norm = key.strip()
                v_norm = val.strip()
                if k_norm == "inlist_sha256":
                    if v_norm:
                        inlists.append(v_norm)
                elif not seen_run and k_norm not in meta:
                    meta[k_norm] = v_norm
            elif line == "RUN":
                seen_run = True
            elif line.startswith("SCHEMA EOS "):
                if schema_line is not None and schema_line != line:
                    raise ValueError(f"{capture_path}: conflicting SCHEMA EOS")
                schema_line = line
            elif line.startswith("CONFIG EOS "):
                cur_cfg = line
            elif line.startswith("EOS "):
                if cur_cfg is None:
                    raise ValueError(
                        f"{capture_path}: EOS record before CONFIG EOS"
                    )
                site = int(line.split(" ")[1])
                records.append((cur_cfg, site, line))

    for req in _REQUIRED_META:
        if not meta.get(req):
            raise ValueError(
                f"{capture_path}: missing required header field {req!r}"
            )
    if schema_line is None:
        raise ValueError(f"{capture_path}: missing SCHEMA EOS line")
    if not records:
        raise ValueError(f"{capture_path}: no EOS records found")
    return meta, sorted(set(inlists)), schema_line, records


def _select_case_blocks(
    capture_path: pathlib.Path, target_n: int
) -> tuple[
    dict[str, str],
    list[str],
    str,
    list[tuple[str, list[tuple[tuple[int, ...], str]]]],
]:
    """Select up to ``target_n`` order-independent EOS records per case."""
    meta, inlists, schema_line, records = _parse_capture(capture_path)
    buckets: dict[tuple[str, int, tuple[int, ...]], list[str]] = {}
    for cfg_line, site, line in records:
        res = line.split(" ")[12].split(",")
        active = tuple(
            idx for idx in range(7) if _hex_to_f64(res[19 + idx]) > 0.0
        )
        buckets.setdefault((cfg_line, site, active), []).append(line)

    per_bucket = max(1, target_n // len(buckets))
    by_cfg: dict[str, list[tuple[tuple[int, ...], str]]] = {}
    for (cfg_line, _, active), rows in sorted(
        buckets.items(), key=lambda item: (item[0][1], item[0][2], item[0][0])
    ):
        rows_sorted = sorted(rows, key=_row_sort_key)
        for row in _pick_evenly(rows_sorted, per_bucket):
            by_cfg.setdefault(cfg_line, []).append((active, row))

    blocks: list[tuple[str, list[tuple[tuple[int, ...], str]]]] = []
    remaining = target_n
    for cfg_line, tagged_rows in sorted(by_cfg.items()):
        if remaining <= 0:
            break
        take = tagged_rows[:remaining]
        if take:
            blocks.append((cfg_line, take))
            remaining -= len(take)
    return meta, inlists, schema_line, blocks


def _format_mask(mask: tuple[int, ...]) -> str:
    """Format an active-component tuple as e.g. ``HELM+FreeEOS``."""
    if not mask:
        return "none"
    return "+".join(_COMP_NAMES[idx] for idx in mask)


def build_sample(
    capture_dirs: list[pathlib.Path], output_path: pathlib.Path
) -> int:
    """Write deterministic EOS regimes sample and return record count."""
    ref_meta: dict[str, str] | None = None
    ref_schema: str | None = None
    inlist_headers: list[str] = []
    selected_blocks: list[tuple[str, str, list[str]]] = []
    comp_counts: Counter[tuple[int, ...]] = Counter()
    total = 0

    for case_id, target_n in SOURCES:
        cap_path = _find_capture(capture_dirs, case_id)
        meta, inlists, schema_line, blocks = _select_case_blocks(
            cap_path, target_n
        )
        if ref_meta is None:
            ref_meta = dict(meta)
            ref_schema = schema_line
        else:
            for key in _REQUIRED_META:
                if meta[key] != ref_meta[key]:
                    raise ValueError(
                        f"{cap_path}: {key}={meta[key]!r} differs from"
                        f" {ref_meta[key]!r}"
                    )
            for key in _OPTIONAL_CONSISTENT_META:
                if (
                    key in meta
                    and key in ref_meta
                    and meta[key] != ref_meta[key]
                ):
                    raise ValueError(
                        f"{cap_path}: {key}={meta[key]!r} differs from"
                        f" {ref_meta[key]!r}"
                    )
            if schema_line != ref_schema:
                raise ValueError(
                    f"{cap_path}: SCHEMA EOS differs from prior capture"
                )
        for entry in inlists:
            inlist_headers.append(f"# inlist_sha256: {case_id} {entry}")
        for cfg_line, tagged_rows in blocks:
            rows = []
            for active, row in tagged_rows:
                comp_counts[active] += 1
                rows.append(row)
                total += 1
            selected_blocks.append((case_id, cfg_line, rows))

    assert ref_meta is not None and ref_schema is not None
    case_names = ", ".join(case_id.split("/", 1)[-1] for case_id, _ in SOURCES)
    comp_desc = ", ".join(
        f"{count} {_format_mask(mask)}"
        for mask, count in sorted(comp_counts.items())
    )
    out_lines: list[str] = [
        f"# case: multi-case EOS regimes sample ({case_names})",
        f"# mesa_version: {ref_meta['mesa_version']}",
        f"# compiler: {ref_meta['compiler']}",
        f"# mesa_sdk_version: {ref_meta['mesa_sdk_version']}",
        f"# omp_num_threads: {ref_meta['omp_num_threads']}",
    ]
    for opt_key in _OPTIONAL_CONSISTENT_META:
        if opt_key in ref_meta:
            out_lines.append(f"# {opt_key}: {ref_meta[opt_key]}")
    out_lines.extend(
        [
            "# produced by: benchmarks/fortran_mesa/replay/run_capture.py"
            " and benchmarks/fortran_mesa/replay/make_eos_regimes_sample.py;"
            " values are IEEE-754 binary64 bit patterns in hexadecimal",
            *inlist_headers,
            f"# sample: {total} EOS records across {len(SOURCES)} site-6"
            f" MESA {ref_meta['mesa_version']} runs ({comp_desc}) (#1505)",
            "RUN",
            ref_schema,
        ]
    )
    for case_id, cfg_line, rows in selected_blocks:
        out_lines.append(f"# case: {case_id}")
        out_lines.append(cfg_line)
        out_lines.extend(rows)

    text = "\n".join(out_lines) + "\n"
    _check_no_forbidden_paths(text, context=str(output_path))
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(text, encoding="utf-8")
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
