# SPDX-License-Identifier: GPL-3.0-or-later
"""Oracle reach report: which MESA lines do the exact oracles reach?

``oracle_exact`` credit comes from ``[[tests.oracles]]`` routine lists in
``benchmarks/dashboard/test_taxonomy/<module>.toml``. This tool measures, for
every routine so credited, the lines the 106-case MESA ``26.4.1`` gcov census
shows the cases executing ("case-taken") and the subset that no credited
oracle source executes ("unreached"). A routine whose unreached list is
non-empty has no evidence that its oracle rows cover what the cases run.

Steps:

``run``
    Builds and runs each Fortran driver behind a module's exact oracle
    entries against the gcov overlay (``build_gcov_overlay.sh``), with
    ``FC="<sdk gfortran> --coverage"``, and stores per-routine hit lines under
    ``--work-dir``. The driver is the oracle's own Makefile (the directory of
    its ``reference`` file); its data rows must equal the committed reference.
``report``
    Joins the stored driver hits with the census and writes
    ``benchmarks/dashboard/reach/<module>.toml``.

Overlay safety (enforced by ``run``, which refuses otherwise):
``MESA_CACHES_DIR`` and ``GCOV_PREFIX`` must be set and resolve outside the
overlay and the pristine ``MESA_DIR``; the overlay's ``data/*/cache``
directories must be unchanged by every driver run (name, size, mtime), and no
``.gcda`` may appear in the overlay.

Blind spots, stated in every report: the unit is a source line, so a branch
inside one line (``merge``, ``a .and. b`` short circuits, ``min``/``max``) is
not distinguished; the census may cover fewer than 106 cases (the report pins
the case count and a hash of the case set); sources with no Fortran driver
(replay captures, module-hex outputs, golden text, scripts) have no
measured reach, so their routines count as reaching nothing.
"""

from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import pathlib
import shutil
import subprocess
import sys
import tomllib
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(HERE))

import aggregate_gcov  # noqa: E402
import run_gcov_cases  # noqa: E402

TAXONOMY_DIR = REPO_ROOT / "benchmarks/dashboard/test_taxonomy"
REACH_DIR = REPO_ROOT / "benchmarks/dashboard/reach"
SCHEMA_VERSION = 1


def sha256_file(path: pathlib.Path) -> str:
    """Return the SHA-256 hex digest of a file."""
    return hashlib.sha256(path.read_bytes()).hexdigest()


def exact_entries(module: str) -> list[dict[str, Any]]:
    """Return the ``precision = "exact"`` oracle entries of a module."""
    tax = tomllib.loads((TAXONOMY_DIR / f"{module}.toml").read_text())
    return [
        o
        for t in tax.get("tests", [])
        for o in t.get("oracles", [])
        if o.get("precision") == "exact"
    ]


def driver_dir(reference: str) -> pathlib.Path | None:
    """Return the Makefile directory of a repository reference, if any."""
    ref = REPO_ROOT / reference
    if ":" in reference or not ref.is_file():
        return None
    d = ref.parent
    return d if (d / "Makefile").is_file() else None


def _outside(path: pathlib.Path, *roots: pathlib.Path) -> bool:
    p = path.resolve()
    return all(p != r.resolve() and r.resolve() not in p.parents for r in roots)


def overlay_cache_files(overlay: pathlib.Path) -> list[str]:
    """Snapshot every file under the overlay's ``data/*/cache`` directories.

    Each entry is ``<path> <size> <mtime_ns>``, so a rewrite shows up even
    when the name is unchanged.
    """
    out = []
    for p in (overlay / "data").glob("*/cache/**/*"):
        if p.is_file():
            st = p.stat()
            out.append(
                f"{p.relative_to(overlay)} {st.st_size} {st.st_mtime_ns}"
            )
    return sorted(out)


def check_safety(overlay: pathlib.Path, mesa_dir: pathlib.Path | None) -> None:
    """Refuse to run unless caches and gcda output sit outside the overlay."""
    roots = [overlay] + ([mesa_dir] if mesa_dir else [])
    for var in ("MESA_CACHES_DIR", "GCOV_PREFIX"):
        val = os.environ.get(var, "").strip()
        if not val:
            raise SystemExit(f"refusing to run: {var} is not set")
        if not _outside(pathlib.Path(val), *roots):
            raise SystemExit(f"refusing to run: {var}={val} is inside MESA")
    # The census itself may have left a cache the eosPC reader ignores
    # MESA_CACHES_DIR for (EXCOR7.bin); runs must leave the snapshot unchanged.


def _data_rows(path: pathlib.Path) -> list[str]:
    return [
        ln for ln in path.read_text().splitlines() if not ln.startswith("#")
    ]


def run_driver(
    reference: str,
    overlay: pathlib.Path,
    work: pathlib.Path,
    mapper: aggregate_gcov.InventoryMapper,
) -> dict[str, Any]:
    """Run one oracle driver under coverage; return per-routine hit lines."""
    ddir = driver_dir(reference)
    if ddir is None:
        raise SystemExit(f"{reference}: no Makefile driver beside reference")
    sdk = os.environ["MESASDK_ROOT"]
    stem = ddir.name
    # Some drivers open files relative to ``build/``: run a private copy so
    # the repository tree is never written.
    src = work / stem / "src"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(ddir, src, ignore=shutil.ignore_patterns("build"))
    out = work / stem / "out.tsv"
    gcda = pathlib.Path(os.environ["GCOV_PREFIX"]) / stem
    gcda.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GCOV_PREFIX=str(gcda), GCOV_PREFIX_STRIP="0")
    env.update(MESA_DIR=str(overlay), MESASDK_ROOT=sdk)
    cmd = [
        "make",
        "-C",
        str(src),
        f"MESA_DIR={overlay}",
        f"OUT={out}",
        f"FC={sdk}/bin/gfortran --coverage",
        "generate",
    ]
    before = overlay_cache_files(overlay)
    subprocess.run(cmd, env=env, check=True)
    after = overlay_cache_files(overlay)
    if after != before:
        changed = sorted(set(after) ^ set(before))
        raise SystemExit(
            f"{stem}: driver changed overlay caches: {changed[:3]}"
        )
    if list(overlay.rglob("*.gcda")):
        raise SystemExit(f"{stem}: .gcda leaked into the overlay")
    got, want = _data_rows(out), _data_rows(REPO_ROOT / reference)
    if len(got) != len(want):
        raise SystemExit(f"{stem}: instrumented row count differs: {reference}")
    # --coverage can change optimiser choices that -fno-sign-zero leaves open
    # (a -0.0 versus +0.0 result); such rows still call the same routines.
    differing = [
        i + 1 for i, (a, b) in enumerate(zip(got, want, strict=True)) if a != b
    ]
    pairs: list[tuple[pathlib.Path, pathlib.Path | None]] = [
        (a, b) for a, b in run_gcov_cases.collect_gcda_pairs(gcda.resolve())
    ]
    docs = aggregate_gcov.run_gcov_staged(pairs, aggregate_gcov.find_gcov_bin())
    cov = aggregate_gcov.extract_gcov_coverage(docs, mapper, overlay, None)
    hits = {
        k: sorted(map(str, v["hit_lines"]))
        for k, v in cov["routines"].items()
        if v["hit_lines"]
    }
    return {
        "reference": reference,
        "reference_sha256": sha256_file(REPO_ROOT / reference),
        "rows": len(want),
        "rows_differing_under_coverage": differing,
        "routines": hits,
    }


def load_census(census_dir: pathlib.Path) -> dict[str, Any]:
    """Union the ``hit_lines`` of every finished case of the census."""
    taken: dict[str, set[str]] = collections.defaultdict(set)
    ids: list[str] = []
    for f in sorted(census_dir.glob("*.json")):
        if f.name.startswith("_"):
            continue
        d = json.loads(f.read_text())
        if d.get("status") != "ok":
            continue
        ids.append(d["case_id"])
        for k, v in d["routines"].items():
            taken[k] |= set(map(str, v["hit_lines"]))
    digest = hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()
    return {"cases": len(ids), "sha": digest, "taken": taken}


def _key(routine_id: str) -> str:
    return routine_id.replace("::", ":", 1)


def _lines(vals: list[str]) -> list[Any]:
    out: list[Any] = [int(v) if v.isdigit() else v for v in vals]
    return sorted(out, key=lambda x: (isinstance(x, str), str(x).zfill(9)))


def build_report(
    module: str, census: dict[str, Any], hits_dir: pathlib.Path
) -> str:
    """Return the ``reach/<module>.toml`` text."""
    ents = exact_entries(module)
    stored = {
        p.stem: json.loads(p.read_text())
        for p in sorted(hits_dir.glob("*.json"))
    }
    by_ref = {s["reference"]: s for s in stored.values()}
    per: dict[str, dict[str, Any]] = {}
    for e in ents:
        for r in e["routines"]:
            rec = per.setdefault(r, {"with": set(), "without": set()})
            ref = e["reference"]
            (rec["with"] if ref in by_ref else rec["without"]).add(ref)
    lines = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        f"# Oracle reach report for {module}: generated by",
        "# benchmarks/fortran_mesa/coverage/oracle_reach.py; do not edit.",
        "# Unit: source lines (branches inside one line are not separated).",
        "# case_taken: lines the gcov census cases executed in the routine.",
        "# unreached: case-taken lines no measured oracle source executes.",
        "# Sources without a Fortran driver reach nothing (fail closed).",
        "",
        f"schema_version = {SCHEMA_VERSION}",
        "",
        "[census]",
        f"cases = {census['cases']}",
        f'case_set_sha256 = "{census["sha"]}"',
        "",
    ]
    for ref, s in sorted(by_ref.items()):
        lines += [
            "[[source]]",
            f'reference = "{ref}"',
            f'reference_sha256 = "{s["reference_sha256"]}"',
            f"rows = {s['rows']}",
            "rows_differing_under_coverage = "
            f"{json.dumps(s['rows_differing_under_coverage'])}",
            "",
        ]
    for rid in sorted(per):
        key = _key(rid)
        taken = census["taken"].get(key, set())
        reached: set[str] = set()
        for ref in per[rid]["with"]:
            reached |= set(by_ref[ref]["routines"].get(key, []))
        miss = _lines(sorted(taken - reached))
        lines += [
            "[[routine]]",
            f'id = "{rid}"',
            f"case_taken_count = {len(taken)}",
            f"unreached_count = {len(miss)}",
            f"unreached = {json.dumps(miss)}",
            f"sources = {json.dumps(sorted(per[rid]['with']))}",
            f"unmeasured_sources = {json.dumps(sorted(per[rid]['without']))}",
            "",
        ]
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report"):
        p = sub.add_parser(name)
        p.add_argument("module")
        p.add_argument("--work-dir", type=pathlib.Path, required=True)
    sub.choices["run"].add_argument(
        "--overlay", type=pathlib.Path, required=True
    )
    sub.choices["report"].add_argument(
        "--census-dir", type=pathlib.Path, required=True
    )
    ns = ap.parse_args(argv)
    work: pathlib.Path = ns.work_dir
    hits_dir = work / ns.module / "hits"
    if ns.cmd == "run":
        mesa = os.environ.get("MESA_DIR", "").strip()
        check_safety(ns.overlay, pathlib.Path(mesa) if mesa else None)
        mapper = aggregate_gcov.InventoryMapper(REPO_ROOT)
        hits_dir.mkdir(parents=True, exist_ok=True)
        refs = sorted({e["reference"] for e in exact_entries(ns.module)})
        for ref in refs:
            if driver_dir(ref) is None:
                print(f"no driver (fail closed): {ref}")
                continue
            res = run_driver(ref, ns.overlay, work / ns.module, mapper)
            name = driver_dir(ref).name  # type: ignore[union-attr]
            (hits_dir / f"{name}.json").write_text(json.dumps(res))
            print(f"ran {ref}: {len(res['routines'])} routines hit")
        return 0
    census = load_census(ns.census_dir)
    text = build_report(ns.module, census, hits_dir)
    REACH_DIR.mkdir(parents=True, exist_ok=True)
    (REACH_DIR / f"{ns.module}.toml").write_text(text)
    print(f"wrote reach/{ns.module}.toml ({census['cases']} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
