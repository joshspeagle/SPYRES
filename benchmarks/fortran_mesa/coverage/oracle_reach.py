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
``check``
    Regenerates the report in memory and fails when the committed file
    differs, for example because the census has grown.

Overlay safety (enforced by ``run``, which refuses otherwise):
``MESA_CACHES_DIR`` and ``GCOV_PREFIX`` must be set and resolve outside the
overlay and the pristine ``MESA_DIR``; the overlay's ``data/*/cache``
directories must be unchanged by every driver run (name, size, content
hash), and no ``.gcda`` may appear in the overlay.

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
import re
import shlex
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

    Each entry is ``<path> <size> <sha256>``. Content, not mtime, because the
    eosPC reader rewrites ``EXCOR7.bin`` (same bytes) wherever it runs and
    ignores ``MESA_CACHES_DIR``; a regeneration is harmless, a new or
    different file is not.
    """
    out = []
    for p in (overlay / "data").glob("*/cache/**/*"):
        if p.is_file():
            out.append(
                f"{p.relative_to(overlay)} {p.stat().st_size} {sha256_file(p)}"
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


SEED_CACHES: list[str] = []
"""Data dirs whose private cache is seeded from the pristine ``MESA_DIR``."""


def private_tree(
    overlay: pathlib.Path, dest: pathlib.Path, skip: str | None = None
) -> pathlib.Path:
    """Return a ``MESA_DIR`` whose entries link into the overlay, except data.

    Several readers write tables into ``data/*/cache`` whatever
    ``MESA_CACHES_DIR`` says (``kap`` writes ``kR_Z*.bin``, eosPC writes
    ``EXCOR7.bin``). Each ``data/<x>`` here links every overlay entry but
    ``cache``, which is a private directory (empty, or a copy of the pristine
    tree's cache for the names in ``SEED_CACHES``: the reference oracles were
    written with those tables present, and some drivers stop early without
    them), so the shared overlay is never written. ``skip`` leaves one
    top-level entry for the caller.
    """
    # MESA reads some data files through ``character(len=256)`` names, and a
    # longer path is silently truncated: keep ``--work-dir`` short.
    if len(str(dest.resolve())) > 100:
        raise SystemExit(f"work path too long (> 100 chars): {dest}")
    if dest.exists():
        shutil.rmtree(dest)
    dest.mkdir(parents=True)
    for ent in overlay.iterdir():
        if ent.name not in ("data", skip):
            (dest / ent.name).symlink_to(ent)
    (dest / "data").mkdir()
    for ent in (overlay / "data").iterdir():
        if not ent.is_dir() or ent.is_symlink():
            (dest / "data" / ent.name).symlink_to(ent)
            continue
        sub = dest / "data" / ent.name
        sub.mkdir()
        for inner in ent.iterdir():
            if inner.name == "cache":
                (sub / "cache").mkdir()
                pristine = os.environ.get("MESA_DIR", "").strip()
                if ent.name in SEED_CACHES and pristine:
                    src = pathlib.Path(pristine) / "data" / ent.name / "cache"
                    if src.is_dir():
                        shutil.copytree(src, sub / "cache", dirs_exist_ok=True)
            else:
                (sub / inner.name).symlink_to(inner)
    return dest


def check_links(root: pathlib.Path, overlay: pathlib.Path) -> None:
    """Refuse when any link under ``root`` resolves into an overlay cache dir.

    A driver Makefile may link ``cache/EXCOR7.bin`` into ``$MESA_DIR/data``;
    with an empty cache that link dangles and a writer would create the file
    through it. Under the private tree it lands in a private directory, and
    this check proves no link reaches ``overlay/data/*/cache``.
    """
    base = os.path.realpath(overlay / "data")
    for dirpath, dirs, files in os.walk(root, followlinks=False):
        for name in dirs + files:
            path = pathlib.Path(dirpath) / name
            if not path.is_symlink():
                continue
            real = os.path.realpath(path)
            parts = pathlib.Path(real).parts
            if real.startswith(base + os.sep) and "cache" in parts:
                raise SystemExit(f"link {path} resolves into overlay: {real}")


def _generate_lines(src: pathlib.Path, make_args: list[str]) -> list[str]:
    """Return the shell lines ``make -n generate`` would run, in order."""
    proc = subprocess.run(
        ["make", "-n", "-C", str(src), *make_args, "generate"],
        check=True,
        capture_output=True,
        text=True,
    )
    joined = proc.stdout.replace("\\\n", " ")
    return [
        ln
        for ln in joined.splitlines()
        if ln.strip() and not ln.startswith(("make", "mkdir"))
    ]


def run_driver_dir(
    ddir: pathlib.Path,
    refs: list[str],
    overlay: pathlib.Path,
    work: pathlib.Path,
    mapper: aggregate_gcov.InventoryMapper,
) -> dict[str, dict[str, Any]]:
    """Run a driver directory under coverage; return hits per reference.

    The Makefile's own ``generate`` commands run one by one in a private copy
    of the directory, each with its own ``GCOV_PREFIX``. A reference gets the
    hits of the commands that name its file, so a Makefile with several
    drivers (``rates_oracles``) does not credit one driver's coverage to
    another driver's rows.
    """
    sdk = os.environ["MESASDK_ROOT"]
    stem = ddir.name
    src = work / stem / "src"
    if src.exists():
        shutil.rmtree(src)
    shutil.copytree(ddir, src, ignore=shutil.ignore_patterns("build"))
    # Makefiles may reach committed fixtures through ``../../../crates/...``
    # (the copy sits three levels below ``work.parent``, as the directory
    # sits three below the repository root).
    crates = work.parent / "crates"
    if not crates.exists():
        crates.symlink_to(REPO_ROOT / "crates")
    mesa = private_tree(overlay, work / stem / "mesa")
    env = dict(os.environ, GCOV_PREFIX_STRIP="0")
    env.update(MESA_DIR=str(mesa), MESASDK_ROOT=sdk)
    make_args = [f"MESA_DIR={mesa}", f"FC={sdk}/bin/gfortran --coverage"]
    before = overlay_cache_files(overlay)
    has_generate = re.search(
        r"^generate\s*:", (src / "Makefile").read_text(), re.MULTILINE
    )
    if has_generate:
        subprocess.run(
            ["make", "-C", str(src), *make_args, "all"], env=env, check=True
        )
        lines = _generate_lines(src, make_args)
    else:
        # ``all`` builds and runs the driver (autodiff_* Makefiles): one
        # command, credited to every reference of the directory.
        lines = ["make -C . " + " ".join(shlex.quote(a) for a in make_args)]
    gcda_root = pathlib.Path(os.environ["GCOV_PREFIX"]) / stem
    for i, line in enumerate(lines):
        gcda = gcda_root / str(i)
        gcda.mkdir(parents=True, exist_ok=True)
        subprocess.run(
            ["bash", "-c", line],
            cwd=src,
            env=dict(env, GCOV_PREFIX=str(gcda)),
            check=True,
        )
    after = overlay_cache_files(overlay)
    if after != before:
        changed = sorted(set(after) ^ set(before))
        raise SystemExit(
            f"{stem}: driver changed overlay caches: {changed[:3]}"
        )
    check_links(work / stem, overlay)
    if list(overlay.rglob("*.gcda")):
        raise SystemExit(f"{stem}: .gcda leaked into the overlay")
    out: dict[str, dict[str, Any]] = {}
    for ref in refs:
        name = pathlib.PurePosixPath(ref).name
        idx = [
            i for i, ln in enumerate(lines) if name in ln or not has_generate
        ]
        if not idx:
            raise SystemExit(f"{ref}: no generate command names {name}")
        got, want = _data_rows(src / name), _data_rows(REPO_ROOT / ref)
        if len(got) != len(want):
            raise SystemExit(f"{stem}: instrumented row count differs: {ref}")
        # --coverage can change optimiser choices that -fno-sign-zero leaves
        # open (a -0.0 versus +0.0 result); such rows call the same routines.
        differing = [
            i + 1
            for i, (a, b) in enumerate(zip(got, want, strict=True))
            if a != b
        ]
        hits: dict[str, set[str]] = collections.defaultdict(set)
        for i in idx:
            for k, v in collect_hits(
                gcda_root / str(i), overlay, mapper
            ).items():
                hits[k] |= set(v)
        out[ref] = {
            "reference": ref,
            "reference_sha256": sha256_file(REPO_ROOT / ref),
            "rows": len(want),
            "rows_differing_under_coverage": differing,
            "routines": {k: sorted(v) for k, v in hits.items()},
        }
    return out


def collect_hits(
    gcda: pathlib.Path,
    overlay: pathlib.Path,
    mapper: aggregate_gcov.InventoryMapper,
) -> dict[str, list[str]]:
    """Map the ``.gcda`` files under ``gcda`` to hit lines per routine."""
    pairs: list[tuple[pathlib.Path, pathlib.Path | None]] = [
        (a, b) for a, b in run_gcov_cases.collect_gcda_pairs(gcda.resolve())
    ]
    docs = aggregate_gcov.run_gcov_staged(pairs, aggregate_gcov.find_gcov_bin())
    cov = aggregate_gcov.extract_gcov_coverage(docs, mapper, overlay, None)
    return {
        k: sorted(map(str, v["hit_lines"]))
        for k, v in cov["routines"].items()
        if v["hit_lines"]
    }


MODULE_HEX_PREFIX = "mesa_module_hex:"


def run_module_test(
    reference: str,
    overlay: pathlib.Path,
    work: pathlib.Path,
    mapper: aggregate_gcov.InventoryMapper,
) -> dict[str, Any]:
    """Run MESA's own ``<module>/test`` under coverage for a module-hex entry.

    The module's ``test/`` directory is copied into a scratch tree whose other
    entries link into the overlay (the test makefile finds the
    overlay's libraries through ``MESA_DIR = ../../..``), rebuilt with the
    overlay's coverage flags, and run with ``./rn``. Nothing in the overlay is
    written other than what the overlay safety check watches.
    """
    mod = reference[len(MODULE_HEX_PREFIX) :].split("/", 1)[0]
    if not (overlay / mod / "test" / "rn").is_file():
        raise SystemExit(f"{reference}: no {mod}/test/rn in the overlay")
    tree = private_tree(overlay, work / f"{mod}_module_test" / "mesa", skip=mod)
    (tree / mod).mkdir()
    for ent in (overlay / mod).iterdir():
        if ent.name != "test":
            (tree / mod / ent.name).symlink_to(ent)
    skip = shutil.ignore_patterns(
        "*.o", "*.mod", "*.gcno", "*.gcda", "tester", "test_quietly"
    )
    shutil.copytree(overlay / mod / "test", tree / mod / "test", ignore=skip)
    tdir = tree / mod / "test"
    gcda = pathlib.Path(os.environ["GCOV_PREFIX"]) / f"{mod}_module_test"
    gcda.mkdir(parents=True, exist_ok=True)
    env = dict(os.environ, GCOV_PREFIX=str(gcda), GCOV_PREFIX_STRIP="0")
    env.update(OMP_NUM_THREADS="1", MESASDK_ROOT=os.environ["MESASDK_ROOT"])
    env.pop("MESA_DIR", None)
    before = overlay_cache_files(overlay)
    subprocess.run(["make", "-C", str(tdir / "make")], env=env, check=True)
    subprocess.run(["bash", "./rn"], cwd=tdir, env=env, check=True)
    after = overlay_cache_files(overlay)
    if after != before:
        changed = sorted(set(after) ^ set(before))
        raise SystemExit(f"{mod}: test changed overlay caches: {changed[:3]}")
    check_links(tree.parent, overlay)
    if list(overlay.rglob("*.gcda")):
        raise SystemExit(f"{mod}: .gcda leaked into the overlay")
    return {
        "reference": reference,
        "reference_sha256": "bundle-member",
        "rows": 0,
        "rows_differing_under_coverage": [],
        "routines": collect_hits(gcda, overlay, mapper),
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
    for name in ("run", "report", "check"):
        p = sub.add_parser(name)
        p.add_argument("module")
        p.add_argument("--work-dir", type=pathlib.Path, required=True)
    sub.choices["run"].add_argument(
        "--seed-cache",
        action="append",
        default=[],
        help="data dir (e.g. rates_data) whose cache is copied from MESA_DIR",
    )
    sub.choices["run"].add_argument(
        "--overlay", type=pathlib.Path, required=True
    )
    for name in ("report", "check"):
        sub.choices[name].add_argument(
            "--census-dir", type=pathlib.Path, required=True
        )
    ns = ap.parse_args(argv)
    work: pathlib.Path = ns.work_dir
    hits_dir = work / ns.module / "hits"
    if ns.cmd == "run":
        mesa = os.environ.get("MESA_DIR", "").strip()
        check_safety(ns.overlay, pathlib.Path(mesa) if mesa else None)
        mapper = aggregate_gcov.InventoryMapper(REPO_ROOT)
        SEED_CACHES.extend(ns.seed_cache)
        if hits_dir.exists():
            shutil.rmtree(hits_dir)
        hits_dir.mkdir(parents=True)
        refs = sorted({e["reference"] for e in exact_entries(ns.module)})
        by_dir: dict[pathlib.Path, list[str]] = collections.defaultdict(list)
        for ref in refs:
            if ref.startswith(MODULE_HEX_PREFIX):
                res = run_module_test(ref, ns.overlay, work / ns.module, mapper)
                name = ref[len(MODULE_HEX_PREFIX) :].split("/", 1)[0] + "_test"
                (hits_dir / f"{name}.json").write_text(json.dumps(res))
                print(f"ran {ref}: {len(res['routines'])} routines hit")
            elif (ddir := driver_dir(ref)) is not None:
                by_dir[ddir].append(ref)
            else:
                print(f"no driver (fail closed): {ref}")
        for ddir, drefs in by_dir.items():
            for ref, res in run_driver_dir(
                ddir, drefs, ns.overlay, work / ns.module, mapper
            ).items():
                name = pathlib.PurePosixPath(ref).stem
                (hits_dir / f"{name}.json").write_text(json.dumps(res))
                print(f"ran {ref}: {len(res['routines'])} routines hit")
        return 0
    census = load_census(ns.census_dir)
    text = build_report(ns.module, census, hits_dir)
    if ns.cmd == "check":
        have = (REACH_DIR / f"{ns.module}.toml").read_text(encoding="utf-8")
        if have != text:
            print(
                f"reach/{ns.module}.toml is stale against the census "
                f"({census['cases']} cases now); regenerate with `report`"
            )
            return 1
        print(f"reach/{ns.module}.toml is current ({census['cases']} cases)")
        return 0
    REACH_DIR.mkdir(parents=True, exist_ok=True)
    (REACH_DIR / f"{ns.module}.toml").write_text(text)
    print(f"wrote reach/{ns.module}.toml ({census['cases']} cases)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
