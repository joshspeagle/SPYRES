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
    ``benchmarks/dashboard/reach/<module>.toml``. Census hits are kept only
    on body statements of the routine (``body_lines``, read from the MESA
    source tree named by ``--mesa-src`` or ``MESA_DIR``), so a count gcov
    puts on a header, ``end``, ``use`` or declaration line never makes a
    line case-taken; ``report``, ``check`` and ``case-reached`` fail when
    the source tree is missing.
``check``
    Regenerates the report in memory and fails when the committed file
    differs, for example because the census has grown.
``census``
    Writes ``benchmarks/dashboard/reach/census.toml`` (target case ids from
    the case manifest, finished ids, their hash); ``--check`` compares.
``case-reached``
    Writes ``benchmarks/dashboard/reach/case_reached.toml``: for every
    routine the census cases that executed at least one of its body
    statements (``body_lines``; header, ``end``, ``use`` and declaration
    lines do not count), as a
    bitmask over the census case list (`#174`). The census directories must
    give exactly the committed ``census.toml`` case set; ``--check``
    compares. The routine table joins this map with the strict passes of
    the case table to derive its ``case_reached`` level.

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
from collections.abc import Sequence
from typing import Any

HERE = pathlib.Path(__file__).resolve().parent
REPO_ROOT = HERE.parents[2]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(HERE))

import aggregate_gcov  # noqa: E402
import body_lines  # noqa: E402
import run_gcov_cases  # noqa: E402

from spyres.testing.inventory import _oracle_reach, routine_gate  # noqa: E402

TAXONOMY_DIR = REPO_ROOT / "benchmarks/dashboard/test_taxonomy"
REACH_DIR = REPO_ROOT / "benchmarks/dashboard/reach"
SCHEMA_VERSION = 1
TAKEN_UNIT = _oracle_reach.TAKEN_UNIT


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


def overlay_build_files(overlay: pathlib.Path) -> list[str]:
    """Snapshot ``lib/`` and every ``<module>/make`` of the overlay.

    These are linked into each private tree, so a Makefile that rebuilds a
    library or writes ``.mod`` or ``.o`` files there would change the shared
    overlay; entries are ``<path> <size> <mtime_ns>``.
    """
    out = []
    dirs = [overlay / "lib", *sorted(overlay.glob("*/make"))]
    for d in dirs:
        for dirpath, _dirs, files in os.walk(d):
            for name in files:
                p = pathlib.Path(dirpath) / name
                st = p.stat()
                out.append(
                    f"{p.relative_to(overlay)} {st.st_size} {st.st_mtime_ns}"
                )
    return sorted(out)


def check_unchanged(
    overlay: pathlib.Path,
    before_caches: list[str],
    before_build: list[str],
    label: str,
) -> None:
    """Fail when a run changed the overlay's caches, libraries or objects."""
    for what, was, now in (
        ("caches", before_caches, overlay_cache_files(overlay)),
        ("lib/ or */make", before_build, overlay_build_files(overlay)),
    ):
        if now != was:
            changed = sorted(set(now) ^ set(was))
            raise SystemExit(
                f"{label}: run changed overlay {what}: {changed[:3]}"
            )
    if list(overlay.rglob("*.gcda")):
        raise SystemExit(f"{label}: .gcda leaked into the overlay")


def check_safety(
    overlay: pathlib.Path,
    mesa_dir: pathlib.Path | None,
    work_dir: pathlib.Path | None = None,
) -> None:
    """Refuse to run unless caches, gcda output and work sit outside MESA."""
    roots = [overlay] + ([mesa_dir] if mesa_dir else [])
    if work_dir is not None and not _outside(work_dir, *roots):
        raise SystemExit(
            f"refusing to run: --work-dir {work_dir} is inside MESA"
        )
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


def private_tree(
    overlay: pathlib.Path, dest: pathlib.Path, skip: str | None = None
) -> pathlib.Path:
    """Return a ``MESA_DIR`` whose entries link into the overlay, except data.

    Several readers write tables into ``data/*/cache`` whatever
    ``MESA_CACHES_DIR`` says (``kap`` writes ``kR_Z*.bin``, eosPC writes
    ``EXCOR7.bin``). Each ``data/<x>`` here links every overlay entry but
    ``cache``, which is a private empty directory, so the shared overlay's
    caches are never written. ``skip`` leaves one top-level entry for the
    caller.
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
        if ln.strip() and not ln.startswith(("make:", "make["))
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
    before_build = overlay_build_files(overlay)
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
    check_unchanged(overlay, before, before_build, stem)
    check_links(work / stem, overlay)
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
    overlay's coverage flags, and run with ``./rn`` (or, when ``test/rn`` is
    absent and ``test/ck`` exists, such as ``adipls/test/ck`` at MESA
    ``26.4.1``, run directly with ``./ck`` against the overlay's prebuilt
    instrumented binaries). Nothing in the overlay is written other than what
    the overlay safety check watches.
    """
    mod = reference[len(MODULE_HEX_PREFIX) :].split("/", 1)[0]
    has_rn = (overlay / mod / "test" / "rn").is_file()
    has_ck = (overlay / mod / "test" / "ck").is_file()
    if not has_rn and not has_ck:
        raise SystemExit(
            f"{reference}: no {mod}/test/rn or {mod}/test/ck in the overlay"
        )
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
    before_build = overlay_build_files(overlay)
    if has_rn:
        subprocess.run(["make", "-C", str(tdir / "make")], env=env, check=True)
        subprocess.run(["bash", "./rn"], cwd=tdir, env=env, check=True)
    else:
        # `adipls/test/ck` at MESA 26.4.1 runs prebuilt binaries in
        # `../adipack.c/bin` and checks `obs.txt` against `obs.test.txt`.
        subprocess.run(["bash", "./ck"], cwd=tdir, env=env, check=True)
    check_unchanged(overlay, before, before_build, mod)
    check_links(tree.parent, overlay)
    return {
        "reference": reference,
        "reference_sha256": "bundle-member",
        "rows": 0,
        "rows_differing_under_coverage": [],
        "routines": collect_hits(gcda, overlay, mapper),
    }


def case_target(repo_root: pathlib.Path = REPO_ROOT) -> list[str]:
    """Return the sorted ``suite/case`` ids of the case manifest."""
    raw = tomllib.loads(
        (repo_root / "benchmarks/history_harness/case_manifest.toml").read_text(
            encoding="utf-8"
        )
    )
    return sorted(f"{c['suite']}/{c['case']}" for c in raw["cases"])


def case_set_sha256(ids: list[str]) -> str:
    """Return the hash recorded for a set of case ids."""
    return hashlib.sha256("\n".join(sorted(ids)).encode()).hexdigest()


def _case_provenance(doc: dict[str, Any]) -> dict[str, str]:
    """Return sanitized provenance tags for one parsed census case."""
    prov = doc.get("provenance") or {}
    overlay = str(prov.get("overlay_dir", ""))
    env_raw = str(prov.get("environment", ""))
    if "/mnt/mesa-ci/" in overlay or env_raw == "hosted":
        env = "hosted"
    elif overlay or env_raw == "local":
        env = "local"
    else:
        env = "unknown"
    started_empty = doc.get("caches_dir_started_empty")
    if started_empty is True:
        cache = "cold"
    elif started_empty is False:
        cache = "warm"
    else:
        cache = "unknown"
    sha = str(prov.get("build_summary_sha256") or "unknown")
    return {
        "environment": env,
        "cache": cache,
        "build_summary_sha256": sha,
    }


class BodyFilter:
    """Keep a census hit only when it falls on a body statement.

    Args:
        mesa_src: Root of an unmodified MESA ``26.4.1`` source tree (with
            the bundled GYRE and ADIPLS sources unpacked), against whose
            files the census line numbers were recorded.
    """

    def __init__(self, mesa_src: pathlib.Path) -> None:
        self.mesa_src = mesa_src
        self._cache: dict[str, set[int]] = {}

    def lines(self, path: str) -> set[int]:
        """Return the body-statement lines of one upstream file.

        Raises:
            SystemExit: When the file is not in ``mesa_src``; a hit that
                cannot be classified is never kept by default.
        """
        if path not in self._cache:
            src = self.mesa_src / path
            if not src.is_file():
                raise SystemExit(
                    f"{path}: not in the MESA source tree {self.mesa_src}; "
                    "census hits cannot be classified"
                )
            text = src.read_text(encoding="utf-8", errors="replace")
            self._cache[path] = body_lines.body_statement_lines(text, path)
        return self._cache[path]

    def keep(self, key: str, hit: str) -> bool:
        """Return whether census hit ``hit`` of routine ``key`` is kept.

        ``hit`` is a line number of the routine's own file, or
        ``<included file>:<line>`` for a line of an included fragment.
        """
        if hit.isdigit():
            return int(hit) in self.lines(key.split(":", 1)[0])
        path, _, num = hit.rpartition(":")
        return num.isdigit() and int(num) in self.lines(path)


def load_census(
    census_dir: pathlib.Path | Sequence[pathlib.Path],
    body: BodyFilter | None = None,
) -> dict[str, Any]:
    """Union the ``hit_lines`` of every finished case across census dirs.

    Only ``status == "ok"`` runs count. Multiple directories (such as local
    and hosted sweeps) are merged by case id without single-build filtering,
    preferring cold-cache runs over warm-cache runs when a case appears in
    more than one directory. With ``body``, only hits on body statements are
    kept, and a routine left with none is not taken by that case.
    """
    dirs = (
        [pathlib.Path(census_dir)]
        if isinstance(census_dir, (str, pathlib.Path))
        else [pathlib.Path(d) for d in census_dir]
    )
    chosen: dict[str, tuple[dict[str, str], dict[str, Any]]] = {}
    for root in dirs:
        for f in sorted(root.glob("*.json")):
            if f.name.startswith("_"):
                continue
            d = json.loads(f.read_text())
            if d.get("status") != "ok":
                continue
            cid = d["case_id"]
            prov = _case_provenance(d)
            prev = chosen.get(cid)
            if prev is None or (
                prev[0]["cache"] != "cold" and prov["cache"] == "cold"
            ):
                chosen[cid] = (prov, d["routines"])
    taken: dict[str, set[str]] = collections.defaultdict(set)
    cases_by_key: dict[str, set[str]] = collections.defaultdict(set)
    case_provenance: list[dict[str, str]] = []
    counts: collections.Counter[tuple[str, str, str]] = collections.Counter()
    ids = sorted(chosen)
    for cid in ids:
        prov, routines = chosen[cid]
        case_provenance.append({"id": cid, **prov})
        counts[
            (
                prov["environment"],
                prov["cache"],
                prov["build_summary_sha256"],
            )
        ] += 1
        for k, v in routines.items():
            hits = set(map(str, v["hit_lines"]))
            if body is not None:
                hits = {h for h in hits if body.keep(k, h)}
            if hits:
                taken[k] |= hits
                cases_by_key[k].add(cid)
    provenance_counts = [
        {
            "environment": env,
            "cache": cache,
            "build_summary_sha256": bsha,
            "cases": n,
        }
        for (env, cache, bsha), n in sorted(counts.items())
    ]
    return {
        "cases": len(ids),
        "ids": ids,
        "sha": case_set_sha256(ids),
        "taken": taken,
        "cases_by_key": cases_by_key,
        "taken_unit": TAKEN_UNIT if body is not None else "lines",
        "case_provenance": case_provenance,
        "provenance_counts": provenance_counts,
    }


def format_provenance_summary(census: dict[str, Any]) -> str:
    """Return a concise summary of case counts per provenance bucket."""
    buckets = census.get("provenance_counts") or []
    if not buckets:
        return f"census provenance: {census['cases']} cases (untagged)"
    parts = [
        f"{b['cases']} {b['environment']}/{b['cache']}"
        f"({b['build_summary_sha256'][:12]})"
        for b in buckets
    ]
    return (
        "census provenance: "
        + ", ".join(parts)
        + "; warm runs may undercount cache-building routines"
    )


def census_toml(census: dict[str, Any], target: list[str]) -> str:
    """Return the text of ``reach/census.toml`` (case ids, no paths)."""
    extra = sorted(set(census["ids"]) - set(target))
    if extra:
        raise SystemExit(f"census cases not in the case manifest: {extra[:3]}")
    lines = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Census the reach reports were judged against: generated by",
        "# benchmarks/fortran_mesa/coverage/oracle_reach.py census.",
        "# target: every case of the case manifest. measured: finished",
        "# gcov runs. Exact credit needs measured == target.",
        "",
        "schema_version = 1",
        "",
        "[census]",
        f"target = {json.dumps(target)}",
        f"measured = {json.dumps(census['ids'])}",
        f'measured_sha256 = "{census["sha"]}"',
        "",
    ]
    for p in census.get("provenance_counts") or []:
        lines += [
            "[[provenance]]",
            f'environment = "{p["environment"]}"',
            f'cache = "{p["cache"]}"',
            f'build_summary_sha256 = "{p["build_summary_sha256"]}"',
            f"cases = {p['cases']}",
            "",
        ]
    for c in census.get("case_provenance") or []:
        lines += [
            "[[case]]",
            f'id = "{c["id"]}"',
            f'environment = "{c["environment"]}"',
            f'cache = "{c["cache"]}"',
            f'build_summary_sha256 = "{c["build_summary_sha256"]}"',
            "",
        ]
    text = "\n".join(lines)
    for row in (census.get("provenance_counts") or []) + (
        census.get("case_provenance") or []
    ):
        for key in ("environment", "cache", "build_summary_sha256"):
            val = row[key]
            if not re.fullmatch(r"[0-9a-zA-Z_.-]+", val):
                raise SystemExit(
                    f"census.toml invalid provenance {key}: {val!r}"
                )
    return text


CASE_REACHED_NAME = "case_reached.toml"


def case_reached_toml(census: dict[str, Any], committed_sha: str) -> str:
    """Return the text of ``reach/case_reached.toml``.

    Args:
        census: Result of `load_census`.
        committed_sha: ``measured_sha256`` of the committed ``census.toml``.

    Returns:
        TOML text: the census case ids and, per census routine key that some
        case executed, a lowercase hexadecimal bitmask in which bit ``i``
        is set when ``cases[i]`` executed at least one line of the routine.

    Raises:
        SystemExit: When the census is empty or its case set is not the
            committed one (regenerate ``census.toml`` first).
    """
    if census["cases"] == 0:
        raise SystemExit("refusing to write: the census has no finished case")
    if census["sha"] != committed_sha:
        raise SystemExit(
            "census directories give a case set other than census.toml's; "
            "run `census` first"
        )
    ids: list[str] = census["ids"]
    bit = {cid: 1 << i for i, cid in enumerate(ids)}
    lines = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        "# Case-reached map: generated by",
        "# benchmarks/fortran_mesa/coverage/oracle_reach.py case-reached;",
        "# do not edit.",
        "# Per MESA 26.4.1 routine (census key <file>:<routine id>), the",
        "# census cases that executed at least one of its body statements",
        "# (not its header, end, use or declaration lines), as a hexadecimal",
        "# bitmask: bit i is set for cases[i].",
        "# This is MESA-side evidence only. It shows that MESA ran the",
        "# routine in a case; it does not show that the Rust counterpart ran.",
        "",
        f"schema_version = {SCHEMA_VERSION}",
        "",
        "[census]",
        f'case_set_sha256 = "{census["sha"]}"',
        f'taken_unit = "{census["taken_unit"]}"',
        f"cases = {json.dumps(ids)}",
        "",
        "[routines]",
    ]
    for key in sorted(census["cases_by_key"]):
        mask = sum(bit[c] for c in census["cases_by_key"][key])
        lines.append(f'{json.dumps(key)} = "{mask:x}"')
    lines.append("")
    return "\n".join(lines)


def _key(routine_id: str) -> str:
    return routine_id.replace("::", ":", 1)


def resolve_key(routine_id: str, mapper: aggregate_gcov.InventoryMapper) -> str:
    """Return the census key of a taxonomy routine id, or refuse.

    The taxonomy may name a contained procedure by its bare name; the census
    uses ``file:parent::name`` (or ``@line`` for duplicates). Resolve through
    the same ``routine_gate`` matching the routine table uses. An id that
    does not name exactly one routine is an error, never an empty set.
    """
    path, _, name = routine_id.partition("::")
    rec = mapper.files.get(path)
    if rec is None:
        raise SystemExit(f"{routine_id}: file not in the routine inventory")
    rows = rec["routines"]
    hits = routine_gate.match_routines(name, rows)
    if len(hits) != 1:
        raise SystemExit(f"{routine_id}: matches {len(hits)} routines")
    key = f"{path}:{aggregate_gcov.canonical_routine_id(hits[0], rows)}"
    if key not in mapper.routines_by_key:
        raise SystemExit(f"{routine_id}: no census key {key}")
    return key


def _lines(vals: list[str]) -> list[Any]:
    out: list[Any] = [int(v) if v.isdigit() else v for v in vals]
    return sorted(out, key=lambda x: (isinstance(x, str), str(x).zfill(9)))


def build_report(
    module: str,
    census: dict[str, Any],
    hits_dir: pathlib.Path,
    mapper: aggregate_gcov.InventoryMapper,
) -> str:
    """Return the ``reach/<module>.toml`` text.

    Raises:
        SystemExit: On an empty census, a taxonomy id that names no single
            routine, or a hits directory with no usable source.
    """
    if census["cases"] == 0:
        raise SystemExit("refusing to report: the census has no finished case")
    ents = exact_entries(module)
    stored = {
        p.stem: json.loads(p.read_text())
        for p in sorted(hits_dir.glob("*.json"))
    }
    by_ref = {s["reference"]: s for s in stored.values()}
    # A source whose rows changed under coverage has no reach: the lines it
    # ran are not the lines the committed rows exercised.
    usable = {
        r for r, s in by_ref.items() if not s["rows_differing_under_coverage"]
    }
    per: dict[str, dict[str, Any]] = {}
    for e in ents:
        for r in e["routines"]:
            rec = per.setdefault(r, {"with": set(), "without": set()})
            ref = e["reference"]
            (rec["with"] if ref in usable else rec["without"]).add(ref)
    lines = [
        "# SPDX-License-Identifier: GPL-3.0-or-later",
        f"# Oracle reach report for {module}: generated by",
        "# benchmarks/fortran_mesa/coverage/oracle_reach.py; do not edit.",
        "# Unit: source lines (branches inside one line are not separated).",
        "# case_taken: body-statement lines the gcov census cases executed in",
        "# the routine (hits on its header, end, use or declaration lines",
        "# are dropped: they do not show that it ran).",
        "# unreached: case-taken lines no measured oracle source executes.",
        "# Reach is lines executed, not lines whose output a row compares: a",
        "# module-test or driver line counts when it runs, whether or not a",
        "# compared value depends on it.",
        "# Sources with no Fortran driver, or with rows that differ under",
        "# coverage, reach nothing (fail closed). A routine with no",
        "# case-taken lines has nothing to reach: it keeps credit if some",
        "# source is measured.",
        "",
        f"schema_version = {SCHEMA_VERSION}",
        "",
        "[census]",
        f"cases = {census['cases']}",
        f'case_set_sha256 = "{census["sha"]}"',
        f'taken_unit = "{census["taken_unit"]}"',
        "",
    ]
    for ref, src in sorted(by_ref.items()):
        lines += [
            "[[source]]",
            f'reference = "{ref}"',
            f'reference_sha256 = "{src["reference_sha256"]}"',
            f"rows = {src['rows']}",
            "rows_differing_under_coverage = "
            f"{json.dumps(src['rows_differing_under_coverage'])}",
            "",
        ]
    for rid in sorted(per):
        key = resolve_key(rid, mapper)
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


def _body_filter(mesa_src: pathlib.Path | None) -> BodyFilter:
    """Return the body filter for ``--mesa-src`` (default ``$MESA_DIR``)."""
    root = mesa_src or pathlib.Path(os.environ.get("MESA_DIR", "").strip())
    if not str(root) or str(root) == "." or not root.is_dir():
        raise SystemExit(
            "--mesa-src (or MESA_DIR) must name the MESA 26.4.1 source tree "
            "the census lines refer to"
        )
    return BodyFilter(root)


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("run", "report", "check"):
        p = sub.add_parser(name)
        p.add_argument("module")
        p.add_argument("--work-dir", type=pathlib.Path, required=True)
    sub.choices["run"].add_argument(
        "--overlay", type=pathlib.Path, required=True
    )
    for name in ("report", "check"):
        sub.choices[name].add_argument(
            "--census-dir",
            action="append",
            type=pathlib.Path,
            required=True,
        )
        sub.choices[name].add_argument(
            "--mesa-src", type=pathlib.Path, default=None
        )
    pc = sub.add_parser("census")
    pc.add_argument(
        "--census-dir",
        action="append",
        type=pathlib.Path,
        required=True,
    )
    pc.add_argument("--check", action="store_true")
    pr = sub.add_parser("case-reached")
    pr.add_argument(
        "--census-dir",
        action="append",
        type=pathlib.Path,
        required=True,
    )
    pr.add_argument("--check", action="store_true")
    pr.add_argument("--mesa-src", type=pathlib.Path, default=None)
    ns = ap.parse_args(argv)
    if ns.cmd == "case-reached":
        census = load_census(ns.census_dir, _body_filter(ns.mesa_src))
        print(format_provenance_summary(census))
        committed = tomllib.loads(
            (REACH_DIR / "census.toml").read_text(encoding="utf-8")
        )["census"]["measured_sha256"]
        text = case_reached_toml(census, committed)
        path = REACH_DIR / CASE_REACHED_NAME
        if ns.check:
            same = path.is_file() and path.read_text(encoding="utf-8") == text
            print(f"{CASE_REACHED_NAME} is " + ("current" if same else "stale"))
            return 0 if same else 1
        path.write_text(text, encoding="utf-8")
        print(f"wrote {CASE_REACHED_NAME} ({len(census['cases_by_key'])} keys)")
        return 0
    if ns.cmd == "census":
        census = load_census(ns.census_dir)
        print(format_provenance_summary(census))
        text = census_toml(census, case_target())
        path = REACH_DIR / "census.toml"
        if ns.check:
            same = path.is_file() and path.read_text(encoding="utf-8") == text
            print("census.toml is " + ("current" if same else "stale"))
            return 0 if same else 1
        REACH_DIR.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        print(f"wrote {path.name}")
        return 0
    work: pathlib.Path = ns.work_dir
    hits_dir = work / ns.module / "hits"
    if ns.cmd == "run":
        mesa = os.environ.get("MESA_DIR", "").strip()
        check_safety(
            ns.overlay,
            pathlib.Path(mesa) if mesa else None,
            ns.work_dir.resolve(),
        )
        mapper = aggregate_gcov.InventoryMapper(REPO_ROOT)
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
    census = load_census(ns.census_dir, _body_filter(ns.mesa_src))
    print(format_provenance_summary(census))
    text = build_report(
        ns.module, census, hits_dir, aggregate_gcov.InventoryMapper(REPO_ROOT)
    )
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
