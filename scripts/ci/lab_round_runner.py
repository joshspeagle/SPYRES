#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Planner and per-group runner for the hosted ``lab-round.yml`` workflow.

Subcommands:
    plan  --manifest PATH [--parts SPEC] [--github-output PATH]
    run   --manifest PATH --group-id ID --parts CSV --bins-dir DIR
          --repl-root DIR --mesa-dir DIR --data-dir DIR --cache-dir DIR
          --out-dir DIR [--on-demand-dir DIR] [--engine-commit SHA]
          [--timeout-margin FLOAT]

No machine paths are hardcoded; all directories come from CLI arguments or
standard environment variables.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import pathlib
import re
import shutil
import subprocess
import time
from typing import Any

csv.field_size_limit(10**9)

YEAR_S = 365.25 * 86400.0

BANNED_ENV = frozenset(
    {
        "STAR_MESH_PLANNER",
        "STAR_MESH_ONE_SIDED",
        "STAR_MIX_CARRIES_HEAT",
        "STAR_GRADT_FLOOR",
        "STAR_ALLOW_MISSING",
        "STAR_SPECIES_D",
    }
)

HIST_KEYS = (
    "star_age",
    "star_mass",
    "log_L",
    "log_Teff",
    "log_R",
    "log_center_Rho",
    "log_center_T",
    "he_core_mass",
    "co_core_mass",
    "fe_core_mass",
    "mass_conv_core",
    "center_h1",
    "center_he4",
    "num_zones",
)

BINARY_KEYS = (
    "age_yr",
    "period_days",
    "m1_msun",
    "m2_msun",
    "lg_mdot",
    "rl1",
    "rl2",
)

RUNNERS = (
    "case_run",
    "binary_case_run",
    "multi_stars_run",
    "astero_run",
)


def sha256_of(path: pathlib.Path) -> str:
    """Return lower-case hex SHA-256 digest of ``path``."""
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def load_manifest(path: pathlib.Path) -> list[dict[str, Any]]:
    """Load and validate manifest entries."""
    payload = json.loads(path.read_text(encoding="utf-8"))
    entries = list(payload["entries"])
    seen: set[str] = set()
    for e in entries:
        rid = str(e["run_id"])
        if rid in seen:
            raise ValueError(f"Duplicate run_id in manifest: {rid}")
        seen.add(rid)
        if e["runner"] not in RUNNERS:
            raise ValueError(f"Unknown runner for {rid}: {e['runner']}")
    return entries


def build_groups(
    entries: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """Group chained entries by ``depends_on`` so chains run in one job."""
    by_id = {str(e["run_id"]): e for e in entries}
    children: dict[str, list[str]] = {}
    for rid, e in by_id.items():
        parent = e.get("depends_on")
        if parent:
            if parent not in by_id:
                raise ValueError(f"{rid} depends_on unknown part {parent!r}")
            children.setdefault(str(parent), []).append(rid)

    groups: list[dict[str, Any]] = []
    used_ids: set[str] = set()
    for rid in sorted(by_id):
        if by_id[rid].get("depends_on"):
            continue
        chain = [rid]
        cur = rid
        while cur in children:
            nxt_list = sorted(children[cur])
            if len(nxt_list) != 1:
                raise ValueError(
                    f"Branching chain not supported at {cur}: {nxt_list}"
                )
            cur = nxt_list[0]
            if cur in chain:
                raise ValueError(f"Cyclic dependency involving {cur}")
            chain.append(cur)

        if len(chain) == 1:
            gid = chain[0]
        else:
            gid = f"{by_id[chain[0]]['case']}_chain_{len(chain)}"
            if gid in used_ids:
                gid = f"{chain[0]}_chain_{len(chain)}"
        used_ids.add(gid)

        bundles: list[str] = []
        seen_b: set[str] = set()
        est_local_s = 0.0
        max_timeout_s = 0
        for part_id in chain:
            pe = by_id[part_id]
            est_local_s += float(pe.get("local_wall_s") or 0.0)
            max_timeout_s = max(max_timeout_s, int(pe.get("timeout_s") or 0))
            for b in pe.get("bundles") or ():
                if b not in seen_b:
                    seen_b.add(b)
                    bundles.append(str(b))

        # Allow generous hosted-runner headroom over local wall times plus
        # setup/cache overhead (capped at 180 min per job). For parts without
        # a measured local wall time, base the estimate on timeout_s.
        if est_local_s > 0.0:
            est_hosted_min = max(15, int((est_local_s * 2.5) / 60.0) + 15)
        else:
            est_hosted_min = max(30, int((max_timeout_s * 2.0) / 60.0))
        if "op_mono_master_grid" in bundles or "op_mono_op4stars" in bundles:
            est_hosted_min = max(est_hosted_min, 60)
        timeout_min = min(180, est_hosted_min)
        counted = all(bool(by_id[p].get("counted", True)) for p in chain)

        groups.append(
            {
                "group_id": gid,
                "parts": chain,
                "counted": counted,
                "bundles": bundles,
                "timeout_minutes": timeout_min,
                "needs_disk_prune": "op_mono_master_grid" in bundles,
            }
        )

    total_parts = sum(len(g["parts"]) for g in groups)
    if total_parts != len(entries):
        raise ValueError(
            f"Group partition mismatch: {total_parts} != {len(entries)}"
        )
    groups.sort(key=lambda g: g["group_id"])
    return groups


def resolve_selected_groups(
    entries: list[dict[str, Any]],
    parts_spec: str,
) -> list[dict[str, Any]]:
    """Select groups matching ``parts_spec`` (``'all'`` or run_id/case list)."""
    groups = build_groups(entries)
    spec = parts_spec.strip()
    if not spec or spec.lower() == "all":
        return groups

    tokens = [tok for tok in re.split(r"[\s,]+", spec) if tok]
    by_id = {str(e["run_id"]): e for e in entries}
    known_cases = {str(e["case"]) for e in entries}
    wanted_parts: set[str] = set()
    unknown: list[str] = []

    for tok in tokens:
        if tok in by_id:
            wanted_parts.add(tok)
        elif tok in known_cases:
            for e in entries:
                if e["case"] == tok:
                    wanted_parts.add(str(e["run_id"]))
        else:
            unknown.append(tok)

    if unknown:
        raise ValueError(
            f"Unknown part(s) or case(s) in inputs.parts: {', '.join(unknown)}"
        )

    # Pull in full owning chain so chained parts read their predecessor's .mod.
    selected: list[dict[str, Any]] = []
    for g in groups:
        if wanted_parts.intersection(g["parts"]):
            selected.append(g)
    if not selected:
        raise ValueError(f"No manifest entries matched parts={parts_spec!r}")
    return selected


def cmd_plan(args: argparse.Namespace) -> int:
    entries = load_manifest(args.manifest)
    selected = resolve_selected_groups(entries, args.parts)
    if len(selected) > 256:
        raise ValueError(
            f"GitHub Actions matrix limit exceeded: {len(selected)} > 256"
        )
    matrix = {"include": selected}
    matrix_json = json.dumps(matrix, separators=(",", ":"))
    part_count = sum(len(g["parts"]) for g in selected)
    print(
        f"PLAN groups={len(selected)} parts={part_count} "
        f"on_demand_groups={sum(1 for g in selected if g['bundles'])}"
    )
    if args.github_output:
        with args.github_output.open("a", encoding="utf-8") as fh:
            fh.write(f"matrix={matrix_json}\n")
            fh.write(f"group_count={len(selected)}\n")
            fh.write(f"part_count={part_count}\n")
    else:
        print(matrix_json)
    return 0


def overlay_canonical_mods(case_dir: pathlib.Path, work: pathlib.Path) -> None:
    """Copy canonical ``*.mod`` files and ``standard_*.mod`` aliases."""
    if case_dir.is_dir():
        for src_mod in case_dir.glob("*.mod"):
            dst = work / src_mod.name
            if not dst.exists():
                shutil.copy2(src_mod, dst)
    for std_mod in list(work.glob("standard_*.mod")):
        plain = work / std_mod.name.removeprefix("standard_")
        if not plain.exists():
            shutil.copy2(std_mod, plain)


def apply_mod_overrides(
    entry: dict[str, Any],
    work: pathlib.Path,
    on_demand_dir: pathlib.Path | None,
) -> None:
    """Copy pinned start-model overrides before canonical ``.mod`` overlay."""
    overrides = entry.get("mod_overrides") or {}
    if not overrides:
        return
    if on_demand_dir is None:
        raise RuntimeError(
            f"{entry['run_id']}: --on-demand-dir required for mod_overrides"
        )
    for dst_name, meta in overrides.items():
        src = on_demand_dir / str(meta["relpath"])
        if not src.is_file():
            raise FileNotFoundError(
                f"{entry['run_id']}: missing override model {src}"
            )
        expected_sha = str(meta.get("sha256", "")).lower()
        if expected_sha:
            actual_sha = sha256_of(src)
            if actual_sha != expected_sha:
                raise RuntimeError(
                    f"{entry['run_id']}: sha256 mismatch for {src}: "
                    f"got {actual_sha}, expected {expected_sha}"
                )
        shutil.copy2(src, work / dst_name)


def parse_hist_end(
    out_dir: pathlib.Path, runner: str
) -> tuple[int, dict[str, float]]:
    """Parse final row summary from a runner's history output."""
    if runner == "binary_case_run":
        hp = out_dir / "binary_history.tsv"
        if not hp.is_file():
            return 0, {}
        lines = hp.read_text(errors="replace").splitlines()
        if len(lines) < 2:
            return 0, {}
        hdr = lines[0].split()
        vals = lines[-1].split()
        if len(vals) != len(hdr):
            return 0, {}
        last = dict(zip(hdr, vals, strict=True))
        out: dict[str, float] = {}
        for k in BINARY_KEYS:
            if k in last:
                try:
                    out[k] = float(last[k])
                except ValueError:
                    pass
        return len(lines) - 1, out

    hp = (
        out_dir / "star_1/LOGS/history.data"
        if runner == "multi_stars_run"
        else out_dir / "LOGS/history.data"
    )
    if not hp.is_file():
        return 0, {}
    lines = hp.read_text(errors="replace").splitlines()
    if len(lines) < 7:
        return 0, {}
    hdr = lines[5].split()
    vals = lines[-1].split()
    if len(vals) != len(hdr):
        return 0, {}
    last = dict(zip(hdr, vals, strict=True))
    out = {}
    for k in HIST_KEYS:
        if k in last:
            try:
                out[k] = float(last[k])
            except ValueError:
                pass
    return len(lines) - 6, out


def parse_steps(sp: pathlib.Path) -> tuple[int, int, int, float]:
    """Return ``(steps, tries, refused, first_dt_yr)`` from ``steps.tsv``."""
    if not sp.is_file():
        return 0, 0, 0, 0.0
    with sp.open(encoding="utf-8", errors="replace") as fh:
        rows = [
            r
            for r in csv.DictReader(fh, delimiter="\t")
            if (r.get("model") or "").isdigit()
        ]
    if not rows:
        return 0, 0, 0, 0.0
    first_dt_yr = 0.0
    try:
        if "dt_s" in rows[0]:
            first_dt_yr = float(rows[0]["dt_s"]) / YEAR_S
        elif "dt" in rows[0]:
            first_dt_yr = float(rows[0]["dt"]) / YEAR_S
    except (ValueError, TypeError):
        first_dt_yr = 0.0
    if "tries" in rows[0]:
        tries = sum(int(r["tries"]) for r in rows)
        return len(rows), tries, tries - len(rows), first_dt_yr
    if "retries" in rows[0]:
        ref = sum(int(r["retries"]) for r in rows)
        return len(rows), len(rows) + ref, ref, first_dt_yr
    return len(rows), len(rows), 0, first_dt_yr


def find_last_profile(prof_dir: pathlib.Path) -> pathlib.Path | None:
    """Return numerically highest ``profile_*.tsv`` in ``prof_dir``."""
    if not prof_dir.is_dir():
        return None
    best: tuple[int, pathlib.Path] | None = None
    for p in prof_dir.glob("profile_*.tsv"):
        m = re.match(r"profile_(\d+)\.tsv$", p.name)
        idx = int(m.group(1)) if m else -1
        if (
            best is None
            or idx > best[0]
            or (idx == best[0] and p.name > best[1].name)
        ):
            best = (idx, p)
    return best[1] if best else None


def stage_artifacts(
    runner: str,
    rid: str,
    run_out: pathlib.Path,
    art_root: pathlib.Path,
    rc: int,
) -> None:
    """Copy minimal requested artifacts for one finished part."""
    dst = art_root / runner / rid
    dst.mkdir(parents=True, exist_ok=True)
    if runner == "multi_stars_run":
        for star in ("star_1", "star_2"):
            s_src = run_out / star
            if not s_src.is_dir():
                continue
            s_dst = dst / star
            s_dst.mkdir(parents=True, exist_ok=True)
            for fn in ("run.txt", "intake.txt"):
                if (s_src / fn).is_file():
                    shutil.copy2(s_src / fn, s_dst / fn)
            hp = s_src / "LOGS/history.data"
            if hp.is_file():
                shutil.copy2(hp, s_dst / "history.data")
            lp = find_last_profile(s_src / "profiles")
            if lp is not None:
                shutil.copy2(lp, s_dst / "last_profile.tsv")
    else:
        for fn in ("run.txt", "intake.txt", "binary_history.tsv"):
            if (run_out / fn).is_file():
                shutil.copy2(run_out / fn, dst / fn)
        hp = run_out / "LOGS/history.data"
        if hp.is_file():
            shutil.copy2(hp, dst / "history.data")
        lp = find_last_profile(run_out / "profiles")
        if lp is not None:
            shutil.copy2(lp, dst / "last_profile.tsv")
    if rc != 0 and (run_out / "stderr.txt").is_file():
        shutil.copy2(run_out / "stderr.txt", dst / "stderr.txt")


def cmd_run(args: argparse.Namespace) -> int:
    entries = load_manifest(args.manifest)
    by_id = {str(e["run_id"]): e for e in entries}
    part_ids = [p.strip() for p in args.parts.split(",") if p.strip()]
    if not part_ids:
        raise ValueError("--parts must name at least one run_id")
    for rid in part_ids:
        if rid not in by_id:
            raise ValueError(f"Unknown run_id in --parts: {rid}")

    args.out_dir.mkdir(parents=True, exist_ok=True)
    args.cache_dir.mkdir(parents=True, exist_ok=True)
    scratch = args.scratch_dir or (
        args.out_dir.parent / f"scratch_{args.group_id}"
    )
    scratch.mkdir(parents=True, exist_ok=True)

    results_path = args.out_dir / "results.jsonl"
    bin_shas: dict[str, str] = {}
    for rname in RUNNERS:
        bp = args.bins_dir / rname
        if not bp.is_file():
            raise FileNotFoundError(f"Missing runner binary: {bp}")
        bin_shas[rname] = sha256_of(bp)

    any_fail = False
    stage_dirs: dict[str, pathlib.Path] = {}

    for rid in part_ids:
        e = by_id[rid]
        runner = str(e["runner"])
        suite = str(e["suite"])
        case = str(e["case"])
        base = scratch / runner / rid
        work = base / "work"
        out = base / "out"
        if base.exists():
            shutil.rmtree(base)
        case_src = args.mesa_dir / suite / "test_suite" / case
        if not case_src.is_dir():
            raise FileNotFoundError(f"{rid}: missing case directory {case_src}")
        shutil.copytree(case_src, work)
        out.mkdir(parents=True)
        stage_dirs[rid] = base

        # Apply pinned start-model override before canonical .mod overlay.
        apply_mod_overrides(e, work, args.on_demand_dir)
        overlay_canonical_mods(case_src, work)

        prev_id = e.get("depends_on")
        if prev_id and e.get("dst_mod"):
            prev_base = stage_dirs.get(str(prev_id))
            dst_mod = str(e["dst_mod"])
            cands = (
                [
                    prev_base / "out" / dst_mod,
                    prev_base / "work" / dst_mod,
                    prev_base / "out" / "final.mod",
                ]
                if prev_base is not None
                else []
            )
            prev_mod = next((p for p in cands if p.is_file()), None)
            if prev_mod is None:
                rec = {
                    "run_id": rid,
                    "case": case,
                    "suite": suite,
                    "runner": runner,
                    "counted": bool(e.get("counted", True)),
                    "count_status": str(e.get("count_status", "counted")),
                    "commit": args.engine_commit,
                    "bin_sha256": bin_shas[runner],
                    "start_model": e.get("start_model", "-"),
                    "rc": -2,
                    "wall_s": 0.0,
                    "rows": 0,
                    "steps": 0,
                    "tries": 0,
                    "refused": 0,
                    "first_dt_yr": 0.0,
                    "hlc": "N/A",
                    "hlc_line": "",
                    "eos_health": "-",
                    "eos_bad_layers": None,
                    "own_check": "",
                    "stop": f"missing_prev_mod: {prev_id}/{dst_mod}",
                    "err_tail": "",
                    "end": {},
                }
                with results_path.open("a", encoding="utf-8") as jf:
                    jf.write(json.dumps(rec) + "\n")
                any_fail = True
                print(
                    f"[CHAIN_STOP] {rid}: missing {prev_id}/{dst_mod}",
                    flush=True,
                )
                break
            shutil.copy2(prev_mod, work / dst_mod)

        env = {
            "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
            "HOME": os.environ.get("HOME", str(scratch)),
            "MESA_DIR": str(args.mesa_dir),
            "SPYRES_DATA_DIR": str(args.data_dir),
            "SPYRES_CACHE_DIR": str(args.cache_dir),
            "OPENBLAS_NUM_THREADS": "1",
            "OMP_NUM_THREADS": "1",
            "MKL_NUM_THREADS": "1",
            "RAYON_NUM_THREADS": "2",
            "STAR_ACCURACY": "1",
            "STAR_ACCURACY_SOLVER": "1",
        }
        if runner != "astero_run":
            env["STAR_CASE_NAME"] = case
        for k, v in (e.get("extra_env") or {}).items():
            if k not in BANNED_ENV:
                env[str(k)] = str(v)
        for k, rel in (e.get("bundle_env") or {}).items():
            if args.on_demand_dir is None:
                raise RuntimeError(
                    f"{rid}: --on-demand-dir required for bundle_env {k}"
                )
            env[str(k)] = str(args.on_demand_dir / str(rel))

        bp = args.bins_dir / runner
        star_repl_dir = args.repl_root / "star"
        bin_repl_dir = args.repl_root / "binary"
        if runner == "case_run":
            env["STAR_INLISTS"] = str(work / str(e["header"]))
            if e.get("star_start"):
                env["STAR_START"] = str(e["star_start"])
            if e.get("use_repl", True):
                repl = star_repl_dir / f"{case}.toml"
                if repl.is_file():
                    env["STAR_REPLACEMENTS_FILE"] = str(repl)
            bin_cmd = [
                str(bp),
                str(work),
                str(out),
                "control",
                str(e["max_steps"]),
            ]
        elif runner == "multi_stars_run":
            repl = star_repl_dir / f"{case}.toml"
            if repl.is_file():
                env["STAR_REPLACEMENTS_FILE"] = str(repl)
            bin_cmd = [
                str(bp),
                str(work),
                str(out),
                "control",
                str(e["max_steps"]),
            ]
        elif runner == "binary_case_run":
            repl = bin_repl_dir / f"{case}.toml"
            if repl.is_file():
                env["STAR_REPLACEMENTS_FILE"] = str(repl)
            bin_cmd = [
                str(bp),
                "--inlist",
                str(work / "inlist"),
                "--mesa-dir",
                str(args.mesa_dir),
                "--out",
                str(out),
                *[str(x) for x in (e.get("extra_args") or ())],
            ]
        elif runner == "astero_run":
            bin_cmd = [
                str(bp),
                "--case-dir",
                str(work),
                "--header",
                str(e["header"]),
                "--mesa-dir",
                str(args.mesa_dir),
                "--out-dir",
                str(out),
            ]
        else:
            raise ValueError(f"Unknown runner {runner}")

        tmo = int(float(e["timeout_s"]) * float(args.timeout_margin))
        cmd = ["timeout", "-s", "TERM", "-k", "60", str(tmo), *bin_cmd]
        t0 = time.monotonic()
        with (
            (out / "stdout.txt").open("w", encoding="utf-8") as fo,
            (out / "stderr.txt").open("w", encoding="utf-8") as fe,
        ):
            rc = subprocess.call(cmd, cwd=work, env=env, stdout=fo, stderr=fe)
        wall = round(time.monotonic() - t0, 2)

        rt_path = out / (
            "star_1/run.txt" if runner == "multi_stars_run" else "run.txt"
        )
        rt = rt_path.read_text(errors="replace") if rt_path.is_file() else ""
        se = (out / "stderr.txt").read_text(errors="replace")
        own = next(
            (
                ln.strip()[:220]
                for ln in reversed(rt.splitlines())
                if ln.startswith("own_check ")
            ),
            "",
        )
        hlc_line = next(
            (
                ln.strip()
                for ln in reversed(rt.splitlines())
                if ln.startswith("heat_ledger_check:")
            ),
            "",
        )
        hlc = hlc_line.split()[1] if hlc_line else "N/A"
        eh_line = next(
            (
                ln.strip()
                for ln in reversed(rt.splitlines())
                if ln.startswith("eos_health:")
            ),
            "",
        )
        eh_bad: int | None = None
        if eh_line:
            m = re.search(r"bad_layers=(\d+)", eh_line)
            eh_bad = int(m.group(1)) if m else None
        stop = next(
            (
                ln.strip()[:140]
                for ln in reversed(rt.splitlines())
                if ln.startswith(("stop:", "outcome:"))
            ),
            "",
        )
        err_tail = " | ".join(se.splitlines()[-3:])[:220] if rc != 0 else ""
        rows, end = parse_hist_end(out, runner)
        steps_path = out / (
            "star_1/steps.tsv" if runner == "multi_stars_run" else "steps.tsv"
        )
        steps, tries, refused, first_dt_yr = parse_steps(steps_path)

        rec = {
            "run_id": rid,
            "case": case,
            "suite": suite,
            "runner": runner,
            "counted": bool(e.get("counted", True)),
            "count_status": str(e.get("count_status", "counted")),
            "commit": args.engine_commit,
            "bin_sha256": bin_shas[runner],
            "start_model": e.get("start_model", "-"),
            "rc": rc,
            "wall_s": wall,
            "rows": rows,
            "steps": steps,
            "tries": tries,
            "refused": refused,
            "first_dt_yr": first_dt_yr,
            "hlc": hlc,
            "hlc_line": hlc_line,
            "eos_health": eh_line or "-",
            "eos_bad_layers": eh_bad,
            "own_check": own,
            "stop": stop,
            "err_tail": err_tail,
            "end": end,
        }
        with results_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(rec) + "\n")
        stage_artifacts(runner, rid, out, args.out_dir, rc)
        print(
            f"[{rid}] rc={rc} wall={wall:.1f}s rows={rows} steps={steps} "
            f"ref={refused} hlc={hlc} eh={eh_bad} | {own[:80]}",
            flush=True,
        )
        if rc != 0:
            any_fail = True
            if len(part_ids) > 1:
                print(f"[CHAIN_STOP] {rid} rc={rc}", flush=True)
                break

    return 1 if any_fail else 0


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Hosted lab-round planner/runner.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Emit matrix JSON for selected parts.")
    p_plan.add_argument("--manifest", type=pathlib.Path, required=True)
    p_plan.add_argument("--parts", default="all")
    p_plan.add_argument("--github-output", type=pathlib.Path, default=None)

    p_run = sub.add_parser(
        "run", help="Run one matrix group (single or chain)."
    )
    p_run.add_argument("--manifest", type=pathlib.Path, required=True)
    p_run.add_argument("--group-id", required=True)
    p_run.add_argument(
        "--parts", required=True, help="Comma-separated ordered run_ids."
    )
    p_run.add_argument("--bins-dir", type=pathlib.Path, required=True)
    p_run.add_argument("--repl-root", type=pathlib.Path, required=True)
    p_run.add_argument("--mesa-dir", type=pathlib.Path, required=True)
    p_run.add_argument("--data-dir", type=pathlib.Path, required=True)
    p_run.add_argument("--cache-dir", type=pathlib.Path, required=True)
    p_run.add_argument("--out-dir", type=pathlib.Path, required=True)
    p_run.add_argument("--scratch-dir", type=pathlib.Path, default=None)
    p_run.add_argument("--on-demand-dir", type=pathlib.Path, default=None)
    p_run.add_argument("--engine-commit", default="unknown")
    p_run.add_argument("--timeout-margin", type=float, default=2.0)
    return ap


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "plan":
        return cmd_plan(args)
    if args.cmd == "run":
        # Each part runs in its own work directory, so a relative path
        # would not be found there.
        for name, value in vars(args).items():
            if isinstance(value, pathlib.Path):
                setattr(args, name, value.resolve())
        return cmd_run(args)
    raise AssertionError(f"Unhandled subcommand: {args.cmd}")


if __name__ == "__main__":
    raise SystemExit(main())
