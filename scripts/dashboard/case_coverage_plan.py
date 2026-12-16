#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Case-run selection and shard planning for instrumented coverage (``#345``).

Selects and shards verified strict upstream test cases run under
``cargo llvm-cov`` / ``-C instrument-coverage`` in
``.github/workflows/dashboard.yml`` across three tiers:

- ``short``: 16 fast, diverse strict cases spanning ``astero``, ``binary``,
  and ``star`` packed into 4 balanced shards for fast daily measurement.
- ``canary``: the ``--preset canary --canary-max-sec 600`` passing subset
  sharded across 8 runners.
- ``all``: all 106 manifest cases sharded across 16 runners for full release
  measurement (`L-v010-coverage`).
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
import tomllib

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MANIFEST_REL = pathlib.Path("benchmarks/history_harness/case_manifest.toml")
BUDGETS_REL = pathlib.Path("benchmarks/history_harness/case_budgets.toml")
BASELINE_REL = pathlib.Path(
    "benchmarks/history_harness/baseline_run_26_4_1.json"
)

CANARY_MAX_SEC = 600

# 16 diverse, fast strict cases exercising astero (ADIPLS/search), binary
# (jdot/RLOF/point mass), star evolution, OP-mono opacity, diffusion, RSP+GYRE,
# overshoot, irradiated planet, physics hooks, envelope, nuclear net updates,
# and rotation.
SHORT_CASES: tuple[str, ...] = (
    "astero/surface_effects",
    "astero/fast_scan_grid",
    "binary/jdot_gr_check",
    "binary/jdot_ls_check",
    "binary/star_plus_point_mass_explicit_mdot",
    "star/1.4M_ms_op_mono",
    "star/diffusion_smoothness",
    "star/rsp_save_and_load_file",
    "star/rsp_gyre",
    "star/extended_convective_penetration",
    "star/irradiated_planet",
    "star/other_physics_hooks",
    "star/make_env",
    "star/1.3M_ms_high_Z",
    "star/adjust_net",
    "star/high_rot_darkening",
)

MODE_CONFIG: dict[str, dict[str, int]] = {
    "short": {"n_shards": 4, "job_minutes": 120, "timeout_sec": 3000},
    "canary": {"n_shards": 8, "job_minutes": 120, "timeout_sec": 1800},
    "all": {"n_shards": 16, "job_minutes": 330, "timeout_sec": 3000},
}


def _load_manifest_and_budgets(
    repo_root: pathlib.Path,
) -> tuple[list[str], dict[str, int], set[str]]:
    manifest = tomllib.loads(
        (repo_root / MANIFEST_REL).read_text(encoding="utf-8")
    )
    budgets = tomllib.loads(
        (repo_root / BUDGETS_REL).read_text(encoding="utf-8")
    )
    baseline = json.loads(
        (repo_root / BASELINE_REL).read_text(encoding="utf-8")
    )
    all_keys = [f"{c['suite']}/{c['case']}" for c in manifest.get("cases", ())]
    projected = {
        f"{c['suite']}/{c['case']}": int(c.get("projected_sec", 300))
        for c in budgets.get("cases", ())
    }
    passing = {
        f"{c['suite']}/{c['case']}"
        for c in baseline.get("cases", ())
        if c.get("verdict") == "pass"
    }
    missing = [k for k in SHORT_CASES if k not in set(all_keys)]
    if missing:
        raise ValueError(
            f"SHORT_CASES entries missing from case_manifest.toml: {missing}"
        )
    return all_keys, projected, passing


def pack_short_shards(
    projected: dict[str, int],
    n_shards: int,
) -> list[list[str]]:
    """Assign ``SHORT_CASES`` deterministically across ``n_shards``."""
    if n_shards < 1:
        raise ValueError(f"n_shards must be >= 1, got {n_shards}")
    shards: list[list[str]] = [[] for _ in range(n_shards)]
    loads = [0] * n_shards
    ordered = sorted(
        SHORT_CASES,
        key=lambda k: (-projected.get(k, 300), k),
    )
    for key in ordered:
        best = min(range(n_shards), key=lambda idx: (loads[idx], idx))
        shards[best].append(key)
        loads[best] += projected.get(key, 300)
    return shards


def cases_count_for_mode(mode: str, repo_root: pathlib.Path) -> int:
    """Return total cases selected by ``mode``."""
    all_keys, projected, passing = _load_manifest_and_budgets(repo_root)
    if mode == "short":
        return len(SHORT_CASES)
    if mode == "canary":
        return sum(
            1
            for k in all_keys
            if k in passing and projected.get(k, float("inf")) <= CANARY_MAX_SEC
        )
    if mode == "all":
        return len(all_keys)
    raise ValueError(f"Unsupported coverage case mode: {mode!r}")


def harness_args_for_shard(
    mode: str,
    shard: int,
    total: int,
    repo_root: pathlib.Path,
) -> list[str]:
    """Build exact ``spyres harness run`` selection args for a shard."""
    if shard < 1 or shard > total:
        raise ValueError(f"Invalid shard {shard}/{total}")
    _, projected, _ = _load_manifest_and_budgets(repo_root)
    base_flags = [
        "--numerics-mode",
        "strict",
        "--enforce-step-counts",
        "--step-cap-factor",
        "1.5",
    ]
    if mode == "short":
        shards = pack_short_shards(projected, total)
        selected = shards[shard - 1]
        if not selected:
            raise ValueError(f"Shard {shard}/{total} received 0 cases")
        return ["--cases", *selected, *base_flags, "--timeout-sec", "3000"]
    if mode == "canary":
        return [
            "--preset",
            "canary",
            "--canary-max-sec",
            str(CANARY_MAX_SEC),
            "--shard",
            f"{shard}/{total}",
            *base_flags,
            "--timeout-sec",
            "1800",
        ]
    if mode == "all":
        return [
            "--preset",
            "all",
            "--shard",
            f"{shard}/{total}",
            "--no-reference-timeout-sec",
            "1800",
            *base_flags,
            "--timeout-sec",
            "3000",
        ]
    raise ValueError(f"Unsupported coverage case mode: {mode!r}")


def main(argv: list[str] | None = None) -> int:
    """CLI entry point for ``case_coverage_plan.py``."""
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--repo-root",
        type=pathlib.Path,
        default=REPO_ROOT,
        help="Repository root directory.",
    )
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_plan = sub.add_parser("plan", help="Emit matrix & timeout outputs.")
    p_plan.add_argument(
        "--mode",
        choices=sorted(MODE_CONFIG),
        default="short",
    )
    p_plan.add_argument("--github-output", type=pathlib.Path, default=None)

    p_args = sub.add_parser(
        "harness-args", help="Emit shell-quoted harness selection flags."
    )
    p_args.add_argument(
        "--mode",
        choices=sorted(MODE_CONFIG),
        default="short",
    )
    p_args.add_argument("--shard", type=int, required=True)
    p_args.add_argument("--total", type=int, required=True)

    ns = parser.parse_args(argv)
    repo_root = ns.repo_root.resolve()

    if ns.cmd == "plan":
        cfg = MODE_CONFIG[ns.mode]
        count = cases_count_for_mode(ns.mode, repo_root)
        lines = [
            f"mode={ns.mode}",
            f"shards={json.dumps(list(range(1, cfg['n_shards'] + 1)))}",
            f"n_shards={cfg['n_shards']}",
            f"job_minutes={cfg['job_minutes']}",
            f"timeout_sec={cfg['timeout_sec']}",
            f"cases_count={count}",
        ]
        if ns.github_output is not None:
            with ns.github_output.open("a", encoding="utf-8") as fh:
                for line in lines:
                    fh.write(f"{line}\n")
        else:
            for line in lines:
                print(line)
        return 0

    if ns.cmd == "harness-args":
        args = harness_args_for_shard(ns.mode, ns.shard, ns.total, repo_root)
        print(" ".join(args))
        return 0

    return 2


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
