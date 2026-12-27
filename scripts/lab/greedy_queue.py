#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Generate a deterministic greedy cheapest-next-case schedule.

Reads a ``spyres-lab scoreboard`` JSON report, optionally applies fresh
``declarations_json`` output-only declarations (removing ``run_star_extras``
for declared cases and promoting any case with zero remaining items to
accepted), and schedules every remaining case deterministically:

* Single-star cases are ordered greedily by fewest unbuilt items, then lowest
  estimated item cost, then highest downstream leverage, then case ID.
* Driver/solver suites are kept in explicit groups so implicit multi-star,
  asteroseismology, pulsation, and binary work never masquerades as a 1-item
  single-star fix: ``multi_star``, ``astero`` (adds ``astero_driver``),
  ``RSP``, and ``binary`` (adds ``binary_suite``).
* ``do_conv_premix`` cases are tagged ``mixing lane`` and rotation-control
  cases are tagged ``species lane``.

Usage:
    python scripts/lab/greedy_queue.py --scoreboard PATH [--declarations PATH]
        [--accepted CASE1,CASE2] [--out PATH]
    python scripts/lab/greedy_queue.py --self-test
"""

from __future__ import annotations

import argparse
import collections
import json
import pathlib
import sys
from typing import Any

ACCEPTED_STATES: frozenset[str] = frozenset(
    {"settings_accepted", "starts_outputs_missing", "start"}
)
HOOK_ONLY_KEYS: frozenset[str] = frozenset({"run_star_extras"})
W1_CASES: frozenset[str] = frozenset(
    {"star/R_CrB_star", "star/gyre_in_mesa_envelope", "star/twin_studies"}
)
W2_CASES: frozenset[str] = frozenset(
    {
        "star/make_he_wd",
        "star/make_zams_ultra_high_mass",
        "star/make_brown_dwarf",
        "star/make_metals",
        "star/make_sdb",
    }
)
W3_KEYS: frozenset[str] = frozenset(
    {
        "x_ctrl",
        "x_integer_ctrl",
        "x_logical_ctrl",
        "x_logical_ctrl(1)",
        "x_character_ctrl",
    }
)
ROTATION_KEYS: frozenset[str] = frozenset(
    {
        "change_rotation_flag",
        "new_rotation_flag",
        "change_initial_rotation_flag",
        "set_initial_omega_div_omega_crit",
        "set_initial_omega",
        "set_initial_surface_rotation_v",
        "relax_initial_omega_div_omega_crit",
        "relax_omega_max_yrs_dt",
        "near_zams_relax_initial_surface_rotation_v",
        "near_zams_relax_omega_div_omega_crit",
        "new_omega_div_omega_crit",
        "change_w_div_wc_flag",
        "new_w_div_wc_flag",
        "change_initial_w_div_wc_flag",
        "am_d_mix_factor",
        "am_gradmu_factor",
        "am_nu_sh_factor",
        "am_nu_st_factor",
        "am_nu_visc_factor",
        "d_dsi_factor",
        "d_es_factor",
        "d_gsf_factor",
        "d_sh_factor",
        "d_ssi_factor",
        "d_st_factor",
        "smooth_am_nu_rot",
        "smooth_d_omega",
        "smooth_d_st",
        "smooth_nu_st",
        "num_steps_to_relax_rotation",
        "start_carries_rotation",
        "angular_momentum_error_retry",
        "angular_momentum_error_warn",
        "rotational_mdot_boost_fac",
        "rotational_mdot_kh_fac",
        "surf_omega_div_omega_crit_limit",
        "surf_omega_div_omega_crit_tol",
        "change_d_omega_flag",
        "new_d_omega_flag",
        "new_surface_rotation_v",
        "omega_function_weight",
    }
)
GROUP_ORDER: tuple[str, ...] = (
    "star",
    "multi_star",
    "astero",
    "RSP",
    "binary",
)
GROUP_NOTES: dict[str, str] = {
    "star": "single-star greedy queue (W1/W2/W3, premix, rotation)",
    "multi_star": "multi-star driver (inlist_multi_stars_job)",
    "astero": "all require astero_driver (pulsation + optimization loop)",
    "RSP": "all require create_rsp_model + rsp_* pulsation solver",
    "binary": "unsupported_suite (not intake-parsed; require binary_suite)",
}


def load_output_only_cases(path: pathlib.Path) -> set[str]:
    """Extract star case names declared as output-only in declarations JSON."""
    data = json.loads(path.read_text(encoding="utf-8"))
    entries = data if isinstance(data, list) else data.get("declarations", [])
    declared: set[str] = set()
    for entry in entries:
        if not isinstance(entry, dict):
            continue
        case = entry.get("case")
        kind = str(entry.get("kind", entry.get("mode", "output_only"))).lower()
        if case and "redo" not in kind:
            declared.add(str(case))
    return declared


def item_cost(key: str) -> int:
    """Return complexity weight for deterministic tie-breaks."""
    if key in ("x_logical_ctrl(1)", "steps_to_take_before_terminate"):
        return 1
    if key in (
        "run_star_extras",
        "x_ctrl",
        "x_integer_ctrl",
        "x_logical_ctrl",
        "x_character_ctrl",
    ):
        return 2
    if key == "remove_initial_center_by_temperature":
        return 4
    if key == "do_conv_premix":
        return 6
    if key in ROTATION_KEYS:
        return 5
    if key.startswith("rsp_") or key == "create_rsp_model":
        return 40
    if key in ("astero_driver", "binary_suite", "multi_stars_driver"):
        return 100
    return 3


def classify_group(suite: str, case: str, items: set[str]) -> str:
    """Assign a case to its scheduling group."""
    if suite == "binary":
        return "binary"
    if suite == "astero":
        return "astero"
    if any(k.startswith("rsp_") or k == "create_rsp_model" for k in items):
        return "RSP"
    if case == "twin_studies":
        return "multi_star"
    return "star"


def build_schedule(
    scoreboard: dict[str, Any],
    *,
    declared_output_only: set[str] | None = None,
    extra_accepted: set[str] | None = None,
) -> tuple[list[str], list[dict[str, Any]]]:
    """Compute `(accepted_case_ids, schedule_rows)` from scoreboard JSON."""
    declared = declared_output_only or set()
    extra = extra_accepted or set()

    accepted: list[str] = []
    remaining: dict[str, dict[str, Any]] = {}

    for entry in scoreboard.get("cases", []):
        suite = str(entry["suite"])
        case = str(entry["case"])
        cid = f"{suite}/{case}"
        state = str(entry["state"])

        if state in ACCEPTED_STATES or cid in extra or case in extra:
            accepted.append(cid)
            continue

        items = {str(k) for k in entry.get("refused_keys", [])}
        if suite == "star" and (case in declared or cid in declared):
            items -= HOOK_ONLY_KEYS

        if suite == "astero":
            items.add("astero_driver")
        elif suite == "binary":
            items.add("binary_suite")
        elif state == "reader_error":
            items.add("multi_stars_driver")

        if not items:
            accepted.append(cid)
            continue

        group = classify_group(suite, case, items)
        tags: list[str] = []
        if cid in W1_CASES:
            tags.append("W1")
        if cid in W2_CASES:
            tags.append("W2")
        if group == "star" and (items & W3_KEYS):
            tags.append("W3")
        if "do_conv_premix" in items:
            tags.append("mixing lane")
        if items & ROTATION_KEYS:
            tags.append("species lane")
        if group in ("RSP", "binary", "astero", "multi_star"):
            tags.append(group)

        remaining[cid] = {
            "cid": cid,
            "group": group,
            "tags": tags,
            "orig_items": items,
            "start_needed": [
                str(s) for s in entry.get("start_controls_needed", [])
            ],
        }

    accepted.sort()
    built: set[str] = set()
    schedule: list[dict[str, Any]] = []
    total_cases = len(accepted) + len(remaining)

    for grp in GROUP_ORDER:
        pool = {cid for cid, r in remaining.items() if r["group"] == grp}
        while pool:
            freq: collections.Counter[str] = collections.Counter()
            for cid in pool:
                for key in remaining[cid]["orig_items"] - built:
                    freq[key] += 1

            def _rank(
                cid: str,
                _freq: collections.Counter[str] = freq,
            ) -> tuple[int, int, int, str]:
                need = remaining[cid]["orig_items"] - built
                return (
                    len(need),
                    sum(item_cost(k) for k in need),
                    -sum(_freq[k] for k in need),
                    cid,
                )

            pick = min(pool, key=_rank)
            info = remaining[pick]
            need = sorted(info["orig_items"] - built)
            built.update(need)
            pool.remove(pick)
            schedule.append(
                {
                    "step": len(schedule) + 1,
                    "cid": pick,
                    "group": grp,
                    "tags": info["tags"],
                    "n_new": len(need),
                    "new_items": need,
                    "n_orig": len(info["orig_items"]),
                    "cum_accepted": len(accepted) + len(schedule) + 1,
                    "total_cases": total_cases,
                    "cum_items": len(built),
                    "start_needed": info["start_needed"],
                }
            )

    return accepted, schedule


def render_markdown(
    accepted: list[str],
    schedule: list[dict[str, Any]],
    *,
    git_rev: str,
) -> str:
    """Render the group rollup and full greedy table as Markdown."""
    total = len(accepted) + len(schedule)
    out = [
        (
            "# Greedy Cheapest-Next-Case Schedule "
            f"({len(schedule)} remaining, `{git_rev}`)"
        ),
        "",
        (
            f"- **Starting point:** `{len(accepted)}` accepted, "
            f"`{len(schedule)}` remaining (`{total}` total)."
        ),
        (
            "- **Driver groups:** `astero` adds implicit `astero_driver`; "
            "`binary` adds `binary_suite`; `reader_error` (`twin_studies`) "
            "adds `multi_stars_driver`."
        ),
        (
            "- **Lane tags:** `do_conv_premix` -> `mixing lane`; "
            "rotation controls -> `species lane`."
        ),
        "",
        "## Group Rollup",
        "",
        "| group | cases | steps | total_new_items | note |",
        "| --- | ---: | --- | ---: | --- |",
    ]
    for grp in GROUP_ORDER:
        rows = [r for r in schedule if r["group"] == grp]
        if not rows:
            continue
        step_span = f"#{rows[0]['step']}-#{rows[-1]['step']}"
        total_new = sum(int(r["n_new"]) for r in rows)
        out.append(
            f"| `{grp}` | {len(rows)} | {step_span} | {total_new} | "
            f"{GROUP_NOTES[grp]} |"
        )

    out.extend(
        [
            "",
            "## Full Greedy Schedule",
            "",
            (
                "| # | cum_acc | case | group | tags | +new | orig | "
                "cum_items | start_need | new_items_to_build |"
            ),
            (
                "| ---: | ---: | --- | --- | --- | ---: | ---: | "
                "---: | --- | --- |"
            ),
        ]
    )
    for row in schedule:
        tags = ", ".join(row["tags"]) if row["tags"] else "-"
        start_need = (
            ",".join(row["start_needed"]) if row["start_needed"] else "-"
        )
        items = ", ".join(f"`{k}`" for k in row["new_items"])
        out.append(
            f"| {row['step']} | {row['cum_accepted']}/{row['total_cases']} | "
            f"`{row['cid']}` | `{row['group']}` | {tags} | +{row['n_new']} | "
            f"{row['n_orig']} | {row['cum_items']} | {start_need} | {items} |"
        )
    return "\n".join(out) + "\n"


def _self_test() -> int:
    """Verify deterministic ordering, declarations stripping, and grouping."""
    sample: dict[str, Any] = {
        "git_rev": "deadbeef",
        "cases": [
            {
                "suite": "star",
                "case": "accepted_a",
                "state": "starts_outputs_missing",
                "refused_keys": [],
            },
            {
                "suite": "star",
                "case": "low_z",
                "state": "refused",
                "refused_keys": ["run_star_extras"],
            },
            {
                "suite": "star",
                "case": "R_CrB_star",
                "state": "refused",
                "refused_keys": ["x_logical_ctrl(1)"],
            },
            {
                "suite": "star",
                "case": "16M_conv_premix",
                "state": "refused",
                "refused_keys": ["do_conv_premix"],
            },
            {
                "suite": "star",
                "case": "conv_core_cpm",
                "state": "refused",
                "refused_keys": ["do_conv_premix"],
            },
            {
                "suite": "star",
                "case": "twin_studies",
                "state": "reader_error",
                "refused_keys": [],
            },
            {
                "suite": "astero",
                "case": "example_astero",
                "state": "refused",
                "refused_keys": ["run_star_extras"],
            },
            {
                "suite": "star",
                "case": "rsp_test",
                "state": "refused",
                "refused_keys": ["create_rsp_model", "rsp_nz"],
            },
            {
                "suite": "binary",
                "case": "double_bh",
                "state": "unsupported_suite",
                "refused_keys": [],
            },
        ],
    }
    acc1, sch1 = build_schedule(sample, declared_output_only={"low_z"})
    acc2, sch2 = build_schedule(sample, declared_output_only={"low_z"})
    assert acc1 == acc2 == ["star/accepted_a", "star/low_z"]
    assert (
        [r["cid"] for r in sch1]
        == [r["cid"] for r in sch2]
        == [
            "star/R_CrB_star",
            "star/16M_conv_premix",
            "star/conv_core_cpm",
            "star/twin_studies",
            "astero/example_astero",
            "star/rsp_test",
            "binary/double_bh",
        ]
    )
    assert sch1[2]["n_new"] == 0
    assert "mixing lane" in sch1[1]["tags"]
    assert "astero_driver" in sch1[4]["new_items"]
    md = render_markdown(acc1, sch1, git_rev="deadbeef")
    assert "Greedy Cheapest-Next-Case Schedule" in md
    print("SELF_TEST_OK")
    return 0


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--scoreboard", type=pathlib.Path, default=None)
    parser.add_argument("--declarations", type=pathlib.Path, default=None)
    parser.add_argument(
        "--accepted",
        type=str,
        default="",
        help="Comma-separated extra case IDs/names to treat as accepted.",
    )
    parser.add_argument("--out", type=pathlib.Path, default=None)
    parser.add_argument("--self-test", action="store_true")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    if args.self_test:
        return _self_test()
    if args.scoreboard is None:
        print(
            "error: --scoreboard is required (or pass --self-test)",
            file=sys.stderr,
        )
        return 1
    scoreboard = json.loads(args.scoreboard.read_text(encoding="utf-8"))
    declared = (
        load_output_only_cases(args.declarations)
        if args.declarations is not None
        else set()
    )
    extra = {s.strip() for s in args.accepted.split(",") if s.strip()}
    accepted, schedule = build_schedule(
        scoreboard,
        declared_output_only=declared,
        extra_accepted=extra,
    )
    md = render_markdown(
        accepted,
        schedule,
        git_rev=str(scoreboard.get("git_rev", "unknown")),
    )
    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(md, encoding="utf-8")
    sys.stdout.write(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
