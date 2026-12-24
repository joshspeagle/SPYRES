# SPDX-License-Identifier: GPL-3.0-or-later
"""Markdown and JSON scorecards for one scored window."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
from collections.abc import Mapping, Sequence
from typing import Any

from spyres.lab.drift import extract as _extract
from spyres.lab.drift import score as _score
from spyres.lab.drift import spec as _spec

__all__ = ["SCORE_SCHEMA", "render_markdown", "scorecard_dict", "write"]

SCORE_SCHEMA = "spyres-drift-score/1"

NOT_VERIFIED = (
    "Track (curve) scoring along a clock is not implemented in v1; tracks "
    "are sampled at fixed clock values instead.",
    "Branch switches across the ladder are not detected; an observable "
    "missing from a ladder member is only flagged as an incomplete ladder.",
    "No convergence-aware credit (Richardson 'toward converged') is given.",
    "No chaotic-statistics rule; chaotic quantities are tier 2 or rely on "
    "sigma_chaos from the perturbation ensemble.",
    "The frozen ensemble counts as MESA's spread only after the Fortran "
    "spot checks of the design (section 5.2); this scorecard does not "
    "check that.",
)


def _jf(val: float | None) -> float | str | None:
    if val is None:
        return None
    if math.isinf(val):
        return "inf"
    return val


def scorecard_dict(
    note: _spec.Note,
    window_id: str,
    result: _score.WindowScore,
    run: _extract.WindowExtraction,
    base_label: str,
    members: Sequence[_score.Member],
) -> dict[str, Any]:
    """Build the JSON scorecard (schema ``spyres-drift-score/1``).

    Args:
        note: Validated note.
        window_id: Window scored.
        result: Window score.
        run: Extraction of the scored run.
        base_label: Label of the base run.
        members: Ensemble members.

    Returns:
        JSON-ready mapping.
    """
    win = note.window(window_id)
    cal = result.calibration
    obs_by_name = {o.name: o for o in note.observables_in(window_id)}
    return {
        "schema": SCORE_SCHEMA,
        "canary": note.canary,
        "window": window_id,
        "case": f"{win.suite}/{win.case}",
        "reference_part": win.reference_part,
        "spec_file": note.path.name,
        "spec_sha256": note.computed_sha256,
        "spec_pinned_sha256": note.spec_sha256,
        "calibration": {
            **dataclasses.asdict(cal),
        },
        "run": {
            "label": run.run_label,
            "termination_code": run.termination_code,
            "termination_source": run.termination_source,
            "histories": run.histories,
            "meta": run.run_meta,
        },
        "base": base_label,
        "members": [{"role": m.role, "label": m.label} for m in members],
        "verdict": result.verdict,
        "band_verdict": result.band_verdict,
        "limiting_observable": result.limiting,
        "max_z": _jf(result.max_z),
        "n_tier1_scored": result.n_scored,
        "n_exceed_band": result.n_exceed,
        "allowance": result.allowance,
        "model_false_alarm_rate": result.false_alarm_rate,
        "p_band": result.p_band,
        "p_ceiling": result.p_ceiling,
        "n_axis_members": result.n_axis,
        "n_chaos_members": result.n_chaos,
        "gates": [dataclasses.asdict(g) for g in result.gates],
        "observables": [
            {
                "name": s.name,
                "tier": s.tier,
                "units": s.units,
                "kind": obs_by_name[s.name].kind,
                "clock": obs_by_name[s.name].clock,
                "base": s.base,
                "run": s.run,
                "run_reason": s.run_reason,
                "sigma_res": s.sigma_res,
                "sigma_chaos": s.sigma_chaos,
                "floor": s.floor,
                "scale": s.scale,
                "z": _jf(s.z),
                "n_axis": s.n_axis,
                "status": s.status,
                "flags": list(s.flags),
                "ladder": s.ladder,
            }
            for s in result.observables
        ],
        "not_verified": list(NOT_VERIFIED),
    }


def _g(val: Any) -> str:
    if val is None:
        return "n/a"
    if isinstance(val, str):
        return val
    return f"{float(val):.6g}"


def _table(rows: Sequence[Mapping[str, Any]]) -> list[str]:
    head = (
        "| observable | units | base | run | sigma_res | sigma_chaos | floor "
        "| s | z | status | flags |"
    )
    out = [head, "| :-- | :-- | --: | --: | --: | --: | --: | --: | --: "
           "| :-- | :-- |"]  # fmt: skip
    for r in rows:
        run = (
            _g(r["run"])
            if r["run"] is not None
            else (f"missing ({r['run_reason']})")
        )
        out.append(
            f"| `{r['name']}` | {r['units']} | {_g(r['base'])} | {run} | "
            f"{_g(r['sigma_res'])} | {_g(r['sigma_chaos'])} | "
            f"{_g(r['floor'])} | {_g(r['scale'])} | {_g(r['z'])} | "
            f"{r['status']} | {'; '.join(r['flags'])} |"
        )
    return out


def render_markdown(card: Mapping[str, Any]) -> str:
    """Render a JSON scorecard as Markdown.

    Args:
        card: Mapping from :func:`scorecard_dict`.

    Returns:
        Markdown text ending with a newline.
    """
    cal = card["calibration"]
    lines = [
        f"# Drift scorecard: {card['case']} ({card['canary']}, window "
        f"`{card['window']}`)",
        "",
        f"Run `{card['run']['label']}` against frozen base "
        f"`{card['base']}`; spec `{card['spec_file']}` "
        f"(sha256 `{card['spec_sha256'][:16]}`); calibration "
        f"{cal['status']} (k = {cal['band_k']:g}, ceiling "
        f"{_g(cal['ceiling_k'])}, target false-alarm rate "
        f"{cal['target_false_alarm_rate']:g}).",
        "",
        f"**Verdict: {card['verdict']}**",
        "",
    ]
    if card["verdict"] != card["band_verdict"]:
        lines += [f"Band verdict before the label: {card['band_verdict']}", ""]
    lines += [
        f"Tier-1 exceedances (z > {cal['band_k']:g}): {card['n_exceed_band']} "
        f"of {card['n_tier1_scored']} scored, allowance "
        f"{card['allowance']} (model false-alarm rate "
        f"{card['model_false_alarm_rate']:.3g}, per-observable rate "
        f"{card['p_band']:.3g}); limiting observable "
        f"`{card['limiting_observable'] or 'n/a'}`, max z "
        f"{_g(card['max_z'])}. Ensemble: {card['n_axis_members']} ladder "
        f"axis members, {card['n_chaos_members']} perturbation members.",
        "",
        "## Hard gates",
        "",
        "| gate | status | detail |",
        "| :-- | :-- | :-- |",
    ]
    for g in card["gates"]:
        lines.append(f"| {g['name']} | {g['status']} | {g['detail']} |")
    for tier in (1, 2):
        rows = [o for o in card["observables"] if o["tier"] == tier]
        if not rows:
            continue
        title = (
            "Tier-1 observables"
            if tier == 1
            else ("Tier-2 observables (reported, not gating)")
        )
        lines += ["", f"## {title}", "", *_table(rows)]
    lines += ["", "## Not verified by this scorecard", ""]
    lines += [f"- {item}" for item in card["not_verified"]]
    return "\n".join(lines) + "\n"


def write(card: Mapping[str, Any], prefix: pathlib.Path | str) -> list[str]:
    """Write ``<prefix>.json`` and ``<prefix>.md``.

    Args:
        card: Mapping from :func:`scorecard_dict`.
        prefix: Output path without extension.

    Returns:
        The two paths written.
    """
    base = pathlib.Path(prefix)
    base.parent.mkdir(parents=True, exist_ok=True)
    jpath = base.with_name(base.name + ".json")
    mpath = base.with_name(base.name + ".md")
    jpath.write_text(
        json.dumps(card, indent=2, sort_keys=False) + "\n", encoding="utf-8"
    )
    mpath.write_text(render_markdown(card), encoding="utf-8")
    return [str(jpath), str(mpath)]
