#!/usr/bin/env python3
# SPDX-License-Identifier: GPL-3.0-or-later
"""Build the v0.3.0 canary feature inventory and manage the held-out seal.

Package ``I0.3`` (#2213). For every case of the MESA ``26.4.1`` test suites
the script resolves the inlists of the stages that the stored reference run
covers (``MESA_SKIP_OPTIONAL`` set, as in the reference), derives physics
and numerics features from them, from the case's ``run_*_extras`` sources
and from the reference ``final.mod`` header, and writes:

* ``benchmarks/v030/canary_inventory.toml``: per-canary detail, the wave
  stratum of every case and the feature-by-case coverage matrix;
* ``benchmarks/v030/canary_inventory.md``: the same in readable form.

Rerunning on the same inputs gives byte-identical files.

The held-out set is drawn once with ``--draw-heldout`` by a referee. Its
plaintext goes to a private path outside the repository; only the seal
(``benchmarks/v030/heldout_seal.toml``) is committed. ``--verify-seal``
recomputes the hash from the private plaintext.

Usage:
    python scripts/lab/build_canary_inventory.py [--mesa-inputs DIR]
        [--histories DIR] [--out-dir benchmarks/v030] [--check]
    python scripts/lab/build_canary_inventory.py --draw-heldout PLAINTEXT
    python scripts/lab/build_canary_inventory.py --verify-seal PLAINTEXT
"""

from __future__ import annotations

import argparse
import datetime
import hashlib
import json
import pathlib
import secrets
import sys
import tomllib
from dataclasses import dataclass, field
from typing import Any

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent))
import canary_lib as lib
import heldout_seal as hs
import lab_toml

REPO = pathlib.Path(__file__).resolve().parents[2]
DEFAULT_OUT = REPO / "benchmarks" / "v030"
INVENTORY_SCHEMA = "spyres-canary-inventory/1"

# Canaries chosen by the project lead (docs/design/spyres-engine-v030.md,
# section 5.6), in increasing difficulty. Each entry: (canary id, member
# case ids). The core-collapse canary uses the final rn part of each case,
# the only part the stored MESA reference covers (#2210 tracks the chain).
CANARIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("timing", ("star/timing",)),
    ("1.3M_ms_high_Z", ("star/1.3M_ms_high_Z",)),
    ("1.5M_with_diffusion", ("star/1.5M_with_diffusion",)),
    ("16M_predictive_mix", ("star/16M_predictive_mix",)),
    ("c13_pocket", ("star/c13_pocket",)),
    ("20M_z2m2_high_rotation", ("star/20M_z2m2_high_rotation",)),
    (
        "core_collapse_windows",
        (
            "star/12M_pre_ms_to_core_collapse",
            "star/20M_pre_ms_to_core_collapse",
        ),
    ),
    ("evolve_both_stars", ("binary/evolve_both_stars",)),
)

# Held-out size from #2213 (12 to 15 of the 106) and its quotas per wave
# stratum: heldout_seal.proportional_quotas of the pool sizes, with W7 held
# at 0 so its single case stays available for development. main() checks
# that these constants still match the pools before any draw.
HELDOUT_SET_ID = "heldout-v1"
HELDOUT_TOTAL = 13
HELDOUT_ZERO = ("W7",)
HELDOUT_QUOTAS = {"W1": 4, "W2": 4, "W3": 1, "W4": 1, "W5": 1, "W6": 2}
DRAWN_BY = (
    "a referee agent that implements no prototypes and has no role in "
    "tuning the spyres engine"
)

SELECTION_RULE = (
    "Pool: every case of the 106 that is not a canary member. Stratum: the "
    "wave assigned by canary_lib.assign_wave and recorded in "
    "canary_inventory.toml [waves]. Within each stratum, rank pool cases by "
    "SHA-256(salt || 0x00 || case_id) and take the first quota cases. The "
    "salt is 32 random bytes from the operating system, stored only in the "
    "private plaintext."
)

ROTATION_POLICY = (
    "heldout-v1 is scored only by the referee, from the first held-out "
    "scoring (M2.3) through gate G4 (M2.4) and the generalization step "
    "M3.2. It is then retired: its cases become ordinary development cases "
    "of their waves. Each coverage wave after the canaries starts with a "
    "fresh draw (heldout-v2, -v3, ...) with a new salt, from cases of the "
    "next wave and later waves that no implementer has tuned on, following "
    "the plan rule that the held-out rotation draws from the next wave. A "
    "set whose names reach an implementer is retired at once and redrawn."
)


@dataclass
class CaseInfo:
    """Everything collected about one case.

    Attributes:
        case_id: ``suite/case``.
        suite: Suite name.
        features: All derived features.
        modules: Live-module features.
        mass_msun: Mass used for wave assignment, if known.
        wave: Wave stratum.
        detail: Canary-only detail (stages, counters, histories).
    """

    case_id: str
    suite: str
    features: set[str] = field(default_factory=set)
    modules: set[str] = field(default_factory=set)
    mass_msun: float | None = None
    wave: str = ""
    detail: dict[str, lab_toml.TomlValue] = field(default_factory=dict)


def _flatten(stage: Any) -> tuple[dict[tuple[str, str], Any], set[Any]]:
    """Return effective values and explicit keys of a resolved stage."""
    from spyres.migrate.resolver import WriteKind

    values: dict[tuple[str, str], Any] = {}
    explicit: set[tuple[str, str]] = set()
    for key, prov in stage.resolved.items():
        values[key] = prov.effective_value
        if any(ev.kind != WriteKind.MESA_DEFAULT for ev in prov.history):
            explicit.add(key)
    return values, explicit


def _read(path: pathlib.Path) -> str:
    return path.read_text(encoding="utf-8", errors="replace")


def _summary_rows(histories: pathlib.Path) -> dict[str, dict[str, Any]]:
    data = json.loads(_read(histories / "summary_table.json"))
    return {f"{c['suite']}/{c['case']}": c for c in data["cases"]}


def _loaded_mass(case_dir: pathlib.Path, controls: Any) -> float | None:
    """Return the mass of the model a stage loads, if it is on disk."""
    if not lib._truthy(controls.get(("star_job", "load_saved_model"))):
        return None
    name = controls.get(("star_job", "load_model_filename"))
    if not isinstance(name, str) or not name:
        return None
    for cand in (case_dir / name, case_dir / f"standard_{name}"):
        if cand.is_file():
            return lib.parse_mod_header(_read(cand)).mass_msun
    return None


def collect_case(
    case_id: str,
    inputs: pathlib.Path,
    histories: pathlib.Path,
    row: dict[str, Any],
    *,
    detail: bool,
) -> CaseInfo:
    """Resolve one case and derive its features.

    Args:
        case_id: ``suite/case``.
        inputs: Unpacked MESA test-inputs root (holds ``*/defaults`` and
            ``*/test_suite``).
        histories: Stored reference-run root (``runs/<suite>/<case>``).
        row: The case's row of ``summary_table.json``.
        detail: Collect the canary-only detail as well.

    Returns:
        Populated :class:`CaseInfo`.
    """
    from spyres.migrate import extras_analyzer, resolver

    suite, name = case_id.split("/", 1)
    case_dir = inputs / suite / "test_suite" / name
    run_dir = histories / "runs" / suite / name
    info = CaseInfo(case_id, suite)
    res = resolver.resolve_case(case_dir, mesa_dir=inputs, skip_optional=True)
    mod = None
    for mod_name in (str(row.get("expected_mod", "")), "final.mod"):
        if mod_name and (run_dir / mod_name).is_file():
            mod = lib.parse_mod_header(_read(run_dir / mod_name))
            break
    structure = mod.columns if mod else ()
    explicit_feats: set[str] = set()
    first_controls: dict[tuple[str, str], Any] | None = None
    for stage in res.stages:
        comps = [stage.components[k] for k in sorted(stage.components)]
        for part in [stage, *comps]:
            values, explicit = _flatten(part)
            if not values:
                continue
            parent = bool(comps) and part is stage
            if first_controls is None and not parent:
                first_controls = values
            explicit_feats |= lib.explicit_features(values, explicit)
            info.modules |= lib.module_features(
                values, suite, binary_parent=parent, structure=structure
            )
    rep = extras_analyzer.analyze_case(suite, case_dir, mesa_dir=inputs)
    src = (
        "".join(
            _read(p)
            for p in sorted((case_dir / "src").glob("*.f90"))
            if "stub" not in p.name
        )
        if (case_dir / "src").is_dir()
        else ""
    )
    extras = lib.extras_features(
        sorted({o.hook_name for o in rep.lifecycle_overrides}),
        sorted({h.hook_name for h in rep.other_hooks}),
        src,
    )
    net = lib.network_features(mod.net_name, mod.species) if mod else set()
    info.modules |= lib.inlist_text_features(
        _read(p) for p in sorted(case_dir.glob("inlist*")) if p.is_file()
    )
    info.features = explicit_feats | info.modules | extras | net
    controls = first_controls or {}
    mass = _loaded_mass(case_dir, controls)
    if mass is None and not lib._truthy(
        controls.get(("star_job", "load_saved_model"))
    ):
        im = controls.get(("controls", "initial_mass"))
        mass = float(im) if isinstance(im, (int, float)) else None
    if mass is None and mod is not None:
        mass = mod.mass_msun
    info.mass_msun = mass
    info.wave = lib.assign_wave(suite, info.features, mass)
    if detail:
        info.detail = _canary_detail(
            case_dir,
            run_dir,
            row,
            res,
            controls,
            mod,
            explicit_feats,
            info,
            extras,
            inputs,
        )
    return info


def _canary_detail(
    case_dir: pathlib.Path,
    run_dir: pathlib.Path,
    row: dict[str, Any],
    res: Any,
    controls: dict[tuple[str, str], Any],
    mod: lib.ModHeader | None,
    explicit_feats: set[str],
    info: CaseInfo,
    extras: set[str],
    inputs: pathlib.Path,
) -> dict[str, lab_toml.TomlValue]:
    """Collect stages, reference counters and observables for a canary."""
    from spyres.migrate import resolver

    full = resolver.parse_rn_stages(case_dir, skip_optional=False)
    chain = [s.inlist for s in full if s.inlist and s.op != "cp"]
    ref_inlists = [s.spec.inlist for s in res.stages]
    parts = [chain.index(i) + 1 for i in ref_inlists if i in chain]
    out: dict[str, lab_toml.TomlValue] = {
        "suite": info.suite,
        "wave": info.wave,
        "rn_parts_full_chain": len(chain),
        "rn_chain_inlists": chain,
        "reference_parts": parts,
        "reference_inlists": ref_inlists,
    }
    if info.mass_msun is not None:
        out["mass_msun"] = info.mass_msun
    ref: dict[str, lab_toml.TomlValue] = {
        "termination_code": str(row.get("termination_code", "")),
        "final_model_number": int(row["steps"]),
        "retries": int(row["retries"]),
        "wall_seconds": float(row["wall_seconds"]),
        "omp_num_threads": int(row["omp_num_threads"]),
        "peak_rss_gb": float(row["peak_rss_gb"]),
    }
    th = run_dir / "testhub.yml"
    if th.is_file():
        stages: dict[str, lab_toml.TomlValue] = {}
        for i, blk in enumerate(lib.parse_testhub(_read(th)), 1):
            stage: dict[str, lab_toml.TomlValue] = {"inlist": blk["inlist"]}
            for k in (
                "steps",
                "retries",
                "redos",
                "model_number",
                "solver_calls_made",
                "solver_calls_failed",
                "solver_iterations",
            ):
                if k in blk:
                    stage[k] = int(blk[k])
            if "runtime_minutes" in blk:
                stage["runtime_minutes"] = float(blk["runtime_minutes"])
            stages[f"stage_{i}"] = stage
        ref["testhub_stages"] = stages
    out["mesa_reference"] = ref
    if mod is not None:
        out["final_mod"] = {
            "net_name": mod.net_name,
            "species": mod.species if mod.species is not None else -1,
            "n_shells": mod.n_shells if mod.n_shells is not None else -1,
            "solver_columns": list(mod.solver_columns),
            "nvar": mod.nvar if mod.nvar is not None else -1,
        }
    hist: dict[str, lab_toml.TomlValue] = {}
    hi = controls.get(("controls", "history_interval"))
    for rel in row.get("history_files", []):
        p = run_dir / rel
        if not p.is_file():
            continue
        text = _read(p)
        cols = lib.parse_history_columns(text)
        entry: dict[str, lab_toml.TomlValue] = {
            "n_columns": len(cols),
            "n_rows": len(lib.history_column_values(text, cols[0]))
            if cols
            else 0,
            "columns": cols,
        }
        iters = lib.history_column_values(text, "num_iters")
        if iters:
            entry["num_iters_histogram"] = dict(lib.histogram(iters))
        hist[rel] = entry
    out["history_interval"] = int(hi) if isinstance(hi, int) else -1
    out["histories"] = hist
    ti = controls.get(("controls", "terminal_interval"))
    out_txt = run_dir / "out.txt"
    if out_txt.is_file():
        out["dt_limit_terminal_sample"] = {
            "terminal_interval": int(ti) if isinstance(ti, int) else -1,
            "counts": dict(lib.dt_limit_tally(_read(out_txt))),
        }
    fams: dict[str, list[str]] = {}
    for feat in sorted(explicit_feats):
        fam, _, rest = feat.partition(":")
        fams.setdefault(fam, []).append(rest)
    out["modules"] = sorted(info.modules)
    out["extras"] = sorted(extras)
    out["explicit_controls"] = {k: list(v) for k, v in sorted(fams.items())}
    return out


def build(
    inputs: pathlib.Path, histories: pathlib.Path
) -> tuple[dict[str, CaseInfo], list[str], dict[str, str]]:
    """Collect every case and run the canary name check.

    Args:
        inputs: Unpacked MESA test-inputs root.
        histories: Stored reference-run root.

    Returns:
        ``(cases, canary member ids found, name check)`` where the name
        check maps each canary member to ``"ok"`` or a problem.
    """
    rows = _summary_rows(histories)
    members = [m for _, ms in CANARIES for m in ms]
    check = {
        m: "ok" if m in rows else "not in the 106 reference cases"
        for m in members
    }
    found = [m for m in members if m in rows]
    cases: dict[str, CaseInfo] = {}
    for cid in sorted(rows):
        cases[cid] = collect_case(
            cid, inputs, histories, rows[cid], detail=cid in found
        )
    return cases, found, check


def inventory_doc(
    cases: dict[str, CaseInfo],
    found: list[str],
    check: dict[str, str],
    bundle: str,
) -> dict[str, lab_toml.TomlValue]:
    """Assemble the TOML document."""
    rows = lib.coverage_matrix({c: i.features for c, i in cases.items()}, found)
    canaries: dict[str, lab_toml.TomlValue] = {}
    for cid, ms in CANARIES:
        canaries[cid] = {
            "members": list(ms),
            **{m: cases[m].detail for m in ms if m in cases},
        }
    feats: dict[str, lab_toml.TomlValue] = {}
    for r in rows:
        feats[r.feature] = {
            "family": r.family,
            "n_cases": len(r.canaries) + len(r.others),
            "canaries": list(r.canaries),
            "others": list(r.others),
        }
    waves: dict[str, lab_toml.TomlValue] = {
        c: cases[c].wave for c in sorted(cases)
    }
    return {
        "schema": INVENTORY_SCHEMA,
        "mesa_release": "26.4.1",
        "reference_bundle": bundle,
        "n_cases": len(cases),
        "stage_selection": "rn stages with MESA_SKIP_OPTIONAL set, as in "
        "the stored reference runs",
        "canary_name_check": dict(check),
        "wave_labels": dict(lib.WAVES),
        "canaries": canaries,
        "waves": waves,
        "features": feats,
    }


def _md_table(head: list[str], body: list[list[str]]) -> list[str]:
    lines = [
        "| " + " | ".join(head) + " |",
        "| " + " | ".join(":--" for _ in head) + " |",
    ]
    lines += ["| " + " | ".join(r) + " |" for r in body]
    return lines


def inventory_md(
    cases: dict[str, CaseInfo],
    found: list[str],
    check: dict[str, str],
    bundle: str,
) -> str:
    """Render the readable inventory."""
    rows = lib.coverage_matrix({c: i.features for c, i in cases.items()}, found)
    short = {m: m.split("/", 1)[1] for m in found}
    md: list[str] = [
        "# v0.3.0 canary feature inventory (#2213)",
        "",
        "Generated by `scripts/lab/build_canary_inventory.py`; do not edit "
        "by hand. Features are derived from each case's resolved inlists "
        "(the `rn` stages the stored MESA `26.4.1` reference covers), its "
        "`run_*_extras` sources and the reference `final.mod` header. "
        f"Reference counters come from `{bundle}`.",
        "",
        "Feature prefixes: `module:` live physics or numerics module from "
        "effective values (defaults included); `<family>:` a control the "
        "inlists set explicitly; `network:` from `final.mod`; `extras:` and "
        "`hook:` from the extras sources.",
        "",
        "## Canary name check",
        "",
        *_md_table(
            ["Case", "Status"], [[f"`{k}`", v] for k, v in check.items()]
        ),
        "",
        "## Canaries",
        "",
    ]
    body = []
    for cid, ms in CANARIES:
        for m in ms:
            if m not in cases:
                continue
            d = cases[m].detail
            ref = d.get("mesa_reference", {})
            assert isinstance(ref, dict)
            th = ref.get("testhub_stages", {})
            assert isinstance(th, dict)
            steps = sum(
                int(s.get("steps", 0))
                for s in th.values()
                if isinstance(s, dict)
            )
            fm = d.get("final_mod", {})
            assert isinstance(fm, dict)
            body.append(
                [
                    cid,
                    f"`{m}`",
                    str(d.get("wave", "")),
                    f"{d.get('reference_parts', [])} of "
                    f"{d.get('rn_parts_full_chain', '')}",
                    str(steps),
                    str(ref.get("final_model_number", "")),
                    str(ref.get("retries", "")),
                    f"{float(ref.get('wall_seconds', 0.0)):.0f}",
                    str(fm.get("net_name", "")),
                    str(fm.get("nvar", "")),
                ]
            )
    md += _md_table(
        [
            "Canary",
            "Case",
            "Wave",
            "Parts",
            "Steps (testhub)",
            "Final model",
            "Retries",
            "Wall (s)",
            "Net",
            "nvar",
        ],
        body,
    )
    md += [
        "",
        "Steps are the testhub step counts summed over the reference "
        "stages (binary: both stars). nvar is the structure columns of "
        "`final.mod` (`lnd`, `lnT`, `lnR`, `L`, `v`, ...) plus species. "
        "Wall time is the reference run's, at the thread count recorded "
        "in the TOML.",
        "",
    ]
    for cid, ms in CANARIES:
        for m in ms:
            if m in cases:
                md += _canary_section(cid, m, cases[m].detail)
    md += _matrix_section(rows, found, short)
    md += _waves_section(cases, found)
    return "\n".join(md) + "\n"


def _canary_section(
    cid: str, m: str, d: dict[str, lab_toml.TomlValue]
) -> list[str]:
    md = [f"### {cid}: `{m}`", ""]
    md.append(f"Reference inlists: {d.get('reference_inlists')}.")
    hist = d.get("histories", {})
    assert isinstance(hist, dict)
    for rel, h in hist.items():
        assert isinstance(h, dict)
        md.append(
            f"History `{rel}`: {h.get('n_columns')} columns, "
            f"{h.get('n_rows')} rows (history_interval "
            f"{d.get('history_interval')}); num_iters histogram "
            f"{h.get('num_iters_histogram', {})}."
        )
    dtl = d.get("dt_limit_terminal_sample")
    if isinstance(dtl, dict):
        md.append(
            f"dt_limit sample (every {dtl.get('terminal_interval')} steps): "
            f"{dtl.get('counts')}."
        )
    md.append("")
    md.append(
        "Modules: "
        + ", ".join(
            f"`{x}`"
            for x in d.get("modules", []) or []  # type: ignore[union-attr]
        )
        + "."
    )
    ext = d.get("extras", [])
    assert isinstance(ext, list)
    md.append("Extras: " + (", ".join(f"`{x}`" for x in ext) or "none") + ".")
    md.append("")
    ec = d.get("explicit_controls", {})
    assert isinstance(ec, dict)
    for fam, items in ec.items():
        assert isinstance(items, list)
        md.append(f"- {fam}: " + ", ".join(f"`{x}`" for x in items))
    md.append("")
    return md


def _matrix_section(
    rows: list[lib.CoverageRow], found: list[str], short: dict[str, str]
) -> list[str]:
    md = [
        "## Coverage matrix",
        "",
        "Features exercised by at least one canary. `x` marks a canary "
        "that exercises the feature; the last column counts the other "
        "cases of the 106 that share it.",
        "",
    ]
    body = []
    for r in rows:
        if not r.canaries:
            continue
        body.append(
            [f"`{r.feature}`"]
            + ["x" if m in r.canaries else "" for m in found]
            + [str(len(r.others))]
        )
    md += _md_table(["Feature", *[short[m] for m in found], "Others"], body)
    gaps = lib.uncovered(rows)
    md += [
        "",
        "## Features no canary exercises",
        "",
        f"{len(gaps)} features, ranked by how many of the 106 cases use "
        "them. Live-module features (`module:`, `network:`, `extras:`, "
        "`hook:`) are listed first; explicitly set controls follow.",
        "",
    ]
    first = [
        r for r in gaps if r.family in ("module", "network", "extras", "hook")
    ]
    rest = [r for r in gaps if r not in first]
    for title, group in (
        ("Modules, networks and hooks", first),
        ("Explicit controls (top 80)", rest[:80]),
    ):
        md += [f"### {title}", ""]
        md += _md_table(
            ["Feature", "Cases", "Examples"],
            [
                [f"`{r.feature}`", str(len(r.others)), ", ".join(r.others[:3])]
                for r in group
            ],
        )
        md.append("")
    return md


def _waves_section(cases: dict[str, CaseInfo], found: list[str]) -> list[str]:
    md = [
        "## Wave strata",
        "",
        "Rule-based approximation of the design's coverage waves "
        "(`canary_lib.assign_wave`), used as held-out strata.",
        "",
    ]
    body = []
    for w, label in lib.WAVES.items():
        members = [c for c in sorted(cases) if cases[c].wave == w]
        can = [c for c in members if c in found]
        body.append(
            [
                w,
                label,
                str(len(members)),
                str(len(can)),
                str(len(members) - len(can)),
            ]
        )
    md += _md_table(
        ["Wave", "Families", "Cases", "Canary members", "Pool"], body
    )
    return md


def draw_and_seal(
    cases: dict[str, CaseInfo],
    found: list[str],
    plaintext: pathlib.Path,
    seal_path: pathlib.Path,
    inventory_sha: str,
    date: str,
) -> dict[str, dict[str, int]]:
    """Draw the held-out set, write the private plaintext and the seal.

    Args:
        cases: Collected cases.
        found: Canary member ids (excluded from the pool).
        plaintext: Private output path (must not exist).
        seal_path: Repository seal path.
        inventory_sha: SHA-256 of the inventory TOML used for strata.
        date: Seal date (ISO).

    Returns:
        Per-stratum ``pool`` and ``drawn`` counts.

    Raises:
        FileExistsError: If the plaintext already exists.
    """
    if plaintext.exists():
        raise FileExistsError(f"{plaintext} exists; refusing to redraw")
    pool = {c: i.wave for c, i in cases.items() if c not in found}
    salt = secrets.token_bytes(32)
    drawn = hs.draw_heldout(salt, pool, HELDOUT_QUOTAS)
    strata = {
        w: {
            "pool": sum(1 for s in pool.values() if s == w),
            "drawn": sum(1 for s in drawn.values() if s == w),
        }
        for w in lib.WAVES
    }
    digest = hs.seal_hash(salt, drawn)
    plain: dict[str, lab_toml.TomlValue] = {
        "schema": hs.PLAINTEXT_SCHEMA,
        "set_id": HELDOUT_SET_ID,
        "sealed_on": date,
        "salt_hex": salt.hex(),
        "cases": sorted(drawn),
        "strata": dict(drawn),
    }
    plaintext.parent.mkdir(parents=True, exist_ok=True)
    plaintext.write_text(
        lab_toml.dump_toml(
            plain, "PRIVATE: held-out plaintext (#2213). Never commit or share."
        )
    )
    seal: dict[str, lab_toml.TomlValue] = {
        "schema": hs.SEAL_SCHEMA,
        "set_id": HELDOUT_SET_ID,
        "sealed_on": date,
        "drawn_by": DRAWN_BY,
        "sha256": digest,
        "n_cases": len(drawn),
        "canonical_form": "UTF-8 lines joined by newline with a trailing "
        f"newline: '{hs.PLAINTEXT_SCHEMA}', 'salt=<64 hex>', then the "
        "sorted case ids (suite/case)",
        "selection_rule": SELECTION_RULE,
        "inventory_sha256": inventory_sha,
        "rotation_policy": ROTATION_POLICY,
        "total": HELDOUT_TOTAL,
        "quota_rule": "proportional to stratum pools (largest share "
        "deficit first), at least 1 per non-empty stratum, W7 fixed at 0",
        "quotas": dict(HELDOUT_QUOTAS),
        "strata": {w: dict(v) for w, v in strata.items()},
    }
    seal_path.write_text(
        lab_toml.dump_toml(
            seal,
            "Held-out seal (#2213). The case list is private; "
            "verify with --verify-seal.",
        )
    )
    return strata


def verify_seal(plaintext: pathlib.Path, seal_path: pathlib.Path) -> bool:
    """Recompute the seal hash and stratum counts from the plaintext.

    Args:
        plaintext: Private held-out plaintext.
        seal_path: Committed seal.

    Returns:
        ``True`` when hash, case count and drawn counts all match.
    """
    plain = tomllib.loads(plaintext.read_text())
    seal = tomllib.loads(seal_path.read_text())
    salt = bytes.fromhex(plain["salt_hex"])
    ok = hs.seal_hash(salt, plain["cases"]) == seal["sha256"]
    ok &= len(plain["cases"]) == seal["n_cases"]
    drawn: dict[str, int] = {}
    for s in plain["strata"].values():
        drawn[s] = drawn.get(s, 0) + 1
    for w, counts in seal["strata"].items():
        ok &= drawn.get(w, 0) == counts["drawn"]
    return bool(ok)


def _default_dirs() -> tuple[pathlib.Path, pathlib.Path]:
    from spyres.data import fetch

    return (
        fetch.resolve_mesa_test_inputs_dir(),
        fetch.resolve_mesa_histories_dir(),
    )


def main(argv: list[str] | None = None) -> int:
    """Command-line entry point."""
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--mesa-inputs", type=pathlib.Path)
    ap.add_argument("--histories", type=pathlib.Path)
    ap.add_argument("--out-dir", type=pathlib.Path, default=DEFAULT_OUT)
    ap.add_argument(
        "--check",
        action="store_true",
        help="fail if the committed files differ",
    )
    ap.add_argument("--draw-heldout", type=pathlib.Path, metavar="PLAINTEXT")
    ap.add_argument("--verify-seal", type=pathlib.Path, metavar="PLAINTEXT")
    ap.add_argument("--seal", type=pathlib.Path)
    ap.add_argument("--date", default=datetime.date.today().isoformat())
    args = ap.parse_args(argv)
    seal_path = args.seal or args.out_dir / "heldout_seal.toml"
    if args.verify_seal:
        ok = verify_seal(args.verify_seal, seal_path)
        print("seal ok" if ok else "seal MISMATCH")
        return 0 if ok else 1
    d_in, d_hist = _default_dirs()
    inputs = args.mesa_inputs or d_in
    histories = args.histories or d_hist
    bundle = json.loads(_read(histories / "summary_table.json"))["bundle_name"]
    cases, found, check = build(inputs, histories)
    toml_text = lab_toml.dump_toml(
        inventory_doc(cases, found, check, bundle),
        "Generated by scripts/lab/build_canary_inventory.py (#2213). "
        "Do not edit.",
    )
    md_text = inventory_md(cases, found, check, bundle)
    toml_path = args.out_dir / "canary_inventory.toml"
    md_path = args.out_dir / "canary_inventory.md"
    if args.check:
        same = (
            toml_path.is_file()
            and toml_path.read_text() == toml_text
            and md_path.is_file()
            and md_path.read_text() == md_text
        )
        print("inventory up to date" if same else "inventory differs")
        return 0 if same else 1
    args.out_dir.mkdir(parents=True, exist_ok=True)
    toml_path.write_text(toml_text)
    md_path.write_text(md_text)
    print(f"wrote {toml_path.name} and {md_path.name} ({len(cases)} cases)")
    if args.draw_heldout:
        pools: dict[str, int] = {}
        for cid, info in cases.items():
            if cid not in found:
                pools[info.wave] = pools.get(info.wave, 0) + 1
        want = hs.proportional_quotas(pools, HELDOUT_TOTAL, HELDOUT_ZERO)
        if want != HELDOUT_QUOTAS:
            print(f"HELDOUT_QUOTAS out of date; proportional quotas: {want}")
            return 1
        sha = hashlib.sha256(toml_text.encode()).hexdigest()
        strata = draw_and_seal(
            cases, found, args.draw_heldout, seal_path, sha, args.date
        )
        print(
            "sealed held-out set; strata (pool/drawn): "
            + ", ".join(
                f"{w} {v['pool']}/{v['drawn']}" for w, v in strata.items()
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
