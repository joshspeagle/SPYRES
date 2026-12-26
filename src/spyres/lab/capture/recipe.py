# SPDX-License-Identifier: GPL-3.0-or-later
"""Capture recipe: which frozen-engine windows to capture (``#2219``).

A recipe (``benchmarks/v030/capture_targets.toml``, schema
``spyres-capture-targets/1``) lists targets, one per case and part, each
with one or more windows. A window is one run of the frozen engine with
the step dump open over a contiguous range of model numbers, optionally
filtered afterwards to the models worth keeping.
"""

from __future__ import annotations

import dataclasses
import pathlib
import re
import tomllib
from typing import Any

RECIPE_SCHEMA = "spyres-capture-targets/1"
"""Schema identifier of a recipe file."""

_LABEL = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]*$")
_JAC_SPEC = re.compile(r"^(\d+(:\d+)?)(,\d+(:\d+)?)*$")


def parse_models(spec: str) -> list[int]:
    """Parses a model list such as ``"10-20,35,40-42"``.

    Args:
        spec: Comma-separated model numbers and inclusive ranges.

    Returns:
        Sorted distinct model numbers.

    Raises:
        ValueError: For an empty, malformed or descending item, or a
            model number below 1.
    """
    out: set[int] = set()
    for item in (x.strip() for x in spec.split(",")):
        if not item:
            raise ValueError(f"empty item in model list {spec!r}")
        lo_s, sep, hi_s = item.partition("-")
        try:
            lo = int(lo_s)
            hi = int(hi_s) if sep else lo
        except ValueError as exc:
            raise ValueError(f"bad model item {item!r}") from exc
        if lo < 1 or hi < lo:
            raise ValueError(f"bad model range {item!r}")
        out.update(range(lo, hi + 1))
    return sorted(out)


@dataclasses.dataclass(frozen=True)
class Window:
    """One run of the frozen engine with the step dump open.

    Attributes:
        label: Short name, unique within the target.
        models: Contiguous model numbers the dump covers.
        keep: Models whose records are kept afterwards (all if empty).
        occurrence: The window opens at this crossing of its first model.
        every_call: Write per-zone records at every solver call (retries).
        jacobian_zones: ``SPYRES_STEPDUMP_XTRA_JAC_ZONES`` value (1-based
            zones and ranges, ``"1:100000"`` for all), or ``""`` for none.
        jacobian_iterations: Keep Jacobian records of iterations up to this
            number, or 0 for all.
        artifacts: Output files of the run to keep (for example a saved
            ``.mod``), matched by name under the trace output.
        profiles: Run a staged copy with ``profile_interval`` and archive
            ``trace/LOGS*/profile*.data`` + ``profiles.index`` as ``step_end``.
        profile_interval: Profile output cadence injected into the staged
            copy's ``&controls`` block (default ``1``; requires ``profiles``).
        profile_columns: Extra columns appended to the staged copy's
            ``profile_columns.list`` if not already active.
        write_model_with_profile: Inject ``write_model_with_profile = .true.``
            into the staged copy's ``&controls`` block so MESA writes
            ``profile<N>.mod`` alongside each profile (requires ``profiles``).
        replace_profile_columns: Replace the staged copy's
            ``profile_columns.list`` with only ``profile_columns`` instead of
            appending to the case's list (requires ``profiles`` and non-empty
            ``profile_columns``).
        history_columns: Extra columns (including multi-token MESA specs such
            as ``"center si28"``) activated in a staged copy's
            ``history_columns.list`` on both baseline and profiled runs (or
            the single run when ``profiles`` is false).
        until_termination: Omit ``SPYRES_STEPDUMP_STAGE`` so the frozen step
            loop runs to the stage's own termination instead of stopping when
            ``models`` is dumped (requires ``single_stage = true`` on the
            target).
        optional: Not needed for the package's done criterion.
        status: ``"ready"`` or ``"provisional"`` (model numbers to be
            confirmed; see ``notes``).
        notes: Why this window, and what it feeds.
    """

    label: str
    models: tuple[int, ...]
    keep: tuple[int, ...] = ()
    occurrence: int = 1
    every_call: bool = False
    jacobian_zones: str = ""
    jacobian_iterations: int = 0
    artifacts: tuple[str, ...] = ()
    profiles: bool = False
    profile_interval: int = 1
    profile_columns: tuple[str, ...] = ()
    write_model_with_profile: bool = False
    replace_profile_columns: bool = False
    history_columns: tuple[str, ...] = ()
    until_termination: bool = False
    optional: bool = False
    status: str = "ready"
    notes: str = ""

    @property
    def first(self) -> int:
        """First model of the window."""
        return self.models[0]

    @property
    def last(self) -> int:
        """Last model of the window."""
        return self.models[-1]


@dataclasses.dataclass(frozen=True)
class Target:
    """One case and part with its windows.

    Attributes:
        name: Target name, unique in the recipe.
        suite: ``star`` or ``binary`` (astero is not supported yet).
        case: Case name under ``$MESA_DIR/<suite>/test_suite``.
        part: 1-based solver stage with ``MESA_SKIP_OPTIONAL`` set (the
            ``SPYRES_STEPDUMP_STAGE`` value).
        part_inlist: Header inlist of that part (documentation).
        nvar: Solver unknowns per zone, from the reference final model.
        op_split_burn: The part burns hot zones operator-split before the
            solve, so ``STATE`` mass fractions are post-burn.
        rotation: The part evolves rotation; angular velocity is not in
            the step dump.
        consumers: Prototypes fed by this target.
        windows: The windows.
        nstars: Expected stars in the step dump (1 for ``star``, default 2
            for ``binary``; range ``1..=16``).
        full_stages: Pass ``--full-stages`` to ``spyres trace`` so optional
            early ``./rn`` stages run instead of being skipped.
        single_stage: Pass ``--stage-inlist <part_inlist>`` to
            ``spyres trace`` so only that single stage runs from its shipped
            ``standard_*.mod`` input (``SPYRES_STEPDUMP_STAGE=1``).
    """

    name: str
    suite: str
    case: str
    part: int
    part_inlist: str
    nvar: int
    op_split_burn: bool
    rotation: bool
    consumers: tuple[str, ...]
    windows: tuple[Window, ...]
    nstars: int = 1
    full_stages: bool = False
    single_stage: bool = False

    def window(self, label: str) -> Window:
        """Returns the window named ``label``.

        Raises:
            KeyError: If there is none.
        """
        for w in self.windows:
            if w.label == label:
                return w
        raise KeyError(f"target {self.name!r} has no window {label!r}")


def _req(d: dict[str, Any], key: str, typ: type, ctx: str) -> Any:
    if key not in d:
        raise ValueError(f"{ctx}: missing {key!r}")
    v = d[key]
    if not isinstance(v, typ) or (typ is int and isinstance(v, bool)):
        raise ValueError(f"{ctx}: {key!r} must be {typ.__name__}")
    return v


def _opt(d: dict[str, Any], key: str, typ: type, default: Any, ctx: str) -> Any:
    return _req(d, key, typ, ctx) if key in d else default


_WINDOW_KEYS = {
    "label",
    "models",
    "keep",
    "occurrence",
    "every_call",
    "jacobian_zones",
    "jacobian_iterations",
    "artifacts",
    "profiles",
    "profile_interval",
    "profile_columns",
    "write_model_with_profile",
    "replace_profile_columns",
    "history_columns",
    "until_termination",
    "optional",
    "status",
    "notes",
}
_TARGET_KEYS = {
    "name",
    "suite",
    "case",
    "part",
    "part_inlist",
    "nvar",
    "nstars",
    "full_stages",
    "single_stage",
    "op_split_burn",
    "rotation",
    "consumers",
    "windows",
}


def _window(d: dict[str, Any], ctx: str) -> Window:
    extra = set(d) - _WINDOW_KEYS
    if extra:
        raise ValueError(f"{ctx}: unknown keys {sorted(extra)}")
    label = _req(d, "label", str, ctx)
    if not _LABEL.match(label):
        raise ValueError(f"{ctx}: bad label {label!r}")
    ctx = f"{ctx} window {label!r}"
    models = parse_models(_req(d, "models", str, ctx))
    if models != list(range(models[0], models[-1] + 1)):
        raise ValueError(f"{ctx}: models must be one contiguous range")
    keep_s = _opt(d, "keep", str, "", ctx)
    keep = parse_models(keep_s) if keep_s else []
    if any(m not in models for m in keep):
        raise ValueError(f"{ctx}: keep lists models outside the window")
    jac = _opt(d, "jacobian_zones", str, "", ctx)
    if jac and not _JAC_SPEC.match(jac):
        raise ValueError(f"{ctx}: bad jacobian_zones {jac!r}")
    status = _opt(d, "status", str, "ready", ctx)
    if status not in ("ready", "provisional"):
        raise ValueError(f"{ctx}: status must be ready or provisional")
    occ = _opt(d, "occurrence", int, 1, ctx)
    jit = _opt(d, "jacobian_iterations", int, 0, ctx)
    if occ < 1 or jit < 0:
        raise ValueError(f"{ctx}: occurrence >= 1, jacobian_iterations >= 0")
    arts = _opt(d, "artifacts", list, [], ctx)
    if not all(isinstance(a, str) and "/" not in a for a in arts):
        raise ValueError(f"{ctx}: artifacts must be file names")
    profiles = _opt(d, "profiles", bool, False, ctx)
    pinterval = _opt(d, "profile_interval", int, 1, ctx)
    if pinterval < 1:
        raise ValueError(f"{ctx}: profile_interval must be >= 1")
    if pinterval != 1 and not profiles:
        raise ValueError(f"{ctx}: profile_interval requires profiles = true")
    pcols = _opt(d, "profile_columns", list, [], ctx)
    if not all(isinstance(c, str) and c.strip() for c in pcols):
        raise ValueError(f"{ctx}: profile_columns must be non-empty strings")
    if pcols and not profiles:
        raise ValueError(f"{ctx}: profile_columns requires profiles = true")
    write_mod = _opt(d, "write_model_with_profile", bool, False, ctx)
    if write_mod and not profiles:
        raise ValueError(
            f"{ctx}: write_model_with_profile requires profiles = true"
        )
    replace_pcols = _opt(d, "replace_profile_columns", bool, False, ctx)
    if replace_pcols and not profiles:
        raise ValueError(
            f"{ctx}: replace_profile_columns requires profiles = true"
        )
    if replace_pcols and not pcols:
        raise ValueError(
            f"{ctx}: replace_profile_columns requires non-empty profile_columns"
        )
    hcols = _opt(d, "history_columns", list, [], ctx)
    if not all(isinstance(c, str) and c.strip() for c in hcols):
        raise ValueError(f"{ctx}: history_columns must be non-empty strings")
    return Window(
        label=label,
        models=tuple(models),
        keep=tuple(keep),
        occurrence=occ,
        every_call=_opt(d, "every_call", bool, False, ctx),
        jacobian_zones=jac,
        jacobian_iterations=jit,
        artifacts=tuple(arts),
        profiles=profiles,
        profile_interval=pinterval,
        profile_columns=tuple(pcols),
        write_model_with_profile=write_mod,
        replace_profile_columns=replace_pcols,
        history_columns=tuple(hcols),
        until_termination=_opt(d, "until_termination", bool, False, ctx),
        optional=_opt(d, "optional", bool, False, ctx),
        status=status,
        notes=_opt(d, "notes", str, "", ctx),
    )


def _target(d: dict[str, Any]) -> Target:
    name = _req(d, "name", str, "target")
    ctx = f"target {name!r}"
    extra = set(d) - _TARGET_KEYS
    if extra:
        raise ValueError(f"{ctx}: unknown keys {sorted(extra)}")
    suite = _req(d, "suite", str, ctx)
    if suite not in ("star", "binary"):
        raise ValueError(f"{ctx}: suite must be 'star' or 'binary'")
    default_nstars = 2 if suite == "binary" else 1
    nstars = _opt(d, "nstars", int, default_nstars, ctx)
    if not 1 <= nstars <= 16:
        raise ValueError(f"{ctx}: nstars must be in 1..=16")
    part = _req(d, "part", int, ctx)
    if part < 1:
        raise ValueError(f"{ctx}: part must be >= 1")
    wins = [_window(w, ctx) for w in _req(d, "windows", list, ctx)]
    if not wins:
        raise ValueError(f"{ctx}: no windows")
    labels = [w.label for w in wins]
    if len(set(labels)) != len(labels):
        raise ValueError(f"{ctx}: duplicate window labels")
    consumers = _opt(d, "consumers", list, [], ctx)
    full_stages = _opt(d, "full_stages", bool, False, ctx)
    single_stage = _opt(d, "single_stage", bool, False, ctx)
    if full_stages and single_stage:
        raise ValueError(
            f"{ctx}: full_stages and single_stage are mutually exclusive"
        )
    if any(w.until_termination for w in wins) and not single_stage:
        raise ValueError(f"{ctx}: until_termination requires single_stage")
    return Target(
        name=name,
        suite=suite,
        case=_req(d, "case", str, ctx),
        part=part,
        part_inlist=_req(d, "part_inlist", str, ctx),
        nvar=_req(d, "nvar", int, ctx),
        op_split_burn=_opt(d, "op_split_burn", bool, False, ctx),
        rotation=_opt(d, "rotation", bool, False, ctx),
        consumers=tuple(str(c) for c in consumers),
        windows=tuple(wins),
        nstars=nstars,
        full_stages=full_stages,
        single_stage=single_stage,
    )


def load_recipe(path: pathlib.Path) -> dict[str, Target]:
    """Loads and validates a recipe file.

    Args:
        path: Recipe TOML.

    Returns:
        Targets by name, in file order.

    Raises:
        ValueError: For a wrong schema, an unknown or missing key, a bad
            value or a duplicate name.
    """
    doc = tomllib.loads(path.read_text(encoding="utf-8"))
    if doc.get("schema") != RECIPE_SCHEMA:
        raise ValueError(f"{path}: schema must be {RECIPE_SCHEMA!r}")
    targets: dict[str, Target] = {}
    for d in doc.get("targets", []):
        t = _target(d)
        if t.name in targets:
            raise ValueError(f"{path}: duplicate target {t.name!r}")
        targets[t.name] = t
    if not targets:
        raise ValueError(f"{path}: no targets")
    return targets
