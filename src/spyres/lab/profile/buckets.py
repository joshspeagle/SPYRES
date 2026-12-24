# SPDX-License-Identifier: GPL-3.0-or-later
"""Fold sampled stacks into component buckets (``I0.5``, ``#2215``).

A bucket map (``spyres-profile-map/1`` TOML, default
``benchmarks/v030/profile_map.toml``) lists component buckets. Each bucket
has **anchors**, **context** rules, **fallbacks** and **generic** rules,
rules that match one frame by regular expressions (:func:`re.search`) on
its function name, normalized source file and library. A stack (innermost
frame first) goes to:

1. the bucket of the innermost frame matched by any bucket's anchor;
2. else the bucket of the innermost frame matched by any context rule;
3. else the bucket of the innermost frame matched by any fallback;
4. else the bucket of the innermost frame matched by any generic rule;
5. else nothing (unbucketed).

Within one frame the first bucket in file order wins. Anchors are the
functions the frozen engine's own ``show_times`` timers wrap, so rule 1
reproduces the timers' self-time convention: a timed region nested inside
another (``do_eos`` inside ``set_hydro_vars``) is charged to the inner one,
as MESA's ``update_time`` subtracts nested time from the outer timer.
Context rules name untimed functions called from more than one timed region
(``do_brunt_b`` runs inside ``set_hydro_vars`` and inside ``do_conv_premix``):
the visible anchor decides, and the context rule names the usual caller only
when no anchor is visible. Fallbacks attribute stacks whose anchor frame is
missing by an inner frame's crate or file: parallel bodies
run on a ``rayon`` worker whose stack does not hold the caller, and stacks
truncated by the profiler's 32000-byte stack copy (see
:mod:`spyres.lab.profile.samply`). Generic rules name shared numerical
crates (automatic differentiation) whose frames sit innermost in stacks of
every component: they decide only a stack in which nothing more specific is
visible.

Samples are split by time into phases: ``steps`` runs from the first to the
last sample whose stack holds a frame matching the map's ``step_loop``
rules, ``setup`` precedes it and ``teardown`` follows it. Bucket fractions
are fractions of the CPU time of the ``steps`` phase, the part the engine's
``show_times`` table covers.
"""

from __future__ import annotations

import dataclasses
import hashlib
import pathlib
import re
import tomllib
from collections.abc import Iterable, Mapping, Sequence
from typing import Any

from spyres.lab.profile.samply import Frame, Sample

#: Schema tag of a bucket map.
MAP_SCHEMA = "spyres-profile-map/1"

#: Bucket map used when none is given, relative to the repository root.
DEFAULT_MAP = pathlib.Path("benchmarks/v030/profile_map.toml")

#: Rule tiers of a bucket, in the order they are tried.
TIERS = ("anchors", "context", "fallbacks", "generic")

#: The phases, in time order.
PHASES = ("setup", "steps", "teardown")

_RULE_KEYS = frozenset({"function", "file", "lib"})


@dataclasses.dataclass(frozen=True)
class Rule:
    """A frame rule: every given pattern must match.

    Attributes:
        function: Pattern on the function name, or None.
        file: Pattern on the normalized source file, or None.
        lib: Pattern on the library name, or None.
    """

    function: re.Pattern[str] | None = None
    file: re.Pattern[str] | None = None
    lib: re.Pattern[str] | None = None

    @classmethod
    def parse(cls, spec: Mapping[str, Any], where: str) -> Rule:
        """Build a rule from its TOML table.

        Raises:
            ValueError: For unknown keys, no keys, or a bad pattern.
        """
        keys = set(spec)
        if not keys or keys - _RULE_KEYS:
            raise ValueError(
                f"{where}: a rule takes one or more of function, file, lib; "
                f"got {sorted(keys)}"
            )
        try:
            return cls(
                **{
                    k: re.compile(v)
                    for k, v in spec.items()
                    if isinstance(v, str)
                }
            )
        except re.error as exc:
            raise ValueError(f"{where}: bad pattern: {exc}") from exc

    def matches(self, frame: Frame) -> bool:
        """Return whether ``frame`` matches every given pattern."""
        return (
            (
                self.function is None
                or bool(self.function.search(frame.function))
            )
            and (self.file is None or bool(self.file.search(frame.file)))
            and (self.lib is None or bool(self.lib.search(frame.lib)))
        )


@dataclasses.dataclass(frozen=True)
class Bucket:
    """One component bucket.

    Attributes:
        name: Bucket name.
        show_times: The ``show_times`` row this bucket is compared with,
            or None.
        description: What the bucket holds.
        anchors: Rules that assign a frame for certain.
        context: Rules used only when no anchor matches the stack.
        fallbacks: Rules used only when no anchor or context rule matches.
        generic: Rules used only when no other rule matches.
    """

    name: str
    show_times: str | None
    description: str
    anchors: tuple[Rule, ...]
    context: tuple[Rule, ...]
    fallbacks: tuple[Rule, ...]
    generic: tuple[Rule, ...]


@dataclasses.dataclass(frozen=True)
class BucketMap:
    """A parsed bucket map.

    Attributes:
        engine: Engine the map is written for.
        step_loop: Rules marking a sample as inside the step loop.
        roots: Rules matching the outermost frame of an untruncated stack.
        buckets: The buckets, in file order.
        sha256: SHA-256 of the map file's bytes.
    """

    engine: str
    step_loop: tuple[Rule, ...]
    roots: tuple[Rule, ...]
    buckets: tuple[Bucket, ...]
    sha256: str

    def classify(self, stack: Sequence[Frame]) -> tuple[str | None, str]:
        """Return ``(bucket, tier)`` of one stack.

        Args:
            stack: Frames, innermost first.

        Returns:
            The bucket name and ``"anchor"``, ``"context"``,
            ``"fallback"`` or ``"generic"``, or ``(None, "none")`` when no
            rule matches.
        """
        for tier in TIERS:
            for frame in stack:
                for b in self.buckets:
                    if any(r.matches(frame) for r in getattr(b, tier)):
                        return b.name, tier.rstrip("s")
        return None, "none"

    def in_step_loop(self, stack: Sequence[Frame]) -> bool:
        """Return whether a frame of ``stack`` matches a step-loop rule."""
        return any(r.matches(f) for f in stack for r in self.step_loop)

    def truncated(self, stack: Sequence[Frame]) -> bool:
        """Return whether the outermost frame matches no root rule."""
        return not stack or not any(r.matches(stack[-1]) for r in self.roots)


def _rules(specs: Any, where: str) -> tuple[Rule, ...]:
    if specs is None:
        return ()
    if not isinstance(specs, list):
        raise ValueError(f"{where}: expected an array of rule tables")
    return tuple(Rule.parse(s, f"{where}[{i}]") for i, s in enumerate(specs))


def parse_map(text: str, *, source: str = "<map>") -> BucketMap:
    """Parse a bucket map.

    Args:
        text: TOML text.
        source: Name used in error messages.

    Returns:
        The map.

    Raises:
        ValueError: For a wrong schema, repeated or missing bucket names,
            unknown keys or bad patterns.
    """
    doc = tomllib.loads(text)
    if doc.get("schema") != MAP_SCHEMA:
        raise ValueError(f"{source}: schema must be {MAP_SCHEMA!r}")
    buckets: list[Bucket] = []
    seen: set[str] = set()
    allowed = {"name", "show_times", "description", *TIERS}
    for i, spec in enumerate(doc.get("buckets", [])):
        where = f"{source}: buckets[{i}]"
        extra = set(spec) - allowed
        if extra:
            raise ValueError(f"{where}: unknown keys {sorted(extra)}")
        name = spec.get("name")
        if not isinstance(name, str) or not name or name in seen:
            raise ValueError(f"{where}: missing or repeated name {name!r}")
        if name in PHASES:
            raise ValueError(f"{where}: {name!r} is a phase name")
        seen.add(name)
        buckets.append(
            Bucket(
                name=name,
                show_times=spec.get("show_times"),
                description=str(spec.get("description", "")),
                anchors=_rules(spec.get("anchors"), f"{where}.anchors"),
                context=_rules(spec.get("context"), f"{where}.context"),
                fallbacks=_rules(spec.get("fallbacks"), f"{where}.fallbacks"),
                generic=_rules(spec.get("generic"), f"{where}.generic"),
            )
        )
    if not buckets:
        raise ValueError(f"{source}: no buckets")
    return BucketMap(
        engine=str(doc.get("engine", "")),
        step_loop=_rules(doc.get("step_loop"), f"{source}: step_loop"),
        roots=_rules(doc.get("roots"), f"{source}: roots"),
        buckets=tuple(buckets),
        sha256=hashlib.sha256(text.encode()).hexdigest(),
    )


def load_map(path: pathlib.Path) -> BucketMap:
    """Read and parse a bucket map file."""
    return parse_map(path.read_text(encoding="utf-8"), source=str(path))


def _signature(stack: Sequence[Frame], depth: int = 3) -> str:
    """Short label of a stack: its innermost frames that carry a file."""
    named = [f for f in stack if f.file] or list(stack)
    return " < ".join(
        f"{f.function} ({f.file or f.lib})" for f in named[:depth]
    )


def _leaf(stack: Sequence[Frame]) -> str:
    """Return ``crate::function`` of the innermost workspace frame."""
    for f in stack:
        if f.file.startswith("crates/"):
            return f"{f.file.split('/')[1]}::{f.function}"
    return f"{stack[0].lib}::{stack[0].function}" if stack else "?"


def _top(acc: Mapping[str, int], total: int, n: int) -> list[list[Any]]:
    ranked = sorted(acc.items(), key=lambda kv: (-kv[1], kv[0]))[:n]
    return [[k, v / total if total else 0.0] for k, v in ranked]


def step_range(
    samples: Iterable[Sample], bmap: BucketMap
) -> tuple[float, float] | None:
    """Return the first and last time of a step-loop sample, or None."""
    times = [s.time_ms for s in samples if bmap.in_step_loop(s.stack)]
    return (min(times), max(times)) if times else None


def fold(
    samples: Sequence[Sample],
    bmap: BucketMap,
    *,
    top: int = 8,
) -> dict[str, Any]:
    """Fold samples into buckets.

    Args:
        samples: Samples from :func:`~spyres.lab.profile.samply.iter_samples`.
        bmap: The bucket map.
        top: Entries kept in each ranked list.

    Returns:
        A JSON-ready result: ``map_sha256``;
        ``step_range_ms`` (None when no sample matched ``step_loop``, in
        which case every sample counts as ``steps``); ``phases`` (samples
        and CPU seconds per phase); ``threads`` (CPU seconds per thread in
        the step phase); and ``steps`` with ``samples``, ``seconds``,
        per-bucket ``buckets`` (``samples``, ``seconds``, ``fraction``,
        ``anchor_fraction``), ``unbucketed`` (with the
        ``top`` stack signatures), the fractions assigned by anchors
        (``anchor_fraction``), context rules (``context_fraction``),
        fallbacks (``fallback_fraction``) and generic rules
        (``generic_fraction``), ``fallback_top`` (the largest stack
        signatures assigned by fallback or generic rules, prefixed by their
        bucket),
        ``truncated_fraction``, ``top_functions`` per bucket and
        ``leaf_functions`` overall. Seconds are CPU seconds, and every
        fraction is of the step phase's CPU time.
    """
    rng = step_range(samples, bmap)
    phase_acc = {p: [0, 0] for p in PHASES}
    names = [b.name for b in bmap.buckets]
    acc = dict.fromkeys(names, 0)
    count = dict.fromkeys(names, 0)
    anchored = dict.fromkeys(names, 0)
    funcs: dict[str, dict[str, int]] = {n: {} for n in names}
    leaves: dict[str, int] = {}
    unb: dict[str, int] = {}
    unb_w = unb_n = trunc = 0
    tier_w = {"anchor": 0, "context": 0, "fallback": 0, "generic": 0}
    fb: dict[str, int] = {}
    per_thread: dict[str, int] = {}
    memo: dict[tuple[Frame, ...], tuple[str | None, str, bool]] = {}
    for s in samples:
        w = s.cpu_us
        if rng is None or rng[0] <= s.time_ms <= rng[1]:
            phase = "steps"
        else:
            phase = "setup" if s.time_ms < rng[0] else "teardown"
        phase_acc[phase][0] += 1
        phase_acc[phase][1] += w
        if phase != "steps":
            continue
        per_thread[s.thread] = per_thread.get(s.thread, 0) + w
        hit = memo.get(s.stack)
        if hit is None:
            b, tier = bmap.classify(s.stack)
            hit = (b, tier, bmap.truncated(s.stack))
            memo[s.stack] = hit
        b, tier, is_trunc = hit
        if is_trunc:
            trunc += w
        leaf = _leaf(s.stack)
        leaves[leaf] = leaves.get(leaf, 0) + w
        if b is None:
            unb_w += w
            unb_n += 1
            sig = _signature(s.stack)
            unb[sig] = unb.get(sig, 0) + w
            continue
        tier_w[tier] += w
        acc[b] += w
        count[b] += 1
        if tier == "anchor":
            anchored[b] += w
        elif tier in ("fallback", "generic"):
            sig = f"{b}: {_signature(s.stack)}"
            fb[sig] = fb.get(sig, 0) + w
        funcs[b][leaf] = funcs[b].get(leaf, 0) + w
    total = phase_acc["steps"][1]

    def frac(x: int) -> float:
        return x / total if total else 0.0

    return {
        "map_sha256": bmap.sha256,
        "step_range_ms": None if rng is None else [rng[0], rng[1]],
        "phases": {
            p: {"samples": n, "seconds": us / 1e6}
            for p, (n, us) in phase_acc.items()
        },
        "threads": {k: v / 1e6 for k, v in sorted(per_thread.items())},
        "steps": {
            "samples": phase_acc["steps"][0],
            "seconds": total / 1e6,
            "buckets": {
                n: {
                    "samples": count[n],
                    "seconds": acc[n] / 1e6,
                    "fraction": frac(acc[n]),
                    "anchor_fraction": frac(anchored[n]),
                }
                for n in names
            },
            "unbucketed": {
                "samples": unb_n,
                "seconds": unb_w / 1e6,
                "fraction": frac(unb_w),
                "top": _top(unb, total, top),
            },
            "anchor_fraction": frac(tier_w["anchor"]),
            "context_fraction": frac(tier_w["context"]),
            "fallback_fraction": frac(tier_w["fallback"]),
            "generic_fraction": frac(tier_w["generic"]),
            "fallback_top": _top(fb, total, top),
            "truncated_fraction": frac(trunc),
            "top_functions": {
                n: _top(funcs[n], total, top) for n in names if funcs[n]
            },
            "leaf_functions": _top(leaves, total, top * 3),
        },
    }


def show_times_fractions(
    result: Mapping[str, Any], bmap: BucketMap
) -> dict[str, float]:
    """Sum step-phase bucket fractions by their ``show_times`` row.

    Buckets without a ``show_times`` row and the unbucketed time are
    summed under ``"(none)"``.
    """
    out: dict[str, float] = {}
    buckets = result["steps"]["buckets"]
    for b in bmap.buckets:
        key = b.show_times or "(none)"
        out[key] = out.get(key, 0.0) + buckets[b.name]["fraction"]
    out["(none)"] = (
        out.get("(none)", 0.0) + result["steps"]["unbucketed"]["fraction"]
    )
    return out


__all__ = [
    "DEFAULT_MAP",
    "MAP_SCHEMA",
    "PHASES",
    "TIERS",
    "Bucket",
    "BucketMap",
    "Rule",
    "fold",
    "load_map",
    "parse_map",
    "show_times_fractions",
    "step_range",
]
