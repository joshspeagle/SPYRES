# SPDX-License-Identifier: GPL-3.0-or-later
"""Band scoring of one run against the frozen engine's ensemble.

Scale and score follow ``docs/design/spyres-engine-v030.md`` section 5.3:
for observable ``j``,

``z_j = |Q_run,j - Q_base,j| / s_j``,
``s_j = max(sigma_res,j, sigma_chaos,j, floor_j)``,

where ``sigma_res`` is the largest absolute deviation of the four ladder
axis points (``M-``, ``M+``, ``T-``, ``T+``) from the base, ``sigma_chaos``
the largest absolute deviation of the perturbation-ensemble members from
the base, and ``floor`` the pinned floor of the note. The acceptance rule
uses a band constant ``k`` and an exceedance allowance ``a``: a window is
within band when its hard gates hold and at most ``a`` of its ``n``
tier-1 observables have ``z > k`` (and, if a ceiling ``c`` is set, none
has ``z > c``). The allowance is the smallest ``a`` for which the
probability that an engine equivalent to another resolution perturbation
fails is at most the target false-alarm rate (see
:func:`allowance_for`).
"""

from __future__ import annotations

import dataclasses
import functools
import hashlib
import math
import pathlib
import tomllib
from collections.abc import Mapping, Sequence
from typing import Any

from scipy import integrate, special

from spyres.lab.drift import spec as _spec

__all__ = [
    "AXIS_POINTS",
    "BASE_ROLE",
    "CALIBRATION_SCHEMA",
    "CHAOS_ROLE",
    "Calibration",
    "GateResult",
    "LooResult",
    "Member",
    "ObservableScore",
    "WindowScore",
    "allowance_for",
    "default_calibration",
    "gaussian_exceedance_probability",
    "leave_one_out",
    "load_calibration",
    "score_window",
]

AXIS_POINTS = ("M-", "M+", "T-", "T+")
"""Ladder points whose deviations from the base define ``sigma_res``."""

BASE_ROLE = "base"
CHAOS_ROLE = "chaos"
CALIBRATION_SCHEMA = "spyres-drift-calibration/1"


@dataclasses.dataclass(frozen=True)
class Member:
    """One frozen-engine ensemble run, reduced to its observable values.

    Attributes:
        role: ``base``, a ladder point (``M-``, ``M+``, ``T-``, ``T+``,
            ``F``, ``C``, ...) or ``chaos`` (perturbation ensemble).
        label: Display label, unique in the ensemble.
        values: Observable name to value, ``None`` when unavailable.
    """

    role: str
    label: str
    values: Mapping[str, float | None]


@dataclasses.dataclass(frozen=True)
class Calibration:
    """Band constant, ceiling and exceedance model.

    Attributes:
        status: ``provisional`` (model-based) or ``calibrated`` (rates
            measured by leave-one-out on the ladder).
        band_k: Band constant ``k``.
        ceiling_k: Optional ceiling ``c`` (``None`` for no ceiling).
        target_false_alarm_rate: Largest accepted probability that an
            engine equivalent to a resolution perturbation is outside band.
        p_band: Measured per-observable rate of ``z > k`` (calibrated).
        p_ceiling: Measured per-observable rate of ``z > c`` (calibrated).
        sha256: Hash of the calibration file, or ``"built-in"``.
    """

    status: str
    band_k: float
    ceiling_k: float | None
    target_false_alarm_rate: float
    p_band: float | None = None
    p_ceiling: float | None = None
    sha256: str = "built-in"


def default_calibration() -> Calibration:
    """Return the built-in provisional calibration (``k = 2``, 5 %)."""
    return Calibration("provisional", 2.0, None, 0.05)


def load_calibration(path: pathlib.Path | str) -> Calibration:
    """Read a ``spyres-drift-calibration/1`` file.

    Args:
        path: Calibration TOML file.

    Returns:
        The calibration.

    Raises:
        SpecError: If the file breaks the schema.
    """
    fpath = pathlib.Path(path)
    raw_bytes = fpath.read_bytes()
    doc = tomllib.loads(raw_bytes.decode("utf-8"))
    if doc.get("schema") != CALIBRATION_SCHEMA:
        raise _spec.SpecError(f"{fpath.name}: schema must be calibration/1")
    status = doc.get("status")
    if status not in ("provisional", "calibrated"):
        raise _spec.SpecError(f"{fpath.name}: unknown status {status!r}")
    band_k = float(doc["band_k"])
    ceil = doc.get("ceiling_k")
    rate = float(doc["target_false_alarm_rate"])
    if band_k <= 0.0 or not 0.0 < rate < 1.0:
        raise _spec.SpecError(f"{fpath.name}: band_k or rate out of range")
    p_band = doc.get("p_band")
    p_ceil = doc.get("p_ceiling")
    if status == "calibrated" and p_band is None:
        raise _spec.SpecError(f"{fpath.name}: calibrated needs p_band")
    return Calibration(
        status=str(status),
        band_k=band_k,
        ceiling_k=None if ceil is None else float(ceil),
        target_false_alarm_rate=rate,
        p_band=None if p_band is None else float(p_band),
        p_ceiling=None if p_ceil is None else float(p_ceil),
        sha256=hashlib.sha256(raw_bytes).hexdigest(),
    )


@functools.lru_cache(maxsize=256)
def gaussian_exceedance_probability(k: float, n_axis: int) -> float:
    """Return ``P(|X| > k max_i |X_i|)`` for ``n_axis + 1`` iid normals.

    This is the per-observable rate of ``z > k`` for an engine whose
    deviation from the base is exchangeable with ``n_axis`` Gaussian
    ladder deviations, when ``sigma_res`` dominates the scale. For
    ``k = 1`` it is ``1 / (n_axis + 1)`` for any continuous distribution.

    Args:
        k: Band constant (> 0).
        n_axis: Number of ladder deviations in ``sigma_res`` (>= 1).

    Returns:
        Probability in ``(0, 1)``.
    """
    if n_axis < 1:
        return 1.0
    s2 = math.sqrt(2.0)

    def _f(x: float) -> float:
        dens = math.sqrt(2.0 / math.pi) * math.exp(-0.5 * x * x)
        return dens * float(special.erf(x / (k * s2))) ** n_axis

    val, _ = integrate.quad(_f, 0.0, math.inf, epsabs=1e-12, epsrel=1e-10)
    return float(val)


def _pass_probability(n: int, a: int, p_band: float, p_ceil: float) -> float:
    """P(no z > c and at most a observables with k < z <= c), iid."""
    p_mid = max(0.0, p_band - p_ceil)
    p_in = max(0.0, 1.0 - p_band)
    return sum(
        math.comb(n, m) * p_mid**m * p_in ** (n - m)
        for m in range(0, min(a, n) + 1)
    )


def allowance_for(
    n: int, p_band: float, p_ceiling: float, target: float
) -> tuple[int, float]:
    """Return the exceedance allowance and the model false-alarm rate.

    The allowance is the smallest ``a`` with
    ``1 - P(pass | a) <= target``, where observables are treated as
    independent with per-observable rates ``p_band`` (``z > k``) and
    ``p_ceiling`` (``z > c``). When even ``a = n`` cannot meet the target
    (a ceiling alone fails too often), ``a = n`` is returned with its
    false-alarm rate, which the scorecard reports.

    Args:
        n: Number of scored tier-1 observables.
        p_band: Per-observable probability of ``z > k``.
        p_ceiling: Per-observable probability of ``z > c`` (0 without a
            ceiling).
        target: Target false-alarm rate.

    Returns:
        ``(a, false_alarm_rate)``.
    """
    for a in range(0, n + 1):
        fa = 1.0 - _pass_probability(n, a, p_band, p_ceiling)
        if fa <= target:
            return a, max(0.0, fa)
    return n, max(0.0, 1.0 - _pass_probability(n, n, p_band, p_ceiling))


@dataclasses.dataclass(frozen=True)
class ObservableScore:
    """Score of one observable.

    Attributes:
        name: Observable name.
        tier: 1 or 2.
        units: Units.
        base: Base value.
        run: Run value, ``None`` when unavailable.
        run_reason: Why the run value is unavailable.
        sigma_res: Ladder spread, ``None`` with fewer than two axis points.
        sigma_chaos: Perturbation spread (0 without an ensemble).
        floor: Pinned floor.
        scale: ``s = max(sigma_res, sigma_chaos, floor)``.
        z: Score, ``None`` when the run value is unavailable.
        n_axis: Number of axis points with a value.
        status: ``within``, ``exceeds band``, ``exceeds ceiling``,
            ``missing`` or ``not scored``.
        flags: Notes such as ``incomplete ladder (3/4)``.
        ladder: Member label to value, for the record.
    """

    name: str
    tier: int
    units: str
    base: float | None
    run: float | None
    run_reason: str
    sigma_res: float | None
    sigma_chaos: float
    floor: float
    scale: float
    z: float | None
    n_axis: int
    status: str
    flags: tuple[str, ...]
    ladder: dict[str, float | None]


@dataclasses.dataclass(frozen=True)
class GateResult:
    """One hard gate.

    Attributes:
        name: Gate name (``termination`` or ``conservation:<obs>``).
        status: ``holds``, ``fails`` or ``not measured``.
        detail: Values compared.
    """

    name: str
    status: str
    detail: str


@dataclasses.dataclass(frozen=True)
class WindowScore:
    """Scored window: observables, gates, allowance and verdict.

    Attributes:
        verdict: ``within band``, ``outside band (...)``, ``did not
            terminate`` (with the code when one was reported) or
            ``experimental``.
        band_verdict: The verdict before the ``experimental`` label.
        observables: Scores in note order.
        gates: Hard gates.
        n_scored: Number of tier-1 observables scored.
        n_exceed: Tier-1 observables with ``z > k``.
        allowance: Exceedance allowance ``a``.
        false_alarm_rate: Model false-alarm rate at ``a``.
        p_band: Per-observable rate used for the allowance.
        p_ceiling: Per-observable ceiling rate used.
        n_axis: Number of ladder axis members supplied.
        n_chaos: Number of perturbation members supplied.
        limiting: Tier-1 observable with the largest ``z``.
        max_z: Its ``z``.
        calibration: Calibration used.
    """

    verdict: str
    band_verdict: str
    observables: tuple[ObservableScore, ...]
    gates: tuple[GateResult, ...]
    n_scored: int
    n_exceed: int
    allowance: int
    false_alarm_rate: float
    p_band: float
    p_ceiling: float
    n_axis: int
    n_chaos: int
    limiting: str
    max_z: float | None
    calibration: Calibration


def _spread(
    name: str, base: float, members: Sequence[Member]
) -> tuple[float | None, float, int, dict[str, float | None]]:
    axis: list[float] = []
    chaos: list[float] = []
    ladder: dict[str, float | None] = {}
    for mem in members:
        val = mem.values.get(name)
        ladder[mem.label] = val
        if val is None:
            continue
        if mem.role in AXIS_POINTS:
            axis.append(abs(val - base))
        elif mem.role == CHAOS_ROLE:
            chaos.append(abs(val - base))
    sigma_res = max(axis) if len(axis) >= 2 else None
    sigma_chaos = max(chaos) if chaos else 0.0
    return sigma_res, sigma_chaos, len(axis), ladder


def _score_one(
    obs: _spec.Observable,
    base: float | None,
    run: float | None,
    run_reason: str,
    members: Sequence[Member],
    cal: Calibration,
    n_axis_supplied: int,
) -> ObservableScore:
    if base is None and obs.tier == 2:
        return ObservableScore(
            obs.name, obs.tier, obs.units, None, run, run_reason, None,
            0.0, obs.floor, obs.floor, None, 0, "not scored",
            ("no base value",), {},
        )  # fmt: skip
    if base is None:
        raise _spec.SpecError(
            f"base value of {obs.name!r} is unavailable; the ensemble "
            "cannot score this note"
        )
    sigma_res, sigma_chaos, n_axis, ladder = _spread(obs.name, base, members)
    flags: list[str] = []
    if n_axis_supplied and n_axis < len(AXIS_POINTS):
        flags.append(f"incomplete ladder ({n_axis}/{len(AXIS_POINTS)})")
    if n_axis_supplied == 0:
        flags.append("no ladder")
    scale = max(sigma_res or 0.0, sigma_chaos, obs.floor)
    if scale == obs.floor and obs.floor > 0.0:
        flags.append("floor-limited")
    if run is None:
        return ObservableScore(
            obs.name, obs.tier, obs.units, base, None, run_reason,
            sigma_res, sigma_chaos, obs.floor, scale, None, n_axis,
            "missing", tuple(flags), ladder,
        )  # fmt: skip
    diff = abs(run - base)
    if scale > 0.0:
        z = diff / scale
    else:
        z = 0.0 if diff == 0.0 else math.inf
    if cal.ceiling_k is not None and z > cal.ceiling_k:
        status = "exceeds ceiling"
    elif z > cal.band_k:
        status = "exceeds band"
    else:
        status = "within"
    return ObservableScore(
        obs.name, obs.tier, obs.units, base, run, "", sigma_res,
        sigma_chaos, obs.floor, scale, z, n_axis, status, tuple(flags),
        ladder,
    )  # fmt: skip


def _gates(
    note: _spec.Note,
    window_id: str,
    run_term: str | None,
    run_values: Mapping[str, float | None],
    base_values: Mapping[str, float | None],
) -> tuple[GateResult, ...]:
    win = note.window(window_id)
    out: list[GateResult] = []
    expected = win.termination.code
    if run_term is None:
        out.append(GateResult("termination", "not measured", "not recorded"))
    elif run_term == expected:
        out.append(GateResult("termination", "holds", run_term))
    else:
        out.append(
            GateResult(
                "termination",
                "fails",
                f"{run_term or '(empty)'} (expected {expected})",
            )
        )
    by_name = {o.name: o for o in note.observables_in(window_id)}
    for cname in note.conservation:
        obs = by_name.get(cname)
        if obs is None:
            continue
        b, r = base_values.get(cname), run_values.get(cname)
        if b is None or r is None:
            out.append(
                GateResult(f"conservation:{cname}", "not measured", "absent")
            )
            continue
        worse = (
            r > b + obs.floor if obs.better == "lower" else (r < b - obs.floor)
        )
        out.append(
            GateResult(
                f"conservation:{cname}",
                "fails" if worse else "holds",
                f"run {r:.6g} vs frozen base {b:.6g} ({obs.better} is better)",
            )
        )
    return tuple(out)


def _rates(cal: Calibration, n_axis: int) -> tuple[float, float]:
    if cal.status == "calibrated" and cal.p_band is not None:
        p_band = cal.p_band
        p_ceil = cal.p_ceiling or 0.0
    else:
        p_band = gaussian_exceedance_probability(cal.band_k, n_axis)
        p_ceil = (
            gaussian_exceedance_probability(cal.ceiling_k, n_axis)
            if cal.ceiling_k is not None
            else 0.0
        )
    if cal.ceiling_k is None:
        p_ceil = 0.0
    return p_band, p_ceil


def _fmt_z(z: float) -> str:
    return "inf" if math.isinf(z) else f"{z:.2f}"


def score_window(
    note: _spec.Note,
    window_id: str,
    run_values: Mapping[str, float | None],
    run_reasons: Mapping[str, str],
    run_termination: str | None,
    base_values: Mapping[str, float | None],
    members: Sequence[Member],
    calibration: Calibration,
    *,
    experimental: bool = False,
) -> WindowScore:
    """Score one run of one window against the frozen-engine ensemble.

    Args:
        note: Validated note.
        window_id: Window scored.
        run_values: Observable name to the run's value.
        run_reasons: Observable name to why a run value is missing.
        run_termination: Run's termination code (``None`` if unrecorded).
        base_values: Observable name to the base value (frozen engine at
            the inlist's own settings, equal to the stored reference).
        members: Ladder and perturbation members (the base excluded).
        calibration: Band constant, ceiling and exceedance model.
        experimental: Label the verdict ``experimental``.

    Returns:
        The window score.

    Raises:
        SpecError: If a base value is unavailable.
    """
    n_axis = sum(1 for m in members if m.role in AXIS_POINTS)
    n_chaos = sum(1 for m in members if m.role == CHAOS_ROLE)
    scores = tuple(
        _score_one(
            obs,
            base_values.get(obs.name),
            run_values.get(obs.name),
            run_reasons.get(obs.name, "not extracted"),
            members,
            calibration,
            n_axis,
        )
        for obs in note.observables_in(window_id)
    )
    gates = _gates(note, window_id, run_termination, run_values, base_values)
    tier1 = [s for s in scores if s.tier == 1]
    scored = [s for s in tier1 if s.z is not None]
    missing = [s.name for s in tier1 if s.z is None]
    n_exceed = sum(1 for s in scored if s.status != "within")
    over_ceiling = [s for s in scored if s.status == "exceeds ceiling"]
    p_band, p_ceil = _rates(calibration, max(n_axis, 1))
    allowance, fa = allowance_for(
        len(tier1), p_band, p_ceil, calibration.target_false_alarm_rate
    )
    limiting = max(scored, key=lambda s: s.z or 0.0) if scored else None
    max_z = limiting.z if limiting else None

    term = gates[0]
    gate_fails = [g for g in gates[1:] if g.status == "fails"]
    if term.status == "not measured":
        verdict = "did not terminate (termination not recorded)"
    elif term.status == "fails":
        verdict = f"did not terminate ({run_termination or 'no code'})"
    elif gate_fails:
        verdict = (
            "outside band (hard gate: "
            + ", ".join(g.name for g in gate_fails)
            + ")"
        )
    elif missing:
        verdict = "outside band (missing: " + ", ".join(missing) + ")"
    elif over_ceiling or n_exceed > allowance:
        verdict = f"outside band (z = {_fmt_z(max_z or 0.0)})"
    else:
        verdict = "within band"
    return WindowScore(
        verdict="experimental" if experimental else verdict,
        band_verdict=verdict,
        observables=scores,
        gates=gates,
        n_scored=len(scored),
        n_exceed=n_exceed,
        allowance=allowance,
        false_alarm_rate=fa,
        p_band=p_band,
        p_ceiling=p_ceil,
        n_axis=n_axis,
        n_chaos=n_chaos,
        limiting=limiting.name if limiting else "",
        max_z=max_z,
        calibration=calibration,
    )


@dataclasses.dataclass(frozen=True)
class LooResult:
    """Leave-one-out scoring of the ladder axis points.

    Attributes:
        points: Axis member label to its window score, each computed with
            that member as the run and the remaining members as the
            ensemble.
        n_values: Tier-1 ``(point, observable)`` pairs scored.
        n_exceed_band: Pairs with ``z > k``.
        n_exceed_ceiling: Pairs with ``z > c`` (0 without a ceiling).
        n_within: Points whose verdict is ``within band``.
    """

    points: dict[str, WindowScore]
    n_values: int
    n_exceed_band: int
    n_exceed_ceiling: int
    n_within: int

    def summary(self) -> dict[str, Any]:
        """Return a JSON-ready summary with the exceedance rates."""
        rate = self.n_exceed_band / self.n_values if self.n_values else None
        crate = self.n_exceed_ceiling / self.n_values if self.n_values else None
        return {
            "n_points": len(self.points),
            "n_within": self.n_within,
            "n_values": self.n_values,
            "exceedance_rate_band": rate,
            "exceedance_rate_ceiling": crate,
            "verdicts": {k: v.verdict for k, v in self.points.items()},
        }


def leave_one_out(
    note: _spec.Note,
    window_id: str,
    base_values: Mapping[str, float | None],
    members: Sequence[Member],
    calibration: Calibration,
    base_termination: str | None,
) -> LooResult:
    """Score each ladder axis point against the spread of the others.

    Each axis member in turn plays the run; its ``sigma_res`` then comes
    from the remaining axis points (three of four), so the measured
    exceedance rate is that of a three-point spread and slightly
    overstates the rate of the four-point spread used on real runs.

    Args:
        note: Validated note.
        window_id: Window scored.
        base_values: Base values.
        members: Ensemble members (the base excluded).
        calibration: Calibration used for each point's verdict.
        base_termination: Termination code assumed for every point (the
            ladder runs are frozen-engine runs that terminated).

    Returns:
        The leave-one-out result.
    """
    points: dict[str, WindowScore] = {}
    n_values = n_band = n_ceil = n_within = 0
    for idx, mem in enumerate(members):
        if mem.role not in AXIS_POINTS:
            continue
        rest = [m for j, m in enumerate(members) if j != idx]
        res = score_window(
            note,
            window_id,
            mem.values,
            {},
            base_termination,
            base_values,
            rest,
            calibration,
        )
        points[mem.label] = res
        for sc in res.observables:
            if sc.tier != 1 or sc.z is None:
                continue
            n_values += 1
            n_band += sc.z > calibration.band_k
            if calibration.ceiling_k is not None:
                n_ceil += sc.z > calibration.ceiling_k
        n_within += res.verdict == "within band"
    return LooResult(points, n_values, n_band, n_ceil, n_within)
