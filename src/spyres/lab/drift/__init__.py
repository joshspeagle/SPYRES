# SPDX-License-Identifier: GPL-3.0-or-later
"""Science-target notes and the drift scorer v1 (``#2216``).

The ``spyres`` engine is judged per case by science targets
(``docs/design/spyres-engine-v030.md`` section 5): tier-1 observables,
read at physical clocks, must lie within a band of a few times MESA
``26.4.1``'s resolution spread, measured on the frozen engine's
resolution ladder. This package reads the hash-pinned notes
(:mod:`~spyres.lab.drift.spec`), extracts observables from run directories
(:mod:`~spyres.lab.drift.extract`), scores a run against a frozen-engine
ensemble (:mod:`~spyres.lab.drift.score`) and writes scorecards
(:mod:`~spyres.lab.drift.scorecard`). Library code holds no case names;
everything case-specific comes from the notes.

Choices made where the design page is silent (each recorded for review):

1. **Base.** ``Q_base`` is the ensemble member with role ``base`` or, when
   none is given, the ``--reference`` run (the stored MESA reference,
   bit-identical to the frozen base). A missing tier-1 base value
   raises; a missing tier-2 base value leaves that observable "not
   scored".
2. **Chaos spread.** ``sigma_chaos`` is the largest absolute deviation of
   the perturbation members from the base, matching the definition of
   ``sigma_res``; it is 0 when no perturbation member is supplied.
3. **Incomplete ladder.** ``sigma_res`` is the maximum over the axis
   points that produced a value; with fewer than two it is not used and
   the scale falls back to ``max(sigma_chaos, floor)``; both cases are
   flagged.
4. **Exceedance allowance.** Observables are treated as independent, each
   exceeding ``k`` with probability ``p`` (provisional: the Gaussian
   exchangeable model of :func:`score.gaussian_exceedance_probability`
   with as many ladder deviations as supplied; calibrated: the pooled
   leave-one-out rate). The allowance is the smallest count whose model
   false-alarm rate is at most the target (5 % by default). The scorecard
   reports that rate.
5. **Ceiling.** An optional ceiling ``c`` fails any tier-1 observable
   with ``z > c`` outright. It is off in the provisional calibration
   because no value inside "about 2 to 3" keeps the false-alarm rate at
   5 % for eight observables and a four-point spread.
6. **Missing tier-1 value.** A tier-1 observable the run does not reach
   makes the window ``outside band (missing: ...)``.
7. **Termination gate.** The run must report the note's termination code
   exactly. Another code, or none, gives ``did not terminate``.
8. **Conservation gate.** A conservation observable must be no worse than
   the frozen base run plus its floor. It is ``not measured`` (and does
   not fail) when either side lacks the column.
9. **Experimental.** A run whose ``run.json`` sets ``experimental`` or
   lists ``experiment_flags`` gets the verdict ``experimental``; the band
   verdict is kept beside it.
10. **Clock interpolation.** See :mod:`~spyres.lab.drift.extract`: first
    crossing, located linearly in the clock's ``linear`` or ``log10``
    space between the bracketing rows; the observable is interpolated
    linearly in that fraction. Extremum observables are row values
    without interpolation.
11. **Calibration file.** ``calibration.toml`` is not hash-pinned (it is
    expected to change once, from provisional to calibrated); every
    scorecard records its SHA-256.
"""

from __future__ import annotations
