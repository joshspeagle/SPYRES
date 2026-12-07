# SPDX-License-Identifier: GPL-3.0-or-later
"""Per-stage step-count gate and error sanitization for case verdicts."""

from __future__ import annotations

import functools
import pathlib
import re

from spyres.data import fetch
from spyres.testing.harness import case_manifest, testhub_counters
from spyres.testing.harness import stage_steps as stage_steps_mod


def _sanitize_error_message(msg: str) -> str:
    if not msg:
        return ""
    cleaned = msg
    for raw_dir, token in (
        (str(fetch.resolve_mesa_test_inputs_dir()), "$MESA_DIR"),
        (str(fetch.resolve_mesa_histories_dir()), "$SPYRES_HISTORIES_DIR"),
        (str(fetch.resolve_data_dir()), "$SPYRES_DATA_DIR"),
        (str(case_manifest.repo_root()), "<repo>"),
        (str(pathlib.Path.home()), "~"),
    ):
        if raw_dir:
            cleaned = cleaned.replace(raw_dir, token)
    cleaned = re.sub(r"/(?:tmp|var/folders)/[^\s:'\")\]]+", "<tmpdir>", cleaned)
    cleaned = re.sub(r"/(?:home|Users|mnt)/[^\s:'\")\]]+", "<path>", cleaned)
    return cleaned


def first_step_difference(run: tuple[int, ...], mesa: tuple[int, ...]) -> str:
    """Describe the first stage that ends at another model than MESA's.

    Args:
        run: SPYRES's model number at the end of each stage.
        mesa: MESA's model number at the end of each stage.

    Returns:
        ``"step count differs from MESA at stage S (N vs M)"``, or ``""``
        when nothing was reported or every aligned stage agrees. A stage
        MESA does not have counts as a difference.
    """
    if not run or not mesa:
        return ""
    for d in stage_steps_mod.stage_deltas(run, mesa):
        if d.delta != 0:
            return (
                f"step count differs from MESA at stage {d.stage} "
                f"({d.run} vs {d.mesa if d.mesa is not None else 'none'})"
            )
    return ""


def enforced_step_difference(
    run: tuple[int, ...], mesa: tuple[int, ...]
) -> str:
    """Describe why a run fails the exact step-count gate (``#546``).

    Unlike :func:`first_step_difference`, which only reports, the gate
    fails closed: every MESA stage must have a SPYRES stage that ends at
    the same model number, so missing counts on either side and a different
    number of stages are failures.

    Args:
        run: SPYRES's model number at the end of each stage.
        mesa: MESA's model number at the end of each stage.

    Returns:
        The first difference, or ``""`` when both list the same stages and
        every stage ends at MESA's model number.
    """
    if not mesa:
        return "no MESA stage step count to compare with"
    if not run:
        return "no SPYRES stage step count to compare with MESA"
    diff = first_step_difference(run, mesa)
    if diff:
        return diff
    if len(run) != len(mesa):
        return (
            f"stage count differs from MESA ({len(run)} vs {len(mesa)} stages)"
        )
    return ""


_STEP_NOTE_PREFIXES = (
    "step count differs from MESA at stage ",
    "stage count differs from MESA (",
    "no MESA stage step count to compare with",
    "no SPYRES stage step count to compare with MESA",
)


def _drop_step_notes(message: str) -> str:
    """Remove the step-count notes this module adds from ``message``.

    Args:
        message: ``"; "``-joined error notes of a record.

    Returns:
        ``message`` without the notes written by
        :func:`first_step_difference` and :func:`enforced_step_difference`.
    """
    parts = [p for p in message.split("; ") if p]
    return "; ".join(p for p in parts if not p.startswith(_STEP_NOTE_PREFIXES))


@functools.cache
def _mesa_stage_table() -> dict[tuple[str, str], tuple[int, ...]]:
    return stage_steps_mod.load_mesa_stage_steps()


@functools.cache
def _mesa_testhub_table() -> testhub_counters.MesaTesthubTable:
    return testhub_counters.load_mesa_testhub()


def _mesa_stage_steps(key: tuple[str, str]) -> tuple[int, ...]:
    return _mesa_stage_table().get(key, ())


def has_history_reference(spec: case_manifest.CaseManifestEntry) -> bool:
    """Return whether ``spec`` has a stored `MESA` history to compare with.

    A case judged by its artifact (``mesa_26_4_1_artifact``, ``#606``) has a
    reference file but no history.
    """
    return bool(spec.reference_path) and spec.reference_status not in (
        "no_reference_yet",
        "mesa_26_4_1_artifact",
    )
