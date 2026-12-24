# SPDX-License-Identifier: GPL-3.0-or-later
"""Star ages by model number from a frozen-engine history file (``#2219``).

The step dump records the time step of each solver call but not the age,
so the capture takes the start-of-step age from ``history.data``: the
state entering the solve of model ``m`` is the end of model ``m - 1``, whose
row carries ``star_age``. ``spyres trace`` writes every model's row unless
``--respect-intervals`` is passed.
"""

from __future__ import annotations

import pathlib

SECONDS_PER_YEAR = 365.25 * 86400.0
"""MESA ``secyer`` (``const/public/const_def.f90``): Julian year in s."""


def read_star_ages(path: pathlib.Path) -> dict[int, float]:
    """Reads ``star_age`` (yr) by ``model_number`` from a history file.

    The file has MESA's layout: a header block (column numbers, names,
    values), a blank line, then column numbers, column names and one row
    per model.

    Args:
        path: ``history.data`` path.

    Returns:
        Model number to age in years, as printed (17 significant digits).
        A model written twice (after a retry or redo) keeps its last row.

    Raises:
        ValueError: If the file has no ``model_number`` and ``star_age``
            columns.
    """
    lines = path.read_text(encoding="ascii").splitlines()
    names: list[str] | None = None
    ages: dict[int, float] = {}
    for line in lines:
        toks = line.split()
        if not toks:
            continue
        if names is None:
            if "model_number" in toks and "star_age" in toks:
                names = toks
            continue
        if len(toks) != len(names):
            continue
        i_model = names.index("model_number")
        i_age = names.index("star_age")
        ages[int(toks[i_model])] = float(toks[i_age].replace("D", "E"))
    if names is None:
        raise ValueError(f"{path}: no model_number/star_age columns")
    return ages
