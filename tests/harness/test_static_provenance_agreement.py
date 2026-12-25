# SPDX-License-Identifier: GPL-3.0-or-later
"""Direct and ``--via-config`` runs load the same controls in every case.

Runs ``scripts/ci/check_static_provenance.py`` over the 106 end-to-end
manifest cases, split into parts of about twenty seconds each, and checks a
negative control so the comparison cannot pass vacuously (``#2234``).
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from typing import Any

import pytest

_SCRIPT = (
    pathlib.Path(__file__).resolve().parents[2]
    / "scripts"
    / "ci"
    / "check_static_provenance.py"
)

_PARTS = [
    ("star", "1/4"),
    ("star", "2/4"),
    ("star", "3/4"),
    ("star", "4/4"),
    ("binary", "1/1"),
    ("astero", "1/1"),
]


def _load() -> Any:
    spec = importlib.util.spec_from_file_location(
        "_check_static_provenance_mod", _SCRIPT
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def _roots(mod: Any) -> tuple[pathlib.Path, pathlib.Path]:
    from spyres.data import fetch

    mesa_root = mod.stage_resets.discover_defaults_root()
    inputs_root = pathlib.Path(fetch.resolve_mesa_test_inputs_dir())
    # Missing inputs fail rather than skip (`SPYRES_REQUIRE_ZERO_SKIPS`).
    assert mesa_root is not None, "no MESA root with */defaults"
    assert (inputs_root / "star" / "test_suite").is_dir(), (
        "MESA test inputs not fetched (spyres data fetch --include-test-inputs)"
    )
    return mesa_root, inputs_root


def test_manifest_holds_all_106_cases() -> None:
    mod = _load()
    cases = mod.manifest_cases()
    assert len(cases) == 106
    assert sum(len(mod._part(cases, f"{i}/4")) for i in range(1, 5)) == 106


@pytest.mark.parametrize("mesa_dir_set", [True, False])
@pytest.mark.parametrize(("suite", "part"), _PARTS)
def test_direct_and_config_load_the_same_controls(
    suite: str,
    part: str,
    mesa_dir_set: bool,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load()
    mesa_root, inputs_root = _roots(mod)
    # Astero runs record a `MESA_DIR` fallback, so check both environments.
    if mesa_dir_set:
        monkeypatch.setenv("MESA_DIR", str(mesa_root))
    else:
        monkeypatch.delenv("MESA_DIR", raising=False)
    lookup = mod.stage_resets.mesa_defaults_lookup(mesa_root)
    cases = mod._part(mod.manifest_cases(suite), part)
    assert cases
    results = [
        mod.check_case(s, c, inputs_root, mesa_root, lookup=lookup)
        for s, c in cases
    ]
    failed = {
        f"{r.suite}/{r.case}": (r.mismatches, r.errors)
        for r in results
        if not r.ok
    }
    assert failed == {}
    # Every case compared real controls.
    assert min(r.compared for r in results) >= 20


def test_check_flags_a_changed_config_value(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    mod = _load()
    mesa_root, inputs_root = _roots(mod)
    real_static = mod._static

    def corrupt(*args: Any, **kwargs: Any) -> dict[str, Any]:
        rec: dict[str, Any] = real_static(*args, **kwargs)
        if args[1] == "config":
            entry = rec["provenance"]["controls.max_model_number"]
            entry["effective_value"] = -12345
            for ev in entry["history"]:
                ev["value"] = -12345
        return rec

    monkeypatch.setattr(mod, "_static", corrupt)
    res = mod.check_case("star", "make_planets", inputs_root, mesa_root)
    assert res.mismatches == ("controls.max_model_number",)
