# SPDX-License-Identifier: GPL-3.0-or-later
"""Science-target notes, pins and note expressions (#2216).

The committed notes in ``benchmarks/v030/drift/`` are read as files; every
other input is a small synthetic note written to ``tmp_path``.
"""

from __future__ import annotations

import pathlib
import shutil
import tomllib

import numpy as np
import numpy.typing as npt
import pytest

from spyres.lab.drift import expr, spec

REPO = pathlib.Path(__file__).resolve().parents[2]
DRIFT_DIR = REPO / "benchmarks" / "v030" / "drift"
LIB_DIR = REPO / "src" / "spyres" / "lab" / "drift"

EXPECTED_CANARIES = {
    "timing",
    "1.3M_ms_high_Z",
    "1.5M_with_diffusion",
    "16M_predictive_mix",
    "c13_pocket",
    "20M_z2m2_high_rotation",
    "core_collapse_windows",
    "evolve_both_stars",
}

MINIMAL_NOTE = """
schema = "spyres-drift-target/1"
canary = "toy"
spec_sha256 = ""

[purpose]
summary = "A toy note."
sources = ["synthetic"]

[[windows]]
id = "main"
suite = "star"
case = "toy"
reference_part = 1
stage_inlist = "inlist_toy"
histories = { star = "LOGS/history.data" }

[windows.termination]
class = "physical_threshold"
code = "xa_central_lower_limit"
pinned = ["center_h1"]
description = "toy"

[[clocks]]
name = "end"   # a comment
window = "main"
at = "end"
description = "last row"

[[observables]]
name = "age_end"
tier = 1
kind = "event"
window = "main"
quantity = "star_age"
clock = "end"
units = "yr"
floor = 1.0
floor_reason = "toy"
description = "age at the end"
"""


def _write(
    tmp: pathlib.Path, text: str, name: str = "toy.toml"
) -> pathlib.Path:
    path = tmp / name
    path.write_text(text, encoding="utf-8")
    return path


def test_committed_notes_cover_the_eight_canaries_and_match_their_pins() -> (
    None
):
    problems = spec.check_pins(DRIFT_DIR)
    assert problems == []
    canaries = set(spec.load_pins(DRIFT_DIR))
    assert canaries == EXPECTED_CANARIES
    for pin in spec.load_pins(DRIFT_DIR).values():
        note = spec.load_note(DRIFT_DIR / pin["file"])
        assert note.spec_sha256 == note.computed_sha256 == pin["spec_sha256"]


def test_committed_tier1_observables_have_positive_floors_and_reasons() -> None:
    for pin in spec.load_pins(DRIFT_DIR).values():
        note = spec.load_note(DRIFT_DIR / pin["file"])
        tier1 = [o for o in note.observables if o.tier == 1]
        assert tier1, note.canary
        for obs in tier1:
            assert obs.floor > 0.0 and obs.floor_reason.strip(), obs.name
            assert "model_number" not in obs.quantity, obs.name
        for clk in note.clocks.values():
            assert "model_number" not in clk.quantity, clk.name


def test_core_collapse_note_has_the_12m_part6_and_20m_part7_windows() -> None:
    note = spec.load_note(DRIFT_DIR / "core_collapse_windows.toml")
    parts = {(w.case, w.reference_part) for w in note.windows}
    assert parts == {
        ("12M_pre_ms_to_core_collapse", 6),
        ("20M_pre_ms_to_core_collapse", 7),
    }


def test_edit_after_pin_is_reported(tmp_path: pathlib.Path) -> None:
    work = tmp_path / "drift"
    shutil.copytree(DRIFT_DIR, work)
    target = work / "timing.toml"
    text = target.read_text(encoding="utf-8")
    assert "floor = 9e4" in text
    target.write_text(text.replace("floor = 9e4", "floor = 9e5"), "utf-8")
    problems = spec.check_pins(work)
    assert any("timing.toml" in p and "changed" in p for p in problems)
    assert any("differs from the pinned" in p for p in problems)


def test_comment_and_layout_changes_keep_the_canonical_hash(
    tmp_path: pathlib.Path,
) -> None:
    a = spec.load_note(_write(tmp_path, MINIMAL_NOTE, "a.toml"))
    edited = MINIMAL_NOTE.replace("# a comment", "# another").replace(
        'units = "yr"', 'units   =   "yr"'
    )
    b = spec.load_note(_write(tmp_path, edited, "b.toml"))
    assert a.computed_sha256 == b.computed_sha256
    changed = MINIMAL_NOTE.replace('summary = "A toy note."', 'summary = "x"')
    c = spec.load_note(_write(tmp_path, changed, "c.toml"))
    assert c.computed_sha256 != a.computed_sha256


def test_pin_writes_the_hash_and_refuses_to_repin(
    tmp_path: pathlib.Path,
) -> None:
    _write(tmp_path, MINIMAL_NOTE)
    assert spec.check_pins(tmp_path) != []
    assert spec.pin_notes(tmp_path, ["toy.toml"], "2026-12-24") == ["toy"]
    assert spec.check_pins(tmp_path) == []
    with (tmp_path / "pins.toml").open("rb") as fh:
        pins = tomllib.load(fh)
    assert pins["pins"]["toy"]["pinned_on"] == "2026-12-24"
    with pytest.raises(spec.SpecError, match="already pinned"):
        spec.pin_notes(tmp_path, ["toy.toml"], "2026-12-25")


def test_pin_without_note_is_reported(tmp_path: pathlib.Path) -> None:
    _write(tmp_path, MINIMAL_NOTE)
    spec.pin_notes(tmp_path, ["toy.toml"], "2026-12-24")
    (tmp_path / "toy.toml").unlink()
    assert spec.check_pins(tmp_path) == ["pins.toml: pin 'toy' has no note"]


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("floor = 1.0\n", "floor = 0.0\n", "floor > 0"),
        ('clock = "end"', 'clock = "nope"', "unknown clock"),
        ('quantity = "star_age"', 'quantity = "__import__(1)"', "called"),
        ('quantity = "star_age"', 'quantity = "star_age.real"', "construct"),
        ("tier = 1", "tier = 3", "tier"),
        ('class = "physical_threshold"', 'class = "vibes"', "termination"),
        ('kind = "event"', 'kind = "track"', "unknown kind"),
    ],
)
def test_invalid_notes_are_rejected(
    tmp_path: pathlib.Path, old: str, new: str, message: str
) -> None:
    assert old in MINIMAL_NOTE
    path = _write(tmp_path, MINIMAL_NOTE.replace(old, new, 1))
    with pytest.raises(spec.SpecError, match=message):
        spec.load_note(path)


def test_derived_cycle_is_rejected(tmp_path: pathlib.Path) -> None:
    text = MINIMAL_NOTE + "".join(
        f"""
[[observables]]
name = "{a}"
tier = 2
kind = "derived"
window = "main"
expression = "{b} + 1"
units = "yr"
description = "cycle"
"""
        for a, b in (("d1", "d2"), ("d2", "d1"))
    )
    with pytest.raises(spec.SpecError, match="cycle"):
        spec.load_note(_write(tmp_path, text))


def test_expression_names_and_vector_evaluation() -> None:
    assert expr.names_in("log10(a) - b * 2") == {"a", "b"}
    env: dict[str, npt.NDArray[np.float64] | float] = {
        "a": np.array([10.0, 100.0]),
        "b": 1.5,
    }
    out = expr.evaluate("log10(a) - b * 2", env)
    assert isinstance(out, np.ndarray)
    np.testing.assert_array_equal(out, np.array([-2.0, -1.0]))
    assert expr.evaluate("pow10(2) + abs(-1)", {}) == 101.0
    with pytest.raises(KeyError):
        expr.evaluate("missing + 1", {})
    for bad in ("a[0]", "a if b else c", "lambda: 1", "'s'", "a < b"):
        with pytest.raises(expr.ExpressionError):
            expr.names_in(bad)


def test_library_code_holds_no_case_names() -> None:
    inv = REPO / "benchmarks" / "v030" / "canary_inventory.toml"
    with inv.open("rb") as fh:
        doc = tomllib.load(fh)
    cases = {c.split("/", 1)[1] for c in doc["canary_name_check"]}
    names = cases | EXPECTED_CANARIES
    for path in sorted(LIB_DIR.glob("*.py")):
        text = path.read_text(encoding="utf-8")
        hits = sorted(n for n in names if n in text)
        assert hits == [], f"{path.name} names cases {hits}"
