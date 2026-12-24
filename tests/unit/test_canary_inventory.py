# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit tests for the canary inventory and held-out seal scripts (#2213).

All inputs are small synthetic fixtures; no MESA data is read.
"""

from __future__ import annotations

import hashlib
import importlib.util
import pathlib
import sys
import tomllib
from types import ModuleType

import pytest

LAB = pathlib.Path(__file__).resolve().parents[2] / "scripts" / "lab"


def _load(name: str) -> ModuleType:
    if str(LAB) not in sys.path:
        sys.path.insert(0, str(LAB))
    spec = importlib.util.spec_from_file_location(name, LAB / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


lib = _load("canary_lib")
hs = _load("heldout_seal")
lab_toml = _load("lab_toml")
bci = _load("build_canary_inventory")

SALT = bytes(range(32))

MOD_TEXT = """! note
!
            44 -- model for mesa/star, cell boundary velocities (v)
                  version_number   'r26.4.1'
                          M/Msun      1.2000000000000000D+01
                        n_shells                            2104
                        net_name   'approx21_cr60_plus_co56.net'
                         species                              22
       lnd    lnT    lnR    L    dq    v    mlt_vc    neut    h1
    1  -2.0D+01  8.0D+00  3.1D+01  3.8D+38  1.0D-12  1.9D+03  0.0D+00
"""

TERMINAL = """\
         50   7.299280   6039.080   0.439940   0.439940   1.300000   \
1.300000   0.222577   0.016481   0.320000  -2.252645    823      0
 7.8198E+00   7.299280   0.180454 -37.630478  -0.839835 -99.000000   \
0.000000   0.737220   0.011311   0.040000   0.103987     10
 2.6967E+09   2.077321   0.439485 -99.000000 -99.000000  -7.095976   \
0.000000   0.000087   0.004170   0.040203  0.000E+00  max increase
                               rel_E_err    2.5D-13
         60   7.322090   5936.315   0.447415   0.447415   1.300000   \
1.300000   0.106283   0.018517   0.320000  -2.271058    870      0
 7.6308E+00   7.322090   0.199082 -36.386421  -0.791258 -99.000000   \
0.000000   0.853811   0.008958   0.040000   0.124343     10
 3.2108E+09   2.146775   0.446925 -99.000000 -99.000000  -7.085510   \
0.000000   0.000106   0.004170   0.039906  0.000E+00      XHe_cntr
"""


def _controls() -> dict[tuple[str, str], object]:
    return {
        ("controls", "mlt_option"): "Henyey",
        ("controls", "use_ledoux_criterion"): True,
        ("controls", "alpha_semiconvection"): 0.1,
        ("controls", "semiconvection_option"): "Langer_85",
        ("controls", "thermohaline_coeff"): 0.0,
        ("controls", "overshoot_scheme"): {"1": "exponential", "2": ""},
        ("controls", "delta_lgt_limit"): 0.01,
        ("controls", "history_interval"): 5,
        ("controls", "okay_to_remesh"): True,
        ("eos", "use_freeeos"): True,
        ("kap", "use_type2_opacities"): False,
        ("pgstar", "grid1_title"): "x",
    }


def test_explicit_features_classify_by_family_and_skip_bookkeeping() -> None:
    c = _controls()
    feats = lib.explicit_features(c, sorted(c))
    assert "mixing:controls.mlt_option=Henyey" in feats
    assert "mixing:controls.alpha_semiconvection:set" in feats
    assert "mixing:controls.overshoot_scheme=exponential" in feats
    assert "timestep:controls.delta_lgt_limit:set" in feats
    assert "eos:eos.use_freeeos=true" in feats
    assert not any("history_interval" in f for f in feats)
    assert not any(f.startswith("pgstar") or "grid1" in f for f in feats)


def test_explicit_features_ignore_input_order() -> None:
    c = _controls()
    keys = sorted(c)
    assert lib.explicit_features(c, keys) == lib.explicit_features(
        c, list(reversed(keys))
    )


def test_module_features_need_positive_coefficients() -> None:
    feats = lib.module_features(_controls(), "star")
    assert "module:mix.semiconvection=Langer_85" in feats
    assert not any("thermohaline" in f for f in feats)
    assert "module:mix.overshoot=exponential" in feats
    assert "module:eos.freeeos" in feats
    assert "module:kap.type2" not in feats


def test_module_features_take_rotation_and_v_from_mod_columns() -> None:
    plain = lib.module_features(_controls(), "star")
    assert "module:rot.rotation" not in plain
    feats = lib.module_features(
        _controls(), "star", structure=("lnd", "v", "omega")
    )
    assert {"module:rot.rotation", "module:hydro.v_flag"} <= feats


def test_binary_parent_gives_only_binary_modules() -> None:
    c = {
        ("binary_job", "evolve_both_stars"): True,
        ("binary_controls", "mdot_scheme"): "Ritter",
        ("binary_controls", "do_jdot_gr"): True,
        ("controls", "mlt_option"): "Henyey",
    }
    feats = lib.module_features(c, "binary", binary_parent=True)
    assert feats == {
        "module:bin.evolve_both_stars",
        "module:bin.mdot_scheme=Ritter",
        "module:bin.do_jdot_gr",
    }


def test_parse_mod_header_counts_solver_columns_and_species() -> None:
    mod = lib.parse_mod_header(MOD_TEXT)
    assert mod.net_name == "approx21_cr60_plus_co56.net"
    assert mod.species == 22
    assert mod.mass_msun == 12.0
    assert mod.solver_columns == ("lnd", "lnt", "lnr", "l", "v")
    assert mod.nvar == 27


def test_parse_testhub_reads_each_stage_block() -> None:
    text = (
        "    - inlist: inlist_a\n      steps:   38\n      retries:  0\n"
        "      extra_testhub_names:\n            - 'x'\n"
        "    - inlist: inlist_b\n      steps:   42\n"
    )
    blocks = lib.parse_testhub(text)
    assert blocks == [
        {"inlist": "inlist_a", "steps": "38", "retries": "0"},
        {"inlist": "inlist_b", "steps": "42"},
    ]


def test_dt_limit_tally_reads_terminal_summaries() -> None:
    assert lib.dt_limit_tally(TERMINAL) == {"XHe_cntr": 1, "max increase": 1}


def test_history_columns_and_histogram() -> None:
    header = "\n".join(["h"] * 5)
    text = header + "\n model_number num_iters\n 1 5\n 2 10\n 3 5\n"
    assert lib.parse_history_columns(text) == ["model_number", "num_iters"]
    vals = lib.history_column_values(text, "num_iters")
    assert lib.histogram(vals) == {"5": 2, "10": 1}


def test_coverage_matrix_and_gap_ranking() -> None:
    feats = {
        "star/a": {"f1", "f2"},
        "star/b": {"f2", "f3"},
        "star/c": {"f3"},
        "star/d": {"f4"},
    }
    rows = lib.coverage_matrix(feats, ["star/a"])
    by = {r.feature: r for r in rows}
    assert by["f2"].canaries == ["star/a"]
    assert by["f2"].others == ["star/b"]
    gaps = [r.feature for r in lib.uncovered(rows)]
    assert gaps == ["f3", "f4"]


@pytest.mark.parametrize(
    ("suite", "features", "mass", "wave"),
    [
        ("binary", set(), 1.0, "W5"),
        ("star", {"module:init.create_rsp_model"}, 5.0, "W4"),
        ("astero", set(), 1.0, "W6"),
        ("star", {"extras:calls_gyre"}, 1.0, "W6"),
        ("star", {"module:out.stella_export"}, 15.0, "W7"),
        ("star", {"module:hydro.u_flag_set"}, 1.0, "W3"),
        (
            "star",
            {
                "module:hydro.v_flag_set",
                "termination:controls.fe_core_infall_limit:set",
            },
            12.0,
            "W3",
        ),
        ("star", {"module:hydro.v_flag_set"}, 1.0, "W1"),
        ("star", {"module:hydro.v_flag", "module:mix.rti"}, 1.0, "W1"),
        ("star", {"module:hydro.v_flag_set"}, 20.0, "W2"),
        ("star", set(), 12.0, "W2"),
        ("star", {"module:rot.rotation"}, 1.0, "W2"),
        ("star", set(), 1.0, "W1"),
        ("star", set(), None, "W1"),
    ],
)
def test_assign_wave_follows_rule_order(
    suite: str, features: set[str], mass: float | None, wave: str
) -> None:
    assert lib.assign_wave(suite, features, mass) == wave


def test_dynamical_markers_pick_only_shock_and_collapse_controls() -> None:
    feats = {
        "hydro_bc:controls.d_visc_factor:set",
        "hydro_bc:controls.velocity_logt_lower_bound:set",
        "module:mesh.split_merge_amr",
        "timestep:controls.non_fe_core_infall_limit:set",
    }
    assert lib.dynamical_markers(feats) == [
        "hydro_bc:controls.d_visc_factor:set",
        "module:mesh.split_merge_amr",
    ]


def test_module_features_mark_inlist_set_hydro_flags() -> None:
    c = dict(_controls())
    c[("star_job", "new_v_flag")] = True
    c[("star_job", "change_v_flag")] = True
    feats = lib.module_features(c, "star")
    assert {"module:hydro.v_flag", "module:hydro.v_flag_set"} <= feats
    inherited = lib.module_features(_controls(), "star", structure=("v",))
    assert "module:hydro.v_flag" in inherited
    assert "module:hydro.v_flag_set" not in inherited


def test_inlist_text_detects_stella_namelist() -> None:
    assert lib.inlist_text_features(["&star_job\n/\n", "  &stella\n /\n"]) == {
        "module:out.stella_export"
    }
    assert lib.inlist_text_features(["stellar_atm = 'x'\n"]) == set()


def test_dump_toml_is_deterministic_and_round_trips() -> None:
    doc = {
        "schema": "x/1",
        "n": 3,
        "pi": 0.1,
        "flag": True,
        "names": ["b", "a"],
        "table": {"k": "v", "sub": {"a": 1, "b": [1, 2]}},
        "weird key": {"a.b": "c"},
    }
    text = lab_toml.dump_toml(doc, "header line")
    assert text == lab_toml.dump_toml(doc, "header line")
    assert text.startswith("# header line\n")
    assert tomllib.loads(text) == doc


def test_seal_hash_matches_independent_digest_of_canonical_form() -> None:
    cases = ["star/b", "binary/a", "star/b"]
    expected = hashlib.sha256(
        (
            "spyres-heldout/1\nsalt=" + SALT.hex() + "\nbinary/a\nstar/b\n"
        ).encode()
    ).hexdigest()
    assert hs.seal_hash(SALT, cases) == expected
    assert hs.seal_hash(SALT, list(reversed(cases))) == expected
    assert hs.seal_hash(SALT, ["binary/a"]) != expected
    assert hs.seal_hash(bytes(32), cases) != expected


def test_draw_heldout_respects_quotas_and_is_reproducible() -> None:
    pool = {f"star/c{i}": ("W1" if i < 6 else "W2") for i in range(10)}
    quotas = {"W1": 2, "W2": 1}
    first = hs.draw_heldout(SALT, pool, quotas)
    assert first == hs.draw_heldout(SALT, dict(reversed(pool.items())), quotas)
    assert sorted(first.values()) == ["W1", "W1", "W2"]
    with pytest.raises(ValueError, match="exceeds pool"):
        hs.draw_heldout(SALT, pool, {"W2": 5})


def test_proportional_quotas_floor_one_and_zero_strata() -> None:
    pools = {"W1": 33, "W2": 28, "W3": 5, "W4": 9, "W5": 7, "W6": 14, "W7": 1}
    q = hs.proportional_quotas(pools, 13, ["W7"])
    assert q == {"W1": 4, "W2": 4, "W3": 1, "W4": 1, "W5": 1, "W6": 2}
    assert hs.proportional_quotas({"A": 1, "B": 99}, 3) == {"A": 1, "B": 2}
    assert hs.proportional_quotas({"A": 0, "B": 5}, 2) == {"B": 2}
    with pytest.raises(ValueError):
        hs.proportional_quotas({"A": 1, "B": 1}, 3)
    with pytest.raises(ValueError):
        hs.proportional_quotas({"A": 5, "B": 5, "C": 5}, 2)


def _synthetic_cases() -> dict[str, object]:
    cases: dict[str, object] = {}
    for w, n in (("W1", 6), ("W2", 5), ("W3", 2), ("W4", 2), ("W5", 2)):
        for i in range(n):
            cid = f"star/{w.lower()}_{i}"
            cases[cid] = bci.CaseInfo(cid, "star", {f"f{i}"}, wave=w)
    for i in range(3):
        cid = f"astero/a{i}"
        cases[cid] = bci.CaseInfo(cid, "astero", {"fa"}, wave="W6")
    return cases


def test_draw_and_verify_seal_round_trip(tmp_path: pathlib.Path) -> None:
    cases = _synthetic_cases()
    plain = tmp_path / "private" / "heldout.toml"
    seal = tmp_path / "seal.toml"
    strata = bci.draw_and_seal(cases, [], plain, seal, "0" * 64, "2026-01-01")
    assert sum(v["drawn"] for v in strata.values()) == sum(
        bci.HELDOUT_QUOTAS.values()
    )
    assert bci.verify_seal(plain, seal)
    seal_doc = tomllib.loads(seal.read_text())
    plain_doc = tomllib.loads(plain.read_text())
    assert seal_doc["schema"] == hs.SEAL_SCHEMA
    assert not any(c in seal.read_text() for c in plain_doc["cases"])
    with pytest.raises(FileExistsError):
        bci.draw_and_seal(cases, [], plain, seal, "0" * 64, "2026-01-01")


def test_verify_seal_detects_a_swapped_case(tmp_path: pathlib.Path) -> None:
    cases = _synthetic_cases()
    plain = tmp_path / "heldout.toml"
    seal = tmp_path / "seal.toml"
    bci.draw_and_seal(cases, [], plain, seal, "0" * 64, "2026-01-01")
    doc = tomllib.loads(plain.read_text())
    swapped = next(c for c in cases if c not in doc["cases"])
    doc["cases"] = sorted([swapped, *doc["cases"][1:]])
    plain.write_text(lab_toml.dump_toml(doc))
    assert not bci.verify_seal(plain, seal)


def test_inventory_outputs_are_deterministic() -> None:
    cases = _synthetic_cases()
    found = ["star/w1_0"]
    check = {"star/w1_0": "ok"}
    a = bci.inventory_md(cases, found, check, "bundle")
    b = bci.inventory_md(dict(reversed(cases.items())), found, check, "bundle")
    assert a == b
    t1 = lab_toml.dump_toml(bci.inventory_doc(cases, found, check, "bundle"))
    t2 = lab_toml.dump_toml(
        bci.inventory_doc(dict(reversed(cases.items())), found, check, "bundle")
    )
    assert t1 == t2
    assert tomllib.loads(t1)["features"]["f0"]["canaries"] == ["star/w1_0"]
