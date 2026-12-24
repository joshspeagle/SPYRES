# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests of the frozen-engine profiler (``I0.5``, ``#2215``).

The folding is checked on the synthetic profile of
``tests/fixtures/lab_profile/synthetic.py``, whose bucket totals are
derived by hand. Runs use the stand-ins ``fake_samply.py`` (``record``
from the start, ``record --pid`` until ``SIGINT``, and ``load`` serving
the symbol API) and ``fake_engine.py``, so no test needs ``samply``, the
compiled extension or a real case.
"""

from __future__ import annotations

import importlib.util
import json
import pathlib
import shlex
import sys
import tomllib
from types import ModuleType
from typing import Any

import pytest

from spyres.lab import ledger as lg
from spyres.lab.profile import buckets as bk
from spyres.lab.profile import cli, runner
from spyres.lab.profile import samply as sp
from spyres.lab.timing.load import LoadSnapshot

REPO = pathlib.Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "lab_profile"
_PY = shlex.quote(sys.executable)
_SAMPLY = f"{_PY} {shlex.quote(str(FIXTURES / 'fake_samply.py'))}"
_ENGINE = f"{_PY} {shlex.quote(str(FIXTURES / 'fake_engine.py'))}"


def _synthetic() -> ModuleType:
    spec = importlib.util.spec_from_file_location(
        "lab_profile_synthetic", FIXTURES / "synthetic.py"
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SYN = _synthetic()


def _samples() -> list[sp.Sample]:
    return sp.iter_samples(SYN.profile(), SYN.symbols())


def _frame(
    function: str, file: str = "", lib: str = "_rust.abi3.so"
) -> sp.Frame:
    return sp.Frame(function, file, lib)


def _quiet() -> LoadSnapshot:
    return LoadSnapshot(
        loadavg=(0.5, 0.5, 0.5),
        cpu_count=16,
        mem_available_mib=20_000.0,
        other_cpu_cores=0.0,
        heavy=(),
        sample_s=1.0,
    )


# Reading and symbolication.


@pytest.mark.parametrize(
    ("raw", "normalized"),
    [
        ("/a/b/crates/spyres-eos/src/x.rs", "crates/spyres-eos/src/x.rs"),
        (
            "git:github.com/o/r:crates/spyres-eos/src/x.rs:" + "0" * 40,
            "crates/spyres-eos/src/x.rs",
        ),
        (
            "/h/.cargo/registry/src/index.crates.io-1/rayon-1.12.0/src/a.rs",
            "registry/rayon-1.12.0/src/a.rs",
        ),
        (
            "cargo:index.crates.io-1:rayon-core-1.13.0:src/registry.rs",
            "registry/rayon-core-1.13.0/src/registry.rs",
        ),
        (
            "/cargo/registry/25cd/hashbrown-0.17.1/src/map.rs",
            "registry/hashbrown-0.17.1/src/map.rs",
        ),
        (
            "/t/lib/rustlib/src/rust/library/std/src/panic.rs",
            "rustlib/std/src/panic.rs",
        ),
        (
            "/rustc/0ef1/library/alloc/src/vec/mod.rs",
            "rustlib/alloc/src/vec/mod.rs",
        ),
        (
            "git:github.com/rust-lang/rust:library/std/src/a.rs:" + "f" * 40,
            "rustlib/std/src/a.rs",
        ),
        ("/x/y/z/w.rs", "y/z/w.rs"),
        ("", ""),
        (None, ""),
    ],
)
def test_normalize_file_folds_every_path_form_into_a_machine_free_one(
    raw: str | None, normalized: str
) -> None:
    assert sp.normalize_file(raw) == normalized


def test_iter_samples_expands_inlining_and_drops_profiler_and_idle() -> None:
    samples = _samples()
    # 9 samples in the two engine threads, one of them without CPU time.
    assert len(samples) == 8
    assert {s.thread for s in samples} == {"python:1", "python:2"}
    eos = next(s for s in samples if s.time_ms == 10.0)
    # One native frame holding an inlined call expands into two frames.
    assert [f.function for f in eos.stack] == [
        "get1_eos",
        "do_eos",
        "set_hydro_vars_with_skips",
        "star_evolve_step",
        "start",
    ]
    assert eos.stack[0].file == "registry/spyres-eos-0.1.0/src/a.rs"
    assert eos.stack[1].file == "crates/spyres-star/src/micro/micro.rs"
    # An address without a symbol keeps the profile's own name.
    unresolved = next(s for s in samples if s.time_ms == 13.5)
    assert unresolved.stack[0] == _frame("0x90")


def test_symbolicate_queries_the_samply_symbol_server_for_every_address(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    profile = tmp_path / "profile.json.gz"
    SYN.write(profile)
    monkeypatch.setattr(sp, "_BATCH", 3)  # several requests per library
    sidecar = _symbolicate_with_fake(profile)
    assert sidecar == tmp_path / "profile.symbols.json"
    got = sp.load_symbols(sidecar)
    want = SYN.symbols()
    # Every address with a symbol comes back with its full inline chain,
    # innermost first; the address without one is absent.
    assert got == want


def _symbolicate_with_fake(profile: pathlib.Path) -> pathlib.Path:
    """Run :func:`samply.symbolicate` with the fake server as ``samply``."""
    wrapper = profile.parent / "samply"
    wrapper.write_text(
        f"#!/bin/sh\nexec {shlex.quote(sys.executable)} "
        f'{shlex.quote(str(FIXTURES / "fake_samply.py"))} "$@"\n'
    )
    wrapper.chmod(0o755)
    return sp.symbolicate(profile, samply=str(wrapper))


def test_load_symbols_rejects_another_schema(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "s.json"
    path.write_text(json.dumps({"schema": "other/1", "libs": {}}))
    with pytest.raises(ValueError, match="spyres-profile-symbols/1"):
        sp.load_symbols(path)


# Folding.


def test_rule_tiers_rank_anchor_context_fallback_then_generic() -> None:
    bmap = bk.parse_map(
        """
schema = "spyres-profile-map/1"
engine = "mesa-26.4.1"
step_loop = [{ function = '^step$' }]
roots = []
[[buckets]]
name = "a"
anchors = [{ function = '^outer_a$' }]
context = [{ function = '^shared$' }]
[[buckets]]
name = "b"
anchors = [{ function = '^outer_b$' }]
fallbacks = [{ file = '^lib_b/' }]
[[buckets]]
name = "c"
generic = [{ file = '^lib_c/' }]
"""
    )
    gen = sp.Frame("gen", "lib_c/g.rs", "")
    leaf = sp.Frame("leaf", "lib_b/x.rs", "")
    shared = sp.Frame("shared", "s.rs", "")
    outer_b = sp.Frame("outer_b", "o.rs", "")
    assert bmap.classify((gen, leaf, shared, outer_b)) == ("b", "anchor")
    assert bmap.classify((gen, leaf, shared)) == ("a", "context")
    assert bmap.classify((gen, leaf)) == ("b", "fallback")
    assert bmap.classify((gen,)) == ("c", "generic")


def test_fold_of_the_synthetic_profile_matches_the_hand_derived_totals() -> (
    None
):
    bmap = bk.parse_map(SYN.MAP_TOML)
    result = bk.fold(_samples(), bmap)
    exp = SYN.EXPECTED
    assert result["step_range_ms"] == [10.0, 14.0]
    for phase, (n, us) in exp["phases"].items():
        assert result["phases"][phase] == {"samples": n, "seconds": us / 1e6}
    st = result["steps"]
    total = exp["phases"]["steps"][1]
    assert st["seconds"] == total / 1e6
    for name, us in exp["buckets"].items():
        b = st["buckets"][name]
        assert b["seconds"] == us / 1e6
        assert b["fraction"] == us / total
        assert b["anchor_fraction"] == exp["anchored"][name] / total
    assert st["unbucketed"]["seconds"] == exp["unbucketed"] / 1e6
    assert st["unbucketed"]["samples"] == 2
    assert st["truncated_fraction"] == exp["truncated"] / total
    assert st["anchor_fraction"] == 625 / total
    assert st["context_fraction"] == 0.0
    assert st["generic_fraction"] == 0.0
    assert st["fallback_fraction"] == 50 / total
    assert [f for _, f in st["fallback_top"]] == [50 / total]
    assert st["fallback_top"][0][0].startswith("eos: ")
    assert result["threads"] == {k: v / 1e6 for k, v in exp["threads"].items()}
    # Every step-phase microsecond lands in exactly one place.
    bucketed = sum(b["seconds"] for b in st["buckets"].values())
    assert bucketed + st["unbucketed"]["seconds"] == pytest.approx(
        st["seconds"], abs=1e-15
    )
    assert result["map_sha256"] == bmap.sha256


def test_show_times_fractions_sum_buckets_that_share_a_row() -> None:
    bmap = bk.parse_map(
        SYN.MAP_TOML.replace('show_times = "matrix"', 'show_times = "eos"')
    )
    result = bk.fold(_samples(), bmap)
    got = bk.show_times_fractions(result, bmap)
    assert got["eos"] == (350 / 740) + (125 / 740)
    assert got["(none)"] == 65 / 740


def test_without_step_loop_frames_every_sample_counts_as_steps() -> None:
    bmap = bk.parse_map(SYN.MAP_TOML.replace("star_evolve_step", "no_such_fn"))
    result = bk.fold(_samples(), bmap)
    assert result["step_range_ms"] is None
    assert result["steps"]["seconds"] == (100 + 740 + 7) / 1e6


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ('schema = "other/1"', "schema"),
        (
            'schema = "spyres-profile-map/1"\n[[buckets]]\nname = "a"\n'
            '[[buckets]]\nname = "a"',
            "repeated",
        ),
        (
            'schema = "spyres-profile-map/1"\n[[buckets]]\nname = "a"\n'
            "anchors = [{ symbol = 'x' }]",
            "rule takes",
        ),
        (
            'schema = "spyres-profile-map/1"\n[[buckets]]\nname = "a"\n'
            "anchors = [{ function = '(' }]",
            "bad pattern",
        ),
        (
            'schema = "spyres-profile-map/1"\n[[buckets]]\nname = "steps"',
            "phase",
        ),
        (
            'schema = "spyres-profile-map/1"\n[[buckets]]\nname = "a"\n'
            "colour = 1",
            "unknown",
        ),
        ('schema = "spyres-profile-map/1"', "no buckets"),
    ],
)
def test_parse_map_rejects_malformed_maps(text: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        bk.parse_map(text)


_STAR = "crates/spyres-star/src"


@pytest.mark.parametrize(
    ("stack", "bucket", "tier"),
    [
        # do_eos nested in set_hydro_vars is charged to eos, as the timers do.
        (
            [
                _frame("get1", "crates/spyres-eos/src/a.rs"),
                _frame("do_eos", f"{_STAR}/micro/micro.rs"),
                _frame("set_hydro_vars_with_skips", f"{_STAR}/hydro/vars.rs"),
                _frame("star_evolve_step_part2", f"{_STAR}/evolve/evolve.rs"),
            ],
            "eos",
            "anchor",
        ),
        # Network work inside the operator-split burn is burn time.
        (
            [
                _frame("screen", "crates/spyres-rates/src/s.rs"),
                _frame("{closure#0}", f"{_STAR}/evolve/struct_burn_mix.rs"),
                _frame(
                    "call_once<(usize), &spyres_star::evolve::struct_burn_mix"
                    "::op_split_burn_zones::{closure_env#0}>",
                    "rustlib/core/src/ops/function.rs",
                ),
            ],
            "burn",
            "anchor",
        ),
        # A burn body on the worker: closures carry the _timed_body name.
        (
            [
                _frame("add_terms", "crates/spyres-net/src/approx21_dydt.rs"),
                _frame("{closure#2}", f"{_STAR}/evolve/struct_burn_mix.rs"),
                _frame(
                    "call_once<(usize), &spyres_star::evolve::struct_burn_mix"
                    "::op_split_burn_zones_timed_body::{closure_env#2}>",
                    "rustlib/core/src/ops/function.rs",
                ),
            ],
            "burn",
            "anchor",
        ),
        # The block-cyclic solver under the Newton loop is matrix time.
        (
            [
                _frame(
                    "solve_block", "crates/spyres-mtx/src/bcyclic/kernels.rs"
                ),
                _frame("solve_henyey_step_body", f"{_STAR}/solver/henyey.rs"),
                _frame(
                    "do_struct_burn_mix", f"{_STAR}/evolve/struct_burn_mix.rs"
                ),
            ],
            "matrix",
            "anchor",
        ),
        # A parallel opacity body on the worker, anchored by its closure.
        (
            [
                _frame("get_kap", "crates/spyres-kap/src/eval.rs"),
                _frame("{closure#6}", f"{_STAR}/micro/micro.rs"),
                _frame(
                    "call_once<(usize), &spyres_star::micro::micro"
                    "::eval_kap_for_range::{closure_env#6}>",
                    "rustlib/core/src/ops/function.rs",
                ),
            ],
            "kap",
            "anchor",
        ),
        # Brunt inside conv_premix: the visible anchor decides.
        (
            [
                _frame("get1", "crates/spyres-eos/src/a.rs"),
                _frame("do_brunt_b", f"{_STAR}/hydro/brunt_surf.rs"),
                _frame("do_conv_premix", f"{_STAR}/mix/conv_premix.rs"),
            ],
            "conv_premix",
            "anchor",
        ),
        # A truncated Brunt stack goes to its usual caller, not to eos.
        (
            [
                _frame("get1", "crates/spyres-eos/src/a.rs"),
                _frame("do_brunt_b", f"{_STAR}/hydro/brunt_surf.rs"),
            ],
            "hydro_vars",
            "context",
        ),
        # Finite-difference EOS partials on the worker are solve time.
        (
            [
                _frame("get1", "crates/spyres-eos/src/a.rs"),
                _frame("{closure#2}", f"{_STAR}/micro/micro.rs"),
                _frame(
                    "call_once<(usize), &spyres_star::micro::micro"
                    "::fix_d_eos_dxa_partials::{closure_env#2}>",
                    "rustlib/core/src/ops/function.rs",
                ),
            ],
            "solve",
            "anchor",
        ),
        # Skye EOS arithmetic in autodiff on a truncated stack is eos, not
        # the generic autodiff rule.
        (
            [
                _frame("mul_self", "crates/spyres-autodiff/src/order3_gen.rs"),
                _frame(
                    "ocp_solid_harmonic_free_energy",
                    "crates/spyres-eos/src/skye/coulomb_solid.rs",
                ),
            ],
            "eos",
            "fallback",
        ),
        (
            [_frame("mul_self", "crates/spyres-autodiff/src/order1_ops.rs")],
            "solve",
            "generic",
        ),
        # A truncated worker stack in the EOS tables falls back to eos.
        (
            [_frame("eos_dt_get", "crates/spyres-eos/src/blend_dt.rs")],
            "eos",
            "fallback",
        ),
        # A rayon worker between jobs.
        (
            [
                _frame("yield_now", "rustlib/std/src/thread/functions.rs"),
                _frame(
                    "wait_until_cold",
                    "registry/rayon-core-1.13.0/src/registry.rs",
                ),
            ],
            "rayon_idle",
            "fallback",
        ),
        ([_frame("memcpy", "", "libc.so.6")], None, "none"),
    ],
)
def test_the_repository_map_assigns_representative_frozen_engine_stacks(
    stack: list[sp.Frame], bucket: str | None, tier: str
) -> None:
    bmap = bk.load_map(REPO / bk.DEFAULT_MAP)
    assert bmap.classify(stack) == (bucket, tier)


def test_every_map_bucket_compared_with_show_times_names_a_real_row() -> None:
    rows = {
        "remesh", "adjust_mass", "conv_premix", "element_diffusion", "burn",
        "mix", "solve", "matrix", "omega_mix", "eos", "neu_and_kap", "net",
        "mlt", "hydro_vars", "mixing_info", "evolve_step", "run1_star",
    }  # fmt: skip
    bmap = bk.load_map(REPO / bk.DEFAULT_MAP)
    assert {b.show_times for b in bmap.buckets} - {None} <= rows


# Targets.


def test_every_canary_has_a_profile_target() -> None:
    targets = cli.load_targets(REPO / cli.DEFAULT_TARGETS)
    cases = {f"{t['suite']}/{t['case']}" for t in targets.values()}
    assert cases == {
        "star/timing",
        "star/1.3M_ms_high_Z",
        "star/1.5M_with_diffusion",
        "star/16M_predictive_mix",
        "star/c13_pocket",
        "star/20M_z2m2_high_rotation",
        "star/12M_pre_ms_to_core_collapse",
        "binary/evolve_both_stars",
    }
    inventory = tomllib.loads(
        (REPO / "benchmarks/v030/canary_inventory.toml").read_text()
    )
    assert cases <= set(inventory["canary_name_check"])
    assert all(t.get("phase") for t in targets.values())


def test_load_targets_rejects_a_cap_and_a_window_together(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "t.toml"
    path.write_text(
        'schema = "spyres-profile-targets/1"\n[[targets]]\nname = "x"\n'
        'suite = "star"\ncase = "c"\nmax_steps = 3\nwindow = [1, 2]\n'
    )
    with pytest.raises(ValueError, match="max_steps or window"):
        cli.load_targets(path)


# History helpers.


def _history(path: pathlib.Path, models: list[int], tail: str = "") -> None:
    rows = "".join(f"{m} 100 {m % 4}\n" for m in models)
    path.write_text(
        "1 2\nversion_number date\n1 x\n\n1 2 3\n"
        "model_number num_zones num_iters\n" + rows + tail
    )


def test_latest_model_ignores_a_row_still_being_written(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "history.data"
    path.write_text("1 2\nversion_number date\n")
    assert runner.latest_model(path) is None
    _history(path, [], "")
    assert runner.latest_model(path) is None
    _history(path, [1, 2, 3], tail="4 10")
    assert runner.latest_model(path) == 3
    assert runner.latest_model(tmp_path / "missing") is None


def test_window_totals_count_only_rows_inside_the_window(
    tmp_path: pathlib.Path,
) -> None:
    path = tmp_path / "history.data"
    _history(path, list(range(1, 11)))
    got = runner.window_totals(path, (4, 6))
    assert got == {
        "rows": 3,
        "first_model": 4,
        "last_model": 6,
        "iterations": 4 % 4 + 5 % 4 + 6 % 4,
        "zone_iterations": 100 * (0 + 1 + 2),
    }
    assert runner.window_totals(path, None)["rows"] == 10


# Runs.


def _fake_symbolicate(
    profile: pathlib.Path, *, samply: str = "samply", **_: Any
) -> pathlib.Path:
    out = sp.symbols_path(profile)
    out.write_text(
        json.dumps({"schema": sp.SYMBOLS_SCHEMA, "libs": SYN.symbols()})
    )
    return out


def _spec(tmp_path: pathlib.Path, **kw: Any) -> runner.ProfileSpec:
    map_path = tmp_path / "map.toml"
    map_path.write_text(SYN.MAP_TOML)
    base: dict[str, Any] = {
        "suite": "star",
        "case": "c",
        "out_root": tmp_path / "runs",
        "engine_cmd": tuple(shlex.split(_ENGINE)),
        "samply": str(FIXTURES / "fake_samply.py"),
        "map_path": map_path,
        "phase": "test phase",
        "nice": 0,
        "poll_s": 0.02,
    }
    base.update(kw)
    return runner.ProfileSpec(**base)


@pytest.fixture
def fake_samply(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> str:
    """Return a ``samply`` executable that runs the fake one."""
    wrapper = tmp_path / "samply"
    wrapper.write_text(f'#!/bin/sh\nexec {_SAMPLY} "$@"\n')
    wrapper.chmod(0o755)
    monkeypatch.setattr(sp, "symbolicate", _fake_symbolicate)
    return str(wrapper)


def test_a_run_from_the_start_writes_valid_ledger_rows_and_the_fold(
    tmp_path: pathlib.Path, fake_samply: str
) -> None:
    ledger = lg.Ledger(tmp_path / "ledger.jsonl")
    spec = _spec(tmp_path, samply=fake_samply, max_steps=4)
    record = runner.profile_run(spec, ledger, probe=_quiet)
    assert record["exit_status"] == "ok", record
    out = pathlib.Path(record["out_dir"])
    argv = json.loads((out / "argv.json").read_text())
    assert argv[argv.index("--max-steps") + 1] == "4"
    assert argv[argv.index("--numerics-mode") + 1] == "strict"
    m = record["metrics"]
    assert m["buckets"]["eos"] == 350 / 740
    assert m["unbucketed_fraction"] == 65 / 740
    assert m["show_times"] == {"total": 2.0, "eos": 1.5, "matrix": 0.5}
    assert m["models"]["rows"] == 4
    # The fake engine writes num_iters = 2 + model % 3 and 100 zones.
    iters = sum(2 + k % 3 for k in range(1, 5))
    assert record["cost"] == {
        "steps": 4,
        "iterations": iters,
        "zone_iterations": 100 * iters,
    }
    assert json.loads((out / "record.json").read_text())["run"] == record["run"]
    summary = ledger.summary()
    assert not summary.problems
    (exp,) = summary.experiments
    assert (exp.experiment, exp.finished, exp.no_result) == (
        runner.EXPERIMENT,
        1,
        0,
    )
    # A second run reuses the registration.
    runner.profile_run(spec, ledger, probe=_quiet)
    rows = [json.loads(x) for x in ledger.read_text().splitlines()]
    assert sum(r["kind"] == "registration" for r in rows) == 1


def test_a_window_run_attaches_at_the_first_model_and_stops_at_the_last(
    tmp_path: pathlib.Path,
    fake_samply: str,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("FAKE_STEPS", "400")
    monkeypatch.setenv("FAKE_STEP_S", "0.02")
    ledger = lg.Ledger(tmp_path / "ledger.jsonl")
    spec = _spec(tmp_path, samply=fake_samply, window=(5, 9), timeout_s=60)
    record = runner.profile_run(spec, ledger, probe=_quiet)
    assert record["exit_status"] == "ok", record
    out = pathlib.Path(record["out_dir"])
    args = json.loads((out / "fake_samply_args.json").read_text())
    assert "--pid" in args and "-o" in args
    # The profiler attached at model 5 or later, and the engine was
    # stopped soon after model 9 instead of running its 400 steps.
    assert record["metrics"]["models"]["first_model"] == 5
    assert record["metrics"]["models"]["last_model"] == 9
    last = runner.latest_model(out / "LOGS" / "history.data")
    assert last is not None and last < 400
    assert record["metrics"]["window"] == [5, 9]
    assert not ledger.summary().problems


def test_a_window_the_engine_never_reaches_fails_with_the_reason(
    tmp_path: pathlib.Path, fake_samply: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("FAKE_STEPS", "3")
    ledger = lg.Ledger(tmp_path / "ledger.jsonl")
    spec = _spec(tmp_path, samply=fake_samply, window=(5, 9), timeout_s=60)
    record = runner.profile_run(spec, ledger, probe=_quiet)
    assert record["exit_status"] == "failed"
    assert "before model 5" in record["problem"]
    assert record["fold_error"] == "no profile was saved"
    summary = ledger.summary()
    assert not summary.problems
    assert summary.experiments[0].no_result == 0


def test_the_cli_runs_a_target_and_prints_the_bucket_table(
    tmp_path: pathlib.Path,
    fake_samply: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    monkeypatch.setattr(runner, "probe_load", lambda _s: _quiet())
    targets = tmp_path / "targets.toml"
    targets.write_text(
        'schema = "spyres-profile-targets/1"\n[[targets]]\nname = "t"\n'
        'suite = "star"\ncase = "c"\nmax_steps = 2\nphase = "start"\n'
    )
    map_path = tmp_path / "map.toml"
    map_path.write_text(SYN.MAP_TOML)
    md = tmp_path / "table.md"
    code = cli.main(
        [
            "run", "--target", "t", "--targets", str(targets),
            "--out-root", str(tmp_path / "runs"), "--map", str(map_path),
            "--engine-cmd", _ENGINE, "--samply", fake_samply, "--nice", "0",
            "--ledger", str(tmp_path / "ledger.jsonl"), "--md-out", str(md),
        ]
    )  # fmt: skip
    # The synthetic profile leaves 65/740 = 8.8% unbucketed: over the limit.
    assert code == 1
    table = md.read_text()
    assert "| star/c | start | 6 | 0.0 | 47.3 | 27.0 | 16.9 | 8.8 |" in table
    assert "solve" not in table.splitlines()[0]
    assert table in capsys.readouterr().out


def test_fold_command_refolds_a_saved_profile(
    tmp_path: pathlib.Path, fake_samply: str
) -> None:
    profile = tmp_path / "profile.json.gz"
    SYN.write(profile)
    map_path = tmp_path / "map.toml"
    map_path.write_text(SYN.MAP_TOML)
    out = tmp_path / "fold.json"
    code = cli.main(
        ["fold", str(profile), "--map", str(map_path), "--json-out", str(out)]
    )
    assert code == 1  # 8.8% unbucketed
    result = json.loads(out.read_text())
    assert result["steps"]["buckets"]["matrix"]["fraction"] == 125 / 740
    assert result["show_times_profile"]["hydro_vars"] == 200 / 740


def test_a_frame_without_a_library_keeps_its_name_and_no_library() -> None:
    prof = SYN.profile()
    worker = prof["threads"][2]
    # samply marks a frame outside every library with resource -1.
    worker["funcTable"]["resource"] = [-1] * len(
        worker["funcTable"]["resource"]
    )
    samples = sp.iter_samples(prof, SYN.symbols())
    unresolved = next(s for s in samples if s.time_ms == 13.5)
    assert unresolved.stack[0] == sp.Frame("0x90", "", "")
