"""Ordered `star_lib` calls (`ops`) and continuations from extras hooks.

A Python hook returns the `star_lib` calls an upstream routine makes
partway through as an ordered `ops` list; `continue_with` names the method
that holds the rest of the routine, called next with a fresh snapshot
(`crates/spyres-py/src/extras_ops.rs`).
"""

from __future__ import annotations

import pathlib
from typing import Any, ClassVar

import pytest

from spyres.testing.harness import harness_runner, runner_paths

_PREFIX = "tests.harness.test_extras_ops:"
# The case's own controls inlist.
_CASE_INLIST = "inlist_accreted_material_j"


class _OpsExtras:
    """Returns `reply` from the first `extras_start_step` only."""

    seen: ClassVar[list[float]] = []

    def __init__(self, reply: dict[str, Any]) -> None:
        self._reply: dict[str, Any] | None = reply

    def extras_start_step(self, state: dict[str, Any]) -> Any:
        reply, self._reply = self._reply, None
        return reply if reply is not None else "keep_going"

    def after(self, state: dict[str, Any]) -> str:
        _OpsExtras.seen.append(float(state["dt_next"]))
        return "keep_going"


def _ordered_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _OpsExtras(
        {
            "ops": [
                {"op": "updates", "updates": {"dt_next": 1.0}},
                {"op": "write_model", "filename": "ops_test.mod"},
                {"op": "updates", "updates": {"dt_next": 2.0}},
            ],
            "continue_with": "after",
        }
    )


class _SecondStepOpsExtras(_OpsExtras):
    """Returns `reply` from the second `extras_start_step`, once the first
    step's history row has created the logs directory (upstream creates
    `log_directory` when it first writes there, `star/private/history.f90:308`).
    """

    def __init__(self, reply: dict[str, Any]) -> None:
        super().__init__(reply)
        self._calls = 0

    def extras_start_step(self, state: dict[str, Any]) -> Any:
        self._calls += 1
        if self._calls < 2:
            return "keep_going"
        return super().extras_start_step(state)


def _logs_model_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _SecondStepOpsExtras(
        {"ops": [{"op": "write_model", "filename": "LOGS/ops_logs.mod"}]}
    )


def _read_controls_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _OpsExtras(
        {"ops": [{"op": "read_controls", "filename": _CASE_INLIST}]}
    )


class _BurnMixHookExtras:
    """Turns on `use_other_before_struct_burn_mix` at the first step; the
    hook records its `dt` and returns `reply`.
    """

    calls: ClassVar[list[float]] = []

    def __init__(self, reply: dict[str, Any] | str) -> None:
        self._reply = reply
        self._first = True

    def extras_start_step(self, state: dict[str, Any]) -> Any:
        if self._first:
            self._first = False
            return {
                "action": "keep_going",
                "updates": {"use_other_before_struct_burn_mix": True},
            }
        return "keep_going"

    def other_before_struct_burn_mix(
        self, state: dict[str, Any], dt: float
    ) -> Any:
        _BurnMixHookExtras.calls.append(dt)
        return self._reply


def _burn_mix_read_controls_factory(
    suite: str, case_dir: pathlib.Path
) -> object:
    return _BurnMixHookExtras(
        {"ops": [{"op": "read_controls", "filename": _CASE_INLIST}]}
    )


def _burn_mix_relax_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _BurnMixHookExtras(
        {
            "ops": [
                {
                    "op": "relax_to_star_cut",
                    "k_remove": 2,
                    "do_jrot": False,
                    "do_entropy": True,
                    "turn_off_energy_sources_and_sinks": True,
                }
            ]
        }
    )


def _burn_mix_write_profile_factory(
    suite: str, case_dir: pathlib.Path
) -> object:
    return _BurnMixHookExtras(
        {"ops": [{"op": "write_profile", "filename": "p.data"}]}
    )


def _burn_mix_retry_factory(suite: str, case_dir: pathlib.Path) -> object:
    return _BurnMixHookExtras("retry")


def _bad(reply: dict[str, Any]) -> Any:
    def factory(suite: str, case_dir: pathlib.Path) -> object:
        return _OpsExtras(reply)

    return factory


_unknown_op_factory = _bad({"ops": [{"op": "set_rotation_flag"}]})
_unknown_arg_factory = _bad(
    {"ops": [{"op": "set_u_flag", "value": True, "extra": 1}]}
)
_bad_value_factory = _bad({"ops": [{"op": "set_u_flag", "value": 1}]})
_missing_method_factory = _bad({"ops": [], "continue_with": "nowhere"})
_updates_with_ops_factory = _bad({"ops": [], "updates": {"dt_next": 1.0}})
_terminate_and_continue_factory = _bad(
    {"action": "terminate", "continue_with": "after"}
)


def _missing_file_factory(suite: str, case_dir: pathlib.Path) -> object:
    """Missing `read_controls` file discards open error & preserves state."""
    return _OpsExtras(
        {
            "ops": [
                {"op": "updates", "updates": {"dt_next": 3.0}},
                {"op": "read_controls", "filename": "no_such_inlist"},
            ],
            "continue_with": "after",
        }
    )


def _malformed_inlist_factory(suite: str, case_dir: pathlib.Path) -> object:
    import os
    import tempfile

    bad_path = (
        pathlib.Path(tempfile.gettempdir())
        / f"spyres_bad_controls_{os.getpid()}"
    )
    bad_path.write_text("&controls\n  not a valid line\n/\n", encoding="utf-8")
    return _OpsExtras(
        {"ops": [{"op": "read_controls", "filename": str(bad_path)}]}
    )


def _run(
    tmp_path: pathlib.Path, factory: str, max_steps: int = 1
) -> dict[str, Any]:
    case_dir = runner_paths.resolve_case_dir("star", "accreted_material_j")
    rep: dict[str, Any] = harness_runner.run_trace_inprocess(
        "star",
        case_dir,
        tmp_path / factory,
        max_steps=max_steps,
        allow_unsupported_controls=True,
        extras_factory=_PREFIX + factory,
    )
    return rep


def test_ops_run_in_order_and_continuation_sees_fresh_snapshot(
    tmp_path: pathlib.Path,
) -> None:
    """The ops run in list order, and `continue_with` is called afterwards
    with a snapshot taken after them: it sees the last `dt_next` written.
    """
    _OpsExtras.seen.clear()
    rep = _run(tmp_path, "_ordered_factory")
    assert rep["total_steps"] == 1
    assert _OpsExtras.seen == [2.0]


def test_read_controls_op_rereads_the_case_inlist(
    tmp_path: pathlib.Path,
) -> None:
    """`read_controls` of the case's own inlist runs on a model built from
    an inlist (it holds the namelist state) and the step goes on.
    """
    rep = _run(tmp_path, "_read_controls_factory")
    assert rep["total_steps"] == 1


def test_read_controls_missing_file_op_succeeds_and_keeps_controls(
    tmp_path: pathlib.Path,
) -> None:
    """Missing `read_controls` file keeps old controls (`ctrls_io.f90:638`)."""
    _OpsExtras.seen.clear()
    rep = _run(tmp_path, "_missing_file_factory")
    assert rep["total_steps"] == 1
    assert _OpsExtras.seen == [3.0]


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        ("_unknown_op_factory", "unknown op 'set_rotation_flag'"),
        ("_unknown_arg_factory", "unknown argument 'extra'"),
        ("_bad_value_factory", "'value' must be a bool"),
        ("_missing_method_factory", "names 'nowhere'"),
        ("_updates_with_ops_factory", "must put its updates"),
        ("_terminate_and_continue_factory", "must keep going"),
        ("_malformed_inlist_factory", "failed to parse inlist"),
    ],
)
def test_malformed_ops_and_failing_calls_are_errors(
    tmp_path: pathlib.Path, factory: str, match: str
) -> None:
    """Malformed ops, unknown names and a failing call stop the run."""
    with pytest.raises(Exception, match=match):
        _run(tmp_path, factory)


def test_before_struct_burn_mix_hook_runs_and_rereads_controls(
    tmp_path: pathlib.Path,
) -> None:
    """With `use_other_before_struct_burn_mix` set, `do_struct_burn_mix`
    calls the hook with the step's `dt` (`struct_burn_mix.f90:64-67`); its
    `read_controls` op restores the flag to the inlist value `.false.`, so
    later tries do not call it again.
    """
    _BurnMixHookExtras.calls.clear()
    rep = _run(tmp_path, "_burn_mix_read_controls_factory")
    assert rep["total_steps"] == 1
    assert len(_BurnMixHookExtras.calls) == 1
    assert _BurnMixHookExtras.calls[0] > 0.0


@pytest.mark.parametrize(
    ("factory", "match"),
    [
        ("_burn_mix_relax_factory", "not available from this hook"),
        ("_burn_mix_write_profile_factory", "not available from this hook"),
        ("_burn_mix_retry_factory", "only keep_going is ported"),
    ],
)
def test_before_struct_burn_mix_hook_unported_results_are_errors(
    tmp_path: pathlib.Path, factory: str, match: str
) -> None:
    """A relax or a profile with extra columns inside the solve, and a
    non-`keep_going` result, stop the run.
    """
    with pytest.raises(Exception, match=match):
        _run(tmp_path, factory)


def test_file_under_log_directory_lands_in_the_stage_logs(
    tmp_path: pathlib.Path,
) -> None:
    """A name under `log_directory` (`LOGS/...`) is written to the stage's
    logs directory, where the run puts `log_directory`, as upstream's
    working directory would hold it.
    """
    rep = _run(tmp_path, "_logs_model_factory", max_steps=2)
    assert rep["total_steps"] == 2
    found = list(tmp_path.rglob("ops_logs.mod"))
    assert len(found) == 1, found
