# SPDX-License-Identifier: GPL-3.0-or-later
"""Coverage of upstream extras routines by the test-side handlers (`#231`).

Every routine of a case's upstream `run_star_extras.f90` or
`run_binary_extras.f90` that differs from the template or the testhub
skeleton must be declared by the attached handler, either as implemented by
one of its methods or as output-only, restart-only or inert
(`#148`).
"""

from __future__ import annotations

import collections
import importlib
import importlib.util
import inspect
import pathlib
import pkgutil
import struct
from typing import Any, ClassVar, cast

import pytest

import tests.case_extras as case_extras
from spyres.extras import (
    ExtrasSignatureError,
    ExtrasSuiteMismatchError,
    validate_handler,
)
from spyres.extras.types import SuiteName
from spyres.testing.harness import case_manifest, runner_paths
from tests.case_extras import _helpers, routine_diff

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]


def _handler_classes() -> dict[str, type[Any]]:
    """Return every class in `tests.case_extras` that declares routines."""
    out: dict[str, type[Any]] = {}
    for info in pkgutil.iter_modules(case_extras.__path__):
        mod = importlib.import_module(f"tests.case_extras.{info.name}")
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ == mod.__name__ and "upstream_routines" in vars(
                cls
            ):
                out[name] = cls
    return out


def _attached_cases() -> list[tuple[str, str, pathlib.Path, Any]]:
    """Return `(suite, case, case_dir, handler)` for every attached handler."""
    manifest = case_manifest.load_case_manifest()
    rows: list[tuple[str, str, pathlib.Path, Any]] = []
    for entry in manifest.cases:
        case_dir = runner_paths.resolve_case_dir(entry.suite, entry.case)
        handler = case_extras.resolve_case_extras(entry.suite, case_dir)
        if handler is not None:
            rows.append((entry.suite, entry.case, case_dir, handler))
    return rows


def test_routine_ledger_matches_upstream_sources_and_handlers() -> None:
    """The committed custom-routine ledger is regenerated from the sources."""
    spec = importlib.util.spec_from_file_location(
        "render_extras_routines",
        REPO_ROOT / "scripts" / "audit" / "render_extras_routines.py",
    )
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    assert mod.main(["--check"]) == 0


def test_declared_routine_targets_are_handler_methods_or_roles() -> None:
    """Each declaration names a method of the handler or a non-executed role."""
    classes = _handler_classes()
    assert classes
    for name, cls in classes.items():
        for routine, target in cls.upstream_routines.items():
            if target in case_extras.NON_EXECUTED_ROUTINE_ROLES:
                continue
            assert callable(getattr(cls, target, None)), (
                f"{name}.upstream_routines[{routine!r}] = {target!r} is "
                "neither a method of the handler nor a declared role"
            )


def test_attached_handlers_declare_every_custom_routine() -> None:
    """No attached handler leaves a custom upstream routine undeclared."""
    for suite, case, case_dir, handler in _attached_cases():
        assert case_extras.uncovered_routines(suite, case_dir, handler) == (), (
            f"{suite}/{case}: {type(handler).__name__} does not declare "
            "these upstream routines"
        )


def test_declarations_name_only_custom_routines_of_matched_cases() -> None:
    """A declared routine is custom in at least one case the handler serves."""
    custom_by_class: dict[str, set[str]] = collections.defaultdict(set)
    for suite, _case, case_dir, handler in _attached_cases():
        for names in routine_diff.custom_routines(suite, case_dir).values():
            custom_by_class[type(handler).__name__].update(names)
    for name, cls in _handler_classes().items():
        stale = set(cls.upstream_routines) - custom_by_class[name]
        assert not stale, f"{name} declares routines no case has: {stale}"


_TEMPLATE = """\
module run_star_extras
use star_lib
implicit none
contains
include 'standard_run_star_extras.inc'
end module run_star_extras
"""

_STANDARD_INC = """\
subroutine extras_controls(id, ierr)
   integer, intent(in) :: id
   integer, intent(out) :: ierr
   ierr = 0
end subroutine extras_controls
integer function extras_check_model(id)
   integer, intent(in) :: id
   extras_check_model = keep_going
end function extras_check_model
"""


def _case_source(extra_check: str = "", extra_routine: str = "") -> str:
    return f"""\
module run_star_extras
contains
subroutine extras_controls(id, ierr)
   integer, intent(in) :: id
   integer, intent(out) :: ierr
   ierr = 0
   s%  extras_check_model => extras_check_model   ! skeleton pointer
end subroutine extras_controls
integer function extras_check_model(id)
   integer, intent(in) :: id
   real(dp) :: unused_local
   extras_check_model = keep_going
{extra_check}
end function extras_check_model
{extra_routine}
end module run_star_extras
"""


def test_custom_routines_flag_logic_but_not_skeleton_or_declarations(
    tmp_path: pathlib.Path,
) -> None:
    """Skeleton lines, whitespace and declarations are not custom; logic is."""
    root = tmp_path / "mesa"
    (root / "star" / "work" / "src").mkdir(parents=True)
    (root / "star" / "job").mkdir(parents=True)
    (root / "star" / "work" / "src" / "run_star_extras.f90").write_text(
        _TEMPLATE, encoding="utf-8"
    )
    (root / "star" / "job" / "standard_run_star_extras.inc").write_text(
        _STANDARD_INC, encoding="utf-8"
    )
    suite_dir = root / "star" / "test_suite"
    for i in range(4):
        src = suite_dir / f"skeleton_{i}" / "src"
        src.mkdir(parents=True)
        spacing = "s%extras_check_model=>extras_check_model"
        text = _case_source().replace(
            "s%  extras_check_model => extras_check_model", spacing
        )
        (src / "run_star_extras.f90").write_text(text, encoding="utf-8")
    logic = suite_dir / "with_logic" / "src"
    logic.mkdir(parents=True)
    (logic / "run_star_extras.f90").write_text(
        _case_source(
            extra_check="   if (s% star_age > 1d9) "
            "extras_check_model = terminate",
            extra_routine="subroutine my_hook(id)\n"
            "   integer, intent(in) :: id\n"
            "end subroutine my_hook",
        ),
        encoding="utf-8",
    )

    assert routine_diff.custom_routines("star", suite_dir / "skeleton_0") == {
        "run_star_extras.f90": ()
    }
    custom = routine_diff.custom_routines("star", suite_dir / "with_logic")
    assert custom == {"run_star_extras.f90": ("extras_check_model", "my_hook")}

    class _Partial:
        upstream_routines: ClassVar[dict[str, str]] = {
            "extras_check_model": "extras_check_model"
        }

    assert case_extras.uncovered_routines(
        "star", suite_dir / "with_logic", _Partial()
    ) == ("my_hook",)


def _write_tree(
    tmp_path: pathlib.Path,
    template: str,
    standard_inc: str,
    cases: dict[str, str],
) -> pathlib.Path:
    """Write a synthetic MESA `star` tree and return its test-suite dir."""
    root = tmp_path / "mesa"
    (root / "star" / "work" / "src").mkdir(parents=True)
    (root / "star" / "job").mkdir(parents=True)
    (root / "star" / "work" / "src" / "run_star_extras.f90").write_text(
        template, encoding="utf-8"
    )
    (root / "star" / "job" / "standard_run_star_extras.inc").write_text(
        standard_inc, encoding="utf-8"
    )
    suite_dir = root / "star" / "test_suite"
    for name, text in cases.items():
        src = suite_dir / name / "src"
        src.mkdir(parents=True)
        (src / "run_star_extras.f90").write_text(text, encoding="utf-8")
    return suite_dir


_SET_PARAM_INC = """\
subroutine set_param(id, name, val, ierr)
   integer, intent(in) :: id
   integer, intent(out) :: ierr
   ierr = 0
   call star_ptr(id, s, ierr)
   s% initial_mass = val
   s% template_only_line = 1
end subroutine set_param
"""


def _set_param_case(*drop: str) -> str:
    body = [ln for ln in _SET_PARAM_INC.splitlines() if ln.strip() not in drop]
    return "module run_star_extras\ncontains\n" + "\n".join(body) + "\nend\n"


def test_routine_lacking_a_template_line_the_skeleton_keeps_is_custom(
    tmp_path: pathlib.Path,
) -> None:
    """Dropping a kept template line marks the routine custom; dropping a
    template line the skeleton itself drops, or a declaration, does not."""
    skeleton = _set_param_case(
        "s% template_only_line = 1", "integer, intent(out) :: ierr"
    )
    suite_dir = _write_tree(
        tmp_path,
        _TEMPLATE,
        _SET_PARAM_INC,
        {
            **{f"skeleton_{i}": skeleton for i in range(4)},
            "drops_assignment": _set_param_case(
                "s% initial_mass = val", "s% template_only_line = 1"
            ),
            "drops_call": _set_param_case(
                "call star_ptr(id, s, ierr)", "s% template_only_line = 1"
            ),
        },
    )

    assert routine_diff.custom_routines("star", suite_dir / "skeleton_0") == {
        "run_star_extras.f90": ()
    }
    for case in ("drops_assignment", "drops_call"):
        assert routine_diff.custom_routines("star", suite_dir / case) == {
            "run_star_extras.f90": ("set_param",)
        }, case


@pytest.mark.parametrize(
    "header",
    [
        "pure subroutine",
        "impure elemental subroutine",
        "elemental function",
        "recursive subroutine",
        "module subroutine",
        "module function",
        "integer function",
        "real(dp) function",
        "real (dp) function",
        "pure real(dp) function",
        "type(star_info) function",
        "type (star_info) function",
        "logical function",
        "character(len=8) function",
        "integer(kind=selected_int_kind(9)) function",
        "double precision function",
        "real*8 function",
        "RECURSIVE INTEGER FUNCTION",
    ],
)
def test_split_routines_matches_routine_header_with_prefix(
    header: str,
) -> None:
    """A header with a Fortran prefix opens a routine its `end` closes."""
    kind = header.split()[-1].lower()
    text = (
        f"{header} my_hook(x)\n"
        "   x = 1\n"
        f"end {kind} my_hook\n"
        "subroutine after(id)\n"
        "end subroutine after\n"
    )

    routines = routine_diff.split_routines(text, "synthetic.f90")

    assert set(routines) == {"my_hook", "after"}
    assert routines["my_hook"][1] == "x = 1"


def test_split_routines_unmatched_end_raises_naming_file_and_line() -> None:
    """An `end function` with no open routine raises with `file:line`."""
    text = (
        "module m\ncontains\nsubroutine a(id)\nend subroutine a\n"
        "end function orphan\nend module m\n"
    )

    with pytest.raises(ValueError, match=r"^synthetic\.f90:5: `end function`"):
        routine_diff.split_routines(text, "synthetic.f90")


def test_split_routines_unclosed_routine_raises_naming_header_line() -> None:
    """A routine never closed by `end subroutine` raises at its header."""
    text = "module m\ncontains\n\nsubroutine a(id)\n   x = 1\nend module m\n"

    with pytest.raises(
        ValueError, match=r"^synthetic\.f90:4: routine `a` is never closed"
    ):
        routine_diff.split_routines(text, "synthetic.f90")


def test_unmatched_end_in_included_file_raises_naming_that_file(
    tmp_path: pathlib.Path,
) -> None:
    """Errors in an inlined `include` file cite the include file and line."""
    suite_dir = _write_tree(
        tmp_path,
        _TEMPLATE,
        _STANDARD_INC,
        {"stray_end": "module m\ncontains\ninclude 'hooks.inc'\nend module\n"},
    )
    inc = suite_dir / "stray_end" / "src" / "hooks.inc"
    inc.write_text(
        "subroutine a(id)\nend subroutine a\nend subroutine b\n",
        encoding="utf-8",
    )

    with pytest.raises(ValueError) as err:
        routine_diff.custom_routines("star", suite_dir / "stray_end")

    assert str(err.value).startswith(f"{inc}:3: `end subroutine`")


def test_unformatted_record_packs_reals_integers_and_logicals() -> None:
    """`write(iounit)` stores real(dp) as 8 bytes and integer and logical
    as 4 bytes, little-endian, back to back."""
    body = _helpers.unformatted_record([1.5, 7, True, False])
    assert body == struct.pack("<diii", 1.5, 7, 1, 0)
    with pytest.raises(TypeError):
        _helpers.unformatted_record(["x"])


@pytest.mark.parametrize(
    ("module", "cls", "part", "sizes"),
    [
        # Record sizes of each case's extras_photo_write in MESA 26.4.1:
        # real(dp) 8 bytes, integer and logical 4 bytes.
        ("star_burn_flame", "CarbonKhStarExtras", 1, [48]),
        ("star_burn_flame", "ConductiveFlameStarExtras", 1, [32]),
        ("star_wd_hooks", "WdAccSmallDmStarExtras", 1, [16]),
        ("star_agb_hb", "C13PocketStarExtras", 1, [48]),
        ("star_agb_hb", "C13PocketStarExtras", 2, [68]),
        ("star_agb_hb", "C13PocketStarExtras", 3, []),
        ("star_agb_hb", "C13PocketStarExtras", 4, [16]),
        ("star_agb_hb", "Hb2MStarExtras", 3, [8]),
        ("star_agb_hb", "Hb2MStarExtras", 1, []),
        ("star_burn_flame", "CburnInwardStarExtras", 2, [32]),
        ("star_burn_flame", "CburnInwardStarExtras", 1, []),
        ("star_burn_flame", "PisnStarExtras", 7, [8]),
        ("star_burn_flame", "PisnStarExtras", 1, []),
        ("star_ccsn_iip", "CcsnIIpStarExtras", 2, [40, 28]),
        ("star_ns_wd_simplex", "WdNovaBurstStarExtras", 1, [8]),
    ],
)
def test_other_photo_write_writes_upstream_record_sizes(
    module: str, cls: str, part: int, sizes: list[int]
) -> None:
    """Each handler writes the records `extras_photo_write` writes for the
    inlist part `x_integer_ctrl(1)`."""
    mod = importlib.import_module(f"tests.case_extras.{module}")
    state = {"x_integer_ctrl": [part]}
    records = getattr(mod, cls)().other_photo_write(state)
    assert [len(r) for r in records] == sizes


def test_cepheid_extra_iwork_holds_the_flags_finish_step_stored() -> None:
    """`store_extra_info` at the end of `extras_finish_step` writes the two
    crossing flags as 1 or 0; before it, the integers are unset."""
    mod = importlib.import_module("tests.case_extras.star_burn_flame")
    handler = mod.CepheidBlueLoopStarExtras()
    with pytest.raises(RuntimeError):
        handler.extra_iwork({})
    handler.extras_finish_step({})
    assert handler.extra_iwork({}) == [0, 0]
    handler._have_crossed_red_edge = True
    assert handler.extra_iwork({}) == [0, 0]
    handler.extras_finish_step({})
    assert handler.extra_iwork({}) == [1, 0]


_STAR_MODE_ASTERO_HANDLERS = frozenset(
    {
        "AsteroAdiplsExtras",
        "AsteroGyreExtras",
        "SurfaceEffectsExtras",
    }
)


def test_all_case_extras_handlers_pass_validate_handler() -> None:
    """Every ``tests/case_extras`` handler passes ``validate_handler``."""
    checked = {"star": 0, "binary": 0, "astero": 0}
    for info in pkgutil.iter_modules(case_extras.__path__):
        mod = importlib.import_module(f"tests.case_extras.{info.name}")
        for name, cls in inspect.getmembers(mod, inspect.isclass):
            if cls.__module__ != mod.__name__ or name.startswith("_"):
                continue
            suite: SuiteName
            if info.name == "binary_extras":
                suite = "binary"
                require_astero = True
            elif info.name == "astero_extras":
                suite = "astero"
                require_astero = name not in _STAR_MODE_ASTERO_HANDLERS
            else:
                suite = "star"
                require_astero = True
            if info.name == "rsp_extras":
                handler = cast(Any, cls)(
                    emit_eight_history_columns=False, write_lina_file=False
                )
            else:
                handler = cls()
            validate_handler(
                handler,
                expected_suite=suite,
                spec_label=f"{mod.__name__}:{name}",
                require_astero_callbacks=require_astero,
            )
            checked[suite] += 1
    assert checked == {"star": 53, "binary": 5, "astero": 9}

    # Also verify every handler attached across the 106 manifest cases.
    attached = _attached_cases()
    assert attached
    for suite_str, case_name, _case_dir, handler in attached:
        require_astero = (
            type(handler).__name__ not in _STAR_MODE_ASTERO_HANDLERS
        )
        validate_handler(
            handler,
            expected_suite=cast(SuiteName, suite_str),
            spec_label=f"{suite_str}/{case_name}",
            require_astero_callbacks=require_astero,
        )

    # Negative control: star-mode astero handler fails strict search gate,
    # and binary handler fails star suite validation.
    ast_mod = importlib.import_module("tests.case_extras.astero_extras")
    with pytest.raises(ExtrasSignatureError, match="set_param"):
        validate_handler(
            ast_mod.SurfaceEffectsExtras(),
            expected_suite="astero",
            require_astero_callbacks=True,
        )
    bin_mod = importlib.import_module("tests.case_extras.binary_extras")
    with pytest.raises(ExtrasSuiteMismatchError, match="StarExtras"):
        validate_handler(
            bin_mod.DoubleBhBinaryExtras(),
            expected_suite="star",
        )
