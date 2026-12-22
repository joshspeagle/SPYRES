# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and contract tests for the public ``spyres.extras`` API (``#2003``)."""

from __future__ import annotations

import pathlib
import sys
import tomllib

import pytest

import spyres
from spyres.extras import (
    HOOK_REGISTRY,
    SUITE_BASE_CLASSES,
    AsteroExtras,
    BinaryExtras,
    ExtrasError,
    ExtrasFactoryError,
    ExtrasImportError,
    ExtrasSignatureError,
    ExtrasSpecError,
    ExtrasSuiteMismatchError,
    FieldReadable,
    StarExtras,
    load_handler,
    parse_handler_spec,
    validate_handler,
)

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
HOOKS_TOML = REPO_ROOT / "benchmarks" / "migration_map" / "hooks.toml"


class _FakeFieldView:
    """Minimal read-only view implementing ``FieldReadable``."""

    def __init__(self, fields: dict[str, object]) -> None:
        self._fields = fields

    def get(self, name: str) -> object:
        if name not in self._fields:
            raise KeyError(name)
        return self._fields[name]


class _ValidAstero(AsteroExtras):
    """Minimal concrete ``AsteroExtras`` implementing required callbacks."""

    def set_param(
        self, model: FieldReadable, name: str, val: float
    ) -> dict[str, object] | None:
        del model
        return {name: val}

    def set_constraint_value(
        self, model: FieldReadable, name: str
    ) -> float | str:
        val = model.get(name)
        assert isinstance(val, float)
        return val


def test_top_level_lazy_export_and_field_protocol() -> None:
    """``spyres.extras`` is lazily exported and ``FieldReadable`` matches."""
    assert "extras" in spyres.__all__
    assert spyres.extras.StarExtras is StarExtras
    assert spyres.extras.BinaryExtras is BinaryExtras
    assert spyres.extras.AsteroExtras is AsteroExtras
    assert SUITE_BASE_CLASSES == {
        "star": StarExtras,
        "binary": BinaryExtras,
        "astero": AsteroExtras,
    }
    view = _FakeFieldView({"teff": 5772.0})
    assert isinstance(view, FieldReadable)
    assert view.get("teff") == 5772.0
    assert not isinstance(object(), FieldReadable)


def test_suite_base_class_defaults_and_required_astero_callbacks() -> None:
    """Default hooks return stock no-ops; required astero hooks raise."""
    star = StarExtras()
    binary = BinaryExtras()
    astero = AsteroExtras()
    view = _FakeFieldView({"teff": 5772.0})

    assert star.extras_controls(view) is None
    assert star.extras_startup(view, False) is None
    assert star.extras_start_step(view) is None
    assert star.extras_check_model(view) is None
    assert star.extras_finish_step(view) is None
    star.extras_after_evolve(view)
    assert star.extra_history_columns(view) == []
    assert star.extra_history_header_items(view) is None
    assert star.extra_profile_columns(view) is None
    assert star.extra_profile_header_items(view) is None
    assert star.other_remove_surface(view) == 0
    assert star.other_rate_get(1, "r_pp", 1.5e7, 2.0) == 2.0

    assert binary.extras_binary_controls(view) is None
    assert binary.extras_binary_startup(view, True) is None
    assert binary.extras_binary_start_step(view) is None
    assert binary.check_model(view) is None
    assert binary.finish_step(view) is None
    binary.extras_binary_after_evolve(view)
    assert binary.extra_binary_history_columns(view) == []
    assert binary.extra_binary_history_header_items(view) == []
    assert (
        binary.other_wind_msun_yr(view, 1, False, 1.0, 1.0, 1.0, 5772.0) is None
    )

    assert astero.extras_controls(view) is None
    assert astero.extras_after_evolve(view) is None
    assert astero.extra_history_columns(view) == []
    with pytest.raises(NotImplementedError, match="set_param"):
        astero.set_param(view, "initial_mass", 1.0)
    with pytest.raises(NotImplementedError, match="set_constraint_value"):
        astero.set_constraint_value(view, "teff")

    concrete = _ValidAstero()
    assert concrete.set_param(view, "initial_mass", 1.0) == {
        "initial_mass": 1.0
    }
    assert concrete.set_constraint_value(view, "teff") == 5772.0


def test_hook_registry_aligns_with_all_implemented_hooks_toml_rows() -> None:
    """``HOOK_REGISTRY`` matches all 133 implemented ``hooks.toml`` rows."""
    raw = tomllib.loads(HOOKS_TOML.read_text(encoding="utf-8"))
    rows: list[dict[str, object]] = raw["rows"]
    implemented = {
        str(row["mesa_name"]): row
        for row in rows
        if row.get("status") in ("ported", "partial", "inert_unless_enabled")
    }
    assert len(implemented) == 133
    assert set(HOOK_REGISTRY.keys()) == set(implemented.keys())

    internal_count = 0
    suite_methods: dict[str, set[str]] = {
        "star": set(),
        "binary": set(),
        "astero": set(),
    }
    for mesa_name, (target, method_name) in HOOK_REGISTRY.items():
        row = implemented[mesa_name]
        existing_py = str(row.get("python_name", ""))
        if target == "internal":
            assert method_name == ""
            assert existing_py == ""
            internal_count += 1
            continue
        assert method_name, f"missing method name for {mesa_name}"
        base_cls = SUITE_BASE_CLASSES[target]
        assert hasattr(base_cls, method_name), (
            f"{base_cls.__name__} missing {method_name} for {mesa_name}"
        )
        assert callable(getattr(base_cls, method_name))
        suite_methods[target].add(method_name)
        assert existing_py == method_name, (
            f"{mesa_name}: hooks.toml python_name {existing_py!r} != "
            f"HOOK_REGISTRY {method_name!r}"
        )

    for row in rows:
        mesa_name = str(row["mesa_name"])
        if mesa_name not in implemented:
            assert str(row.get("python_name", "")) == "", (
                f"{mesa_name}: non-implemented hook row must have empty "
                f"python_name"
            )

    assert internal_count == 7
    assert len(suite_methods["star"]) == 70
    assert len(suite_methods["binary"]) == 33
    assert len(suite_methods["astero"]) == 11
    assert hasattr(BinaryExtras, "other_wind_msun_yr")


def _write_temp_pkg(
    tmp_path: pathlib.Path, pkg_name: str, module_body: str
) -> pathlib.Path:
    pkg_dir = tmp_path / pkg_name
    pkg_dir.mkdir()
    (pkg_dir / "__init__.py").write_text("", encoding="utf-8")
    (pkg_dir / "handlers.py").write_text(module_body, encoding="utf-8")
    return tmp_path


def test_load_handler_success_modes_and_sys_path_restoration(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``load_handler`` accepts classes, factories, renamed args, defaults."""
    pkg = "spyres_tmp_extras_ok"
    _write_temp_pkg(
        tmp_path,
        pkg,
        """
from spyres.extras import AsteroExtras, BinaryExtras, StarExtras


class CustomStar(StarExtras):
    def extras_startup(self, s, restart, tag="default"):
        del s, restart
        return {"tag": tag}


class CustomBinary(BinaryExtras):
    def check_model(self, b):
        del b
        return "keep_going"


class CustomAstero(AsteroExtras):
    def set_param(self, s, name, val):
        del s
        return {name: val}

    def set_constraint_value(self, s, name):
        del s
        return name


def make_star():
    return CustomStar()
""",
    )
    monkeypatch.delitem(sys.modules, pkg, raising=False)
    monkeypatch.delitem(sys.modules, f"{pkg}.handlers", raising=False)
    before_path = list(sys.path)

    h_cls = load_handler(
        f"{pkg}.handlers:CustomStar",
        expected_suite="star",
        search_paths=[tmp_path],
    )
    assert isinstance(h_cls, StarExtras)
    assert h_cls.extras_startup(_FakeFieldView({}), False) == {"tag": "default"}
    assert list(sys.path) == before_path

    h_fn = load_handler(f"{pkg}.handlers:make_star", search_paths=[tmp_path])
    assert isinstance(h_fn, StarExtras)

    h_bin = load_handler(
        f"{pkg}.handlers:CustomBinary",
        expected_suite="binary",
        search_paths=[tmp_path],
    )
    assert isinstance(h_bin, BinaryExtras)

    h_ast = load_handler(
        f"{pkg}.handlers:CustomAstero",
        expected_suite="astero",
        search_paths=[tmp_path],
    )
    assert isinstance(h_ast, AsteroExtras)
    assert list(sys.path) == before_path


@pytest.mark.parametrize(
    "bad_spec",
    [
        "",
        "   ",
        "no_colon_here",
        "a:b:c",
        " pkg.mod:factory",
        "pkg.mod:factory ",
        ":factory",
        "pkg.mod:",
        "123bad.mod:factory",
        "pkg.mod:123bad",
        "pkg..mod:factory",
    ],
)
def test_parse_handler_spec_rejects_malformed_specs(bad_spec: str) -> None:
    """Malformed ``pkg.mod:factory`` strings raise ``ExtrasSpecError``."""
    with pytest.raises(ExtrasSpecError):
        parse_handler_spec(bad_spec)


def test_load_handler_reports_import_and_factory_failures(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Unimportable modules, missing attrs, non-callables, bad types fail."""
    with pytest.raises(ExtrasImportError, match="no_such_spyres_extras_pkg"):
        load_handler("no_such_spyres_extras_pkg.mod:factory")

    pkg = "spyres_tmp_extras_err"
    _write_temp_pkg(
        tmp_path,
        pkg,
        """
NOT_CALLABLE = 42


def boom():
    raise RuntimeError("factory exploded")


def wrong_type():
    return {"not": "a handler"}
""",
    )
    monkeypatch.delitem(sys.modules, pkg, raising=False)
    monkeypatch.delitem(sys.modules, f"{pkg}.handlers", raising=False)

    with pytest.raises(ExtrasFactoryError, match="missing 'absent'"):
        load_handler(
            f"{pkg}.handlers:absent",
            search_paths=[tmp_path],
        )
    with pytest.raises(ExtrasFactoryError, match="not callable"):
        load_handler(
            f"{pkg}.handlers:NOT_CALLABLE",
            search_paths=[tmp_path],
        )
    with pytest.raises(ExtrasFactoryError, match="RuntimeError"):
        load_handler(
            f"{pkg}.handlers:boom",
            search_paths=[tmp_path],
        )
    with pytest.raises(ExtrasFactoryError, match="dict"):
        load_handler(
            f"{pkg}.handlers:wrong_type",
            search_paths=[tmp_path],
        )

    broken_pkg = "spyres_tmp_extras_transitive"
    _write_temp_pkg(
        tmp_path,
        broken_pkg,
        "import definitely_missing_dep_for_x5p\n",
    )
    monkeypatch.delitem(sys.modules, broken_pkg, raising=False)
    monkeypatch.delitem(sys.modules, f"{broken_pkg}.handlers", raising=False)
    with pytest.raises(
        ExtrasImportError, match="definitely_missing_dep_for_x5p"
    ):
        load_handler(
            f"{broken_pkg}.handlers:make",
            search_paths=[tmp_path],
        )


def test_validate_handler_rejects_suite_mismatch_and_unknown_suite() -> None:
    """Wrong suite base class and unknown ``expected_suite`` fail loudly."""
    with pytest.raises(ExtrasSuiteMismatchError, match="BinaryExtras"):
        validate_handler(StarExtras(), expected_suite="binary")
    with pytest.raises(ExtrasSpecError, match="unknown expected_suite"):
        validate_handler(
            StarExtras(),
            expected_suite="galaxy",  # type: ignore[arg-type]
        )


def test_validate_handler_rejects_bad_signatures_and_missing_astero() -> None:
    """Mismatched arity, extra required args, keyword-only, non-callable."""

    class _WrongArity(StarExtras):
        def extras_startup(self, model: FieldReadable) -> None:  # type: ignore[override]
            del model

    with pytest.raises(ExtrasSignatureError, match="extras_startup"):
        validate_handler(_WrongArity(), expected_suite="star")

    class _ExtraRequiredParam(StarExtras):
        def extras_controls(  # type: ignore[override]
            self, model: FieldReadable, extra: int
        ) -> None:
            del model, extra

    with pytest.raises(ExtrasSignatureError, match="extras_controls"):
        validate_handler(_ExtraRequiredParam(), expected_suite="star")

    class _BadKeywordOnly(StarExtras):
        def extras_controls(self, *, model: FieldReadable) -> None:  # type: ignore[override]
            del model

    with pytest.raises(ExtrasSignatureError, match="extras_controls"):
        validate_handler(_BadKeywordOnly(), expected_suite="star")

    class _NonCallableOverride(StarExtras):
        extras_controls = "oops"  # type: ignore[assignment]

    with pytest.raises(ExtrasSignatureError, match="must be callable"):
        validate_handler(_NonCallableOverride(), expected_suite="star")

    class _MissingAsteroCallback(AsteroExtras):
        def set_param(
            self, model: FieldReadable, name: str, val: float
        ) -> None:
            del model, name, val

    with pytest.raises(ExtrasSignatureError, match="set_constraint_value"):
        validate_handler(_MissingAsteroCallback(), expected_suite="astero")

    # Explicit opt-out skips required astero check when inspecting drafts.
    assert (
        validate_handler(
            _MissingAsteroCallback(),
            expected_suite="astero",
            require_astero_callbacks=False,
        )
        is not None
    )


def test_negative_control_broken_handler_fails_loader_gate(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Negative control: deliberately broken handler raises ``ExtrasError``."""
    pkg = "spyres_tmp_extras_neg"
    _write_temp_pkg(
        tmp_path,
        pkg,
        """
from spyres.extras import StarExtras


class BrokenStar(StarExtras):
    def other_rate_get(self, ir):
        return ir
""",
    )
    monkeypatch.delitem(sys.modules, pkg, raising=False)
    monkeypatch.delitem(sys.modules, f"{pkg}.handlers", raising=False)

    with pytest.raises(ExtrasError) as exc_info:
        load_handler(
            f"{pkg}.handlers:BrokenStar",
            expected_suite="star",
            search_paths=[tmp_path],
        )
    assert isinstance(exc_info.value, ExtrasSignatureError)
    assert "other_rate_get" in str(exc_info.value)
