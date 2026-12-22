# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit and contract tests for the public ``spyres.extras`` API (``#2003``)."""

from __future__ import annotations

import ast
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
    hook_is_active,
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


def test_astero_extras_inherits_star_extras_and_suite_mismatch() -> None:
    """``AsteroExtras`` inherits ``StarExtras`` and keeps only astero hooks."""
    assert issubclass(AsteroExtras, StarExtras)
    own_public = {
        name
        for name, attr in vars(AsteroExtras).items()
        if not name.startswith("_") and callable(attr)
    }
    assert own_public == {
        "set_param",
        "set_constraint_value",
        "other_adipls_mode_info",
        "other_after_get_chi2",
    }
    with pytest.raises(ExtrasSuiteMismatchError, match="StarExtras"):
        validate_handler(AsteroExtras(), expected_suite="star")
    with pytest.raises(ExtrasSuiteMismatchError, match="AsteroExtras"):
        validate_handler(StarExtras(), expected_suite="astero")


def test_hook_is_active_base_override_instance_and_duck_type() -> None:
    """``hook_is_active`` matches override-or-instance vs duck-typed rules."""

    class _BareStar(StarExtras):
        pass

    class _OneStar(StarExtras):
        def other_wind(
            self,
            model: FieldReadable,
            l_surf: float,
            m_surf: float,
            r_surf: float,
            t_surf: float,
        ) -> float | None:
            del model, l_surf, m_surf, r_surf, t_surf
            return None

    class _BareBinary(BinaryExtras):
        pass

    class _BareAstero(AsteroExtras):
        pass

    class _StarModeAstero(AsteroExtras):
        def extras_check_model(self, model: FieldReadable) -> str:
            del model
            return "keep_going"

    class _Duck:
        def other_wind(self) -> None:
            return None

    bare_star = _BareStar()
    assert not hook_is_active(bare_star, "extras_controls")
    assert not hook_is_active(bare_star, "other_surface_pt")
    assert not hook_is_active(bare_star, "other_screening")
    assert not hook_is_active(bare_star, "other_kap_get")
    assert not hook_is_active(bare_star, "other_photo_read")
    assert not hook_is_active(bare_star, "wants_star_model")

    one_star = _OneStar()
    assert hook_is_active(one_star, "other_wind")
    assert not hook_is_active(one_star, "other_cgrav")

    inst_star = _BareStar()
    inst_star.other_cgrav = lambda model: None  # type: ignore[method-assign]
    assert hook_is_active(inst_star, "other_cgrav")
    assert not hook_is_active(inst_star, "other_wind")

    inst_side = _BareStar()
    inst_side.wants_star_model = True  # type: ignore[attr-defined]
    assert hook_is_active(inst_side, "wants_star_model")

    assert not hook_is_active(_BareBinary(), "finish_step")
    assert not hook_is_active(_BareBinary(), "other_wind_msun_yr")

    bare_astero = _BareAstero()
    assert not hook_is_active(bare_astero, "set_param")
    assert not hook_is_active(bare_astero, "set_constraint_value")
    assert not hook_is_active(bare_astero, "extras_check_model")
    assert not hook_is_active(bare_astero, "other_wind")

    star_mode_astero = _StarModeAstero()
    assert not hook_is_active(star_mode_astero, "set_param")
    assert hook_is_active(star_mode_astero, "extras_check_model")

    duck = _Duck()
    assert hook_is_active(duck, "other_wind")
    assert not hook_is_active(duck, "other_cgrav")


def test_spyres_py_has_no_raw_hasattr_hook_probes() -> None:
    """Every ``crates/spyres-py/src`` hook probe uses ``hook_is_active``."""
    rs_root = REPO_ROOT / "crates" / "spyres-py" / "src"
    hits: list[str] = []
    for path in sorted(rs_root.rglob("*.rs")):
        for lineno, line in enumerate(
            path.read_text(encoding="utf-8").splitlines(), start=1
        ):
            if ".hasattr(" in line:
                hits.append(f"{path.relative_to(REPO_ROOT)}:{lineno}: {line}")
    assert hits == [], "raw .hasattr( probes found:\n" + "\n".join(hits)


def _check_case_extras_inheritance(
    case_extras_dir: pathlib.Path,
) -> dict[str, int]:
    """Check every handler class under ``case_extras_dir`` inherits its base."""
    expected_by_file = {
        "binary_extras.py": "BinaryExtras",
        "astero_extras.py": "AsteroExtras",
    }
    counts: dict[str, int] = {
        "StarExtras": 0,
        "BinaryExtras": 0,
        "AsteroExtras": 0,
    }
    violations: list[str] = []
    for path in sorted(case_extras_dir.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        expected = expected_by_file.get(path.name, "StarExtras")
        classes: dict[str, list[str]] = {}
        for node in tree.body:
            if isinstance(node, ast.ClassDef) and node.name != "_EnvCell":
                classes[node.name] = [ast.unparse(base) for base in node.bases]

        def resolves_to_expected(
            cname: str,
            _classes: dict[str, list[str]] = classes,
            _expected: str = expected,
        ) -> bool:
            seen: set[str] = set()
            stack = list(_classes[cname])
            while stack:
                base = stack.pop()
                if base == _expected:
                    return True
                if base in _classes and base not in seen:
                    seen.add(base)
                    stack.extend(_classes[base])
            return False

        for cname, bases in classes.items():
            if not resolves_to_expected(cname):
                violations.append(
                    f"{path.name}:{cname} bases={bases!r} expected {expected}"
                )
            elif not cname.startswith("_"):
                counts[expected] += 1
    if violations:
        raise AssertionError(
            "case_extras handler inheritance violations:\n"
            + "\n".join(violations)
        )
    return counts


def test_case_extras_inherit_public_base_classes_with_negative_control(
    tmp_path: pathlib.Path,
) -> None:
    """Every handler in ``tests/case_extras`` inherits its public base class."""
    counts = _check_case_extras_inheritance(REPO_ROOT / "tests" / "case_extras")
    assert counts == {"StarExtras": 53, "BinaryExtras": 5, "AsteroExtras": 9}

    bad_dir = tmp_path / "bad_case_extras"
    bad_dir.mkdir()
    (bad_dir / "star_broken.py").write_text(
        "class UnmigratedStarExtras:\n    pass\n", encoding="utf-8"
    )
    with pytest.raises(AssertionError, match="UnmigratedStarExtras"):
        _check_case_extras_inheritance(bad_dir)
