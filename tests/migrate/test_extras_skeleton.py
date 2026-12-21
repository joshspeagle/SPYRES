# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit, CLI, trait-sync, and 106-case Python stub tests (#1830)."""

from __future__ import annotations

import ast
import importlib.util
import inspect
import json
import os
import pathlib
import re
import shutil
import subprocess
import tomllib
from types import ModuleType

import pytest

from spyres import cli as top_cli
from spyres.migrate import (
    ACCESSOR_TRACKING_ISSUE,
    MESA_HOOK_TO_TRAIT_METHOD,
    RUST_TRAIT_METHODS,
    RUST_TRAIT_SPECS,
    extras_analyzer,
    generate_extras_skeleton,
    sanitize_camel_ident,
    sanitize_snake_ident,
    store,
)
from spyres.migrate import (
    _fortran_scan as scan,
)
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR = REPO_ROOT / "benchmarks" / "migration_map"
MANIFEST_PATH = (
    REPO_ROOT / "benchmarks" / "history_harness" / "case_manifest.toml"
)
EXTRAS_ROUTINES_PATH = (
    REPO_ROOT / "benchmarks" / "history_harness" / "extras_routines.toml"
)
CASE_EXTRAS_DIR = REPO_ROOT / "tests" / "case_extras"
_NON_EXECUTED_ROLES = frozenset({"output", "restart", "inert"})


def _load_stub_module(py_path: pathlib.Path, mod_name: str) -> ModuleType:
    spec = importlib.util.spec_from_file_location(mod_name, py_path)
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _write_fake_mesa_tree(tmp_path: pathlib.Path) -> pathlib.Path:
    mesa = tmp_path / "mesa_fake"
    star_tmpl = """
module run_star_extras
   use star_lib
   use star_def
   implicit none
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      ierr = 0
      call star_ptr(id, s, ierr)
      if (ierr /= 0) return
      s% extras_finish_step => extras_finish_step
   end subroutine extras_controls

   integer function extras_finish_step(id)
      integer, intent(in) :: id
      extras_finish_step = keep_going
   end function extras_finish_step
end module run_star_extras
""".lstrip()
    bin_tmpl = """
module run_binary_extras
   use binary_def
   use binary_lib
   implicit none
contains
   subroutine extras_binary_controls(binary_id, ierr)
      integer, intent(in) :: binary_id
      integer, intent(out) :: ierr
      type (binary_info), pointer :: b
      ierr = 0
      call binary_ptr(binary_id, b, ierr)
      if (ierr /= 0) return
      b% extras_binary_finish_step => extras_binary_finish_step
   end subroutine extras_binary_controls

   integer function extras_binary_finish_step(binary_id)
      integer, intent(in) :: binary_id
      extras_binary_finish_step = keep_going
   end function extras_binary_finish_step
end module run_binary_extras
""".lstrip()
    for suite in ("star", "binary", "astero"):
        wsrc = mesa / suite / "work" / "src"
        wsrc.mkdir(parents=True, exist_ok=True)
        (wsrc / "run_star_extras.f90").write_text(star_tmpl, encoding="utf-8")
        tsrc = mesa / suite / "test_suite" / "tmpl_case" / "src"
        tsrc.mkdir(parents=True, exist_ok=True)
        (tsrc / "run_star_extras.f90").write_text(star_tmpl, encoding="utf-8")
        if suite == "binary":
            (wsrc / "run_binary_extras.f90").write_text(
                bin_tmpl, encoding="utf-8"
            )
            (tsrc / "run_binary_extras.f90").write_text(
                bin_tmpl, encoding="utf-8"
            )
    return mesa


def _normalize_rust_sig(raw: str, crate_name: str) -> str:
    text = re.sub(r"\s+", " ", raw).strip()
    text = re.sub(r"\(\s+", "(", text)
    text = re.sub(r",\s*\)", ")", text)
    text = re.sub(r"\s+\)", ")", text)
    if crate_name == "spyres_star":
        text = text.replace("crate::", "spyres_star::")
        text = text.replace("spyres_net::", "spyres_star::")
        text = text.replace("spyres_star::rsp::eos_kap::", "spyres_star::")
        text = text.replace("spyres_star::mesh::functions::", "spyres_star::")
        text = text.replace("spyres_star::mesh::support::", "spyres_star::")
        text = text.replace("&RspChemCache", "&spyres_star::RspChemCache")
    elif crate_name == "spyres_binary":
        text = text.replace("crate::", "spyres_binary::")
    elif crate_name == "spyres_astero":
        text = text.replace("crate::", "spyres_astero::")
        text = text.replace(
            "AsteroSearchControls", "spyres_astero::AsteroSearchControls"
        )
        text = text.replace(
            "spyres_star::inlist::runner::ExtrasDirective", "ExtrasDirective"
        )
    return text


def _extract_trait_method_signatures(
    rs_path: pathlib.Path, trait_name: str, crate_name: str
) -> dict[str, str]:
    text = rs_path.read_text(encoding="utf-8")
    marker = f"pub trait {trait_name}"
    start = text.index(marker)
    brace_start = text.index("{", start)
    depth = 0
    end = brace_start
    for idx in range(brace_start, len(text)):
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                end = idx
                break
    body = text[brace_start + 1 : end]
    sigs: dict[str, str] = {}
    i = 0
    lines = body.splitlines()
    while i < len(lines):
        stripped = lines[i].strip()
        if stripped.startswith("fn "):
            chunks = [stripped]
            while "{" not in chunks[-1] and not chunks[-1].endswith(";"):
                i += 1
                chunks.append(lines[i].strip())
            joined = " ".join(chunks)
            head = joined.split("{", 1)[0].split(";", 1)[0].strip()
            match = re.match(r"fn\s+([a-zA-Z0-9_]+)\s*\(", head)
            assert match is not None, head
            sigs[match.group(1)] = _normalize_rust_sig(head, crate_name)
        i += 1
    return sigs


def test_centralized_rust_trait_templates_match_crates() -> None:
    """Every signature in RUST_TRAIT_METHODS matches live Rust trait source."""
    crate_by_scope = {
        "star": "spyres_star",
        "binary": "spyres_binary",
        "astero": "spyres_astero",
    }
    extracted: dict[str, dict[str, str]] = {}
    for scope, spec in RUST_TRAIT_SPECS.items():
        rs_path = REPO_ROOT / spec.source_relpath
        assert rs_path.is_file(), rs_path
        extracted[scope] = _extract_trait_method_signatures(
            rs_path, spec.trait_name, crate_by_scope[scope]
        )

    for (scope, method_name), tmpl in RUST_TRAIT_METHODS.items():
        assert method_name == tmpl.method_name
        assert tmpl.python_return.strip(), (
            f"Empty python_return for {scope}::{method_name}"
        )
        assert method_name in extracted[scope], (
            f"Missing {scope}::{method_name} in live trait"
        )
        expected = extracted[scope][method_name]
        actual = re.sub(r"\s+", " ", tmpl.signature).strip()
        assert actual == expected, (
            f"Signature drift for {scope}::{method_name}:\n"
            f"  template: {actual}\n"
            f"  crate:    {expected}"
        )


def test_ident_sanitization_handles_digits_dots_and_keywords() -> None:
    assert sanitize_snake_ident("1.3M_ms_high_Z") == "case_1p3m_ms_high_z"
    assert sanitize_snake_ident("type") == "case_type"
    assert sanitize_camel_ident("1.4M_ms_op_mono") == "Case1p4MMsOpMono"
    assert sanitize_camel_ident("double_bh") == "DoubleBh"


def test_synthetic_star_other_unmapped_and_field_traps(
    tmp_path: pathlib.Path,
) -> None:
    mesa = _write_fake_mesa_tree(tmp_path)
    case_dir = tmp_path / "1.2m_demo"
    src_dir = case_dir / "src"
    src_dir.mkdir(parents=True)
    (src_dir / "run_star_extras.f90").write_text(
        """
module run_star_extras
   use star_def
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      s% other_wind => custom_wind
      s% other_eos_component => custom_eos_comp
      star_simplex_procs% set_my_vars => set_my_vars
      s% extras_finish_step => extras_finish_step
      ierr = 0
   end subroutine extras_controls

   subroutine custom_wind(id, Lsurf, Msurf, Rsurf, Tsurf, X, Y, Z, w, ierr)
      integer, intent(in) :: id
      real(dp), intent(in) :: Lsurf, Msurf, Rsurf, Tsurf, X, Y, Z
      real(dp), intent(out) :: w
      integer, intent(out) :: ierr
      type (star_info), pointer :: s

      ! Keep this Fortran comment verbatim
      w = 0.0d0
      if (s% star_age > 0.0d0 .and. s% id > 0) ierr = 0
   end subroutine custom_wind

   subroutine custom_eos_comp()
   end subroutine custom_eos_comp

   subroutine set_my_vars(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine set_my_vars

   integer function extras_finish_step(id)
      integer, intent(in) :: id
      extras_finish_step = keep_going
   end function extras_finish_step

   integer function how_many_extra_history_columns(id)
      integer, intent(in) :: id
      how_many_extra_history_columns = 1
   end function how_many_extra_history_columns

   subroutine data_for_extra_history_columns(id, n, names, vals, ierr)
      integer, intent(in) :: id, n
      character(len=80) :: names(n)
      real(dp) :: vals(n)
      integer, intent(out) :: ierr
      names(1) = 'custom_col'
      vals(1) = 1.0d0
      ierr = 0
   end subroutine data_for_extra_history_columns
end module run_star_extras
""".lstrip(),
        encoding="utf-8",
    )

    out_dir = tmp_path / "out_star"
    res = generate_extras_skeleton(
        case_dir,
        suite="star",
        out_dir=out_dir,
        mesa_dir=mesa,
        repo_root=REPO_ROOT,
    )
    assert res.rust_path is not None
    assert res.python_path is not None
    assert res.trait_hook_count >= 4
    assert res.inherent_hook_count == 2  # other_eos_component + set_my_vars
    assert res.mapped_rust_fields >= 1  # star:star_age
    assert res.rust_field_traps >= 1  # star:id (not_applicable, no rust_target)

    rs_text = pathlib.Path(res.rust_path).read_text(encoding="utf-8")
    assert "impl StarExtras for Case1p2mDemoStarExtras" in rs_text
    assert "fn other_wind(" in rs_text
    assert "fn extra_history_columns(" in rs_text
    assert "fn pending_star_other_eos_component(" in rs_text
    assert "fn pending_star_set_my_vars(" in rs_text
    assert "#2015" in rs_text
    assert ACCESSOR_TRACKING_ISSUE in rs_text
    assert "star:star_age" in rs_text
    assert "fn _field_star_id(&self) -> !" in rs_text
    assert "Verbatim Fortran body:" in rs_text
    assert "! Keep this Fortran comment verbatim" in rs_text
    rs_src_lines = (src_dir / "run_star_extras.f90").read_text(encoding="utf-8")
    default_locs = scan.locate_routines(rs_src_lines, "run_star_extras.f90")
    full_locs = scan.locate_routines(
        rs_src_lines,
        "run_star_extras.f90",
        include_comments_and_blanks=True,
    )
    assert all(
        "Keep this Fortran comment" not in loc[2]
        for loc in default_locs["custom_wind"]
    )
    wind_lines = [loc[1] for loc in full_locs["custom_wind"]]
    assert wind_lines == list(range(wind_lines[0], wind_lines[-1] + 1))
    for rs_line in rs_text.splitlines():
        assert rs_line == rs_line.rstrip()

    assert res.python_code is not None
    py_text = res.python_code
    assert "from typing import NoReturn" in py_text
    assert "! Keep this Fortran comment verbatim" in py_text
    assert "extra_history_columns_how_many_extra_history_columns" not in py_text
    assert "extra_history_columns_data_for_extra_history_columns" not in py_text
    assert (
        "def extra_history_columns(self, model: object)"
        " -> list[tuple[str, float]]:"
    ) in py_text
    assert "def other_wind(" in py_text
    assert ") -> float | None:" in py_text
    assert (
        "def set_my_vars(self, *args: object, **kwargs: object) -> object:"
        in py_text
    )
    assert "def _field_star_id(self) -> NoReturn:" in py_text
    for py_line in py_text.splitlines():
        assert py_line == py_line.rstrip()

    mod = _load_stub_module(pathlib.Path(res.python_path), "syn_star_extras")
    handler = mod.Case1p2mDemoStarExtras()
    f90_name = "run_star_extras.f90"
    with pytest.raises(NotImplementedError) as exc_info:
        handler.other_wind(None, 1.0, 1.0, 1.0, 5000.0)
    err_msg = str(exc_info.value)
    assert f"src/{f90_name}:" in err_msg
    assert ACCESSOR_TRACKING_ISSUE in err_msg
    with pytest.raises(NotImplementedError) as exc_hist:
        handler.extra_history_columns(None)
    hist_msg = str(exc_hist.value)
    assert "star:how_many_extra_history_columns" in hist_msg
    assert "star:data_for_extra_history_columns" in hist_msg
    assert hist_msg.count(f"src/{f90_name}:") == 2
    with pytest.raises(NotImplementedError, match=r"#2015"):
        handler.set_my_vars()
    with pytest.raises(NotImplementedError, match=r"star:id"):
        handler._field_star_id()


def test_synthetic_binary_astero_and_cli(
    tmp_path: pathlib.Path,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesa = _write_fake_mesa_tree(tmp_path)
    bin_case = tmp_path / "bin_demo"
    bsrc = bin_case / "src"
    bsrc.mkdir(parents=True)
    (bsrc / "run_binary_extras.f90").write_text(
        """
module run_binary_extras
   use binary_def
contains
   subroutine extras_binary_controls(binary_id, ierr)
      integer, intent(in) :: binary_id
      integer, intent(out) :: ierr
      type (binary_info), pointer :: b
      b% separation = 10.0d0
      if (b% binary_id > 0) ierr = 0
   end subroutine extras_binary_controls

   integer function extras_binary_finish_step(binary_id)
      integer, intent(in) :: binary_id
      extras_binary_finish_step = keep_going
   end function extras_binary_finish_step
end module run_binary_extras
""".lstrip(),
        encoding="utf-8",
    )
    out_bin = tmp_path / "out_bin"
    rc = top_cli.main(
        [
            "extras",
            "skeleton",
            str(bin_case),
            "--suite",
            "binary",
            "--mesa-dir",
            str(mesa),
            "--repo-root",
            str(REPO_ROOT),
            "--out",
            str(out_bin),
            "--json",
        ]
    )
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["suite"] == "binary"
    assert payload["rust_field_traps"] >= 1  # binary:binary_id
    rs_bin = (out_bin / "extras_skeleton.rs").read_text(encoding="utf-8")
    assert "impl BinaryExtras for BinDemoBinaryExtras" in rs_bin
    assert "fn _field_binary_binary_id(&self) -> !" in rs_bin
    assert "binary:separation" in rs_bin

    # Astero case emitting required set_constraint_value alongside set_param.
    ast_case = tmp_path / "ast_demo"
    asrc = ast_case / "src"
    asrc.mkdir(parents=True)
    (asrc / "run_star_extras.f90").write_text(
        """
module run_star_extras
contains
   subroutine set_param(id, name, val, ierr)
      integer, intent(in) :: id
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: val
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine set_param
end module run_star_extras
""".lstrip(),
        encoding="utf-8",
    )
    ast_res = generate_extras_skeleton(
        ast_case,
        suite="astero",
        lang="rust",
        out_dir=tmp_path / "out_ast",
        mesa_dir=mesa,
        repo_root=REPO_ROOT,
    )
    assert ast_res.python_path is None
    assert ast_res.rust_code is not None
    assert "impl AsteroCaseHooks for AstDemoAsteroHooks" in ast_res.rust_code
    assert "fn set_param(" in ast_res.rust_code
    assert "fn set_constraint_value(" in ast_res.rust_code

    # Zero-trap Python skeleton must omit unused NoReturn and Sequence imports,
    # and cross-scope star hooks in a binary file pair onto <Case>StarExtras.
    assert ast_res.python_code is None
    ast_py = generate_extras_skeleton(
        ast_case,
        suite="astero",
        lang="python",
        out_dir=tmp_path / "out_ast_py",
        mesa_dir=mesa,
        repo_root=REPO_ROOT,
    )
    assert ast_py.python_code is not None
    assert "from typing import NoReturn" not in ast_py.python_code
    assert "from collections.abc import Sequence" not in ast_py.python_code
    assert "-> dict[str, object] | None:" in ast_py.python_code
    assert "-> float | str:" in ast_py.python_code

    xscope_case = tmp_path / "bin_xscope"
    xsrc = xscope_case / "src"
    xsrc.mkdir(parents=True)
    (xsrc / "run_binary_extras.f90").write_text(
        """
module run_binary_extras
   use binary_def
   use star_def
contains
   subroutine extras_binary_controls(binary_id, ierr)
      integer, intent(in) :: binary_id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      s% other_wind => my_star_wind
      ierr = 0
   end subroutine extras_binary_controls

   subroutine my_star_wind(id, Lsurf, Msurf, Rsurf, Tsurf, X, Y, Z, w, ierr)
      integer, intent(in) :: id
      real(dp), intent(in) :: Lsurf, Msurf, Rsurf, Tsurf, X, Y, Z
      real(dp), intent(out) :: w
      integer, intent(out) :: ierr
      w = 0.0d0
      ierr = 0
   end subroutine my_star_wind
end module run_binary_extras
""".lstrip(),
        encoding="utf-8",
    )
    xres = generate_extras_skeleton(
        xscope_case,
        suite="binary",
        lang="python",
        out_dir=tmp_path / "out_xscope",
        mesa_dir=mesa,
        repo_root=REPO_ROOT,
    )
    assert xres.python_code is not None
    assert "class BinXscopeBinaryExtras:" in xres.python_code
    assert "class BinXscopeStarExtras:" in xres.python_code
    assert "def other_wind(" in xres.python_code

    rc_bad = top_cli.main(["extras", "skeleton", str(tmp_path / "missing")])
    assert rc_bad == 1
    assert "ERROR:" in capsys.readouterr().err


def test_all_106_manifest_python_stubs_import_and_raise(
    tmp_path: pathlib.Path,
) -> None:
    """Import all 106 generated Python stubs when MESA test inputs exist."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return
    cases = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 106
    mmap = store.load_migration_map(MAP_DIR)

    paired_dup_re = re.compile(
        r"^(?:extra_(?:binary_)?(?:history|profile)_(?:columns|header_items)"
        r"|other_mesh_functions_handle)_(?:how_many|data_for|other_mesh)"
    )
    invoked_hooks = 0
    saw_comment_line = False
    for idx, entry in enumerate(cases):
        suite = str(entry["suite"])
        case_name = str(entry["case"])
        case_dir = mesa_dir / suite / "test_suite" / case_name
        out_dir = tmp_path / f"{suite}_{case_name}"
        res = generate_extras_skeleton(
            case_dir,
            suite=suite,
            lang="python",
            out_dir=out_dir,
            mesa_dir=mesa_dir,
            migration_map=mmap,
        )
        assert res.python_path is not None
        assert res.python_code is not None
        for py_line in res.python_code.splitlines():
            assert py_line == py_line.rstrip(), (
                f"Trailing whitespace in {suite}/{case_name}: {py_line!r}"
            )
            if " | !" in py_line:
                saw_comment_line = True
        tree = ast.parse(res.python_code)
        imported_noreturn = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "typing"
            and any(a.name == "NoReturn" for a in n.names)
            for n in tree.body
        )
        imported_sequence = any(
            isinstance(n, ast.ImportFrom)
            and n.module == "collections.abc"
            and any(a.name == "Sequence" for a in n.names)
            for n in tree.body
        )
        assert imported_noreturn == (res.python_field_traps > 0), (
            f"Unused/missing NoReturn import in {suite}/{case_name}"
        )
        uses_sequence = (
            "-> dict[str, float] | Sequence[float]" in res.python_code
        )
        assert imported_sequence == uses_sequence, (
            f"Unused/missing Sequence import in {suite}/{case_name}"
        )
        py_path = pathlib.Path(res.python_path)
        mod = _load_stub_module(py_path, f"xt2_stub_{idx}")
        classes = [
            obj
            for obj in vars(mod).values()
            if isinstance(obj, type) and obj.__module__ == mod.__name__
        ]
        assert classes, f"No handler class emitted for {suite}/{case_name}"
        expected_returns = {
            name: tmpl.python_return
            for (_sc, name), tmpl in RUST_TRAIT_METHODS.items()
        }
        for cls in classes:
            inst = cls()
            cls_ret_by_name: dict[str, str] = {}
            for cls_node in ast.walk(tree):
                if (
                    isinstance(cls_node, ast.ClassDef)
                    and cls_node.name == cls.__name__
                ):
                    for item in cls_node.body:
                        if (
                            isinstance(item, ast.FunctionDef)
                            and item.returns is not None
                        ):
                            cls_ret_by_name[item.name] = ast.unparse(
                                item.returns
                            )
            for attr, val in vars(cls).items():
                if attr.startswith("__") or not callable(val):
                    continue
                assert paired_dup_re.match(attr) is None, (
                    f"Unpaired duplicate method {attr} in {suite}/{case_name}"
                )
                ret_ann = cls_ret_by_name[attr]
                if attr.startswith("_field_"):
                    assert ret_ann == "NoReturn", (
                        f"{suite}/{case_name}.{attr} returned {ret_ann}"
                    )
                    with pytest.raises(NotImplementedError) as exc_f:
                        getattr(inst, attr)()
                    assert ".f90:" in str(exc_f.value) or ".inc:" in str(
                        exc_f.value
                    )
                else:
                    if attr in expected_returns:
                        valid_rets = {
                            t.python_return
                            for (_sc, mname), t in RUST_TRAIT_METHODS.items()
                            if mname == attr
                        }
                        assert ret_ann in valid_rets, (
                            f"{suite}/{case_name}.{attr}: {ret_ann}"
                            f" not in {valid_rets}"
                        )
                    else:
                        assert ret_ann == "object", (
                            f"{suite}/{case_name}.{attr}: expected object,"
                            f" got {ret_ann}"
                        )
                    sig = inspect.signature(val)
                    params = [
                        p
                        for p in list(sig.parameters.values())[1:]
                        if p.kind
                        in (
                            inspect.Parameter.POSITIONAL_ONLY,
                            inspect.Parameter.POSITIONAL_OR_KEYWORD,
                        )
                    ]
                    with pytest.raises(NotImplementedError) as exc_h:
                        getattr(inst, attr)(*([None] * len(params)))
                    err_h = str(exc_h.value)
                    assert (
                        ".f90:" in err_h
                        or ".inc:" in err_h
                        or (
                            err_h.startswith("Implement required ")
                            and "for src/" in err_h
                        )
                    ), err_h
                    invoked_hooks += 1
    assert invoked_hooks > 0
    assert saw_comment_line


def _resolve_optional_mesa_dir() -> pathlib.Path | None:
    env_dir = os.environ.get("MESA_DIR")
    if env_dir:
        cand = pathlib.Path(env_dir)
        if (cand / "star" / "test_suite").is_dir():
            return cand
    cached = pathlib.Path.home() / ".cache" / "spyres" / "mesa_test_inputs"
    if (cached / "star" / "test_suite").is_dir():
        return cached
    return None


def _write_all_hooks_synth_fortran(
    case_dir: pathlib.Path,
    scope: str,
    file_name: str,
) -> list[str]:
    """Write a synthetic Fortran extras file binding every mapped hook."""
    src_dir = case_dir / "src"
    src_dir.mkdir(parents=True, exist_ok=True)
    keys = sorted(
        mkey
        for mkey, (sc, _method) in MESA_HOOK_TO_TRAIT_METHOD.items()
        if sc == scope
    )
    bare_names = [k.split(":", 1)[1] for k in keys]
    if scope == "binary":
        lines = [
            "module run_binary_extras",
            "   use binary_def",
            "contains",
            "   subroutine extras_binary_controls(binary_id, ierr)",
            "      integer, intent(in) :: binary_id",
            "      integer, intent(out) :: ierr",
            "      type (binary_info), pointer :: b",
        ]
        for bn in bare_names:
            lines.append(f"      b% {bn} => {bn}")
        lines.extend(
            ["      ierr = 0", "   end subroutine extras_binary_controls"]
        )
        for bn in bare_names:
            lines.extend([f"   subroutine {bn}()", f"   end subroutine {bn}"])
        lines.append("end module run_binary_extras")
    else:
        ctrl_name = "extras_controls"
        lines = [
            "module run_star_extras",
            "   use star_def",
            "contains",
            f"   subroutine {ctrl_name}(id, ierr)",
            "      integer, intent(in) :: id",
            "      integer, intent(out) :: ierr",
            "      type (star_info), pointer :: s",
        ]
        for bn in bare_names:
            if bn == ctrl_name:
                continue
            prefix = (
                "star_astero_procs% "
                if scope == "astero"
                and bn
                in (
                    "set_param",
                    "set_constraint_value",
                )
                else "s% "
            )
            lines.append(f"      {prefix}{bn} => {bn}")
        lines.extend(["      ierr = 0", f"   end subroutine {ctrl_name}"])
        for bn in bare_names:
            if bn == ctrl_name:
                continue
            lines.extend([f"   subroutine {bn}()", f"   end subroutine {bn}"])
        lines.append("end module run_star_extras")
    (src_dir / file_name).write_text("\n".join(lines) + "\n", encoding="utf-8")
    return sorted({MESA_HOOK_TO_TRAIT_METHOD[k][1] for k in keys})


def test_generated_rust_skeletons_compile_for_all_suites(
    tmp_path: pathlib.Path,
) -> None:
    """Compile synthetic all-method and real manifest Rust extras skeletons."""
    mesa_fake = _write_fake_mesa_tree(tmp_path)
    mmap = store.load_migration_map(MAP_DIR)

    crate_dir = tmp_path / "rust_skeleton_check"
    src_dir = crate_dir / "src"
    src_dir.mkdir(parents=True)
    shutil.copy2(REPO_ROOT / "Cargo.lock", crate_dir / "Cargo.lock")
    crates = REPO_ROOT / "crates"
    (crate_dir / "Cargo.toml").write_text(
        "\n".join(
            [
                "[workspace]",
                "",
                "[package]",
                'name = "spyres-xt2-skeleton-check"',
                'version = "0.1.0"',
                'edition = "2021"',
                "",
                "[dependencies]",
                "spyres-star = "
                f'{{ path = "{(crates / "spyres-star").as_posix()}" }}',
                "spyres-binary = "
                f'{{ path = "{(crates / "spyres-binary").as_posix()}" }}',
                "spyres-astero = "
                f'{{ path = "{(crates / "spyres-astero").as_posix()}" }}',
                "",
            ]
        ),
        encoding="utf-8",
    )

    mod_names: list[str] = []
    covered: set[tuple[str, str]] = set()
    synth_specs = (
        ("star", "syn_all_star", "run_star_extras.f90"),
        ("binary", "syn_all_binary", "run_binary_extras.f90"),
        ("astero", "syn_all_astero", "run_star_extras.f90"),
    )
    for scope, mod_name, fname in synth_specs:
        case_dir = tmp_path / mod_name
        expected_methods = _write_all_hooks_synth_fortran(
            case_dir, scope, fname
        )
        res = generate_extras_skeleton(
            case_dir,
            suite=scope,
            lang="rust",
            out_dir=tmp_path / f"out_{mod_name}",
            mesa_dir=mesa_fake,
            migration_map=mmap,
        )
        assert res.rust_code is not None
        for method_name in expected_methods:
            assert f"fn {method_name}(" in res.rust_code, (
                f"Expected fn {method_name}( in {mod_name}"
            )
            covered.add((scope, method_name))
        (src_dir / f"{mod_name}.rs").write_text(res.rust_code, encoding="utf-8")
        mod_names.append(mod_name)

    # binary::other_wind_msun_yr has no MESA hook key; compile it directly from
    # RUST_TRAIT_METHODS so every single registry entry is checked by rustc.
    wind_tmpl = RUST_TRAIT_METHODS[("binary", "other_wind_msun_yr")]
    wind_imports = "\n".join(
        sorted({"use spyres_binary::BinaryExtras;", *wind_tmpl.extra_imports})
    )
    (src_dir / "syn_binary_wind.rs").write_text(
        "\n".join(
            [
                wind_imports,
                "",
                "#[derive(Debug, Default, Clone, Copy)]",
                "pub struct SynthBinaryWind;",
                "",
                "impl BinaryExtras for SynthBinaryWind {",
                "    #[allow(unused_variables)]",
                f"    {wind_tmpl.signature} {{",
                '        todo!("Check binary::other_wind_msun_yr signature")',
                "    }",
                "}",
                "",
            ]
        ),
        encoding="utf-8",
    )
    mod_names.append("syn_binary_wind")
    covered.add(("binary", "other_wind_msun_yr"))
    assert covered == set(RUST_TRAIT_METHODS.keys())

    require_mesa = (
        os.environ.get("CI") == "true"
        or os.environ.get("SPYRES_REQUIRE_MESA_SKELETON_COMPILE") == "1"
    )
    mesa_dir = _resolve_optional_mesa_dir()
    if require_mesa:
        assert mesa_dir is not None, (
            "MESA test inputs are required when CI=true or "
            "SPYRES_REQUIRE_MESA_SKELETON_COMPILE=1"
        )
    if mesa_dir is not None:
        manifest_cases = {
            (str(e["suite"]), str(e["case"]))
            for e in tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))[
                "cases"
            ]
        }
        real_cases = (
            ("star", "ppisn"),
            ("binary", "double_bh"),
            ("astero", "astero_gyre"),
        )
        for suite, case_name in real_cases:
            assert (suite, case_name) in manifest_cases
            case_dir = mesa_dir / suite / "test_suite" / case_name
            assert case_dir.is_dir(), case_dir
            res = generate_extras_skeleton(
                case_dir,
                suite=suite,
                lang="rust",
                out_dir=tmp_path / f"out_real_{suite}_{case_name}",
                mesa_dir=mesa_dir,
                migration_map=mmap,
            )
            assert res.rust_code is not None
            mod_name = f"real_{suite}_{sanitize_snake_ident(case_name)}"
            (src_dir / f"{mod_name}.rs").write_text(
                res.rust_code, encoding="utf-8"
            )
            mod_names.append(mod_name)

    lib_lines = ["#![deny(warnings)]", ""]
    lib_lines.extend(f"pub mod {m};" for m in mod_names)
    (src_dir / "lib.rs").write_text(
        "\n".join(lib_lines) + "\n", encoding="utf-8"
    )

    env = dict(os.environ)
    env.setdefault("CARGO_TARGET_DIR", str(REPO_ROOT / "target"))
    proc = subprocess.run(
        [
            "cargo",
            "check",
            "--lib",
            "--offline",
            "--manifest-path",
            str(crate_dir / "Cargo.toml"),
        ],
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert proc.returncode == 0, (
        f"cargo check failed (exit {proc.returncode}):\n"
        f"--- stdout ---\n{proc.stdout}\n--- stderr ---\n{proc.stderr}"
    )


def _extract_case_extras_upstream_maps() -> dict[str, dict[str, str]]:
    """Parse ``upstream_routines`` dicts in ``tests/case_extras`` via AST."""
    raw_maps: dict[str, dict[str, str]] = {}
    bases_by_cls: dict[str, list[str]] = {}
    for py_path in sorted(CASE_EXTRAS_DIR.glob("*.py")):
        if py_path.name in ("__init__.py", "routine_diff.py", "_helpers.py"):
            continue
        tree = ast.parse(py_path.read_text(encoding="utf-8"))
        for node in tree.body:
            if not isinstance(node, ast.ClassDef):
                continue
            up_map: dict[str, str] = {}
            for item in node.body:
                val: ast.expr | None = None
                if (
                    isinstance(item, ast.AnnAssign)
                    and isinstance(item.target, ast.Name)
                    and item.target.id == "upstream_routines"
                ):
                    val = item.value
                elif isinstance(item, ast.Assign) and any(
                    isinstance(t, ast.Name) and t.id == "upstream_routines"
                    for t in item.targets
                ):
                    val = item.value
                if isinstance(val, ast.Dict):
                    for k, v in zip(val.keys, val.values, strict=True):
                        if (
                            isinstance(k, ast.Constant)
                            and isinstance(k.value, str)
                            and isinstance(v, ast.Constant)
                            and isinstance(v.value, str)
                        ):
                            up_map[k.value.lower()] = v.value
            raw_maps[node.name] = up_map
            bases_by_cls[node.name] = [ast.unparse(b) for b in node.bases]
    for _ in range(3):
        for cls_name, bases in bases_by_cls.items():
            for base in bases:
                if base in raw_maps:
                    for rk, rv in raw_maps[base].items():
                        raw_maps[cls_name].setdefault(rk, rv)
    return raw_maps


def _parse_skeleton_symbols(
    rs_code: str, py_code: str
) -> tuple[
    set[str],
    set[str],
    set[tuple[str, str]],
    set[tuple[str, str]],
    set[str],
    set[str],
]:
    """Extract hook keys, upstream pairs, and field keys from both outputs."""
    upstream_re = re.compile(r"Upstream:\s+\S+:\d+-\d+\s+\((\S+)\s+->\s+(\S+),")
    field_ref_re = re.compile(r"\s*(?://|#)\s{3}(\S+)\s+\((?:read|write)")
    rs_hooks: set[str] = set()
    rs_upstream: set[tuple[str, str]] = set()
    rs_fields: set[str] = set()
    for ln in rs_code.splitlines():
        m_port = re.search(r'todo!\("Port (.+?) from ', ln)
        if m_port is not None:
            rs_hooks.update(m_port.group(1).split(", "))
        m_trap = re.search(r'todo!\("No Rust accessor for ([^ ]+) at ', ln)
        if m_trap is not None:
            rs_fields.add(m_trap.group(1))
        m_ref = field_ref_re.match(ln)
        if m_ref is not None:
            rs_fields.add(m_ref.group(1))
        m_up = upstream_re.search(ln)
        if m_up is not None:
            rs_upstream.add(
                (m_up.group(1).split(":", 1)[-1].lower(), m_up.group(2).lower())
            )

    py_hooks: set[str] = set()
    py_upstream: set[tuple[str, str]] = set()
    py_fields: set[str] = set()
    py_tree = ast.parse(py_code)
    for node in ast.walk(py_tree):
        if not isinstance(node, ast.ClassDef):
            continue
        for item in node.body:
            if not isinstance(item, ast.FunctionDef) or not item.body:
                continue
            stmt_src = ast.unparse(item.body[0])
            if item.name.startswith("_field_"):
                m_pt = re.search(
                    r"No Python accessor for ([^ ]+) at ", stmt_src
                )
                if m_pt is not None:
                    py_fields.add(m_pt.group(1))
            else:
                m_ph = re.search(r"Port (.+?) from ", stmt_src)
                if m_ph is not None:
                    py_hooks.update(m_ph.group(1).split(", "))
    for ln in py_code.splitlines():
        m_ref = field_ref_re.match(ln)
        if m_ref is not None:
            py_fields.add(m_ref.group(1))
        m_up = upstream_re.search(ln)
        if m_up is not None:
            py_upstream.add(
                (m_up.group(1).split(":", 1)[-1].lower(), m_up.group(2).lower())
            )
    return rs_hooks, py_hooks, rs_upstream, py_upstream, rs_fields, py_fields


def test_all_106_manifest_skeletons_cover_extras_routines_and_handlers() -> (
    None
):
    """All 106 skeletons match analyzer, extras_routines.toml, and handlers."""
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return
    cases = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["cases"]
    routines_rows = tomllib.loads(
        EXTRAS_ROUTINES_PATH.read_text(encoding="utf-8")
    )["cases"]
    assert len(cases) == 106
    assert len(routines_rows) == 106
    routines_by_case = {
        (str(row["suite"]), str(row["case"])): row for row in routines_rows
    }
    handler_maps = _extract_case_extras_upstream_maps()
    mmap = store.load_migration_map(MAP_DIR)

    emitted_hooks = 0
    emitted_fields = 0
    handlers_checked = 0
    mismatches: list[str] = []

    for entry in cases:
        suite = str(entry["suite"])
        case_name = str(entry["case"])
        label = f"{suite}/{case_name}"
        case_dir = mesa_dir / suite / "test_suite" / case_name
        rt_row = routines_by_case[(suite, case_name)]
        toml_routines = rt_row["routines"]
        toml_names = {str(r["name"]).lower() for r in toml_routines}
        handler_name = str(rt_row["handler"])

        rep = extras_analyzer.analyze_case(
            suite, case_dir, mesa_dir=mesa_dir, migration_map=mmap
        )
        res = generate_extras_skeleton(
            case_dir,
            suite=suite,
            lang="both",
            write_files=False,
            mesa_dir=mesa_dir,
            migration_map=mmap,
        )
        assert res.rust_code is not None and res.python_code is not None
        (
            rs_hooks,
            py_hooks,
            rs_upstream,
            py_upstream,
            rs_fields,
            py_fields,
        ) = _parse_skeleton_symbols(res.rust_code, res.python_code)

        an_hooks = {h.mesa_key for h in rep.other_hooks} | {
            o.mesa_key for o in rep.lifecycle_overrides
        }
        an_fields = {fld.mesa_key for fld in rep.field_accesses}
        bound_names = {
            h.mesa_key.split(":", 1)[-1].lower() for h in rep.other_hooks
        } | {h.target_routine.lower() for h in rep.other_hooks}
        bound_names |= {
            o.mesa_key.split(":", 1)[-1].lower()
            for o in rep.lifecycle_overrides
        } | {o.target_routine.lower() for o in rep.lifecycle_overrides}

        if rs_hooks != py_hooks or rs_hooks != an_hooks:
            mismatches.append(
                f"{label}: hooks rs={sorted(rs_hooks)} py={sorted(py_hooks)}"
                f" an={sorted(an_hooks)}"
            )
        if rs_upstream != py_upstream:
            mismatches.append(
                f"{label}: upstream rs={sorted(rs_upstream)}"
                f" py={sorted(py_upstream)}"
            )
        if rs_fields != py_fields or rs_fields != an_fields:
            mismatches.append(
                f"{label}: fields rs={sorted(rs_fields)} py={sorted(py_fields)}"
                f" an={sorted(an_fields)}"
            )

        emitted_names = {h for h, _t in rs_upstream} | {
            t for _h, t in rs_upstream
        }
        for hk, tgt in sorted(rs_upstream):
            if hk not in toml_names and tgt not in toml_names:
                mismatches.append(
                    f"{label}: spurious hook {hk} -> {tgt} absent from"
                    " extras_routines.toml"
                )
        for rr in toml_routines:
            rname = str(rr["name"]).lower()
            if rname not in emitted_names and rname in bound_names:
                mismatches.append(
                    f"{label}: bound routine {rname} missing from skeleton"
                )

        if handler_name != "-":
            assert handler_name in handler_maps, (
                f"{label}: handler {handler_name} not found in"
                " tests/case_extras"
            )
            handlers_checked += 1
            up_map = handler_maps[handler_name]
            for rr in toml_routines:
                rname = str(rr["name"]).lower()
                role = str(rr["role"])
                if role in _NON_EXECUTED_ROLES:
                    continue
                if rname in up_map and rname in bound_names:
                    if rname not in emitted_names:
                        mismatches.append(
                            f"{label}: handler role {rname}->{role} missing"
                        )

        emitted_hooks += len(rs_hooks)
        emitted_fields += len(rs_fields)

    assert not mismatches, "\n".join(mismatches)
    assert emitted_hooks > 0
    assert emitted_fields > 0
    expected_non_default = sum(
        1 for row in routines_rows if str(row["handler"]) != "-"
    )
    assert expected_non_default > 0
    assert handlers_checked == expected_non_default


def test_all_106_manifest_skeletons_cover_raw_sb_field_tokens() -> None:
    """Every s%/b% field token in extras + src/*.inc appears in both stubs.

    Cross-directory ``<MESA_DIR>/<suite>/job/*.inc`` includes (such as
    ``gyre_in_mesa_extras_finish_step.inc``) and sibling ``src/*.f90`` driver
    files (such as ``simplex_solar_calibration``) stay outside ``EXTRAS_FILES``
    and local ``src/`` include resolution pending a coupled follow-up with
    ``extras_routines.toml``.
    """
    mesa_dir = gap_markers.require_mesa_test_inputs_dir()
    if mesa_dir is None:
        return
    cases = tomllib.loads(MANIFEST_PATH.read_text(encoding="utf-8"))["cases"]
    assert len(cases) == 106
    mmap = store.load_migration_map(MAP_DIR)
    hook_names = {
        e.mesa_name.split(":", 1)[-1].lower()
        for e in mmap.entries
        if e.kind.value == "hook"
    }
    sb_re = re.compile(
        r"\b([sb])\s*%\s*"
        r"(?:(?:eos_rq|job|kap_rq|pg)\s*%\s*)?"
        r"([A-Za-z_][A-Za-z0-9_]*)",
        re.I,
    )
    missing: list[str] = []

    for entry in cases:
        suite = str(entry["suite"])
        case_name = str(entry["case"])
        label = f"{suite}/{case_name}"
        case_dir = mesa_dir / suite / "test_suite" / case_name
        res = generate_extras_skeleton(
            case_dir,
            suite=suite,
            lang="both",
            write_files=False,
            mesa_dir=mesa_dir,
            migration_map=mmap,
        )
        assert res.rust_code is not None and res.python_code is not None
        _rh, _ph, _ru, _pu, rs_fields, py_fields = _parse_skeleton_symbols(
            res.rust_code, res.python_code
        )
        rs_bare: set[str] = set()
        py_bare: set[str] = set()
        for fkey in rs_fields:
            bare = fkey.split(":", 1)[-1].lower()
            rs_bare.add(bare)
            rs_bare.add(bare.split("%", 1)[0])
        for fkey in py_fields:
            bare = fkey.split(":", 1)[-1].lower()
            py_bare.add(bare)
            py_bare.add(bare.split("%", 1)[0])

        for fname in extras_analyzer.EXTRAS_FILES[suite]:
            fpath = case_dir / "src" / fname
            if not fpath.is_file():
                continue
            located = scan.inline_includes(fpath, (case_dir / "src",))
            for src_f, lno, raw in located:
                code = scan.strip_fortran_comments(raw, blank_strings=True)
                for match in sb_re.finditer(code):
                    root = match.group(1).lower()
                    name = match.group(2).lower()
                    if name in hook_names:
                        continue
                    if (
                        root == "b"
                        and name in extras_analyzer.BINARY_STAR_ALIAS_FIELDS
                    ):
                        continue
                    if re.search(
                        rf"{re.escape(match.group(0))}\s*(?:\([^)]*\))?\s*=>",
                        code,
                    ):
                        continue
                    if name not in rs_bare or name not in py_bare:
                        missing.append(
                            f"{label} {pathlib.Path(src_f).name}:{lno} "
                            f"{root}% {name} "
                            f"(rs={name in rs_bare}, py={name in py_bare})"
                        )

    assert not missing, "\n".join(missing)
