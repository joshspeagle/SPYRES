# SPDX-License-Identifier: GPL-3.0-or-later
"""Unit, CLI, trait-sync, and 106-case Python stub tests (#1830)."""

from __future__ import annotations

import importlib.util
import inspect
import json
import pathlib
import re
import tomllib
from types import ModuleType

import pytest

from spyres import cli as top_cli
from spyres.migrate import (
    ACCESSOR_TRACKING_ISSUE,
    RUST_TRAIT_METHODS,
    RUST_TRAIT_SPECS,
    generate_extras_skeleton,
    sanitize_camel_ident,
    sanitize_snake_ident,
    store,
)
from spyres.testing.harness import gap_markers

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR = REPO_ROOT / "benchmarks" / "migration_map"
MANIFEST_PATH = (
    REPO_ROOT / "benchmarks" / "history_harness" / "case_manifest.toml"
)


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

    mod = _load_stub_module(pathlib.Path(res.python_path), "syn_star_extras")
    handler = mod.Case1p2mDemoStarExtras()
    f90_name = "run_star_extras.f90"
    with pytest.raises(NotImplementedError) as exc_info:
        handler.other_wind(None, 1.0, 1.0, 1.0, 5000.0)
    err_msg = str(exc_info.value)
    assert f"src/{f90_name}:" in err_msg
    assert ACCESSOR_TRACKING_ISSUE in err_msg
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

    invoked_hooks = 0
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
        py_path = pathlib.Path(res.python_path)
        mod = _load_stub_module(py_path, f"xt2_stub_{idx}")
        classes = [
            obj
            for obj in vars(mod).values()
            if isinstance(obj, type) and obj.__module__ == mod.__name__
        ]
        assert classes, f"No handler class emitted for {suite}/{case_name}"
        for cls in classes:
            inst = cls()
            for attr, val in vars(cls).items():
                if attr.startswith("__") or not callable(val):
                    continue
                if attr.startswith("_field_"):
                    with pytest.raises(NotImplementedError) as exc_f:
                        getattr(inst, attr)()
                    assert ".f90:" in str(exc_f.value) or ".inc:" in str(
                        exc_f.value
                    )
                else:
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
                    assert ".f90:" in str(exc_h.value) or ".inc:" in str(
                        exc_h.value
                    )
                    invoked_hooks += 1
    assert invoked_hooks > 0
