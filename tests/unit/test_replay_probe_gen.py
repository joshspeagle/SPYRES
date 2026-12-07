# SPDX-License-Identifier: GPL-3.0-or-later
"""Replay probe generator on a synthetic MESA-shaped source tree.

``benchmarks/fortran_mesa/replay/probe_gen.py`` reads MESA Fortran and emits
``probes.toml`` entries. These tests build a two-package tree in a temporary
directory (a ``kern`` library routine and ``star/private`` callers), so they
run without a MESA checkout: argument classification, unsupported kinds,
call-site selection, and that the emitted entry patches the caller files
through ``replay_patch.py`` exactly as declared.
"""

from __future__ import annotations

import importlib.util
import pathlib
import sys
from types import ModuleType
from typing import Any

# Synthetic caller paths, kept out of literal "file:line" form so the
# upstream citation checker does not read them as MESA citations.
_CALLER_A = "star/private/caller_a.f90"
_CALLER_B = "star/private/caller_b.f90"

REPLAY = (
    pathlib.Path(__file__).resolve().parents[2]
    / "benchmarks"
    / "fortran_mesa"
    / "replay"
)


def _load(name: str) -> ModuleType:
    if str(REPLAY) not in sys.path:
        sys.path.insert(0, str(REPLAY))
    spec = importlib.util.spec_from_file_location(name, REPLAY / f"{name}.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    sys.modules[name] = mod
    spec.loader.exec_module(mod)
    return mod


fi = _load("fortran_index")
rp = _load("replay_patch")
pg = _load("probe_gen")

KERN = """\
module kern_lib
   use const_def, only: dp
   implicit none
contains
   subroutine kern_eval(x, v, n, w, opt, name, f, ierr)
      integer, intent(in) :: n
      real(dp), intent(in) :: x, v(n)
      real(dp), intent(in) :: w(:,:)
      logical, intent(in) :: opt
      character(len=*), intent(in) :: name
      real(dp), intent(out) :: f
      integer, intent(out) :: ierr
      f = x + v(1) + w(1,1)
      ierr = 0
   end subroutine kern_eval

   real(dp) function kern_fn(a, b) result(y)
      real(dp), intent(in) :: a, b
      y = a*b
   end function kern_fn

   subroutine kern_bad(s, q, acc)
      type (star_info), pointer :: s
      real(dp), intent(inout) :: q
      real(dp), intent(in), optional :: acc
      q = q + 1
   end subroutine kern_bad
end module kern_lib
"""

CALLER = """\
module caller_a
   use star_private_def
   use kern_lib, only: kern_eval, kern_fn
   implicit none
contains
   subroutine do_cell(s, k, ierr)
      type (star_info), pointer :: s
      integer, intent(in) :: k
      integer, intent(out) :: ierr
      real(dp) :: f, g
      call kern_eval(s% x(k), s% v(:,k), s% n, s% w(:,:,k), .true., &
         'abc', f, ierr)
      g = kern_fn(s% x(k), 2d0)
      s% y(k) = 1d0 + kern_fn(f, g)
      if (g > 0) s% z(k) = kern_fn(g, g)
   end subroutine do_cell
end module caller_a
"""

CALLER_B = """\
module caller_b
   use star_private_def
   use kern_lib, only: kern_eval
   implicit none
contains
   subroutine whole(s, ierr)
      type (star_info), pointer :: s
      integer, intent(out) :: ierr
      real(dp) :: f
      call kern_eval(s% x(1), s% v(:,1), s% n, s% w(:,:,1), .false., &
         'xyz', f, ierr)
   end subroutine whole

   subroutine no_star(x, ierr)
      real(dp), intent(in) :: x
      integer, intent(out) :: ierr
      real(dp) :: f, v(1), w(1,1)
      call kern_eval(x, v, 1, w, .false., 'q', f, ierr)
   end subroutine no_star
end module caller_b
"""


def _tree(tmp_path: pathlib.Path) -> pathlib.Path:
    (tmp_path / "kern" / "public").mkdir(parents=True)
    (tmp_path / "star" / "private").mkdir(parents=True)
    (tmp_path / "kern" / "public" / "kern_lib.f90").write_text(KERN)
    (tmp_path / "star" / "private" / "caller_a.f90").write_text(CALLER)
    (tmp_path / "star" / "private" / "caller_b.f90").write_text(CALLER_B)
    return tmp_path


def _index(tmp_path: pathlib.Path) -> Any:
    return fi.TreeIndex(_tree(tmp_path), ["kern", "star"])


def test_dummy_arguments_map_to_schema_types_and_explicit_shapes(
    tmp_path: pathlib.Path,
) -> None:
    idx = _index(tmp_path)
    fam = pg.build_family(idx, idx.find("kern_eval"), "KEVAL")
    kinds = {a.name: (a.field_type, a.decl_type, a.dims) for a in fam.args}
    assert kinds == {
        "x": ("r", "r", None),
        "v": ("v", "v", "n"),
        "n": ("i", "i", None),
        "w": ("v", "m2", None),
        "opt": ("l", "l", None),
        "name": ("s", "s", None),
        "f": ("r", "r", None),
        "ierr": ("i", "i", None),
    }
    assert pg.schema_fields(fam) == [
        ("x", "r"),
        ("v", "v"),
        ("n", "i"),
        ("w", "v"),
        ("opt", "l"),
        ("name", "s"),
        ("out_f", "r"),
        ("out_ierr", "i"),
    ]


def test_unsupported_kinds_are_reported_not_dropped(
    tmp_path: pathlib.Path,
) -> None:
    idx = _index(tmp_path)
    fam = pg.build_family(idx, idx.find("kern_bad"), "KBAD")
    reasons = {a.name: a.unsupported for a in fam.unsupported}
    assert reasons == {
        "s": "star_info (s): reads star state",
        "q": "intent(inout): wrapper records post-call value only",
        "acc": "optional dummy",
    }
    assert not pg.buildable(fam)


def test_sites_need_a_star_pointer_and_span_files(
    tmp_path: pathlib.Path,
) -> None:
    idx = _index(tmp_path)
    fam = pg.build_family(idx, idx.find("kern_eval"), "KEVAL")
    status = {r.where.split(" ")[0]: r.status for r in fam.site_reports}
    assert status == {
        f"{_CALLER_A}:11": "instrumented",
        f"{_CALLER_B}:10": "instrumented",
        f"{_CALLER_B}:18": ("no star_info pointer `s` in caller scope"),
    }
    assert fam.file_spec == "caller_a.f90"
    assert fam.extra_end_anchors == {"caller_b.f90": "end module caller_b\n"}
    # caller_b has no integer ``k``: its site records zone 0.
    assert fam.k_expr == "{k}"


def test_emitted_entry_patches_every_site_with_its_own_writer(
    tmp_path: pathlib.Path,
) -> None:
    idx = _index(tmp_path)
    fam = pg.build_family(idx, idx.find("kern_eval"), "KEVAL")
    entry = pg.render_entry(fam)
    manifest = pg.manifest_from_entry(entry, REPLAY / "probes.toml")
    probe = manifest.by_family("KEVAL")
    assert probe.fortran is not None
    # ``n`` clashes with the writer's buffer index and is renamed.
    assert probe.fortran.extra_dims == {"v": "fm_n"}
    root = tmp_path / "star" / "private"
    out_a = rp.patch_file_for_probes(
        "caller_a.f90", (root / "caller_a.f90").read_text(), [probe], manifest
    )
    out_b = rp.patch_file_for_probes(
        "caller_b.f90", (root / "caller_b.f90").read_text(), [probe], manifest
    )
    assert "call fm_replay_keval(s, k, 1, s% x(k)" in out_a
    assert "subroutine fm_replay_keval(" in out_a
    assert "real(dp), intent(in) :: v(fm_n)" in out_a
    assert "call fm_replay_keval_caller_b(s, 0, 2, s% x(1)" in out_b
    assert "subroutine fm_replay_keval_caller_b(" in out_b
    # The upstream call is kept verbatim ahead of the record.
    assert out_a.count("call kern_eval(s% x(k)") == 1


def test_function_sites_record_after_or_reevaluate_before(
    tmp_path: pathlib.Path,
) -> None:
    idx = _index(tmp_path)
    fam = pg.build_family(idx, idx.find("kern_fn"), "KFN")
    status = [(r.where.split(" ")[0], r.status) for r in fam.site_reports]
    assert status == [
        (f"{_CALLER_A}:13", "instrumented"),
        (f"{_CALLER_A}:14", "instrumented"),
        (
            f"{_CALLER_A}:15",
            "function reference in a conditional or block statement",
        ),
    ]
    entry = pg.render_entry(fam)
    manifest = pg.manifest_from_entry(entry, REPLAY / "probes.toml")
    probe = manifest.by_family("KFN")
    root = tmp_path / "star" / "private"
    out = rp.patch_file_for_probes(
        "caller_a.f90", (root / "caller_a.f90").read_text(), [probe], manifest
    )
    lines = out.splitlines()
    after = lines.index("      g = kern_fn(s% x(k), 2d0)")
    assert lines[after + 1] == (
        "      call fm_replay_kfn(s, k, 1, s% x(k), 2d0, g)"
    )
    before = lines.index("      s% y(k) = 1d0 + kern_fn(f, g)")
    assert lines[before - 1] == (
        "      call fm_replay_kfn(s, k, 2, f, g, kern_fn(f, g))"
    )


def test_star_utils_dependency_added_for_new_writer_hosts() -> None:
    depend = (
        "star_utils.o star_utils.mod : star_utils.f90 alpha.mod \n"
        "beta.o beta.mod : beta.f90 const_def.mod \n"
    )
    out = rp.add_star_utils_dependency(depend, ["beta"])
    assert out.splitlines()[1] == (
        "beta.o beta.mod : beta.f90 const_def.mod star_utils.mod "
    )
    try:
        rp.add_star_utils_dependency(depend, ["alpha"])
    except ValueError as err:
        assert "circular" in str(err)
    else:
        raise AssertionError("a writer in a star_utils dependency passed")


def test_config_emission_is_keyed_by_star_id() -> None:
    manifest = rp.load_manifest(REPLAY / "probes.toml", {"KAP", "KAP_EC"})
    for fam in ("KAP", "KAP_EC"):
        probe = manifest.by_family(fam)
        sub = rp.render_subroutine(probe, manifest, include_use_common=True)
        sub_lines = sub.splitlines()
        assert (
            "      logical, save :: config_written(16) = .false." in sub_lines
        )
        u_idx = sub_lines.index("      if (u /= 0) then")
        assert (
            sub_lines[u_idx + 1]
            == "         if (.not. config_written(s% id)) then"
        )
        assert (
            sub_lines[u_idx + 2] == "            config_written(s% id) = .true."
        )
        assert not any(
            len(ln) > 132
            for ln in sub_lines
            if "call fm_kv_" in ln or "config_written" in ln
        )
