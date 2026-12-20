"""Invariant tests for the Fortran extras analyzer (#1829)."""

from __future__ import annotations

import json
import os
import pathlib
import sys
import tomllib

import pytest

from spyres import cli as top_cli
from spyres.data import fetch
from spyres.migrate import (
    EXTRAS_FILES,
    SKELETON_FRACTION,
    ExtrasCaseReport,
    ExtrasFileReport,
    FieldAccessKind,
    analyze_case,
    analyze_extras_file,
    analyze_fortran_source,
    custom_routines,
    inline_fortran_includes,
    split_routines,
    store,
)
from spyres.migrate import (
    cli as migrate_cli,
)

pytestmark = pytest.mark.invariant

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
MAP_DIR = REPO_ROOT / "benchmarks" / "migration_map"
EXTRAS_TOML = (
    REPO_ROOT / "benchmarks" / "history_harness" / "extras_routines.toml"
)


def _resolve_mesa_dir() -> pathlib.Path:
    """Resolve MESA_DIR or cached mesa_test_inputs; fail loudly if absent."""
    raw = os.environ.get("MESA_DIR", "").strip()
    candidate = (
        pathlib.Path(raw).expanduser().resolve()
        if raw
        else fetch.resolve_mesa_test_inputs_dir().resolve()
    )
    marker = candidate / "star" / "work" / "src" / "run_star_extras.f90"
    assert marker.is_file(), (
        f"MESA root missing star/work/src/run_star_extras.f90: {candidate}"
    )
    return candidate


def _write_fake_mesa_tree(tmp_path: pathlib.Path) -> pathlib.Path:
    """Create a minimal synthetic MESA tree for template/case tests."""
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
      s% extras_startup => extras_startup
      s% extras_finish_step => extras_finish_step
   end subroutine extras_controls

   subroutine extras_startup(id, restart, ierr)
      integer, intent(in) :: id
      logical, intent(in) :: restart
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine extras_startup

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

    for suite in ("star", "astero", "binary"):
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


def test_split_routines_and_inline_includes(tmp_path: pathlib.Path) -> None:
    inc_dir = tmp_path / "src"
    inc_dir.mkdir()
    (inc_dir / "nested.inc").write_text(
        "s% star_age = s% star_age + 1.0d0\n",
        encoding="utf-8",
    )
    (inc_dir / "body.inc").write_text(
        "include 'nested.inc'\n",
        encoding="utf-8",
    )
    main = inc_dir / "run_star_extras.f90"
    main.write_text(
        """
module run_star_extras
contains
   pure real(dp) function helper_fn(x) result(res)
      real(dp), intent(in) :: x
      res = x * 2.0d0
   end function helper_fn

   recursive subroutine step_sub(s)
      type (star_info), pointer :: s
      include 'body.inc'
   end subroutine step_sub
end module run_star_extras
""".lstrip(),
        encoding="utf-8",
    )

    located = inline_fortran_includes(main, (inc_dir,))
    assert any(loc[0].endswith("nested.inc") and loc[1] == 1 for loc in located)
    routines = split_routines(located)
    assert tuple(routines.keys()) == ("helper_fn", "step_sub")
    assert "s% star_age = s% star_age + 1.0d0" in routines["step_sub"]

    shallow = inline_fortran_includes(main, (inc_dir,), max_depth=1)
    assert not any(loc[0].endswith("nested.inc") for loc in shallow)

    with pytest.raises(ValueError, match="no open subroutine or function"):
        split_routines("end subroutine orphan\n", "synthetic.f90")

    with pytest.raises(ValueError, match="never closed"):
        split_routines("subroutine unclosed()\n  integer :: i\n", "syn.f90")

    with pytest.raises(ValueError, match="never closed"):
        split_routines("subroutine bare_end()\n  end\n", "syn.f90")


def test_custom_routines_template_and_skeleton_rules(
    tmp_path: pathlib.Path,
) -> None:
    tmpl = """
module m
contains
   subroutine unchanged_sub(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      integer :: keep_decl
      ierr = 0
   end subroutine unchanged_sub

   subroutine drop_req_sub(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      ierr = 0
      call something_required()
   end subroutine drop_req_sub
end module m
""".lstrip()

    src_decl_only_diff = """
module m
contains
   subroutine unchanged_sub(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      real(dp) :: extra_local_decl
      ierr = 0
   end subroutine unchanged_sub

   subroutine drop_req_sub(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine drop_req_sub

   subroutine custom_helper()
      integer :: a
      a = 1
   end subroutine custom_helper
end module m
""".lstrip()

    mmap = store.load_migration_map(MAP_DIR)
    rep = analyze_fortran_source(
        src_decl_only_diff,
        template_text=tmpl,
        migration_map=mmap,
    )
    assert isinstance(rep, ExtrasFileReport)
    assert rep.template_checked is True
    assert rep.custom_routines == ("custom_helper", "drop_req_sub")

    # Skeleton fraction rule using 5 test_suite cases: lines appearing in
    # >= SKELETON_FRACTION (60%) of definitions become allowed boilerplate.
    assert 0.5 < SKELETON_FRACTION < 0.7
    skel_mesa = tmp_path / "skel_mesa"
    tmpl_empty = (
        "module run_star_extras\ncontains\nend module run_star_extras\n"
    )
    (skel_mesa / "star" / "work" / "src").mkdir(parents=True)
    (skel_mesa / "star" / "work" / "src" / "run_star_extras.f90").write_text(
        tmpl_empty, encoding="utf-8"
    )
    for idx in range(5):
        cdir = skel_mesa / "star" / "test_suite" / f"case_{idx}" / "src"
        cdir.mkdir(parents=True)
        extra = "   b = 2\n" if idx < 4 else "   y = 9\n"
        (cdir / "run_star_extras.f90").write_text(
            "module run_star_extras\ncontains\nsubroutine shared_skel()\n"
            "   a = 1\n"
            f"{extra}"
            "end subroutine shared_skel\nend module run_star_extras\n",
            encoding="utf-8",
        )
    assert (
        custom_routines(
            "star",
            skel_mesa / "star" / "test_suite" / "case_0",
            mesa_dir=skel_mesa,
        )["run_star_extras.f90"]
        == ()
    )
    assert custom_routines(
        "star",
        skel_mesa / "star" / "test_suite" / "case_4",
        mesa_dir=skel_mesa,
    )["run_star_extras.f90"] == ("shared_skel",)

    no_tmpl = analyze_fortran_source(
        "subroutine f()\n  type(star_info), pointer :: s\n"
        "  s% other_wind => my_wind\n  s% star_age = 1.0d0\nend subroutine f\n",
        migration_map=mmap,
    )
    assert no_tmpl.template_checked is False
    assert no_tmpl.custom_routines == ()
    assert [h.mesa_key for h in no_tmpl.other_hooks] == ["star:other_wind"]
    assert [f.mesa_key for f in no_tmpl.written_fields] == ["star:star_age"]

    # Unused tmp_path check satisfied when passing path object directly.
    assert (tmp_path).exists()


def test_comments_strings_continuations_and_semicolons() -> None:
    mmap = store.load_migration_map(MAP_DIR)
    src = """
module run_star_extras
   use star_def
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      character(len=128) :: msg
      ! s% other_mlt_results => fake_comment_hook
      ! s% fake_comment_field = 1.0d0
      msg = "s% fake_string_field = 2.0d0 ! not a comment"
      msg = 's% other_wind => fake_string_hook'
      if (s% star_age == 0.0d0 .and. s% star_mass /= 1.0d0) ierr = 0
      s% other_&  ! inline continuation comment
         &wind => custom_wind
      s% lxtra(1) = .true. ; s% star_mass = 2.0d0
      if (s% conv_vel(1) >= 0.0d0 .and. s% conv_vel(1) <= 1.0d5) then
         write(*,*) 'keep! s% ignored_in_write_fmt', s% star_age
      end if
   end subroutine extras_controls

   subroutine custom_wind(id, Lsurf, Msurf, Rsurf, Tsurf, X, Y, Z, w, ierr)
      integer, intent(in) :: id
      real(dp), intent(in) :: Lsurf, Msurf, Rsurf, Tsurf, X, Y, Z
      real(dp), intent(out) :: w
      integer, intent(out) :: ierr
      w = 0.0d0
      ierr = 0
   end subroutine custom_wind
end module run_star_extras
""".lstrip()

    rep = analyze_fortran_source(
        src,
        template_text="subroutine extras_controls(id, ierr)\nend subroutine\n",
        migration_map=mmap,
    )
    hook_keys = [h.mesa_key for h in rep.other_hooks]
    assert hook_keys == ["star:other_wind"]
    assert rep.other_hooks[0].target_routine == "custom_wind"
    assert rep.other_hooks[0].is_custom_target is True

    by_key = {f.mesa_key: f for f in rep.field_accesses}
    assert "star:fake_comment_field" not in by_key
    assert "star:fake_string_field" not in by_key
    assert "star:ignored_in_write_fmt" not in by_key
    assert by_key["star:star_age"].access == FieldAccessKind.READ
    assert by_key["star:star_age"].read_count == 2
    assert by_key["star:conv_vel"].access == FieldAccessKind.READ
    assert by_key["star:conv_vel"].read_count == 2
    assert by_key["star:lxtra"].access == FieldAccessKind.WRITE
    assert by_key["star:star_mass"].access == FieldAccessKind.READ_WRITE


def test_hook_assignments_other_and_lifecycle() -> None:
    mmap = store.load_migration_map(MAP_DIR)
    star_src = """
module run_star_extras
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      real(dp), pointer :: f(:,:), f1(:)
      f(1:4, 1:2) => f1(1:8)
      s% extras_startup => extras_startup
      s% extras_finish_step => my_finish_step
      s% other_wind => null()
      s% eos_rq% other_eos_component => my_eos_comp
      if (s% use_other_mlt_results) s% other_mlt_results => my_mlt
      s% other_synthetic_future_hook => my_future_hook
   end subroutine extras_controls

   subroutine extras_startup(id, restart, ierr)
      integer, intent(in) :: id
      logical, intent(in) :: restart
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine extras_startup

   integer function my_finish_step(id)
      integer, intent(in) :: id
      my_finish_step = 0
   end function my_finish_step

   subroutine my_eos_comp()
   end subroutine my_eos_comp

   subroutine my_mlt()
   end subroutine my_mlt

   subroutine my_future_hook()
   end subroutine my_future_hook
end module run_star_extras
""".lstrip()
    star_tmpl = """
module run_star_extras
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      s% extras_startup => extras_startup
   end subroutine extras_controls

   subroutine extras_startup(id, restart, ierr)
      integer, intent(in) :: id
      logical, intent(in) :: restart
      integer, intent(out) :: ierr
      ierr = 0
   end subroutine extras_startup
end module run_star_extras
""".lstrip()
    rep = analyze_fortran_source(
        star_src, template_text=star_tmpl, suite="star", migration_map=mmap
    )
    # Local array slice remap f(1:4, 1:2) => ... must not be parsed as a hook.
    assert all("f" != h.hook_name for h in rep.hook_assignments)

    other_by_key = {h.mesa_key: h for h in rep.other_hooks}
    assert set(other_by_key) == {
        "star:other_wind",
        "star:other_eos_component",
        "star:other_mlt_results",
        "star:other_synthetic_future_hook",
    }
    assert other_by_key["star:other_wind"].is_null_target is True
    assert other_by_key["star:other_wind"].mapped is True
    assert other_by_key["star:other_wind"].status != "unmapped"
    assert other_by_key["star:other_eos_component"].mapped is True
    assert other_by_key["star:other_mlt_results"].is_custom_target is True
    assert other_by_key["star:other_synthetic_future_hook"].mapped is False
    assert other_by_key["star:other_synthetic_future_hook"].status == "unmapped"

    life_by_key = {o.mesa_key: o for o in rep.lifecycle_overrides}
    assert "star:extras_startup" not in life_by_key
    assert life_by_key["star:extras_controls"].via_custom_routine is True
    assert life_by_key["star:extras_controls"].via_pointer_assignment is False
    assert life_by_key["star:extras_finish_step"].target_routine == (
        "my_finish_step"
    )
    assert life_by_key["star:extras_finish_step"].via_pointer_assignment is True
    assert life_by_key["star:extras_finish_step"].via_custom_routine is True

    # Astero suite binding via star_astero_procs + custom set_param.
    astero_src = """
module run_star_extras
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      star_astero_procs% other_adipls_mode_info => my_adipls_info
      ierr = 0
   end subroutine extras_controls

   subroutine set_param(id, name, val, ierr)
      integer, intent(in) :: id
      character(len=*), intent(in) :: name
      real(dp), intent(in) :: val
      integer, intent(out) :: ierr
      ierr = 1
   end subroutine set_param

   subroutine my_adipls_info()
   end subroutine my_adipls_info
end module run_star_extras
""".lstrip()
    astero_rep = analyze_fortran_source(
        astero_src,
        template_text="",
        suite="astero",
        migration_map=mmap,
    )
    assert [h.mesa_key for h in astero_rep.other_hooks] == [
        "astero:other_adipls_mode_info"
    ]
    assert astero_rep.other_hooks[0].mapped is True
    assert {o.mesa_key for o in astero_rep.lifecycle_overrides} >= {
        "astero:extras_controls",
        "astero:set_param",
    }


def test_field_accesses_read_write_subscripts_and_binary_aliases() -> None:
    mmap = store.load_migration_map(MAP_DIR)
    bin_src = """
module run_binary_extras
contains
   subroutine extras_binary_controls(binary_id, ierr)
      integer, intent(in) :: binary_id
      integer, intent(out) :: ierr
      type (binary_info), pointer :: bin
      type (star_info), pointer :: star
      bin% other_rlo_mdot => custom_rlo
      bin% s1% other_wind => custom_s1_wind
      star% job% new_mass = 1.4d0
      read(11, *) star% star_age
      star% xa(star% net_iso(1), 1) = 0.0d0
      do k = 1, star% nz
         if (bin% separation > 0.0d0 .and. star% xa(1, k) > 0.1d0) then
            bin% s2% lxtra(1) = .false.
         end if
      end do
      ierr = 0
   end subroutine extras_binary_controls
end module run_binary_extras
""".lstrip()

    rep = analyze_fortran_source(
        bin_src,
        file_name="run_binary_extras.f90",
        suite="binary",
        migration_map=mmap,
    )
    hooks_by_key = {h.mesa_key: h for h in rep.other_hooks}
    assert set(hooks_by_key) == {"binary:other_rlo_mdot", "star:other_wind"}

    fields = {f.mesa_key: f for f in rep.field_accesses}
    assert fields["binary:s1"].access == FieldAccessKind.READ
    assert fields["binary:s2"].access == FieldAccessKind.READ
    assert fields["binary:separation"].access == FieldAccessKind.READ
    assert fields["binary:separation"].mapped is True
    assert fields["star:net_iso"].access == FieldAccessKind.READ
    assert fields["star:net_iso"].mapped is True
    assert fields["star:nz"].access == FieldAccessKind.READ
    assert fields["star:star_age"].access == FieldAccessKind.WRITE
    assert fields["star:star_age"].mapped is True
    assert fields["star:xa"].access == FieldAccessKind.READ_WRITE
    assert fields["star:xa"].read_count == 1
    assert fields["star:xa"].write_count == 1
    assert fields["star:lxtra"].access == FieldAccessKind.WRITE
    assert fields["star_job:new_mass"].access == FieldAccessKind.WRITE
    assert fields["star_job:new_mass"].mapped is True
    assert fields["star_job:new_mass"].map_kind == "control"
    assert fields["star_job:new_mass"].field_name == "job%new_mass"
    assert fields["star_job:new_mass"].parent_field_key == "star:job"
    assert fields["star_job:new_mass"].parent_status == "ported"

    payload = rep.to_dict()
    assert json.loads(json.dumps(payload))["suite"] == "binary"
    assert {f.mesa_key for f in rep.written_fields} == {
        "star:lxtra",
        "star:star_age",
        "star:xa",
        "star_job:new_mass",
    }
    assert "binary:separation" in {f.mesa_key for f in rep.read_only_fields}
    assert "star:xa" in {f.mesa_key for f in rep.read_fields}


def test_auto_diff_component_suffixes_strip_to_parent_field() -> None:
    mmap = store.load_migration_map(MAP_DIR)
    src = """
module run_star_extras
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      real(dp) :: a, b, c, d, e
      a = s% gradT_ad(1)%d1Array(2)
      b = s% gradT_ad(1)%val
      c = s% gradT_ad(1)%d1val1
      d = s% gradT_ad(1)%d2val1_d1val2
      e = s% gradT_ad(1)%d1val1_d1Array(2)
      s% job% new_mass = 1.4d0
      ierr = 0
   end subroutine extras_controls
end module run_star_extras
""".lstrip()

    rep = analyze_fortran_source(src, suite="star", migration_map=mmap)
    fields = {f.mesa_key: f for f in rep.field_accesses}
    assert "star:gradT_ad%d1array" not in fields
    assert "star:gradT_ad%val" not in fields
    assert fields["star:gradT_ad"].mapped is True
    assert fields["star:gradT_ad"].map_kind == "field"
    assert fields["star:gradT_ad"].status == "ported"
    assert fields["star:gradT_ad"].read_count == 5
    assert fields["star_job:new_mass"].mapped is True
    assert fields["star_job:new_mass"].map_kind == "control"


def test_synthetic_case_dir_and_cli(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    mesa = _write_fake_mesa_tree(tmp_path)
    case_dir = tmp_path / "binary_case"
    src_dir = case_dir / "src"
    src_dir.mkdir(parents=True)
    (src_dir / "run_binary_extras.f90").write_text(
        """
module run_binary_extras
   use binary_def
contains
   subroutine extras_binary_controls(binary_id, ierr)
      integer, intent(in) :: binary_id
      integer, intent(out) :: ierr
      type (binary_info), pointer :: b
      b% other_rlo_mdot => my_rlo
      b% separation = 10.0d0
      ierr = 0
   end subroutine extras_binary_controls

   subroutine my_rlo()
   end subroutine my_rlo

   integer function extras_binary_finish_step(binary_id)
      integer, intent(in) :: binary_id
      extras_binary_finish_step = keep_going
   end function extras_binary_finish_step
end module run_binary_extras
""".lstrip(),
        encoding="utf-8",
    )
    (src_dir / "run_star_extras.f90").write_text(
        """
module run_star_extras
   use star_def
contains
   subroutine extras_controls(id, ierr)
      integer, intent(in) :: id
      integer, intent(out) :: ierr
      type (star_info), pointer :: s
      s% other_wind => my_wind
      if (s% star_age > 1.0d0) ierr = 0
   end subroutine extras_controls

   subroutine my_wind()
   end subroutine my_wind
end module run_star_extras
""".lstrip(),
        encoding="utf-8",
    )

    custom = custom_routines("binary", case_dir, mesa_dir=mesa)
    assert custom == {
        "run_binary_extras.f90": ("extras_binary_controls", "my_rlo"),
        "run_star_extras.f90": ("extras_controls", "my_wind"),
    }

    report = analyze_case(
        "binary", case_dir, mesa_dir=mesa, repo_root=REPO_ROOT
    )
    assert isinstance(report, ExtrasCaseReport)
    assert report.template_checked is True
    assert report.custom_routines_by_file == custom
    assert {h.mesa_key for h in report.other_hooks} == {
        "binary:other_rlo_mdot",
        "star:other_wind",
    }
    assert "binary:separation" in {f.mesa_key for f in report.written_fields}
    assert "star:star_age" in {f.mesa_key for f in report.read_only_fields}
    assert json.loads(json.dumps(report.to_dict()))["suite"] == "binary"

    # Missing template root raises when require_template=True, else succeeds.
    bad_mesa = tmp_path / "not_a_mesa_root"
    bad_mesa.mkdir()
    with pytest.raises(FileNotFoundError):
        analyze_case("binary", case_dir, mesa_dir=bad_mesa, repo_root=REPO_ROOT)

    with monkeypatch.context() as mp:
        mp.delenv("MESA_DIR", raising=False)
        mp.setattr(
            "spyres.migrate.extras_analyzer.fetch.resolve_mesa_test_inputs_dir",
            lambda: bad_mesa,
        )
        with pytest.raises(FileNotFoundError):
            analyze_case(
                "binary",
                case_dir,
                mesa_dir=None,
                repo_root=REPO_ROOT,
                require_template=True,
            )
        relaxed = analyze_case(
            "binary",
            case_dir,
            mesa_dir=None,
            repo_root=REPO_ROOT,
            require_template=False,
        )
        assert relaxed.template_checked is False
        assert relaxed.custom_routines_by_file == {
            "run_binary_extras.f90": (),
            "run_star_extras.f90": (),
        }
        assert {h.mesa_key for h in relaxed.other_hooks} == {
            "binary:other_rlo_mdot",
            "star:other_wind",
        }

    # Single-file analyzer with explicit template_text.
    file_rep = analyze_extras_file(
        src_dir / "run_star_extras.f90",
        suite="star",
        template_text=(
            mesa / "star" / "work" / "src" / "run_star_extras.f90"
        ).read_text(encoding="utf-8"),
        repo_root=REPO_ROOT,
    )
    assert file_rep.custom_routines == ("extras_controls", "my_wind")

    # CLI JSON & text summary + pure-Python (_rust=None) execution.
    monkeypatch.setitem(sys.modules, "spyres._rust", None)
    rc_json = top_cli.main(
        [
            "map",
            "analyze-extras",
            str(case_dir),
            "--suite",
            "binary",
            "--mesa-dir",
            str(mesa),
            "--repo-root",
            str(REPO_ROOT),
            "--json",
        ]
    )
    assert rc_json == 0
    parsed = json.loads(capsys.readouterr().out)
    assert parsed["custom_routines_by_file"] == {
        "run_binary_extras.f90": ["extras_binary_controls", "my_rlo"],
        "run_star_extras.f90": ["extras_controls", "my_wind"],
    }

    rc_text = migrate_cli.main(
        [
            "analyze-extras",
            str(src_dir / "run_star_extras.f90"),
            "--mesa-dir",
            str(mesa),
            "--repo-root",
            str(REPO_ROOT),
        ]
    )
    assert rc_text == 0
    out_text = capsys.readouterr().out
    assert "Extras analysis (star): run_star_extras.f90" in out_text
    assert "star:other_wind => my_wind" in out_text

    rc_missing = migrate_cli.main(
        ["analyze-extras", str(tmp_path / "does_not_exist")]
    )
    assert rc_missing == 1
    assert "ERROR:" in capsys.readouterr().err


def test_extras_routines_manifest_consistency_and_mesa_26_4_1() -> None:
    """Validate extras_routines.toml and full 106-case MESA match."""
    raw_manifest = tomllib.loads(EXTRAS_TOML.read_text(encoding="utf-8"))
    cases = raw_manifest["cases"]
    assert len(cases) == 106
    for entry in cases:
        assert entry["suite"] in EXTRAS_FILES

    mmap = store.load_migration_map(MAP_DIR)
    mesa_dir = _resolve_mesa_dir()

    mismatches: list[str] = []
    unmapped_other: list[str] = []
    unmapped_fields: list[str] = []
    by_name: dict[tuple[str, str], ExtrasCaseReport] = {}

    for entry in cases:
        suite = str(entry["suite"])
        case_name = str(entry["case"])
        case_dir = mesa_dir / suite / "test_suite" / case_name
        assert case_dir.is_dir(), f"Missing MESA case dir: {case_dir}"
        report = analyze_case(
            suite,
            case_dir,
            mesa_dir=mesa_dir,
            migration_map=mmap,
        )
        by_name[(suite, case_name)] = report

        expected_by_file: dict[str, list[str]] = {
            fname: [] for fname in report.custom_routines_by_file
        }
        for r_entry in entry["routines"]:
            expected_by_file.setdefault(str(r_entry["file"]), []).append(
                str(r_entry["name"])
            )
        expected_norm = {
            k: tuple(sorted(v)) for k, v in expected_by_file.items()
        }
        if report.custom_routines_by_file != expected_norm:
            mismatches.append(
                f"{suite}/{case_name}: got {report.custom_routines_by_file!r} "
                f"!= expected {expected_norm!r}"
            )
        for hook in report.other_hooks:
            if not hook.mapped:
                unmapped_other.append(f"{suite}/{case_name}: {hook.mesa_key}")
        for fld in report.field_accesses:
            if not fld.mapped:
                unmapped_fields.append(f"{suite}/{case_name}: {fld.mesa_key}")

    assert not mismatches, "Routine mismatches:\n" + "\n".join(mismatches)
    assert not unmapped_other, "Unmapped other_* hooks:\n" + "\n".join(
        unmapped_other
    )
    assert not unmapped_fields, "Unmapped field accesses:\n" + "\n".join(
        unmapped_fields
    )

    # Spot-check representative real MESA 26.4.1 cases.
    oph = by_name[("star", "other_physics_hooks")]
    assert "star:other_wind" in {h.mesa_key for h in oph.other_hooks}
    assert "star:other_eos_component" in {h.mesa_key for h in oph.other_hooks}

    dbh = by_name[("binary", "double_bh")]
    assert [h.mesa_key for h in dbh.other_hooks] == ["star:other_wind"]
    assert "binary:eq_initial_bh_mass" in {
        f.mesa_key for f in dbh.written_fields
    }

    relax = by_name[("star", "relax_composition_j_entropy")]
    assert "controls:initial_mass" in {f.mesa_key for f in relax.written_fields}
    assert "star:termination_code" in {f.mesa_key for f in relax.written_fields}

    astero = by_name[("astero", "astero_adipls")]
    assert {o.mesa_key for o in astero.lifecycle_overrides} >= {
        "astero:extras_after_evolve",
        "astero:extras_check_model",
        "astero:set_constraint_value",
        "astero:set_param",
    }

    make_env = by_name[("star", "make_env")]
    assert "star:gradT_ad" in {f.mesa_key for f in make_env.read_fields}
    assert all("%d1array" not in f.mesa_key for f in make_env.field_accesses)
