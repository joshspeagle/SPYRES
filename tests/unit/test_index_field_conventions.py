# SPDX-License-Identifier: GPL-3.0-or-later
"""Tests for index-valued field conventions and skeleton warnings (#2246)."""

from __future__ import annotations

import pathlib
import tomllib

from spyres.migrate import extras_skeleton

REPO_ROOT = pathlib.Path(__file__).resolve().parents[2]
STAR_FIELDS_TOML = REPO_ROOT / "benchmarks/migration_map/fields_star.toml"
BINARY_FIELDS_TOML = REPO_ROOT / "benchmarks/migration_map/fields.toml"

ZERO_BASED_STAR_ALWAYS_SLOTS = frozenset(
    {
        "star:i_lnd",
        "star:i_lnt",
        "star:i_lnr",
        "star:i_lum",
        "star:i_equl",
        "star:i_dv_dt",
        "star:i_du_dt",
        "star:i_dlnd_dt",
        "star:i_dlne_dt",
    }
)
ZERO_BASED_STAR_OPTIONAL_SLOTS = frozenset(
    {
        "star:i_alpha_rti",
        "star:i_dalpha_rti_dt",
        "star:i_w",
        "star:i_detrb_dt",
        "star:i_dj_rot_dt",
        "star:i_dlnr_dt",
        "star:i_equ_hp",
        "star:i_equ_w_div_wc",
        "star:i_hp",
        "star:i_j_rot",
        "star:i_u",
        "star:i_v",
        "star:i_w_div_wc",
    }
)
ZERO_BASED_STAR_CORES = frozenset(
    {
        "star:co_core_k",
        "star:fe_core_k",
        "star:he_core_k",
        "star:neutron_rich_core_k",
        "star:one_core_k",
    }
)
ZERO_BASED_STAR_OTHER = frozenset(
    {
        "star:conv_bdy_loc",
        "star:mix_bdy_loc",
        "star:k_const_mass",
        "star:net_iso",
    }
)
ALL_ZERO_BASED_STAR = (
    ZERO_BASED_STAR_ALWAYS_SLOTS
    | ZERO_BASED_STAR_OPTIONAL_SLOTS
    | ZERO_BASED_STAR_CORES
    | ZERO_BASED_STAR_OTHER
)

ONE_BASED_STAR = frozenset(
    {
        "star:chem_id",
        "star:dominant_iso_for_thermohaline",
        "star:mixing_region_bottom",
        "star:mixing_region_top",
        "star:k_below_const_q",
        "star:k_below_just_added",
        "star:k_for_test_cpt_absmdot_div_l",
        "star:photosphere_cell_k",
        "star:shock_k",
        "star:dx_nuc_drop_max_j",
        "star:dx_nuc_drop_max_k",
        "star:tlim_dlgl_nuc_category",
        "star:tlim_dlgl_nuc_cell",
        "star:tlim_dt_div_min_dr_div_cs_cell",
        "star:tlim_dx_cell",
        "star:tlim_dx_div_x_cell",
        "star:tlim_dx_div_x_species",
        "star:tlim_dx_species",
        "star:tlim_dxnuc_cell",
        "star:tlim_dxnuc_drop_cell",
        "star:tlim_dxnuc_drop_species",
        "star:tlim_dxnuc_species",
    }
)
ONE_BASED_BINARY = frozenset(
    {"binary:a_i", "binary:d_i", "binary:point_mass_i"}
)


def _load_rows_by_lower_name(
    path: pathlib.Path,
) -> dict[str, dict[str, object]]:
    raw = tomllib.loads(path.read_text(encoding="utf-8"))
    return {str(row["mesa_name"]).lower(): row for row in raw["rows"]}


def test_migration_map_rows_declare_index_base_and_sentinels() -> None:
    """Every listed star and binary index-valued row declares its base."""
    star_rows = _load_rows_by_lower_name(STAR_FIELDS_TOML)
    bin_rows = _load_rows_by_lower_name(BINARY_FIELDS_TOML)

    assert len(ALL_ZERO_BASED_STAR) == 31
    assert len(ONE_BASED_STAR) == 22
    assert set(extras_skeleton.ZERO_BASED_INDEX_FIELDS) == ALL_ZERO_BASED_STAR

    for key in sorted(ALL_ZERO_BASED_STAR):
        note = str(star_rows[key]["notes"])
        assert "0-based" in note, (key, note)
        assert "MESA is 1-based" in note, (key, note)
        assert "#2246" in note, (key, note)
        if key in ZERO_BASED_STAR_OPTIONAL_SLOTS | ZERO_BASED_STAR_CORES:
            assert "None" in note, (key, note)
        if key == "star:k_const_mass":
            assert "0 when unset" in note, (key, note)
        if key == "star:net_iso":
            assert "-1 when absent" in note, (key, note)

    for key in sorted(ONE_BASED_STAR):
        note = str(star_rows[key]["notes"])
        assert "1-based" in note, (key, note)
        assert "matches MESA" in note, (key, note)
        assert "0-based" not in note, (key, note)
    assert "None when uncached" in str(
        star_rows["star:photosphere_cell_k"]["notes"]
    )
    assert "0 when no shock" in str(star_rows["star:shock_k"]["notes"])

    for key in sorted(ONE_BASED_BINARY):
        note = str(bin_rows[key]["notes"])
        assert "1-based" in note, (key, note)
        assert "matches MESA" in note, (key, note)
        assert "0-based" not in note, (key, note)
    assert "0 when absent" in str(bin_rows["binary:point_mass_i"]["notes"])


def _field_rec(
    mesa_key: str,
    *,
    mapped: bool = True,
    line: int = 10,
) -> extras_skeleton.SkeletonFieldRecord:
    scope, field_name = mesa_key.split(":", 1)
    return extras_skeleton.SkeletonFieldRecord(
        mesa_key=mesa_key,
        scope=scope,
        field_name=field_name,
        access="read",
        map_kind="field",
        status="ported",
        rust_target=f"target::{field_name}" if mapped else "",
        python_name=field_name if mapped else "",
        rel_file="src/run_star_extras.f90",
        line=line,
    )


def test_skeleton_emits_warning_only_for_zero_based_index_fields() -> None:
    """Rust and Python emitters warn on 0-based fields and stay quiet else."""
    zero_mapped = (
        "star:i_lnd",
        "star:i_equL",
        "star:co_core_k",
        "star:conv_bdy_loc",
        "star:k_const_mass",
        "star:net_iso",
    )
    zero_trap = ("star:i_j_rot",)
    one_and_non_index = (
        "star:chem_id",
        "star:shock_k",
        "star:mixing_region_bottom",
        "star:k_below_const_q",
        "star:photosphere_cell_k",
        "star:Tlim_dX_cell",
        "binary:d_i",
        "binary:a_i",
        "binary:point_mass_i",
        "star:star_age",
        "star:lnd",
        "binary:separation",
    )
    fields = [
        *(
            _field_rec(k, mapped=True, line=i + 1)
            for i, k in enumerate(zero_mapped)
        ),
        *(
            _field_rec(k, mapped=False, line=50 + i)
            for i, k in enumerate(zero_trap)
        ),
        *(
            _field_rec(k, mapped=True, line=100 + i)
            for i, k in enumerate(one_and_non_index)
        ),
    ]

    rs_lines, *_ = extras_skeleton._render_rust_file_section(
        case_name="demo_idx",
        file_name="run_star_extras.f90",
        primary_scope="star",
        hooks=(),
        fields=fields,
        imports=set(),
    )
    rs_text = "\n".join(rs_lines)

    py_lines, *_ = extras_skeleton._render_python_file_section(
        case_name="demo_idx",
        file_name="run_star_extras.f90",
        primary_scope="star",
        hooks=(),
        fields=fields,
        imports=set(),
    )
    py_text = "\n".join(py_lines)

    for label, text in (("rust", rs_text), ("python", py_text)):
        for key in (*zero_mapped, *zero_trap):
            assert f"WARNING (#2246): {key} returns 0-based" in text, (
                label,
                key,
            )
        for key in one_and_non_index:
            assert f"WARNING (#2246): {key}" not in text, (label, key)


def test_generate_extras_skeleton_warns_end_to_end(
    tmp_path: pathlib.Path,
) -> None:
    """End-to-end skeleton generation warns on 0-based Fortran s% access."""
    case_dir = tmp_path / "idx_case"
    src_dir = case_dir / "src"
    src_dir.mkdir(parents=True)
    (src_dir / "run_star_extras.f90").write_text(
        """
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
      s% extras_finish_step => extras_finish_step
   end subroutine extras_controls

   integer function extras_finish_step(id)
      integer, intent(in) :: id
      type (star_info), pointer :: s
      integer :: k, idx
      call star_ptr(id, s, idx)
      k = s% co_core_k
      idx = s% i_lnd
      if (s% shock_k > 0 .and. s% star_age > 0.0d0) then
         extras_finish_step = keep_going
      else
         extras_finish_step = keep_going
      end if
   end function extras_finish_step
end module run_star_extras
""".lstrip(),
        encoding="utf-8",
    )
    res = extras_skeleton.generate_extras_skeleton(
        case_dir,
        suite="star",
        lang="both",
        out_dir=tmp_path / "out",
        require_template=False,
    )
    assert res.rust_code is not None
    assert res.python_code is not None
    for code in (res.rust_code, res.python_code):
        assert "WARNING (#2246): star:co_core_k returns 0-based" in code
        assert "WARNING (#2246): star:i_lnd returns 0-based" in code
        assert "WARNING (#2246): star:shock_k" not in code
        assert "WARNING (#2246): star:star_age" not in code
