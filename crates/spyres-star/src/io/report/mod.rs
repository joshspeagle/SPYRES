// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact upstream MESA `26.4.1` report scalar evaluators, sub-cell boundary
//! and burning-zone diagnostics, and fixed-width ASCII log formatters.
//!
//! Corresponds to:
//! - `math/public/math_lib_crmath.f90:146-161` (`safe_log10`, via `spyres_math::safe_log10`)
//! - `star/private/star_utils.f90:959-1229, 1328-1485, 1771-1796, 2063-2137, 2752-2774, 2890-2897, 3611-3655, 3700-3751`
//! - `star/private/mix_info.f90:428-529` (`set_cz_boundary_info`, `set_cz_bdy_mass`)
//! - `star/private/report.f90:170-375, 456-501, 573-851, 1389-1417`
//! - `star/private/hydro_rotation.f90:588-739, 789-795, 882-888`
//! - `star/private/gravity_darkening.f90:43-149`
//!   (`data/star_data/gravity_darkening_coefficients.data`, SHA-256
//!   `6c051e3f1eec1c871680a9df53b16ab7b5c40f1158432ae26b89bada255b08d5`)
//! - `star/private/history.f90:453-466, 614-905, 1155-1204, 3209-3217`

pub mod format;
pub mod log_formats;
pub mod scalars;
pub mod summaries;

pub use spyres_math::safe_log10;

pub use self::format::{
    format_mesa_dbl, format_mesa_dbl_width, format_mesa_header_str,
    format_mesa_header_str_width, format_mesa_int, format_mesa_int_width,
    header_provenance, parse_quoted_include_arg, push_mesa_6line_header,
    run_date, write_fortran_1pes_e3, write_mesa_dbl_width,
    write_mesa_int_width, write_mesa_txt_width, MESA_REF_VERSION_NUMBER,
    STAR_LOG_COL_WIDTH,
};
pub(crate) use self::scalars::lrad_div_ledd_in_range;
pub use self::scalars::{
    cached_photosphere_info, center_avg_x_by_name, center_avg_x_slot,
    center_value, center_value_by, csound_face_at, equatorial_and_polar_r_cm,
    eval_astero_report_scalars, eval_center_omega_div_omega_crit,
    eval_conv_time_scale_zone, eval_conv_time_scales, eval_csound_at,
    eval_ledd_erg_s, eval_photosphere_info, eval_surf_avg_rotation_info,
    eval_surface_w_div_w_kep, eval_upstream_omega_crit,
    get_delta_pg_bildsten2012, get_delta_pg_traditional, get_ledd,
    get_lrad_div_ledd, gravity_darkening_l_coeff, gravity_darkening_table,
    gravity_darkening_teff_coeff, iso_slot_for_chem_id, resolve_iso_slot,
    set_phot_info, set_surf_avg_rotation_info, star_avg_x_slot,
    star_surface_omega_crit, surface_avg_x_by_name, surface_avg_x_slot,
    PhotosphereInfo, SurfAvgRotationInfo,
};
pub(crate) use self::summaries::do_report_v_div_csound_with_face;
pub use self::summaries::{
    center_value_eps_burn, do_report_center_degeneracy, do_report_entropy,
    do_report_v_div_csound,
    eval_cell_entropy_kerg, eval_conv_and_mx_summary, eval_cz_bdy_dq,
    eval_epsnuc_zones, eval_epsnuc_zones_checked, eval_history_burning_regions,
    eval_history_mixing_regions, eval_shock_info, get_mixing_regions,
    set_mass_conv_core, set_mass_semiconv_core, ConvAndMixSummary, ShockInfo,
    StepReportContext,
};
