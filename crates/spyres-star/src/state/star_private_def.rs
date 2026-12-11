// SPDX-License-Identifier: GPL-3.0-or-later
//! Static descriptor tables and data initialization from
//! `star/private/star_private_def.f90` (`star_private_def_init` and
//! `stardata_init`).

use std::path::Path;

use crate::controls::{StarControls, StarError};
use spyres_chem::NuclideCatalog;
use spyres_eos::EosConfig;
use spyres_kap::KapConfig;

/// Number of 1st-order AD slots (`auto_diff_star_num_vars`, `star_data/public/star_data_def.inc:288`).
pub const AUTO_DIFF_STAR_NUM_VARS: usize = 33;

/// Number of termination codes (`num_termination_codes`, `star_data/public/star_data_def.inc:249`).
pub const NUM_TERMINATION_CODES: usize = 133;

/// Number of timestep limiter slots (`numTlim`, `star_data/public/star_data_def.inc:97`).
pub const NUM_TLIM: usize = 58;

/// Number of step result reasons (`num_reasons`, `star_data/public/star_data_def.inc:331`).
pub const NUM_RESULT_REASONS: usize = 17;

/// 1-based upstream AD partial names (`star/private/star_private_def.f90:48-81`).
pub const AUTO_DIFF_STAR_D1_NAMES: [&str; 33] = [
    "i_lnd_m1",
    "i_lnd_00",
    "i_lnd_p1",
    "i_lnT_m1",
    "i_lnT_00",
    "i_lnT_p1",
    "i_w_m1",
    "i_w_00",
    "i_w_p1",
    "i_lnR_m1",
    "i_lnR_00",
    "i_lnR_p1",
    "i_v_m1",
    "i_v_00",
    "i_v_p1",
    "i_L_m1",
    "i_L_00",
    "i_L_p1",
    "i_Hp_m1",
    "i_Hp_00",
    "i_Hp_p1",
    "i_w_div_wc_m1",
    "i_w_div_wc_00",
    "i_w_div_wc_p1",
    "i_jrot_m1",
    "i_jrot_00",
    "i_jrot_p1",
    "i_xtra1_m1",
    "i_xtra1_00",
    "i_xtra1_p1",
    "i_xtra2_m1",
    "i_xtra2_00",
    "i_xtra2_p1",
];

/// 1-based upstream termination code strings (`star/private/star_private_def.f90:83-191`).
pub const TERMINATION_CODE_STR: [&str; 133] = [
    "max_age",
    "max_omega_div_omega_crit",
    "peak_burn_vconv_div_cs_limit",
    "max_model_number",
    "eta_center_limit",
    "log_center_temp_upper_limit",
    "log_center_temp_lower_limit",
    "log_center_density_lower_limit",
    "log_center_density_upper_limit",
    "gamma_center_limit",
    "log_max_temp_upper_limit",
    "log_max_temp_lower_limit",
    "HB_limit",
    "star_mass_min_limit",
    "star_mass_max_limit",
    "remnant_mass_min_limit",
    "ejecta_mass_max_limit",
    "star_species_mass_min_limit",
    "star_species_mass_max_limit",
    "xmstar_min_limit",
    "xmstar_max_limit",
    "envelope_mass_limit",
    "envelope_fraction_left_limit",
    "he_core_mass_limit",
    "co_core_mass_limit",
    "one_core_mass_limit",
    "fe_core_mass_limit",
    "neutron_rich_core_mass_limit",
    "he_layer_mass_lower_limit",
    "abs_diff_lg_LH_lg_Ls_limit",
    "Teff_lower_limit",
    "Teff_upper_limit",
    "delta_nu_lower_limit",
    "delta_nu_upper_limit",
    "delta_Pg_lower_limit",
    "delta_Pg_upper_limit",
    "shock_mass_upper_limit",
    "photosphere_m_sub_M_center_limit",
    "photosphere_m_lower_limit",
    "photosphere_m_upper_limit",
    "photosphere_r_lower_limit",
    "photosphere_r_upper_limit",
    "log_Teff_lower_limit",
    "log_Teff_upper_limit",
    "log_Tsurf_lower_limit",
    "log_Tsurf_upper_limit",
    "log_Rsurf_lower_limit",
    "log_Rsurf_upper_limit",
    "log_Psurf_lower_limit",
    "log_Psurf_upper_limit",
    "log_Dsurf_lower_limit",
    "log_Dsurf_upper_limit",
    "log_L_lower_limit",
    "log_L_upper_limit",
    "log_g_lower_limit",
    "log_g_upper_limit",
    "power_nuc_burn_upper_limit",
    "power_h_burn_upper_limit",
    "power_he_burn_upper_limit",
    "power_z_burn_upper_limit",
    "power_nuc_burn_lower_limit",
    "power_h_burn_lower_limit",
    "power_he_burn_lower_limit",
    "power_z_burn_lower_limit",
    "center_R_lower_limit",
    "center_Ye_lower_limit",
    "fe_core_infall_limit",
    "non_fe_core_infall_limit",
    "non_fe_core_rebound_limit",
    "v_div_csound_max_limit",
    "v_div_csound_surf_limit",
    "gamma1_limit",
    "Pgas_div_P_limit",
    "Lnuc_div_L_lower_limit",
    "Lnuc_div_L_upper_limit",
    "v_surf_div_v_kh_lower_limit",
    "v_surf_div_v_kh_upper_limit",
    "v_surf_div_v_esc_limit",
    "v_surf_kms_limit",
    "Lnuc_div_L_zams_limit",
    "phase_PreMS",
    "phase_ZAMS",
    "phase_IAMS",
    "phase_TAMS",
    "phase_He_Burn",
    "phase_ZACHeB",
    "phase_TACHeB",
    "phase_TP_AGB",
    "phase_C_Burn",
    "phase_Ne_Burn",
    "phase_O_Burn",
    "phase_Si_Burn",
    "phase_WDCS",
    "xa_central_lower_limit",
    "xa_central_upper_limit",
    "xa_surface_lower_limit",
    "xa_surface_upper_limit",
    "xa_average_lower_limit",
    "xa_average_upper_limit",
    "surface_accel_div_grav_limit",
    "adjust_mesh_failed",
    "dt_is_zero",
    "min_timestep_limit",
    "failed_prepare_for_new_try",
    "negative_total_angular_momentum",
    "max_number_retries",
    "redo_limit",
    "solve_burn",
    "solve_hydro",
    "solve_mix",
    "solve_omega_mix",
    "timestep_controller",
    "relax_finished_okay",
    "cumulative extra heating",
    "delta total energy",
    "reached max explicit hydro nsteps",
    "center_entropy_upper_limit",
    "center_entropy_lower_limit",
    "max_entropy_upper_limit",
    "max_entropy_lower_limit",
    "reached max number of periods",
    "exceeded max abs rel_run_E_err",
    "extras_check_model",
    "extras_finish_step",
    "customize by setting termination_code_str(t_xtra1)",
    "customize by setting termination_code_str(t_xtra2)",
    "customize by setting termination_code_str(t_xtra3)",
    "customize by setting termination_code_str(t_xtra4)",
    "customize by setting termination_code_str(t_xtra5)",
    "customize by setting termination_code_str(t_xtra6)",
    "customize by setting termination_code_str(t_xtra7)",
    "customize by setting termination_code_str(t_xtra8)",
    "customize by setting termination_code_str(t_xtra9)",
];

/// 1-based upstream timestep limiter labels (`star/private/star_private_def.f90:206-268`), preserving upstream `Tlim_lg_XSi_cntr` / `Tlim_XH_cntr` assignment order (#617).
pub const DT_WHY_STR: [&str; 58] = [
    "varcontrol",
    "max increase",
    "max decrease",
    "solver",
    "burn steps",
    "diff steps",
    "dX",
    "dX/X",
    "dL/L",
    "lgP",
    "lgRho",
    "lgE",
    "lgT",
    "lgR",
    "Lnuc_cat",
    "Lnuc_H",
    "Lnuc_He",
    "Lnuc_z",
    "Lnuc",
    "lgTeff",
    "lgRho_cntr",
    "lgP_cntr",
    "lgT_cntr",
    "lgT_max",
    "lgT_max_hi_T",
    "lg_XH_cntr",
    "delta_mstar",
    "dt_collapse",
    "min_dr_div_cs",
    "lgL",
    "force_dt",
    "max_dt",
    "hold",
    "dX_div_X_cntr",
    "lg_XHe_cntr",
    "lg_XC_cntr",
    "lg_XSi_cntr",
    "XH_cntr",
    "XHe_cntr",
    "XC_cntr",
    "XNe_cntr",
    "XO_cntr",
    "XSi_cntr",
    "dX_nuc",
    "neg_mass_frac",
    "bad_X_sum",
    "lgL_power_phot",
    "delta_HR",
    "log_eps_nuc",
    "diff iters",
    "delta mdot",
    "adjust_J_q",
    "highT del Ye",
    "rel_E_err",
    "retry",
    "binary",
    "error_other",
    "other_limit",
];

/// 1-based upstream result-reason labels (`star_data/public/star_data_def.f90:134-152`).
pub const RESULT_REASON_STR: [&str; 17] = [
    "normal",
    "dt_is_zero",
    "nonzero_ierr",
    "hydro_failed",
    "do_burn_failed",
    "element_diffusion_failed",
    "too_many_steps_for_burn",
    "too_many_steps_for_diffusion",
    "too_many_steps_for_hydro",
    "adjust_mesh_failed",
    "adjust_mass_failed",
    "core_dump_model_number",
    "cannot find acceptable model",
    "variable_change_limits",
    "explicit_hydro_failed",
    "abs_rel_run_E_err",
    "forced_stop",
];

/// Initialized descriptor tables built by [`star_private_def_init`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StarPrivateDefTables {
    /// First-order AD partial names (`1..=AUTO_DIFF_STAR_NUM_VARS`).
    pub auto_diff_star_d1_names: Vec<String>,
    /// Termination code labels (`1..=NUM_TERMINATION_CODES`).
    pub termination_code_str: Vec<String>,
    /// Timestep limiter labels (`1..=NUM_TLIM`).
    pub dt_why_str: Vec<String>,
}

/// Configuration parameters passed to [`stardata_init`]
/// (`star/private/star_private_def.f90:394-429`).
#[derive(Debug, Clone)]
pub struct StarDataInitConfig<'a> {
    /// Explicit MESA root directory (`''` falls back to `MESA_DIR`).
    pub my_mesa_dir: &'a str,
    /// Isotopes table filename.
    pub chem_isotopes_filename: &'a str,
    /// Reaction definitions filename.
    pub net_reaction_filename: &'a str,
    /// JINA Reaclib filename.
    pub jina_reaclib_filename: &'a str,
    /// Whether Suzuki weak rates are enabled.
    pub use_suzuki_weak_rates: bool,
    /// Whether special weak rates are enabled.
    pub use_special_weak_rates: bool,
    /// Special weak states table path.
    pub special_weak_states_file: &'a str,
    /// Special weak transitions table path.
    pub special_weak_transitions_file: &'a str,
    /// Optional override for `reaclib_min_T9` (`<= 0` leaves default).
    pub reaclib_min_t9_in: f64,
    /// Custom rate tables directory.
    pub rate_tables_dir: &'a str,
    /// Custom rates cache suffix.
    pub rates_cache_suffix: &'a str,
    /// Ionization data prefix.
    pub ionization_file_prefix: &'a str,
    /// Ionization Z=1 suffix.
    pub ionization_z1_suffix: &'a str,
    /// EOS cache directory.
    pub eos_dt_cache_dir: &'a str,
    /// Ionization cache directory.
    pub ionization_cache_dir: &'a str,
    /// Opacity cache directory.
    pub kap_cache_dir: &'a str,
    /// Rates cache directory.
    pub rates_cache_dir: &'a str,
}

impl Default for StarDataInitConfig<'_> {
    fn default() -> Self {
        Self {
            my_mesa_dir: "",
            chem_isotopes_filename: "isotopes.data",
            net_reaction_filename: "reactions.list",
            jina_reaclib_filename: "",
            use_suzuki_weak_rates: false,
            use_special_weak_rates: false,
            special_weak_states_file: "",
            special_weak_transitions_file: "",
            reaclib_min_t9_in: -1.0,
            rate_tables_dir: "",
            rates_cache_suffix: "",
            ionization_file_prefix: "ion",
            ionization_z1_suffix: "",
            eos_dt_cache_dir: "",
            ionization_cache_dir: "",
            kap_cache_dir: "",
            rates_cache_dir: "",
        }
    }
}

/// Runtime descriptor and library initialization state returned by
/// [`stardata_init`] (`star/private/star_private_def.f90:394-546`).
#[derive(Debug, Clone)]
pub struct StarDataInitState {
    /// Descriptor tables from [`star_private_def_init`].
    pub tables: StarPrivateDefTables,
    /// Step outcome strings (`result_reason_str`).
    pub result_reason_str: Vec<String>,
    /// Number of standard history column definitions validated at init.
    pub num_history_column_names: usize,
    /// Number of default profile column entries validated at init.
    pub num_profile_column_names: usize,
    /// Resolved `mesa_dir`.
    pub mesa_dir: String,
    /// Resolved `mesa_data_dir` (`<mesa_dir>/data`).
    pub mesa_data_dir: String,
    /// Stored `rate_tables_dir_for_star`.
    pub rate_tables_dir_for_star: String,
    /// Stored `rates_cache_suffix_for_star`.
    pub rates_cache_suffix_for_star: String,
    /// Active `reaclib_min_T9` value.
    pub reaclib_min_t9: f64,
    /// Built-in nuclide count initialized by `chem_init`.
    pub num_chem_isos: usize,
    /// Version string read from `<mesa_data_dir>/version_number`.
    pub version_number: String,
}

/// Populates and validates `auto_diff_star_d1_names`, `termination_code_str`,
/// and `dt_why_str` (`star/private/star_private_def.f90:39-315`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if any descriptor table entry is empty
/// (`len_trim == 0` check at `star_private_def.f90:193-204, 269-281`).
pub fn star_private_def_init() -> Result<StarPrivateDefTables, StarError> {
    let ad: Vec<String> = AUTO_DIFF_STAR_D1_NAMES
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let tc: Vec<String> = TERMINATION_CODE_STR
        .iter()
        .map(|s| (*s).to_owned())
        .collect();
    let dw: Vec<String> = DT_WHY_STR.iter().map(|s| (*s).to_owned()).collect();
    validate_non_empty(&ad, "auto_diff_star_d1_names")?;
    validate_non_empty(&tc, "termination_code_str")?;
    validate_non_empty(&dw, "dt_why_str")?;
    Ok(StarPrivateDefTables {
        auto_diff_star_d1_names: ad,
        termination_code_str: tc,
        dt_why_str: dw,
    })
}

fn validate_non_empty(items: &[String], table: &str) -> Result<(), StarError> {
    for (idx, item) in items.iter().enumerate() {
        if item.trim().is_empty() {
            return Err(StarError::InvalidInput(format!(
                "star_private_def_init: empty {table} entry at 1-based slot                  {} (star/private/star_private_def.f90:281)",
                idx + 1
            )));
        }
    }
    Ok(())
}

/// Initializes star runtime descriptors, math constants, microphysics configs,
/// column dictionaries, and reads `<mesa_data_dir>/version_number`
/// (`star/private/star_private_def.f90:394-546`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when neither `my_mesa_dir` nor
/// `MESA_DIR` provides a path (`const/public/const_def.f90:186-198`) or when
/// table initialization fails, and [`StarError::IoError`] if
/// `<mesa_data_dir>/version_number` cannot be read (`:522-537`).
pub fn stardata_init(
    cfg: &StarDataInitConfig<'_>,
) -> Result<StarDataInitState, StarError> {
    let rate_tables_dir_for_star = cfg.rate_tables_dir.to_owned();
    let rates_cache_suffix_for_star = cfg.rates_cache_suffix.to_owned();

    let mesa_dir = resolve_mesa_dir(cfg.my_mesa_dir)?;
    let mesa_data_dir = format!("{}/data", mesa_dir.trim_end_matches('/'));

    spyres_math::math_init();

    let tables = star_private_def_init()?;
    let result_reason_str: Vec<String> =
        RESULT_REASON_STR.iter().map(|s| (*s).to_owned()).collect();
    validate_non_empty(&result_reason_str, "result_reason_str")?;

    let num_history_column_names =
        crate::state::star_lib_history_ids::HISTORY_COLUMN_NAMES.len();
    if num_history_column_names == 0
        || crate::state::star_lib_history_ids::HISTORY_COLUMN_NAMES
            .iter()
            .any(|s| s.trim().is_empty())
    {
        return Err(StarError::InvalidInput(String::from(
            "stardata_init: history_column_names_init failed              (star/private/star_private_def.f90:454-455)",
        )));
    }

    let profile_specs = crate::io::profile::default_star_profile_specs();
    if profile_specs.is_empty() {
        return Err(StarError::InvalidInput(String::from(
            "stardata_init: profile_column_names_init failed              (star/private/star_private_def.f90:457-458)",
        )));
    }
    let num_profile_column_names = profile_specs.len();

    let num_chem_isos = NuclideCatalog::builtin_ref().len();
    let _eos = EosConfig::default();
    let _kap = KapConfig::default();
    let _ctrl = StarControls::default();

    let default_reaclib_min_t9 = 1.0e-2_f64;
    let reaclib_min_t9 = if cfg.reaclib_min_t9_in > 0.0
        && cfg.reaclib_min_t9_in != default_reaclib_min_t9
    {
        cfg.reaclib_min_t9_in
    } else {
        default_reaclib_min_t9
    };

    let version_path = Path::new(&mesa_data_dir).join("version_number");
    let raw_version = std::fs::read_to_string(&version_path).map_err(|e| {
        StarError::IoError(format!(
            "stardata_init: failed to open {}: {e}              (star/private/star_private_def.f90:523-527)",
            version_path.display()
        ))
    })?;
    let version_number =
        raw_version.lines().next().unwrap_or("").trim().to_owned();
    if version_number.is_empty() {
        return Err(StarError::IoError(format!(
            "stardata_init: empty version_number in {}              (star/private/star_private_def.f90:530-535)",
            version_path.display()
        )));
    }

    Ok(StarDataInitState {
        tables,
        result_reason_str,
        num_history_column_names,
        num_profile_column_names,
        mesa_dir,
        mesa_data_dir,
        rate_tables_dir_for_star,
        rates_cache_suffix_for_star,
        reaclib_min_t9,
        num_chem_isos,
        version_number,
    })
}

/// `mesa_dir` as `const_def_init` sets it (`const/public/const_def.f90:186-198`):
/// `my_mesa_dir` when it is not blank, else `$MESA_DIR`.
///
/// # Errors
/// [`StarError::InvalidInput`] when both are blank.
pub(crate) fn resolve_mesa_dir(my_mesa_dir: &str) -> Result<String, StarError> {
    let trimmed = my_mesa_dir.trim();
    if !trimmed.is_empty() {
        return Ok(trimmed.to_owned());
    }
    if let Ok(env_dir) = std::env::var("MESA_DIR") {
        let env_trim = env_dir.trim();
        if !env_trim.is_empty() {
            return Ok(env_trim.to_owned());
        }
    }
    Err(StarError::InvalidInput(String::from(
        "stardata_init: you must provide my_mesa_dir or set MESA_DIR          (const/public/const_def.f90:194-197)",
    )))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn star_private_def_init_populates_all_tables() {
        let tables = star_private_def_init().expect("tables init");
        assert_eq!(tables.auto_diff_star_d1_names.len(), 33);
        assert_eq!(tables.auto_diff_star_d1_names[0], "i_lnd_m1");
        assert_eq!(tables.auto_diff_star_d1_names[6], "i_w_m1");
        assert_eq!(tables.auto_diff_star_d1_names[32], "i_xtra2_p1");
        assert_eq!(tables.termination_code_str.len(), 133);
        assert_eq!(tables.termination_code_str[0], "max_age");
        assert_eq!(
            tables.termination_code_str[132],
            "customize by setting termination_code_str(t_xtra9)"
        );
        assert_eq!(tables.dt_why_str.len(), 58);
        assert_eq!(tables.dt_why_str[0], "varcontrol");
        // Verify #617 collision overwrite at 1-based slots 37 and 38.
        assert_eq!(tables.dt_why_str[36], "lg_XSi_cntr");
        assert_eq!(tables.dt_why_str[37], "XH_cntr");
        assert_eq!(tables.dt_why_str[57], "other_limit");
    }

    #[test]
    fn stardata_init_reads_version_number_and_requires_mesa_dir() {
        let stamp = std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .map_or(0, |d| d.as_nanos());
        let root =
            std::env::temp_dir().join(format!("spyres_stardata_init_{stamp}"));
        let data = root.join("data");
        std::fs::create_dir_all(&data).expect("create test data dir");
        std::fs::write(data.join("version_number"), "r26.04.1\n")
            .expect("write version_number");

        let cfg = StarDataInitConfig {
            my_mesa_dir: root.to_str().expect("utf8 path"),
            reaclib_min_t9_in: 0.05,
            rate_tables_dir: "custom_rates",
            ..Default::default()
        };
        let state = stardata_init(&cfg).expect("stardata_init succeeds");
        assert_eq!(state.version_number, "r26.04.1");
        assert_eq!(state.result_reason_str.len(), 17);
        assert_eq!(state.num_history_column_names, 541);
        assert!(state.num_chem_isos > 0);
        assert!((state.reaclib_min_t9 - 0.05).abs() < 1.0e-15);
        assert_eq!(state.rate_tables_dir_for_star, "custom_rates");

        std::fs::remove_file(data.join("version_number")).expect("rm version");
        assert!(stardata_init(&cfg).is_err());
        std::fs::remove_dir(&data).expect("rmdir data");
        std::fs::remove_dir(&root).expect("rmdir root");
    }
}
