// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks, `&simplex_search_controls` reader, start overrides,
//! `age_target` step controller, and 6-term `chi^2` evaluator for
//! `simplex_solar_calibration`
//! (`star/test_suite/simplex_solar_calibration/src/run_star_extras.f90:1-253`,
//! `src/simplex_search_run_support.f90:840-965,1045-1390,1540-1800`).
//!
//! Cooperates with the extra-namelist guard by declaring
//! `inlist_simplex_search_controls` and its chained
//! `extra_simplex_search_inlist{1..5}_name` files here (`&simplex_search_controls`),
//! refusing unknown keys and `just_do_first_values = .false.` loudly.
//!
//! - `gradr_grada_mesh_fcn_data` (`run_star_extras.f90:218-251`): wired via
//!   [`StarHooks::other_mesh_functions`] calling [`gradr_grada_mesh_fcn`].
//! - Start overrides (`simplex_search_run_support.f90:852-955`): emitted via
//!   [`StarHooks::control_overrides`] and recorded verbatim in `intake.txt`
//!   with exact source file and line numbers.
//! - Step rule & stop (`simplex_search_run_support.f90:1061-1125`): caps `dt`
//!   before `age_target` via [`StarHooks::edit_step`] and terminates in
//!   [`StarHooks::check_model`] with `"have reached age_target"`.
//! - `chi^2` (`simplex_search_run_support.f90:1170-1194,1591-1800`): reuses
//!   [`spyres_next_astero::adapter::SurfaceAbundances`] and
//!   [`spyres_next_astero::adapter::find_rcz_rsun`] plus [`calc_solar_cs_rms`].

use std::collections::{BTreeMap, BTreeSet};
use std::path::{Path, PathBuf};

use spyres_next_astero::adapter::{find_rcz_rsun, SurfaceAbundances};
use spyres_next_star::consts::{FOUR_PI, L_SUN, R_SUN, SIGMA_SB, YEAR};
use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlOverride, ControlUse, Declaration,
    EndView, Ending, FinishView, OtherDecl, OtherMeshRule, OtherUse, StarHooks,
    StepAction, StepEdit,
};

use crate::rsp_crossing::pchip_eval;
use crate::CaseValues;

/// Lower normalized radius bound (`R / Rsun`) for `calc_current_rms`.
pub const SOLAR_CS_MIN_R_RSUN: f64 = 0.094;
/// Upper normalized radius bound (`R / Rsun`) for `calc_current_rms`.
pub const SOLAR_CS_MAX_R_RSUN: f64 = 0.94;
/// Clamp matching MESA's `maxval = 700d0` before `tanh` (`run_star_extras.f90:231`).
const TANH_ARG_MAX: f64 = 700.0;
/// Number of header lines skipped in `star_data/solar_csound.data`
/// (`simplex_search_run_support.f90:1544`).
const SOLAR_CSOUND_HEADER_LINES: usize = 11;
/// Extra namelist files owned by this hook module.
pub const SIMPLEX_EXTRA_NAMELIST_FILE: &str = "inlist_simplex_search_controls";
/// Extra namelist group name owned by this hook module.
pub const SIMPLEX_EXTRA_NAMELIST_GROUP: &str = "simplex_search_controls";

/// All 162 valid lower-case keys of MESA `26.4.1`'s
/// `defaults/simplex_search.defaults`.
const KNOWN_SIMPLEX_KEYS: &[&str] = &[
    "age_sigma",
    "age_target",
    "avg_age_sigma_limit",
    "avg_model_number_sigma_limit",
    "best_model_profile_filename",
    "best_model_save_model_filename",
    "chi2_limit",
    "chi2_limit_for_small_timesteps",
    "chi2_limit_for_smaller_timesteps",
    "chi2_limit_for_smallest_timesteps",
    "chi2_relative_increase_limit",
    "chi2_search_limit1",
    "chi2_search_limit2",
    "dt_for_smaller_steps_before_age_target",
    "dydz",
    "eval_chi2_at_target_age_only",
    "extra_simplex_search_inlist1_name",
    "extra_simplex_search_inlist2_name",
    "extra_simplex_search_inlist3_name",
    "extra_simplex_search_inlist4_name",
    "extra_simplex_search_inlist5_name",
    "f0_ov_div_f_ov",
    "feh_sigma",
    "feh_target",
    "first_alpha",
    "first_f_ov",
    "first_feh",
    "first_mass",
    "first_my_param1",
    "first_my_param2",
    "first_my_param3",
    "first_y",
    "include_age_in_chi2",
    "include_feh_in_chi2",
    "include_logg_in_chi2",
    "include_logl_in_chi2",
    "include_logr_in_chi2",
    "include_my_var1_in_chi2",
    "include_my_var2_in_chi2",
    "include_my_var3_in_chi2",
    "include_rcz_in_chi2",
    "include_solar_cs_rms_in_chi2",
    "include_surface_he_in_chi2",
    "include_surface_z_div_x_in_chi2",
    "include_teff_in_chi2",
    "just_do_first_values",
    "last_model_save_info_filename",
    "limit_num_chi2_too_big",
    "lnuc_div_l_limit",
    "logg_sigma",
    "logg_target",
    "logl_sigma",
    "logl_target",
    "logr_sigma",
    "logr_target",
    "max_age_for_chi2",
    "max_alpha",
    "max_f_ov",
    "max_feh",
    "max_mass",
    "max_my_param1",
    "max_my_param2",
    "max_my_param3",
    "max_num_samples_for_avg",
    "max_y",
    "max_yrs_dt_chi2_small_limit",
    "max_yrs_dt_chi2_smaller_limit",
    "max_yrs_dt_chi2_smallest_limit",
    "min_age_for_chi2",
    "min_age_limit",
    "min_alpha",
    "min_f_ov",
    "min_feh",
    "min_mass",
    "min_my_param1",
    "min_my_param2",
    "min_my_param3",
    "min_num_samples_for_avg",
    "min_y",
    "model_num_digits",
    "my_param1_name",
    "my_param2_name",
    "my_param3_name",
    "my_var1_name",
    "my_var1_sigma",
    "my_var1_target",
    "my_var2_name",
    "my_var2_sigma",
    "my_var2_target",
    "my_var3_name",
    "my_var3_sigma",
    "my_var3_target",
    "num_digits",
    "num_smaller_steps_before_age_target",
    "rcz_sigma",
    "rcz_target",
    "read_extra_simplex_search_inlist1",
    "read_extra_simplex_search_inlist2",
    "read_extra_simplex_search_inlist3",
    "read_extra_simplex_search_inlist4",
    "read_extra_simplex_search_inlist5",
    "report_solar_cs_rms",
    "restart_simplex_from_file",
    "sample_results_dir",
    "sample_results_postfix",
    "sample_results_prefix",
    "save_controls",
    "save_controls_filename",
    "save_info_for_last_model",
    "save_model_for_best_model",
    "shell_script_for_each_sample",
    "shell_script_num_string_char",
    "sigmas_coeff_for_logg_limit",
    "sigmas_coeff_for_logl_limit",
    "sigmas_coeff_for_logr_limit",
    "sigmas_coeff_for_my_var1_limit",
    "sigmas_coeff_for_my_var2_limit",
    "sigmas_coeff_for_my_var3_limit",
    "sigmas_coeff_for_solar_cs_rms_limit",
    "sigmas_coeff_for_solar_rcz_limit",
    "sigmas_coeff_for_surface_he_limit",
    "sigmas_coeff_for_surface_z_div_x_limit",
    "sigmas_coeff_for_teff_limit",
    "simplex_adaptive_random_search",
    "simplex_alpha",
    "simplex_beta",
    "simplex_centroid_weight_power",
    "simplex_chi2_tol",
    "simplex_delta",
    "simplex_enforce_bounds",
    "simplex_fcn_calls_max",
    "simplex_gamma",
    "simplex_itermax",
    "simplex_just_call_my_extras_check_model",
    "simplex_output_filename",
    "simplex_seed",
    "simplex_x_atol",
    "simplex_x_rtol",
    "solar_cs_rms_sigma",
    "solar_cs_rms_target",
    "surface_he_sigma",
    "surface_he_target",
    "surface_z_div_x_sigma",
    "surface_z_div_x_target",
    "teff_sigma",
    "teff_target",
    "trace_chi2_info",
    "trace_limits",
    "vary_alpha",
    "vary_f_ov",
    "vary_feh",
    "vary_mass",
    "vary_my_param1",
    "vary_my_param2",
    "vary_my_param3",
    "vary_y",
    "write_best_model_data_for_each_sample",
    "write_profile_for_best_model",
    "y0",
    "y_depends_on_z",
    "y_frac_he3",
    "z_div_x_solar",
];

/// Parsed value with its source provenance (`file:line`).
#[derive(Debug, Clone, PartialEq, Eq)]
struct SourcedVal {
    raw: String,
    source: String,
}

/// Parsed `&simplex_search_controls` settings needed for single-run
/// (`just_do_first_values = .true.`) execution.
#[derive(Debug, Clone)]
pub struct SimplexSearchControls {
    entries: BTreeMap<String, SourcedVal>,
    /// Files read (in order) to build this control set.
    pub files_read: Vec<PathBuf>,
}

fn strip_fortran_comment(line: &str) -> &str {
    let mut in_single = false;
    let mut in_double = false;
    for (i, ch) in line.char_indices() {
        match ch {
            '\'' if !in_double => in_single = !in_single,
            '"' if !in_single => in_double = !in_double,
            '!' if !in_single && !in_double => return &line[..i],
            _ => {}
        }
    }
    line
}

fn parse_bool(raw: &str, name: &str) -> Result<bool, String> {
    let s = raw.trim().to_ascii_lowercase();
    match s.as_str() {
        ".true." | ".t." | "t" => Ok(true),
        ".false." | ".f." | "f" => Ok(false),
        _ => Err(format!(
            "simplex_search_controls: invalid logical {name} = '{raw}'"
        )),
    }
}

fn parse_f64(raw: &str, name: &str) -> Result<f64, String> {
    raw.trim()
        .replace(['d', 'D'], "e")
        .parse::<f64>()
        .map_err(|e| {
            format!("simplex_solar_calibration: invalid {name} = '{raw}': {e}")
        })
}

fn parse_i64(raw: &str, name: &str) -> Result<i64, String> {
    raw.trim().parse::<i64>().map_err(|e| {
        format!(
            "simplex_solar_calibration: invalid integer {name} = '{raw}': {e}"
        )
    })
}

fn unquote(raw: &str) -> &str {
    let s = raw.trim();
    s.strip_prefix('\'')
        .and_then(|t| t.strip_suffix('\''))
        .or_else(|| s.strip_prefix('"').and_then(|t| t.strip_suffix('"')))
        .unwrap_or(s)
}

fn parse_single_namelist(
    path: &Path,
    known: &BTreeSet<&str>,
    out: &mut BTreeMap<String, SourcedVal>,
) -> Result<Vec<String>, String> {
    let text = std::fs::read_to_string(path).map_err(|e| {
        format!(
            "simplex_search_controls: failed to read '{}': {e}",
            path.display()
        )
    })?;
    let fname = path.file_name().map_or_else(
        || path.display().to_string(),
        |n| n.to_string_lossy().into_owned(),
    );
    let mut in_group = false;
    let mut saw_group = false;
    let mut read_flags = [false; 5];
    let mut extra_names: [Option<String>; 5] = Default::default();

    for (idx, raw_line) in text.lines().enumerate() {
        let line_no = idx + 1;
        let code = strip_fortran_comment(raw_line).trim();
        if code.is_empty() {
            continue;
        }
        if !in_group {
            if let Some(rest) = code.strip_prefix('&') {
                let grp = rest
                    .split_whitespace()
                    .next()
                    .unwrap_or("")
                    .to_ascii_lowercase();
                if grp == SIMPLEX_EXTRA_NAMELIST_GROUP {
                    in_group = true;
                    saw_group = true;
                    continue;
                }
                return Err(format!(
                    "simplex_search_controls: unexpected namelist '&{grp}' at {fname}:{line_no}"
                ));
            }
            continue;
        }
        if code == "/" || code.starts_with('/') {
            in_group = false;
            continue;
        }
        let Some((lhs, rhs)) = code.split_once('=') else {
            return Err(format!(
                "simplex_search_controls: expected 'key = value' at {fname}:{line_no}, got '{code}'"
            ));
        };
        let key = lhs.trim().to_ascii_lowercase();
        let val = rhs.trim().trim_end_matches(',').trim();
        if !known.contains(key.as_str()) {
            return Err(format!(
                "simplex_search_controls: unknown key '{key}' at {fname}:{line_no}"
            ));
        }
        let src = format!("{fname}:{line_no}");
        out.insert(
            key.clone(),
            SourcedVal {
                raw: val.to_owned(),
                source: src,
            },
        );
        for i in 0..5 {
            let rf = format!("read_extra_simplex_search_inlist{}", i + 1);
            let en = format!("extra_simplex_search_inlist{}_name", i + 1);
            if key == rf {
                read_flags[i] = parse_bool(val, &rf)?;
            } else if key == en {
                extra_names[i] = Some(unquote(val).to_owned());
            }
        }
    }
    if !saw_group {
        return Err(format!(
            "simplex_search_controls: missing '&{SIMPLEX_EXTRA_NAMELIST_GROUP}' in '{}'",
            path.display()
        ));
    }
    if in_group {
        return Err(format!(
            "simplex_search_controls: unterminated '&{SIMPLEX_EXTRA_NAMELIST_GROUP}' in '{}'",
            path.display()
        ));
    }
    let mut extras = Vec::new();
    for i in 0..5 {
        if read_flags[i] {
            let name = extra_names[i].clone().ok_or_else(|| {
                format!(
                    "simplex_search_controls: read_extra_simplex_search_inlist{} = .true. \
                     without extra_simplex_search_inlist{}_name in {fname}",
                    i + 1,
                    i + 1
                )
            })?;
            extras.push(name);
        }
    }
    Ok(extras)
}

impl SimplexSearchControls {
    /// Reads `defaults/simplex_search.defaults` (if present in `case_dir`),
    /// then `inlist_simplex_search_controls` and any chained
    /// `extra_simplex_search_inlist{1..5}_name`.
    ///
    /// # Errors
    /// Returns an error on missing file, unknown key, invalid literal, cycle,
    /// or `just_do_first_values = .false.`.
    pub fn load(case_dir: &Path) -> Result<Self, String> {
        let known: BTreeSet<&str> =
            KNOWN_SIMPLEX_KEYS.iter().copied().collect();
        let mut entries = BTreeMap::new();
        let defaults_path = case_dir.join("defaults/simplex_search.defaults");
        let mut files_read = Vec::new();
        if defaults_path.is_file() {
            let text =
                std::fs::read_to_string(&defaults_path).map_err(|e| {
                    format!(
                        "simplex_search_controls: failed to read '{}': {e}",
                        defaults_path.display()
                    )
                })?;
            for (idx, raw_line) in text.lines().enumerate() {
                let code = strip_fortran_comment(raw_line).trim();
                if code.is_empty() {
                    continue;
                }
                if let Some((lhs, rhs)) = code.split_once('=') {
                    let key = lhs.trim().to_ascii_lowercase();
                    if known.contains(key.as_str()) {
                        let val = rhs.trim().trim_end_matches(',').trim();
                        entries.insert(
                            key,
                            SourcedVal {
                                raw: val.to_owned(),
                                source: format!(
                                    "defaults/simplex_search.defaults:{}",
                                    idx + 1
                                ),
                            },
                        );
                    }
                }
            }
            files_read.push(defaults_path);
        }
        let root = case_dir.join(SIMPLEX_EXTRA_NAMELIST_FILE);
        let mut visited = BTreeSet::new();
        Self::read_recursive(
            &root,
            &known,
            &mut visited,
            &mut files_read,
            &mut entries,
        )?;
        let out = Self {
            entries,
            files_read,
        };
        if !out.get_bool("just_do_first_values", false)? {
            return Err(
                "simplex_search_controls: just_do_first_values = .false. is \
                 refused (only single-run evaluation of first_* values is \
                 supported here)"
                    .to_owned(),
            );
        }
        Ok(out)
    }

    fn read_recursive(
        path: &Path,
        known: &BTreeSet<&str>,
        visited: &mut BTreeSet<PathBuf>,
        files_read: &mut Vec<PathBuf>,
        entries: &mut BTreeMap<String, SourcedVal>,
    ) -> Result<(), String> {
        let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
        if !visited.insert(canon) {
            return Err(format!(
                "simplex_search_controls: cyclic extra inlist include '{}'",
                path.display()
            ));
        }
        let extras = parse_single_namelist(path, known, entries)?;
        files_read.push(path.to_path_buf());
        let parent = path.parent().unwrap_or_else(|| Path::new("."));
        for name in extras {
            let next = parent.join(name);
            Self::read_recursive(&next, known, visited, files_read, entries)?;
        }
        Ok(())
    }

    fn get_raw(&self, key: &str) -> Option<&SourcedVal> {
        self.entries.get(&key.to_ascii_lowercase())
    }

    /// Reads a logical key with fallback default.
    ///
    /// # Errors
    /// Returns an error if the stored literal is not a valid Fortran logical.
    pub fn get_bool(&self, key: &str, default: bool) -> Result<bool, String> {
        match self.get_raw(key) {
            Some(sv) => parse_bool(&sv.raw, key),
            None => Ok(default),
        }
    }

    /// Reads a real key with fallback default.
    ///
    /// # Errors
    /// Returns an error if the stored literal is not a valid float.
    pub fn get_f64(&self, key: &str, default: f64) -> Result<f64, String> {
        match self.get_raw(key) {
            Some(sv) => parse_f64(&sv.raw, key),
            None => Ok(default),
        }
    }

    /// Reads an integer key with fallback default.
    ///
    /// # Errors
    /// Returns an error if the stored literal is not a valid integer.
    pub fn get_i64(&self, key: &str, default: i64) -> Result<i64, String> {
        match self.get_raw(key) {
            Some(sv) => parse_i64(&sv.raw, key),
            None => Ok(default),
        }
    }

    /// Reads a string key with fallback default.
    #[must_use]
    pub fn get_str(&self, key: &str, default: &str) -> String {
        self.get_raw(key).map_or_else(
            || default.to_owned(),
            |sv| unquote(&sv.raw).to_owned(),
        )
    }

    fn source_of(&self, key: &str, fallback: &str) -> String {
        self.get_raw(key)
            .map_or_else(|| fallback.to_owned(), |sv| sv.source.clone())
    }

    /// Builds the start overrides of `simplex_search_run_support.f90:852-955`
    /// with full provenance for `intake.txt`.
    ///
    /// # Errors
    /// Returns an error if any required control has an invalid value.
    pub fn build_start_overrides(
        &self,
    ) -> Result<Vec<ControlOverride>, String> {
        let alpha = self.get_f64("first_alpha", 2.0)?;
        let f_ov = self.get_f64("first_f_ov", 0.0)?;
        let f0_ratio = self.get_f64("f0_ov_div_f_ov", -1.0)?;
        let feh = self.get_f64("first_feh", 0.0)?;
        let z_div_x_solar = self.get_f64("z_div_x_solar", 0.02293)?;
        let y_depends = self.get_bool("y_depends_on_z", false)?;
        let y0 = self.get_f64("y0", 0.248)?;
        let dydz = self.get_f64("dydz", 1.4)?;
        let first_y = self.get_f64("first_y", 0.27)?;
        let y_frac_he3 = self.get_f64("y_frac_he3", 1.0e-4)?;
        let mass = self.get_f64("first_mass", 1.0)?;

        let init_zx = z_div_x_solar * 10.0_f64.powf(feh);
        let (x, y, _z) = if y_depends {
            let a = init_zx;
            let b = dydz;
            let c = 1.0 + a * (1.0 + b);
            let x = (1.0 - y0) / c;
            let y = (y0 + a * (b + y0)) / c;
            (x, y, 1.0 - (x + y))
        } else {
            let x = (1.0 - first_y) / (1.0 + init_zx);
            (x, first_y, x * init_zx)
        };
        let he3 = y_frac_he3 * y;
        let he4 = y - he3;

        let src_alpha = self.source_of("first_alpha", "default");
        let src_feh = self.source_of("first_feh", "default");
        let src_y = if y_depends {
            self.source_of("y0", "default")
        } else {
            self.source_of("first_y", "default")
        };
        let src_zx = self.source_of("z_div_x_solar", "default");
        let src_he3 = self.source_of("y_frac_he3", "default");
        let src_mass = self.source_of("first_mass", "default");
        let comp_src = format!(
            "{src_feh}, {src_y}, {src_zx}, {src_he3} (simplex_search_run_support.f90:903-936)"
        );

        let mut ov = vec![
            ControlOverride {
                group: "controls",
                name: "mixing_length_alpha".to_owned(),
                subscript: None,
                value: format!("{alpha:.16e}"),
                source: format!(
                    "{src_alpha} (simplex_search_run_support.f90:861)"
                ),
            },
            ControlOverride {
                group: "star_job",
                name: "relax_initial_mass".to_owned(),
                subscript: None,
                value: ".true.".to_owned(),
                source: format!(
                    "{src_mass} (simplex_search_run_support.f90:926)"
                ),
            },
            ControlOverride {
                group: "star_job",
                name: "new_mass".to_owned(),
                subscript: None,
                value: format!("{mass:.16e}"),
                source: format!(
                    "{src_mass} (simplex_search_run_support.f90:923)"
                ),
            },
            ControlOverride {
                group: "star_job",
                name: "set_uniform_initial_composition".to_owned(),
                subscript: None,
                value: ".true.".to_owned(),
                source: comp_src.clone(),
            },
            ControlOverride {
                group: "star_job",
                name: "initial_h1".to_owned(),
                subscript: None,
                value: format!("{x:.16e}"),
                source: comp_src.clone(),
            },
            ControlOverride {
                group: "star_job",
                name: "initial_h2".to_owned(),
                subscript: None,
                value: "0.0".to_owned(),
                source: comp_src.clone(),
            },
            ControlOverride {
                group: "star_job",
                name: "initial_he3".to_owned(),
                subscript: None,
                value: format!("{he3:.16e}"),
                source: comp_src.clone(),
            },
            ControlOverride {
                group: "star_job",
                name: "initial_he4".to_owned(),
                subscript: None,
                value: format!("{he4:.16e}"),
                source: comp_src,
            },
        ];
        if f_ov != 0.0 {
            if !(f0_ratio.is_finite() && f0_ratio > 0.0) {
                return Err(format!(
                    "simplex_search_controls: f0_ov_div_f_ov must be > 0 when \
                     first_f_ov != 0, got {f0_ratio}"
                ));
            }
            let src_f = self.source_of("first_f_ov", "default");
            let src_f0 = self.source_of("f0_ov_div_f_ov", "default");
            let ov_src =
                format!("{src_f} (simplex_search_run_support.f90:949-956)");
            let f0_ov = f0_ratio * f_ov;
            ov.extend([
                ControlOverride {
                    group: "controls",
                    name: "overshoot_scheme".to_owned(),
                    subscript: Some(1),
                    value: "'exponential'".to_owned(),
                    source: ov_src.clone(),
                },
                ControlOverride {
                    group: "controls",
                    name: "overshoot_zone_type".to_owned(),
                    subscript: Some(1),
                    value: "'any'".to_owned(),
                    source: ov_src.clone(),
                },
                ControlOverride {
                    group: "controls",
                    name: "overshoot_zone_loc".to_owned(),
                    subscript: Some(1),
                    value: "'any'".to_owned(),
                    source: ov_src.clone(),
                },
                ControlOverride {
                    group: "controls",
                    name: "overshoot_bdy_loc".to_owned(),
                    subscript: Some(1),
                    value: "'any'".to_owned(),
                    source: ov_src.clone(),
                },
                ControlOverride {
                    group: "controls",
                    name: "overshoot_f".to_owned(),
                    subscript: Some(1),
                    value: format!("{f_ov:.16e}"),
                    source: ov_src,
                },
                ControlOverride {
                    group: "controls",
                    name: "overshoot_f0".to_owned(),
                    subscript: Some(1),
                    value: format!("{f0_ov:.16e}"),
                    source: format!(
                        "{src_f}, {src_f0} (simplex_search_run_support.f90:955)"
                    ),
                },
            ]);
        }
        Ok(ov)
    }
}

/// Pure kernel matching `gradr_grada_mesh_fcn_data`
/// (`run_star_extras.f90:247-249`).
///
/// # Errors
/// Returns an error if slice lengths do not match or `width <= 0` / non-finite.
pub fn gradr_grada_mesh_fcn(
    gradr: &[f64],
    grada: &[f64],
    weight: f64,
    width: f64,
    center: f64,
    out: &mut [f64],
) -> Result<(), String> {
    if gradr.len() != grada.len() || gradr.len() != out.len() {
        return Err(format!(
            "gradr_grada_mesh_fcn: mismatched lengths ({}, {}, {})",
            gradr.len(),
            grada.len(),
            out.len()
        ));
    }
    if !(width.is_finite() && width > 0.0) {
        return Err(format!(
            "gradr_grada_mesh_fcn: width must be finite and > 0, got {width}"
        ));
    }
    for k in 0..gradr.len() {
        let arg = ((gradr[k] - grada[k] - center) / width).min(TANH_ARG_MAX);
        out[k] = weight * arg.tanh() * width;
    }
    Ok(())
}

/// Parses MESA's `star_data/solar_csound.data` (`(r_rsun, cs_cm_s)` pairs),
/// skipping the first 11 header lines (`simplex_search_run_support.f90:1544`).
///
/// # Errors
/// Returns an error if any data line cannot be parsed as finite floats.
pub fn parse_solar_csound_data(text: &str) -> Result<Vec<(f64, f64)>, String> {
    let mut rows = Vec::new();
    for (idx, line) in text.lines().enumerate().skip(SOLAR_CSOUND_HEADER_LINES)
    {
        let trimmed = line.trim();
        if trimmed.is_empty() {
            continue;
        }
        let mut toks = trimmed.split_whitespace();
        // `simplex_search_run_support.f90:1576`: `r0/R, c_mod, c_sun, ...`
        let (Some(r_raw), Some(_c_mod), Some(cs_raw)) =
            (toks.next(), toks.next(), toks.next())
        else {
            return Err(format!(
                "solar_csound.data line {}: expected at least 3 columns \
                 (r0/R, c_mod, c_sun)",
                idx + 1
            ));
        };
        let r: f64 = r_raw.replace(['d', 'D'], "e").parse().map_err(|e| {
            format!("solar_csound.data line {}: bad r '{r_raw}': {e}", idx + 1)
        })?;
        let cs: f64 = cs_raw.replace(['d', 'D'], "e").parse().map_err(|e| {
            format!(
                "solar_csound.data line {}: bad cs '{cs_raw}': {e}",
                idx + 1
            )
        })?;
        if !(r.is_finite() && cs.is_finite() && cs > 0.0) {
            return Err(format!(
                "solar_csound.data line {}: non-finite or non-positive values \
                 ({r}, {cs})",
                idx + 1
            ));
        }
        rows.push((r, cs));
    }
    Ok(rows)
}

/// Resolves and reads `star_data/solar_csound.data` from `SPYRES_DATA_DIR`,
/// falling back to `MESA_DIR/data`.
///
/// # Errors
/// Returns an error listing every checked path if not found or unreadable.
pub fn load_solar_csound_data() -> Result<(PathBuf, Vec<(f64, f64)>), String> {
    let mut checked = Vec::new();
    if let Ok(dir) = std::env::var("SPYRES_DATA_DIR") {
        let p = PathBuf::from(dir).join("star_data/solar_csound.data");
        if p.is_file() {
            let text = std::fs::read_to_string(&p).map_err(|e| {
                format!("failed to read '{}': {e}", p.display())
            })?;
            return Ok((p, parse_solar_csound_data(&text)?));
        }
        checked.push(p);
    }
    if let Ok(dir) = std::env::var("MESA_DIR") {
        let p = PathBuf::from(dir).join("data/star_data/solar_csound.data");
        if p.is_file() {
            let text = std::fs::read_to_string(&p).map_err(|e| {
                format!("failed to read '{}': {e}", p.display())
            })?;
            return Ok((p, parse_solar_csound_data(&text)?));
        }
        checked.push(p);
    }
    Err(format!(
        "solar_csound.data not found (set SPYRES_DATA_DIR or MESA_DIR); checked: {}",
        checked
            .iter()
            .map(|p| p.display().to_string())
            .collect::<Vec<_>>()
            .join(", ")
    ))
}

/// Evaluates MESA's `calc_current_rms`
/// (`simplex_search_run_support.f90:1591-1666`): `dq`-weighted face sound
/// speed interpolated with monotonic cubic Hermite interpolation
/// ([`pchip_eval`]) onto `R_SUN * data_r[i]`, unweighted point RMS (`dr = 1`,
/// line 1653) over `SOLAR_CS_MIN_R_RSUN <= data_r[i] <= SOLAR_CS_MAX_R_RSUN`.
///
/// # Errors
/// Returns an error if input slices mismatch, have length `< 2`, contain no
/// points in range, or interpolation fails.
pub fn calc_solar_cs_rms(
    r_cm: &[f64],
    cs_cell: &[f64],
    dq: &[f64],
    data: &[(f64, f64)],
) -> Result<f64, String> {
    let nz = r_cm.len();
    if nz < 2 || cs_cell.len() != nz || dq.len() != nz {
        return Err(format!(
            "calc_solar_cs_rms: need matching slices of len >= 2, got ({}, {}, {})",
            r_cm.len(),
            cs_cell.len(),
            dq.len()
        ));
    }
    let mut cs_face = vec![0.0; nz];
    cs_face[0] = cs_cell[0];
    for k in 1..nz {
        let wsum = dq[k - 1] + dq[k];
        cs_face[k] = (cs_cell[k] * dq[k - 1] + cs_cell[k - 1] * dq[k]) / wsum;
    }
    let mut sum_y2 = 0.0_f64;
    let mut count = 0_u64;
    for &(r_rsun, cs_obs) in data {
        if !(SOLAR_CS_MIN_R_RSUN..=SOLAR_CS_MAX_R_RSUN).contains(&r_rsun) {
            continue;
        }
        let cs_mod = pchip_eval(r_cm, &cs_face, r_rsun * R_SUN)?;
        let rel = (cs_mod - cs_obs) / cs_obs;
        sum_y2 += rel * rel;
        count += 1;
    }
    if count == 0 {
        return Err("calc_solar_cs_rms: no data points in [0.094, 0.94] Rsun"
            .to_owned());
    }
    #[allow(clippy::cast_precision_loss)]
    Ok((sum_y2 / count as f64).sqrt())
}

/// Computes the next-timestep cap in years matching
/// `simplex_search_run_support.f90:1067-1114`.
#[must_use]
#[allow(clippy::cast_possible_truncation)]
pub fn age_target_max_yr_dt(
    star_age_yr: f64,
    age_target_yr: f64,
    num_smaller_steps: i64,
    dt_smaller_yr: f64,
    reduction_factor: f64,
    max_yr_dt: &mut f64,
    using_revised: &mut bool,
    revised_max_yr_dt: &mut f64,
) -> Option<f64> {
    if age_target_yr <= star_age_yr
        || num_smaller_steps <= 0
        || dt_smaller_yr <= 0.0
    {
        return None;
    }
    let remaining_years = age_target_yr - star_age_yr;
    if *using_revised {
        *max_yr_dt = *revised_max_yr_dt;
    }
    let n = (remaining_years / *max_yr_dt + 1.0e-6).floor() as i64;
    if remaining_years <= *max_yr_dt {
        *max_yr_dt = remaining_years;
        *using_revised = true;
        *revised_max_yr_dt = remaining_years;
        return Some(remaining_years);
    }
    if n <= num_smaller_steps {
        let prev_max = *max_yr_dt;
        let i = (remaining_years / dt_smaller_yr + 1.0e-6).floor() as i64;
        let denom = if ((i as f64) + 1.0e-9) * dt_smaller_yr < remaining_years {
            (i + 1) as f64
        } else {
            i.max(1) as f64
        };
        *max_yr_dt = remaining_years / denom;
        let min_max = prev_max * reduction_factor;
        if *max_yr_dt < min_max {
            *max_yr_dt = min_max;
        }
        *using_revised = true;
        *revised_max_yr_dt = *max_yr_dt;
        return Some(*max_yr_dt);
    }
    None
}

/// One term of the `simplex_solar_calibration` `chi^2` diagnostic.
#[derive(Debug, Clone)]
pub struct Chi2Term {
    /// Term name (`logL`, `surface_Z_div_X`, `surface_He`, `Rcz`, `solar_cs_rms`, or `my_var1_name`).
    pub name: String,
    /// Model value.
    pub value: f64,
    /// Target value.
    pub target: f64,
    /// Uncertainty sigma.
    pub sigma: f64,
    /// `((value - target) / sigma)^2`.
    pub chi2: f64,
}

/// Hook set for `star/test_suite/simplex_solar_calibration`.
#[derive(Debug, Clone)]
pub struct SimplexSolarHooks {
    /// `x_ctrl(1)` mesh-function weight (`gradr_grada_mesh_fcn_data`).
    pub weight: f64,
    /// `x_ctrl(2)` mesh-function transition width.
    pub width: f64,
    /// `x_ctrl(3)` mesh-function center offset.
    pub center: f64,
    /// Parsed `&simplex_search_controls` (present in the solar calibration stage).
    controls: Option<SimplexSearchControls>,
    /// Start overrides produced from `controls`.
    overrides: Vec<ControlOverride>,
    /// Initial `max_years_for_timestep` (`controls.defaults`).
    max_yr_dt: f64,
    /// `reduction_factor_for_max_timestep` (`controls.defaults:1024`, `0.98`).
    reduction_factor: f64,
    /// `surface_avg_abundance_dq` (`controls.defaults:847`, `1e-8`).
    surface_avg_abundance_dq: f64,
    /// Stateful `simplex_using_revised_max_yr_dt`.
    using_revised_max_yr_dt: bool,
    /// Stateful `simplex_revised_max_yr_dt`.
    revised_max_yr_dt: f64,
    /// Last accepted `(log_l, log_teff)` from `FinishView::row`.
    last_phot: Option<(f64, f64)>,
}

impl SimplexSolarHooks {
    /// Parses `x_ctrl(1..=3)` and, when running the solar stage (not
    /// `create_pre_main_sequence_model = .true.`), loads
    /// `inlist_simplex_search_controls` and constructs start overrides.
    ///
    /// # Errors
    /// Returns an error if a value fails to parse, an unknown key appears in
    /// `&simplex_search_controls`, or `just_do_first_values = .false.`.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let weight = match values.value("x_ctrl(1)") {
            Some(v) => parse_f64(&v, "x_ctrl(1)")?,
            None => 500.0,
        };
        let width = match values.value("x_ctrl(2)") {
            Some(v) => parse_f64(&v, "x_ctrl(2)")?,
            None => 0.02,
        };
        let center = match values.value("x_ctrl(3)") {
            Some(v) => parse_f64(&v, "x_ctrl(3)")?,
            None => 0.0,
        };
        let max_yr_dt = match values.value("max_years_for_timestep") {
            Some(v) => parse_f64(&v, "max_years_for_timestep")?,
            None => 1.0e7,
        };
        let reduction_factor =
            match values.value("reduction_factor_for_max_timestep") {
                Some(v) => parse_f64(&v, "reduction_factor_for_max_timestep")?,
                None => 0.98,
            };
        let surface_avg_abundance_dq =
            match values.value("surface_avg_abundance_dq") {
                Some(v) => parse_f64(&v, "surface_avg_abundance_dq")?,
                None => 1.0e-8,
            };
        let is_prems = match values.value("create_pre_main_sequence_model") {
            Some(v) => parse_bool(&v, "create_pre_main_sequence_model")?,
            None => false,
        };
        let (controls, overrides) = if !is_prems {
            if let Some(dir) = values.case_dir() {
                if dir.join(SIMPLEX_EXTRA_NAMELIST_FILE).is_file() {
                    let ctl = SimplexSearchControls::load(dir)?;
                    let ov = ctl.build_start_overrides()?;
                    (Some(ctl), ov)
                } else {
                    (None, Vec::new())
                }
            } else {
                (None, Vec::new())
            }
        } else {
            (None, Vec::new())
        };
        Ok(Self {
            weight,
            width,
            center,
            controls,
            overrides,
            max_yr_dt,
            reduction_factor,
            surface_avg_abundance_dq,
            using_revised_max_yr_dt: false,
            revised_max_yr_dt: max_yr_dt,
            last_phot: None,
        })
    }

    fn age_target_params(
        &self,
    ) -> Result<Option<(f64, i64, f64, bool, bool, f64)>, String> {
        let Some(ctl) = &self.controls else {
            return Ok(None);
        };
        let eval_at_target =
            ctl.get_bool("eval_chi2_at_target_age_only", false)?;
        let include_age = ctl.get_bool("include_age_in_chi2", false)?;
        if !eval_at_target && !include_age {
            return Ok(None);
        }
        let age_target = ctl.get_f64("age_target", -1.0)?;
        let num_smaller =
            ctl.get_i64("num_smaller_steps_before_age_target", 50)?;
        let dt_smaller =
            ctl.get_f64("dt_for_smaller_steps_before_age_target", 6.5e5)?;
        let max_age_chi2 = ctl.get_f64("max_age_for_chi2", 1.0e99)?;
        Ok(Some((
            age_target,
            num_smaller,
            dt_smaller,
            eval_at_target,
            include_age,
            max_age_chi2,
        )))
    }
}

impl StarHooks for SimplexSolarHooks {
    fn declaration(&self) -> &Declaration {
        &SIMPLEX_SOLAR_DECL
    }

    fn extra_namelists(&self) -> &'static [&'static str] {
        &["simplex_search_controls"]
    }

    fn wants_csound(&self) -> bool {
        self.controls.is_some()
    }

    fn control_overrides(&self) -> Vec<ControlOverride> {
        self.overrides.clone()
    }

    fn other_mesh_functions(&self) -> Option<OtherMeshRule> {
        let (weight, width, center) = (self.weight, self.width, self.center);
        Some(std::sync::Arc::new(move |view, out| {
            gradr_grada_mesh_fcn(
                view.gradr, view.grada, weight, width, center, out,
            )
        }))
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        self.last_phot = Some((view.row.log_l, view.row.log_teff));
        let Some((age_target, _, _, eval_at_target, include_age, max_age_chi2)) =
            self.age_target_params()?
        else {
            return Ok(StepAction::Continue);
        };
        let age_yr = view.state.age / YEAR;
        if include_age && age_yr >= max_age_chi2 {
            return Ok(StepAction::Terminate(
                "have reached max_age_for_chi2".to_owned(),
            ));
        }
        if eval_at_target && age_yr >= age_target {
            return Ok(StepAction::Terminate(
                "have reached age_target".to_owned(),
            ));
        }
        Ok(StepAction::Continue)
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        let Some((age_target, num_smaller, dt_smaller, _, _, _)) =
            self.age_target_params()?
        else {
            return Ok(StepEdit::default());
        };
        let age_yr = view.state.age / YEAR;
        let cap_yr = age_target_max_yr_dt(
            age_yr,
            age_target,
            num_smaller,
            dt_smaller,
            self.reduction_factor,
            &mut self.max_yr_dt,
            &mut self.using_revised_max_yr_dt,
            &mut self.revised_max_yr_dt,
        );
        Ok(StepEdit {
            max_dt: cap_yr.map(|yr| yr * YEAR),
            ..StepEdit::default()
        })
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let Some(ctl) = &self.controls else {
            return Ok(None);
        };
        let (log_l, teff) = match self.last_phot {
            Some((ll, lt)) => (ll, 10.0_f64.powf(lt)),
            None => {
                let r_surf = view.state.ln_r[0].exp();
                let l_surf = view.report.l_surf().max(1.0);
                (
                    (l_surf / L_SUN).log10(),
                    (l_surf / (FOUR_PI * r_surf * r_surf * SIGMA_SB))
                        .powf(0.25),
                )
            }
        };
        let surf = SurfaceAbundances::from_state(
            view.state,
            view.species,
            self.surface_avg_abundance_dq,
        );
        let z_div_x = surf.z_div_x();
        let surf_he = surf.surface_he();
        let r_cm: Vec<f64> =
            view.state.ln_r.iter().map(|&lr| lr.exp()).collect();
        let mix_class = view
            .end_diags
            .and_then(|d| d.mixing_type.as_deref())
            .ok_or(
            "simplex_solar_calibration: missing end mixing_type for Rcz",
        )?;
        let rcz = find_rcz_rsun(&r_cm, mix_class).ok_or(
            "simplex_solar_calibration: could not locate surface convection zone base (Rcz)",
        )?;
        let csound = view.end_diags.and_then(|d| d.csound.as_deref()).ok_or(
            "simplex_solar_calibration: missing end csound for solar_cs_rms",
        )?;
        let (cs_path, cs_data) = load_solar_csound_data()?;
        let cs_rms =
            calc_solar_cs_rms(&r_cm, csound, view.report.dq(), &cs_data)?;

        let mut terms = Vec::new();
        let mut push_term = |include_key: &str,
                             target_key: &str,
                             sigma_key: &str,
                             label: String,
                             val: f64|
         -> Result<(), String> {
            if ctl.get_bool(include_key, false)? {
                let target = ctl.get_f64(target_key, 0.0)?;
                let sigma = ctl.get_f64(sigma_key, 0.0)?;
                if sigma > 0.0 {
                    let d = (val - target) / sigma;
                    terms.push(Chi2Term {
                        name: label,
                        value: val,
                        target,
                        sigma,
                        chi2: d * d,
                    });
                }
            }
            Ok(())
        };
        push_term(
            "include_logl_in_chi2",
            "logl_target",
            "logl_sigma",
            "logL".to_owned(),
            log_l,
        )?;
        push_term(
            "include_surface_z_div_x_in_chi2",
            "surface_z_div_x_target",
            "surface_z_div_x_sigma",
            "surface_Z_div_X".to_owned(),
            z_div_x,
        )?;
        push_term(
            "include_surface_he_in_chi2",
            "surface_he_target",
            "surface_he_sigma",
            "surface_He".to_owned(),
            surf_he,
        )?;
        push_term(
            "include_rcz_in_chi2",
            "rcz_target",
            "rcz_sigma",
            "Rcz".to_owned(),
            rcz,
        )?;
        push_term(
            "include_solar_cs_rms_in_chi2",
            "solar_cs_rms_target",
            "solar_cs_rms_sigma",
            "solar_cs_rms".to_owned(),
            cs_rms,
        )?;
        let my_var1_name = ctl.get_str("my_var1_name", "my_var1");
        push_term(
            "include_my_var1_in_chi2",
            "my_var1_target",
            "my_var1_sigma",
            my_var1_name,
            teff,
        )?;

        #[allow(clippy::cast_precision_loss)]
        let chi2 = if terms.is_empty() {
            f64::NAN
        } else {
            terms.iter().map(|t| t.chi2).sum::<f64>() / (terms.len() as f64)
        };
        let mesa_refs = [
            ("logL", 0.000_855_29_f64),
            ("surface_Z_div_X", 9.1357),
            ("surface_He", 2.3333),
            ("Rcz", 1.8490),
            ("solar_cs_rms", 7.9353),
            ("my_Teff", 0.005_401_8),
        ];
        let mut lines = vec![format!(
            "simplex_solar_calibration: solar_csound.data = {}",
            cs_path.display()
        )];
        let mut values = Vec::new();
        for t in &terms {
            let mref = mesa_refs
                .iter()
                .find(|(n, _)| *n == t.name)
                .map_or("n/a".to_owned(), |(_, v)| format!("{v:.6}"));
            lines.push(format!(
                "chi2_term {:16} val={:12.6e} target={:12.6e} sigma={:10.3e} \
                 chi2={:10.6} (MESA 26.4.1 ref={mref})",
                t.name, t.value, t.target, t.sigma, t.chi2
            ));
        }
        lines.push(format!(
            "chi2 total = {chi2:.6} (n={}, MESA 26.4.1 ref=3.54327)",
            terms.len()
        ));
        values.push(("chi2", chi2));
        values.push(("surface_Z_div_X", z_div_x));
        values.push(("surface_He", surf_he));
        values.push(("Rcz", rcz));
        values.push(("solar_cs_rms", cs_rms));
        values.push(("Teff", teff));
        Ok(Some(Ending {
            values,
            lines,
            verdict: CheckVerdict::None,
        }))
    }
}

/// Declaration of `star/test_suite/simplex_solar_calibration/src/run_star_extras.f90`
/// at MESA `26.4.1`.
///
/// Extra namelist files read by [`SimplexSolarHooks::from_values`]:
/// `inlist_simplex_search_controls` (`&simplex_search_controls`) and chained
/// `extra_simplex_search_inlist{1..5}_name` (`inlist_simplex_search_controls_solar`).
pub const SIMPLEX_SOLAR_DECL: Declaration = Declaration {
    extras_sha256:
        "170fb4d63c9b356ae99b7f0634d6d4eee55fb53b6495a341db43ff898bbdd280",
    controls: &[
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("other_mesh_functions"),
            reads: "src/run_star_extras.f90:237",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("other_mesh_functions"),
            reads: "src/run_star_extras.f90:238",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("other_mesh_functions"),
            reads: "src/run_star_extras.f90:239",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_mesh_functions",
        usage: OtherUse::Hook("other_mesh_functions"),
        reads: "src/run_star_extras.f90:61,62",
    }],
    not_written: &[],
};

#[cfg(test)]
mod tests {
    use super::*;

    fn temp_case_dir(tag: &str) -> PathBuf {
        let p = std::env::temp_dir()
            .join(format!("spyres_simplex_test_{tag}_{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&p);
        std::fs::create_dir_all(&p).expect("mkdir");
        p
    }

    #[test]
    fn gradr_grada_mesh_fcn_matches_formula_and_clamps_tanh_arg() {
        let gradr = [0.4, 0.4 + 0.02, 20.0];
        let grada = [0.4, 0.4, 0.0];
        let mut out = [0.0; 3];
        gradr_grada_mesh_fcn(&gradr, &grada, 500.0, 0.02, 0.0, &mut out)
            .expect("mesh fcn");
        assert_eq!(out[0], 0.0);
        assert!((out[1] - 500.0 * 1.0_f64.tanh() * 0.02).abs() <= 1.0e-14);
        assert!((out[2] - 500.0 * 0.02).abs() <= 1.0e-14);
        assert!(gradr_grada_mesh_fcn(
            &gradr, &grada, 500.0, 0.0, 0.0, &mut out
        )
        .is_err());
    }

    #[test]
    fn parse_and_calc_solar_cs_rms_filters_range_and_is_unweighted() {
        use std::fmt::Write as _;
        let mut text = String::new();
        for i in 1..=11 {
            let _ = writeln!(text, "# header {i}");
        }
        text.push_str("0.05  9.9e7  1.0e7\n");
        text.push_str("0.20  9.9e7  1.0e7\n");
        text.push_str("0.80  9.9e7  2.0e7\n");
        text.push_str("0.98  9.9e7  3.0e7\n");
        let data = parse_solar_csound_data(&text).expect("parse");
        assert_eq!(data.len(), 4);
        assert_eq!(data[2], (0.80, 2.0e7));

        let r_u = [1.0 * R_SUN, 0.5 * R_SUN, 0.0];
        let cs_u = [1.0e7, 1.0e7, 1.0e7];
        let dq_u = [0.5, 0.5, 0.0];
        let pts = [(0.05, 9.0e7), (0.20, 1.0e7), (0.80, 1.1e7), (0.98, 9.0e7)];
        let rms = calc_solar_cs_rms(&r_u, &cs_u, &dq_u, &pts).expect("rms");
        let want = (((0.1_f64 / 1.1).powi(2)) / 2.0).sqrt();
        assert!((rms - want).abs() <= 1.0e-14, "got {rms}, want {want}");
    }

    #[test]
    fn simplex_namelist_refuses_unknown_key_and_false_just_do_first_values() {
        let dir = temp_case_dir("rejects");
        std::fs::write(
            dir.join(SIMPLEX_EXTRA_NAMELIST_FILE),
            "&simplex_search_controls\n  just_do_first_values = .true.\n  bogus_key = 42\n/\n",
        )
        .expect("write");
        let err = SimplexSearchControls::load(&dir).expect_err("unknown key");
        assert!(err.contains("bogus_key"), "unexpected err: {err}");

        std::fs::write(
            dir.join(SIMPLEX_EXTRA_NAMELIST_FILE),
            "&simplex_search_controls\n  just_do_first_values = .false.\n/\n",
        )
        .expect("write");
        let err = SimplexSearchControls::load(&dir)
            .expect_err("just_do_first_values=.false.");
        assert!(
            err.contains("just_do_first_values"),
            "unexpected err: {err}"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn simplex_start_overrides_match_fortran_formulas_and_chain_inlist() {
        let dir = temp_case_dir("overrides");
        std::fs::write(
            dir.join(SIMPLEX_EXTRA_NAMELIST_FILE),
            "&simplex_search_controls\n\
               read_extra_simplex_search_inlist1 = .true.\n\
               extra_simplex_search_inlist1_name = 'extra_solar'\n\
             /\n",
        )
        .expect("write root");
        std::fs::write(
            dir.join("extra_solar"),
            "&simplex_search_controls\n\
               just_do_first_values = .true.\n\
               first_FeH = 0.0995779410d0\n\
               first_Y = 0.2772395386d0\n\
               first_alpha = 1.9446893445d0\n\
               first_f_ov = 0.0314081331d0\n\
               f0_ov_div_f_ov = 1\n\
               Z_div_X_solar = 0.02293d0\n\
               first_mass = 1d0\n\
               Y_frac_he3 = 1d-4\n\
             /\n",
        )
        .expect("write extra");
        let ctl = SimplexSearchControls::load(&dir).expect("load");
        let ovs = ctl.build_start_overrides().expect("overrides");
        let find = |g: &str, n: &str, s: Option<usize>| {
            ovs.iter()
                .find(|o| o.group == g && o.name == n && o.subscript == s)
                .unwrap_or_else(|| panic!("missing {g}.{n}({s:?})"))
        };
        let zx = 0.02293_f64 * 10.0_f64.powf(0.099_577_941_0);
        let y = 0.277_239_538_6_f64;
        let x = (1.0 - y) / (1.0 + zx);
        let h1: f64 =
            find("star_job", "initial_h1", None).value.parse().unwrap();
        let he3: f64 =
            find("star_job", "initial_he3", None).value.parse().unwrap();
        let he4: f64 =
            find("star_job", "initial_he4", None).value.parse().unwrap();
        let f0: f64 = find("controls", "overshoot_f0", Some(1))
            .value
            .parse()
            .unwrap();
        assert!((h1 - x).abs() <= 1.0e-15);
        assert!((he3 - 1.0e-4 * y).abs() <= 1.0e-15);
        assert!((he4 - (y - 1.0e-4 * y)).abs() <= 1.0e-15);
        assert!((f0 - 0.031_408_133_1).abs() <= 1.0e-15);
        assert!(find("controls", "mixing_length_alpha", None)
            .source
            .contains("extra_solar:5"));
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn age_target_step_cap_matches_mesa_rule() {
        let mut max_dt = 1.0e7_f64;
        let mut using_rev = false;
        let mut rev = max_dt;
        // Far from target: no cap.
        assert_eq!(
            age_target_max_yr_dt(
                1.0e9,
                4.61e9,
                200,
                1.0e6,
                0.98,
                &mut max_dt,
                &mut using_rev,
                &mut rev
            ),
            None
        );
        // Within 200 * 1e7 = 2e9 yr: caps smoothly (bounded below by 0.98 * prev).
        let cap = age_target_max_yr_dt(
            4.5e9,
            4.61e9,
            200,
            1.0e6,
            0.98,
            &mut max_dt,
            &mut using_rev,
            &mut rev,
        )
        .expect("cap");
        assert!((cap - 0.98 * 1.0e7).abs() <= 1.0e-6);
        // Very close to target: caps to exact remaining years.
        let mut max_dt2 = 1.0e6_f64;
        let mut ur2 = false;
        let mut rev2 = max_dt2;
        let cap2 = age_target_max_yr_dt(
            4.609_5e9,
            4.61e9,
            200,
            1.0e6,
            0.98,
            &mut max_dt2,
            &mut ur2,
            &mut rev2,
        )
        .expect("final cap");
        assert!((cap2 - 5.0e5).abs() <= 1.0e-6);
    }
}
