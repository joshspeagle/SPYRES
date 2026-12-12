// SPDX-License-Identifier: GPL-3.0-or-later
//! `from_file` parameter table reader and `&astero_search_controls`
//! namelist serializer (`astero/private/astero_run_support.f90:277-318`,
//! `astero/public/astero_def.f90:911-940`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_star::StarError;

use crate::inlist::controls::{AsteroParamSet, AsteroSearchControls};

impl AsteroSearchControls {
    /// Returns the initial parameter set (`first_*`).
    #[must_use]
    pub fn first_params(&self) -> AsteroParamSet {
        AsteroParamSet {
            initial_mass: self.mass.first,
            initial_y: self.y.first,
            initial_feh: self.feh_param.first,
            alpha: self.alpha.first,
            f_ov: self.f_ov.first,
            my_param1: self.my_param[0].first,
            my_param2: self.my_param[1].first,
            my_param3: self.my_param[2].first,
        }
    }

    /// Reads candidate parameter rows from `filename_for_parameters` (`from_file`).
    pub fn read_parameters_from_file(
        &self,
        case_dir: &Path,
    ) -> Result<Vec<AsteroParamSet>, StarError> {
        let fname = self.filename_for_parameters.trim();
        if fname.is_empty() || fname.eq_ignore_ascii_case("undefined") {
            return Err(StarError::InvalidInput(String::from(
                "search_type = 'from_file' requires a non-empty filename_for_parameters",
            )));
        }
        let path = case_dir.join(fname);
        let text = fs::read_to_string(&path).map_err(|e| {
            StarError::IoError(format!(
                "failed to open filename_for_parameters '{}': {e}",
                path.display()
            ))
        })?;
        let mut out = Vec::new();
        let mut skipped_header = false;
        for (line_idx, line) in text.lines().enumerate() {
            let trimmed = line.split('!').next().unwrap_or("").trim();
            if trimmed.is_empty() {
                continue;
            }
            let tokens: Vec<&str> = trimmed.split_whitespace().collect();
            let is_col_numbers = tokens.len() >= 3
                && tokens[0].trim() == "1"
                && tokens[1].trim() == "2"
                && tokens[2].trim() == "3";
            if !skipped_header {
                skipped_header = true;
                // Skip non-numeric column header row or `"1 2 3 ..."` index line.
                let first_is_header = tokens
                    .first()
                    .and_then(|t| {
                        t.replace(['d', 'D'], "e").parse::<f64>().ok()
                    })
                    .is_none();
                if first_is_header || is_col_numbers {
                    continue;
                }
            } else if is_col_numbers {
                continue;
            }
            let parse_col = |col_idx: isize,
                             fallback: f64,
                             name: &str,
                             required: bool|
             -> Result<f64, StarError> {
                // `do_get_parameters_from_file`
                // (`astero/private/astero_run_support.f90:277-318`) only reads
                // `filedata(file_column_for_param(i))` when `vary_param(i)` is
                // true; non-varied parameters keep `first_param(i)`
                // (`extras_support.f90:974-988`).
                if !required {
                    return Ok(fallback);
                }
                if col_idx <= 0 {
                    return Err(StarError::InvalidInput(format!(
                        "need to set positive file_column_for_param for varied parameter '{name}'"
                    )));
                }
                let idx = (col_idx as usize) - 1;
                let Some(tok) = tokens.get(idx) else {
                    if required {
                        return Err(StarError::IoError(format!(
                            "missing column {col_idx} ({name}) at {}:{}: row has {} column(s)",
                            path.display(),
                            line_idx + 1,
                            tokens.len()
                        )));
                    }
                    return Ok(fallback);
                };
                let v = tok
                    .replace(['d', 'D'], "e")
                    .parse::<f64>()
                    .map_err(|e| {
                        StarError::IoError(format!(
                            "invalid float '{tok}' in column {col_idx} ({name}) at {}:{}: {e}",
                            path.display(),
                            line_idx + 1
                        ))
                    })?;
                if !v.is_finite() {
                    if required {
                        return Err(StarError::IoError(format!(
                            "non-finite value '{tok}' in column {col_idx} ({name}) at {}:{}",
                            path.display(),
                            line_idx + 1
                        )));
                    }
                    return Ok(fallback);
                }
                Ok(v)
            };
            let mut p = self.first_params();
            p.initial_mass = parse_col(
                self.file_column_for_mass,
                p.initial_mass,
                "initial_mass",
                self.mass.vary,
            )?;
            p.initial_y = parse_col(
                self.file_column_for_y,
                p.initial_y,
                "initial_y",
                self.y.vary,
            )?;
            p.initial_feh = parse_col(
                self.file_column_for_feh,
                p.initial_feh,
                "initial_feh",
                self.feh_param.vary,
            )?;
            p.alpha = parse_col(
                self.file_column_for_alpha,
                p.alpha,
                "alpha",
                self.alpha.vary,
            )?;
            p.f_ov = parse_col(
                self.file_column_for_f_ov,
                p.f_ov,
                "f_ov",
                self.f_ov.vary,
            )?;
            p.my_param1 = parse_col(
                self.file_column_for_my_param[0],
                p.my_param1,
                "my_param1",
                self.my_param[0].vary,
            )?;
            p.my_param2 = parse_col(
                self.file_column_for_my_param[1],
                p.my_param2,
                "my_param2",
                self.my_param[1].vary,
            )?;
            p.my_param3 = parse_col(
                self.file_column_for_my_param[2],
                p.my_param3,
                "my_param3",
                self.my_param[2].vary,
            )?;
            out.push(p);
            if self.max_num_from_file > 0
                && out.len() >= (self.max_num_from_file as usize)
            {
                break;
            }
        }
        if out.is_empty() {
            return Err(StarError::IoError(format!(
                "no candidate parameter rows found in '{}'",
                path.display()
            )));
        }
        Ok(out)
    }

    /// Formats the `&astero_search_controls` namelist (`write_astero_search_controls`,
    /// `astero/public/astero_def.f90:911-940`).
    #[must_use]
    pub fn format_namelist(&self) -> String {
        let fb = |v: bool| if v { ".true." } else { ".false." };
        let fq = |s: &str| format!("'{}'", s.replace('\'', "''"));
        let mut out = String::from("&astero_search_controls\n");
        let _ = writeln!(
            out,
            "   chi2_seismo_fraction = {:.16e}",
            self.weights.chi2_seismo_fraction
        );
        let _ = writeln!(
            out,
            "   chi2_seismo_delta_nu_fraction = {:.16e}",
            self.weights.chi2_seismo_delta_nu_fraction
        );
        let _ = writeln!(
            out,
            "   chi2_seismo_nu_max_fraction = {:.16e}",
            self.weights.chi2_seismo_nu_max_fraction
        );
        let _ = writeln!(
            out,
            "   chi2_seismo_r_010_fraction = {:.16e}",
            self.weights.chi2_seismo_r_010_fraction
        );
        let _ = writeln!(
            out,
            "   chi2_seismo_r_02_fraction = {:.16e}",
            self.weights.chi2_seismo_r_02_fraction
        );
        let _ = writeln!(
            out,
            "   normalize_chi2_seismo_frequencies = {}",
            fb(self.weights.normalize_chi2_seismo_frequencies)
        );
        let _ = writeln!(
            out,
            "   normalize_chi2_seismo_r_010 = {}",
            fb(self.weights.normalize_chi2_seismo_r_010)
        );
        let _ = writeln!(
            out,
            "   normalize_chi2_seismo_r_02 = {}",
            fb(self.weights.normalize_chi2_seismo_r_02)
        );
        let _ = writeln!(
            out,
            "   normalize_chi2_spectro = {}",
            fb(self.weights.normalize_chi2_spectro)
        );
        let _ = writeln!(
            out,
            "   trace_chi2_seismo_delta_nu_info = {}",
            fb(self.trace_chi2_seismo_delta_nu_info)
        );
        let _ = writeln!(
            out,
            "   trace_chi2_seismo_nu_max_info = {}",
            fb(self.trace_chi2_seismo_nu_max_info)
        );
        let _ = writeln!(
            out,
            "   trace_chi2_seismo_ratios_info = {}",
            fb(self.trace_chi2_seismo_ratios_info)
        );
        let _ = writeln!(
            out,
            "   trace_chi2_seismo_frequencies_info = {}",
            fb(self.trace_chi2_seismo_frequencies_info)
        );
        let _ = writeln!(
            out,
            "   trace_chi2_spectro_info = {}",
            fb(self.trace_chi2_spectro_info)
        );
        let _ = writeln!(out, "   trace_limits = {}", fb(self.trace_limits));
        let _ = writeln!(
            out,
            "   trace_time_in_oscillation_code = {}",
            fb(self.trace_time_in_oscillation_code)
        );
        let _ = writeln!(out, "   search_type = {}", fq(&self.search_type));
        let _ = writeln!(
            out,
            "   oscillation_code = {}",
            fq(&self.oscillation_code)
        );
        let _ =
            writeln!(out, "   gyre_input_file = {}", fq(&self.gyre_input_file));
        let _ = writeln!(out, "   gyre_non_ad = {}", fb(self.gyre_non_ad));
        let _ = writeln!(
            out,
            "   correction_scheme = {}",
            fq(&self.correction_scheme)
        );
        let _ = writeln!(out, "   correction_b = {:.16e}", self.correction_b);
        let _ = writeln!(
            out,
            "   correction_factor = {:.16e}",
            self.correction_factor
        );
        let _ =
            writeln!(out, "   surf_coef1_name = {}", fq(&self.surf_coef1_name));
        let _ =
            writeln!(out, "   surf_coef2_name = {}", fq(&self.surf_coef2_name));
        let _ = writeln!(
            out,
            "   save_next_best_at_higher_frequency = {}",
            fb(self.save_next_best_at_higher_frequency)
        );
        let _ = writeln!(
            out,
            "   save_next_best_at_lower_frequency = {}",
            fb(self.save_next_best_at_lower_frequency)
        );
        let _ = writeln!(
            out,
            "   astero_results_directory = {}",
            fq(&self.astero_results_directory)
        );
        let _ = writeln!(
            out,
            "   astero_results_dbl_format = {}",
            fq(&self.astero_results_dbl_format)
        );
        let _ = writeln!(
            out,
            "   astero_results_int_format = {}",
            fq(&self.astero_results_int_format)
        );
        let _ = writeln!(
            out,
            "   astero_results_txt_format = {}",
            fq(&self.astero_results_txt_format)
        );
        let _ = writeln!(
            out,
            "   write_best_model_data_for_each_sample = {}",
            fb(self.write_best_model_data_for_each_sample)
        );
        let _ = writeln!(out, "   num_digits = {}", self.num_digits);
        let _ = writeln!(
            out,
            "   sample_results_prefix = {}",
            fq(&self.sample_results_prefix)
        );
        let _ = writeln!(
            out,
            "   sample_results_postfix = {}",
            fq(&self.sample_results_postfix)
        );
        let _ =
            writeln!(out, "   model_num_digits = {}", self.model_num_digits);
        let _ = writeln!(
            out,
            "   write_fgong_for_each_model = {}",
            fb(self.write_fgong_for_each_model)
        );
        let _ = writeln!(out, "   fgong_prefix = {}", fq(&self.fgong_prefix));
        let _ = writeln!(out, "   fgong_postfix = {}", fq(&self.fgong_postfix));
        let _ = writeln!(
            out,
            "   write_fgong_for_best_model = {}",
            fb(self.write_fgong_for_best_model)
        );
        let _ = writeln!(
            out,
            "   best_model_fgong_filename = {}",
            fq(&self.best_model_fgong_filename)
        );
        let _ = writeln!(
            out,
            "   write_gyre_for_each_model = {}",
            fb(self.write_gyre_for_each_model)
        );
        let _ = writeln!(out, "   gyre_prefix = {}", fq(&self.gyre_prefix));
        let _ = writeln!(out, "   gyre_postfix = {}", fq(&self.gyre_postfix));
        let _ = writeln!(
            out,
            "   max_num_gyre_points = {}",
            self.max_num_gyre_points
        );
        let _ = writeln!(
            out,
            "   write_gyre_for_best_model = {}",
            fb(self.write_gyre_for_best_model)
        );
        let _ = writeln!(
            out,
            "   best_model_gyre_filename = {}",
            fq(&self.best_model_gyre_filename)
        );
        let _ = writeln!(
            out,
            "   write_profile_for_best_model = {}",
            fb(self.write_profile_for_best_model)
        );
        let _ = writeln!(
            out,
            "   best_model_profile_filename = {}",
            fq(&self.best_model_profile_filename)
        );
        let _ = writeln!(
            out,
            "   save_model_for_best_model = {}",
            fb(self.save_model_for_best_model)
        );
        let _ = writeln!(
            out,
            "   best_model_save_model_filename = {}",
            fq(&self.best_model_save_model_filename)
        );
        let _ = writeln!(
            out,
            "   save_info_for_last_model = {}",
            fb(self.save_info_for_last_model)
        );
        let _ = writeln!(
            out,
            "   last_model_save_info_filename = {}",
            fq(&self.last_model_save_info_filename)
        );
        let _ = writeln!(out, "   save_controls = {}", fb(self.save_controls));
        let _ = writeln!(
            out,
            "   save_controls_filename = {}",
            fq(&self.save_controls_filename)
        );
        let _ = writeln!(
            out,
            "   save_mode_model_number = {}",
            self.save_mode_model_number
        );
        let _ = writeln!(
            out,
            "   save_mode_filename = {}",
            fq(&self.save_mode_filename)
        );
        let _ = writeln!(out, "   el_to_save = {}", self.el_to_save);
        let _ = writeln!(out, "   order_to_save = {}", self.order_to_save);
        let _ = writeln!(out, "   em_to_save = {}", self.em_to_save);
        let _ = writeln!(out, "   adipls_irotkr = {}", self.adipls_irotkr);
        let _ = writeln!(out, "   adipls_nprtkr = {}", self.adipls_nprtkr);
        let _ = writeln!(out, "   adipls_igm1kr = {}", self.adipls_igm1kr);
        let _ = writeln!(out, "   adipls_npgmkr = {}", self.adipls_npgmkr);
        let _ =
            writeln!(out, "   add_atmosphere = {}", fb(self.add_atmosphere));
        let _ = writeln!(
            out,
            "   keep_surface_point = {}",
            fb(self.keep_surface_point)
        );
        let _ = writeln!(
            out,
            "   add_center_point = {}",
            fb(self.add_center_point)
        );
        let _ = writeln!(
            out,
            "   do_redistribute_mesh = {}",
            fb(self.do_redistribute_mesh)
        );
        let _ =
            writeln!(out, "   nu_lower_factor = {:.16e}", self.nu_lower_factor);
        let _ =
            writeln!(out, "   nu_upper_factor = {:.16e}", self.nu_upper_factor);
        let _ = writeln!(
            out,
            "   include_age_in_chi2_spectro = {}",
            fb(self.include_age_in_chi2_spectro)
        );
        let _ = writeln!(out, "   age_target = {:.16e}", self.age_target);
        let _ = writeln!(out, "   age_sigma = {:.16e}", self.age_sigma);
        let _ = writeln!(
            out,
            "   num_smaller_steps_before_age_target = {}",
            self.num_smaller_steps_before_age_target
        );
        let _ = writeln!(
            out,
            "   dt_for_smaller_steps_before_age_target = {:.16e}",
            self.dt_for_smaller_steps_before_age_target
        );
        let _ = writeln!(
            out,
            "   eval_chi2_at_target_age_only = {}",
            fb(self.eval_chi2_at_target_age_only)
        );
        let _ = writeln!(
            out,
            "   min_age_for_chi2 = {:.16e}",
            self.min_age_for_chi2.unwrap_or(-1.0)
        );
        let _ = writeln!(
            out,
            "   max_age_for_chi2 = {:.16e}",
            self.max_age_for_chi2.unwrap_or(-1.0)
        );
        let _ = writeln!(out, "   min_age_limit = {:.16e}", self.min_age_limit);
        let _ = writeln!(
            out,
            "   Lnuc_div_L_limit = {:.16e}",
            self.lnuc_div_l_limit
        );
        let _ = writeln!(
            out,
            "   sigmas_coeff_for_delta_nu_limit = {:.16e}",
            self.sigmas_coeff_for_delta_nu_limit
        );
        let _ =
            writeln!(out, "   f0_ov_div_f_ov = {:.16e}", self.f0_ov_div_f_ov);
        let _ = writeln!(
            out,
            "   chi2_spectroscopic_limit = {:.16e}",
            self.chi2_spectroscopic_limit
        );
        let _ = writeln!(
            out,
            "   chi2_radial_limit = {:.16e}",
            self.chi2_radial_limit
        );
        let _ = writeln!(
            out,
            "   chi2_delta_nu_limit = {:.16e}",
            self.chi2_delta_nu_limit
        );
        let _ = writeln!(
            out,
            "   max_yrs_dt_when_cold = {:.16e}",
            self.max_yrs_dt_when_cold
        );
        let _ = writeln!(
            out,
            "   max_yrs_dt_when_warm = {:.16e}",
            self.max_yrs_dt_when_warm
        );
        let _ = writeln!(
            out,
            "   max_yrs_dt_when_hot = {:.16e}",
            self.max_yrs_dt_when_hot
        );
        let _ = writeln!(
            out,
            "   max_yrs_dt_chi2_small_limit = {:.16e}",
            self.max_yrs_dt_chi2_small_limit
        );
        let _ = writeln!(
            out,
            "   chi2_limit_for_small_timesteps = {:.16e}",
            self.chi2_limit_for_small_timesteps
        );
        let _ = writeln!(
            out,
            "   max_yrs_dt_chi2_smaller_limit = {:.16e}",
            self.max_yrs_dt_chi2_smaller_limit
        );
        let _ = writeln!(
            out,
            "   chi2_limit_for_smaller_timesteps = {:.16e}",
            self.chi2_limit_for_smaller_timesteps
        );
        let _ = writeln!(
            out,
            "   max_yrs_dt_chi2_smallest_limit = {:.16e}",
            self.max_yrs_dt_chi2_smallest_limit
        );
        let _ = writeln!(
            out,
            "   chi2_limit_for_smallest_timesteps = {:.16e}",
            self.chi2_limit_for_smallest_timesteps
        );
        let _ = writeln!(
            out,
            "   chi2_search_limit1 = {:.16e}",
            self.chi2_search_limit1
        );
        let _ = writeln!(
            out,
            "   chi2_search_limit2 = {:.16e}",
            self.chi2_search_limit2
        );
        let _ = writeln!(
            out,
            "   limit_num_chi2_too_big = {}",
            self.limit_num_chi2_too_big
        );
        let _ = writeln!(
            out,
            "   chi2_relative_increase_limit = {:.16e}",
            self.chi2_relative_increase_limit
        );
        let _ = writeln!(
            out,
            "   avg_age_sigma_limit = {:.16e}",
            self.avg_age_sigma_limit
        );
        let _ = writeln!(
            out,
            "   avg_model_number_sigma_limit = {:.16e}",
            self.avg_model_number_sigma_limit
        );
        let _ = writeln!(
            out,
            "   min_num_samples_for_avg = {}",
            self.min_num_samples_for_avg
        );
        let _ = writeln!(
            out,
            "   max_num_samples_for_avg = {}",
            self.max_num_samples_for_avg
        );
        let _ =
            writeln!(out, "   Y_depends_on_Z = {}", fb(self.y_depends_on_z));
        let _ = writeln!(out, "   Y0 = {:.16e}", self.y0);
        let _ = writeln!(out, "   dYdZ = {:.16e}", self.dydz);
        let _ = writeln!(
            out,
            "   simplex_output_filename = {}",
            fq(&self.simplex_output_filename)
        );
        let _ = writeln!(out, "   simplex_itermax = {}", self.simplex_itermax);
        let _ = writeln!(
            out,
            "   simplex_fcn_calls_max = {}",
            self.simplex_fcn_calls_max
        );
        let _ = writeln!(out, "   simplex_seed = {}", self.simplex_seed);
        let _ = writeln!(out, "   simplex_alpha = {:.16e}", self.simplex_alpha);
        let _ = writeln!(out, "   simplex_beta = {:.16e}", self.simplex_beta);
        let _ = writeln!(out, "   simplex_gamma = {:.16e}", self.simplex_gamma);
        let _ = writeln!(out, "   simplex_delta = {:.16e}", self.simplex_delta);
        let _ = writeln!(
            out,
            "   simplex_enforce_bounds = {}",
            fb(self.simplex_enforce_bounds)
        );
        let _ = writeln!(
            out,
            "   simplex_adaptive_random_search = {}",
            fb(self.simplex_adaptive_random_search)
        );
        let _ =
            writeln!(out, "   simplex_x_atol = {:.16e}", self.simplex_x_atol);
        let _ =
            writeln!(out, "   simplex_x_rtol = {:.16e}", self.simplex_x_rtol);
        let _ = writeln!(
            out,
            "   simplex_chi2_tol = {:.16e}",
            self.simplex_chi2_tol
        );
        let _ = writeln!(
            out,
            "   simplex_centroid_weight_power = {:.16e}",
            self.simplex_centroid_weight_power
        );
        let _ = writeln!(
            out,
            "   newuoa_output_filename = {}",
            fq(&self.newuoa_output_filename)
        );
        let _ =
            writeln!(out, "   newuoa_rhoend = {:.16e}", self.newuoa_rho_end);
        let _ = writeln!(
            out,
            "   bobyqa_output_filename = {}",
            fq(&self.bobyqa_output_filename)
        );
        let _ =
            writeln!(out, "   bobyqa_rhoend = {:.16e}", self.bobyqa_rho_end);
        let _ = writeln!(
            out,
            "   scan_grid_output_filename = {}",
            fq(&self.scan_grid_output_filename)
        );
        let _ = writeln!(
            out,
            "   filename_for_parameters = {}",
            fq(&self.filename_for_parameters)
        );
        let _ =
            writeln!(out, "   max_num_from_file = {}", self.max_num_from_file);
        let _ = writeln!(
            out,
            "   from_file_output_filename = {}",
            fq(&self.from_file_output_filename)
        );
        let _ = writeln!(
            out,
            "   restart_simplex_from_file = {}",
            fb(self.restart_simplex_from_file)
        );
        let _ = writeln!(
            out,
            "   restart_scan_grid_from_file = {}",
            fb(self.restart_scan_grid_from_file)
        );
        let _ = writeln!(out, "   y_frac_he3 = {:.16e}", self.y_frac_he3);
        let _ = writeln!(out, "   z_div_x_solar = {:.16e}", self.z_div_x_solar);
        let _ = writeln!(out, "   delta_nu = {:.16e}", self.delta_nu);
        let _ =
            writeln!(out, "   delta_nu_sigma = {:.16e}", self.delta_nu_sigma);
        let _ = writeln!(out, "   nu_max = {:.16e}", self.nu_max);
        let _ = writeln!(out, "   nu_max_sigma = {:.16e}", self.nu_max_sigma);
        for (i, name) in self.param_names.iter().enumerate() {
            if !name.trim().is_empty() {
                let p = self.indexed_params[i];
                let idx = i + 1;
                let _ = writeln!(out, "   param_name({idx}) = {}", fq(name));
                let _ = writeln!(out, "   vary_param({idx}) = {}", fb(p.vary));
                let _ =
                    writeln!(out, "   first_param({idx}) = {:.16e}", p.first);
                let _ = writeln!(out, "   min_param({idx}) = {:.16e}", p.min);
                let _ = writeln!(out, "   max_param({idx}) = {:.16e}", p.max);
                let _ =
                    writeln!(out, "   delta_param({idx}) = {:.16e}", p.delta);
                let _ = writeln!(
                    out,
                    "   file_column_for_param({idx}) = {}",
                    self.indexed_file_cols[i]
                );
            }
        }
        for (i, name) in self.constraint_names.iter().enumerate() {
            let c = self.indexed_constraints[i];
            if !name.trim().is_empty()
                || c.include
                || c.sigma > 0.0
                || c.sigmas_coeff != 0.0
            {
                let idx = i + 1;
                let _ =
                    writeln!(out, "   constraint_name({idx}) = {}", fq(name));
                let _ = writeln!(
                    out,
                    "   constraint_target({idx}) = {:.16e}",
                    c.target
                );
                let _ = writeln!(
                    out,
                    "   constraint_sigma({idx}) = {:.16e}",
                    c.sigma
                );
                let _ = writeln!(
                    out,
                    "   include_constraint_in_chi2_spectro({idx}) = {}",
                    fb(c.include)
                );
                let _ = writeln!(
                    out,
                    "   sigmas_coeff_for_constraint_limit({idx}) = {:.16e}",
                    c.sigmas_coeff
                );
            }
        }
        for l in 0..4 {
            let _ = writeln!(out, "   nl({l}) = {}", self.nl[l]);
            let _ = writeln!(
                out,
                "   iscan_factor({l}) = {:.16e}",
                self.iscan_factor[l]
            );
            for (i, &ft) in self.freq_target[l].iter().enumerate() {
                let idx = i + 1;
                let _ = writeln!(out, "   freq_target({l},{idx}) = {ft:.16e}");
            }
            for (i, &fs) in self.freq_sigma[l].iter().enumerate() {
                let idx = i + 1;
                let _ = writeln!(out, "   freq_sigma({l},{idx}) = {fs:.16e}");
            }
        }
        for (i, &ord) in self.l0_n_obs.iter().enumerate() {
            let idx = i + 1;
            let _ = writeln!(out, "   l0_n_obs({idx}) = {ord:.16e}");
        }
        for i in 0..5 {
            let idx = i + 1;
            let _ = writeln!(
                out,
                "   read_extra_astero_search_inlist({idx}) = {}",
                fb(self.read_extra_astero_search_inlist[i])
            );
            let _ = writeln!(
                out,
                "   extra_astero_search_inlist_name({idx}) = {}",
                fq(&self.extra_astero_search_inlist_name[i])
            );
        }
        out.push_str("/ ! end of astero_search_controls namelist\n");
        out
    }

    /// Writes `&astero_search_controls` to `filename_in` under `out_root`,
    /// defaulting blank filenames to `'astero_search_controls.out'`
    /// (`write_astero_search_controls`, `astero/public/astero_def.f90:911-940`).
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if creating the parent directory or writing fails.
    pub fn write_astero_search_controls(
        &self,
        out_root: &Path,
        filename_in: &str,
    ) -> Result<(), StarError> {
        let fname = filename_in.trim();
        let rel = if fname.is_empty() {
            "astero_search_controls.out"
        } else {
            fname
        };
        let path = out_root.join(rel);
        if let Some(parent) = path.parent() {
            fs::create_dir_all(parent).map_err(|e| {
                StarError::IoError(format!(
                    "failed creating directory for save_controls '{}': {e}",
                    parent.display()
                ))
            })?;
        }
        fs::write(&path, self.format_namelist()).map_err(|e| {
            StarError::IoError(format!(
                "failed writing save_controls_filename '{}': {e}",
                path.display()
            ))
        })
    }

    /// Writes the `&astero_search_controls` namelist dump when `save_controls`
    /// is enabled (`astero_run_support.f90:133-135`, `astero_def.f90:911-940`).
    pub fn write_controls_if_requested(
        &self,
        out_root: &Path,
    ) -> Result<(), StarError> {
        if !self.save_controls {
            return Ok(());
        }
        self.write_astero_search_controls(
            out_root,
            &self.save_controls_filename,
        )
    }
}
