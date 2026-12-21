// SPDX-License-Identifier: GPL-3.0-or-later
//! Best-fitting sample diagnostics (`show_best`), sample report files,
//! and best-model artifact writers (`astero/public/astero_def.f90:1338-1503`,
//! `astero/private/extras_support.f90:780-858`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_star::inlist::runner::StarExtras;
use spyres_star::io::profile::{
    resolve_star_profile_columns, ProfileEvalExtras, ProfilesIndex,
};
use spyres_star::io::report::StepReportContext;
use spyres_star::pulse::fgong::{get_fgong_data, PulseDataInput};
use spyres_star::pulse::gyre_data::star_get_pulse_data_gyre;
use spyres_star::pulse::pulse::default_fgong_header;
use spyres_star::pulse::write::{
    fortran_0pe, fortran_1pe, write_fgong_data, write_gyre_data,
};
use spyres_star::state::star_lib::star_write_model;
use spyres_star::state::star_lib_io::{save_profile, star_write_profile_info};
use spyres_star::{StarError, StarModel};

use crate::eval::sample::AsteroSampleResult;
use crate::inlist::controls::{AsteroParamSet, AsteroSearchControls};

/// Formats `show_best` diagnostic summary matching `astero/public/astero_def.f90:1338-1503`.
#[doc(hidden)]
pub fn format_show_best_report(
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
) -> Result<String, StarError> {
    format_show_best_report_with_ratios(ctrl, s, s)
}

/// Formats `show_best_el_info` (`astero/public/astero_def.f90:1338-1368`).
#[doc(hidden)]
pub fn show_best_el_info(
    out: &mut String,
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
) {
    for l in 0..4 {
        if ctrl.nl[l] > 0 && !s.model_freqs[l].is_empty() {
            let h1 = format!("l={l}");
            let h2 = format!("l{l}_freq");
            let h3 = format!("l{l}_corr");
            let h4 = format!("l{l}_obs");
            let h5 = format!("l{l}_sigma");
            let _ = writeln!(
                out,
                "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}{:>20}",
                h1, "n", "chi2term", h2, h3, h4, h5, "log E"
            );
            for i in 0..ctrl.nl[l].min(s.model_freqs[l].len()) {
                let f_obs = ctrl.freq_target[l].get(i).copied().unwrap_or(-1.0);
                if f_obs < 0.0 {
                    continue;
                }
                let f_sig = ctrl.freq_sigma[l].get(i).copied().unwrap_or(1.0);
                let f_m = s.model_freqs[l][i];
                let f_c = s.model_freqs_corr[l].get(i).copied().unwrap_or(f_m);
                let e = s.model_inertias[l].get(i).copied().unwrap_or(1.0e-30);
                let ord = s.model_orders[l].get(i).copied().unwrap_or(0);
                let chi2term = spyres_math::pow2((f_c - f_obs) / f_sig);
                let log_e = spyres_math::safe_log10(e);
                let _ = writeln!(
                    out,
                    "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}{:20.10}",
                    ord,
                    fortran_0pe(chi2term, 20, 10, None),
                    f_m,
                    f_c,
                    f_obs,
                    f_sig,
                    log_e
                );
            }
        }
    }
}

/// Formats `show_best_r010_ratios_info` (`astero/public/astero_def.f90:1371-1400`).
#[doc(hidden)]
pub fn show_best_r010_ratios_info(
    out: &mut String,
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    ratios_source: &AsteroSampleResult,
) {
    let _ = writeln!(
        out,
        "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}",
        "r01", "l=0 n", "chi2term", "r01", "r01_obs", "r01_sigma", "l0_obs"
    );
    for k in 0..s.ratios_n.min(ratios_source.model_r01.len()) {
        let sig = s.obs_r01_sigmas[k];
        let mr01 = ratios_source.model_r01[k];
        let chi2term = spyres_math::pow2((mr01 - s.obs_r01[k]) / sig);
        let idx0 = s.ratios_l0_first + 1 + k;
        let ord0 = ratios_source.model_orders[0]
            .get(idx0)
            .copied()
            .unwrap_or(0);
        let f0_obs = ctrl.freq_target[0].get(idx0).copied().unwrap_or(0.0);
        let _ = writeln!(
            out,
            "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}",
            ord0,
            fortran_0pe(chi2term, 20, 10, None),
            mr01,
            s.obs_r01[k],
            sig,
            f0_obs
        );
    }
    let _ = writeln!(
        out,
        "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}",
        "r10", "l=1 n", "chi2term", "r10", "r10_obs", "r10_sigma", "l1_obs"
    );
    for k in 0..s.ratios_n.min(ratios_source.model_r10.len()) {
        let sig = s.obs_r10_sigmas[k];
        let mr10 = ratios_source.model_r10[k];
        let chi2term = spyres_math::pow2((mr10 - s.obs_r10[k]) / sig);
        let idx1 = s.ratios_l1_first + 1 + k;
        let ord1 = ratios_source.model_orders[1]
            .get(idx1)
            .copied()
            .unwrap_or(0);
        let f1_obs = ctrl.freq_target[1].get(idx1).copied().unwrap_or(0.0);
        let _ = writeln!(
            out,
            "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}",
            ord1,
            fortran_0pe(chi2term, 20, 10, None),
            mr10,
            s.obs_r10[k],
            sig,
            f1_obs
        );
    }
}

/// Formats `show_best_r02_ratios_info` (`astero/public/astero_def.f90:1403-1420`).
#[doc(hidden)]
pub fn show_best_r02_ratios_info(
    out: &mut String,
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    ratios_source: &AsteroSampleResult,
) -> Result<(), StarError> {
    let _ = writeln!(
        out,
        "\n{:>6}{:>6}{:>20}{:>20}{:>20}{:>20}{:>20}",
        "r02", "l=0 n", "chi2term", "r02", "r02_obs", "r02_sigma", "l0_obs"
    );
    // `show_best_r02_ratios_info` (`astero_def.f90:1410-1418`) loops
    // `do i = 1, nl(0)` without adding `ratios_l0_first` and cycles
    // only on `sigmas_r02(i) == 0d0`.
    let nl0 = ctrl.nl[0];
    if s.obs_r02_sigmas.len() < nl0
        || s.obs_r02.len() < nl0
        || ratios_source.model_r02.len() < nl0
        || ratios_source.model_orders[0].len() < nl0
        || ctrl.freq_target[0].len() < nl0
    {
        return Err(StarError::InvalidInput(format!(
            "show_best_r02_ratios_info array length mismatch for nl(0)={nl0}: \
             obs_sigmas={}, obs={}, model_r02={}, model_orders0={}, freq_target0={} \
             (astero/public/astero_def.f90:1410-1418)",
            s.obs_r02_sigmas.len(),
            s.obs_r02.len(),
            ratios_source.model_r02.len(),
            ratios_source.model_orders[0].len(),
            ctrl.freq_target[0].len()
        )));
    }
    for k in 0..nl0 {
        let sig = s.obs_r02_sigmas[k];
        if sig == 0.0 {
            continue;
        }
        let mr02 = ratios_source.model_r02[k];
        let chi2term = spyres_math::pow2((mr02 - s.obs_r02[k]) / sig);
        let ord0 = ratios_source.model_orders[0][k];
        let f0_obs = ctrl.freq_target[0][k];
        let _ = writeln!(
            out,
            "      {:6}{}{:20.10}{:20.10}{:20.10}{:20.10}",
            ord0,
            fortran_0pe(chi2term, 20, 10, None),
            mr02,
            s.obs_r02[k],
            sig,
            f0_obs
        );
    }
    Ok(())
}

/// Contained `write1` helper inside `show_best`
/// (`astero/public/astero_def.f90:1493-1501`).
fn show_best_write1(buf: &mut String, label: &str, x: f64) {
    if x.abs() < 1.0e6 {
        let _ = writeln!(buf, "{label:>40}{x:20.10}");
    } else {
        let _ = writeln!(buf, "{label:>40}{}", fortran_0pe(x, 20, 10, None));
    }
}

/// Formats `show_best` (`astero/public/astero_def.f90:1338-1503`), reading
/// frequency/scalar fields from the best sample `s` while reading
/// `show_best_r010_ratios_info` (`:1371-1400`) and `show_best_r02_ratios_info`
/// (`:1403-1420`) from `ratios_source`, which mirrors upstream's un-restored
/// module `model_order` / `model_ratios_*` state (`set_current_from_best` is
/// never called before `show_best` at `astero_run_support.f90:250-253`).
#[doc(hidden)]
pub fn format_show_best_report_with_ratios(
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    ratios_source: &AsteroSampleResult,
) -> Result<String, StarError> {
    let mut out = String::new();
    if ctrl.weights.chi2_seismo_fraction > 0.0 {
        show_best_el_info(&mut out, ctrl, s);
        if ctrl.weights.chi2_seismo_r_010_fraction > 0.0 {
            show_best_r010_ratios_info(&mut out, ctrl, s, ratios_source);
        }
        if ctrl.weights.chi2_seismo_r_02_fraction > 0.0
            && !s.obs_r02_sigmas.is_empty()
        {
            show_best_r02_ratios_info(&mut out, ctrl, s, ratios_source)?;
        }
    }
    if ctrl.age_sigma > 0.0 && ctrl.include_age_in_chi2_spectro {
        let chi2term =
            spyres_math::pow2((s.age_yr - ctrl.age_target) / ctrl.age_sigma);
        let _ = writeln!(out);
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age",
            fortran_1pe(s.age_yr, 20, 10, None)
        );
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age_target",
            fortran_1pe(ctrl.age_target, 20, 10, None)
        );
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age_sigma",
            fortran_1pe(ctrl.age_sigma, 20, 10, None)
        );
        let _ = writeln!(
            out,
            "{:>40}{}",
            "age chi2term",
            fortran_0pe(chi2term, 20, 10, None)
        );
    }
    for (i, c) in ctrl.indexed_constraints.iter().enumerate() {
        let name = ctrl.constraint_names[i].trim();
        if name.is_empty() {
            continue;
        }
        let _ = writeln!(out);
        show_best_write1(&mut out, name, s.constraint_values[i]);
        if c.sigma > 0.0 && c.include {
            let chi2term = spyres_math::pow2(
                (s.constraint_values[i] - c.target) / c.sigma,
            );
            show_best_write1(&mut out, &format!("{name}_obs"), c.target);
            show_best_write1(&mut out, &format!("{name}_sigma"), c.sigma);
            show_best_write1(&mut out, &format!("{name} chi2term"), chi2term);
        }
    }
    let _ = writeln!(out);
    show_best_write1(&mut out, "delta_nu", s.delta_nu_uhz);
    show_best_write1(&mut out, "nu_max", s.nu_max_uhz);
    let _ = writeln!(out);
    let _ = writeln!(
        out,
        "{:>40}{}",
        ctrl.surf_coef1_name.trim(),
        fortran_1pe(s.surf_coef1, 20, 10, None)
    );
    let _ = writeln!(
        out,
        "{:>40}{}",
        ctrl.surf_coef2_name.trim(),
        fortran_1pe(s.surf_coef2, 20, 10, None)
    );
    let _ = writeln!(out);
    for raw in &ctrl.param_names {
        let pname = raw.trim();
        if pname.is_empty() {
            continue;
        }
        let val = param_slot_value(&s.params, pname).unwrap_or(0.0);
        show_best_write1(&mut out, pname, val);
    }
    let _ =
        writeln!(out, "{:>40}{}", "age", fortran_1pe(s.age_yr, 20, 10, None));
    let _ = writeln!(out);
    if ctrl.weights.chi2_seismo_fraction == 1.0 {
        show_best_write1(&mut out, "chi^2 seismo", s.chi2_seismo);
    } else if ctrl.weights.chi2_seismo_fraction == 0.0 {
        show_best_write1(&mut out, "chi^2 spectro", s.chi2_spectro);
    } else {
        show_best_write1(&mut out, "chi^2 combined", s.chi2);
        show_best_write1(
            &mut out,
            "chi2_seismo_fraction",
            ctrl.weights.chi2_seismo_fraction,
        );
        show_best_write1(&mut out, "chi^2 seismo", s.chi2_seismo);
        show_best_write1(&mut out, "chi^2 spectro", s.chi2_spectro);
    }
    let _ = writeln!(out, "\n{:>40}{:16}\n\n", "model number", s.model_number);
    Ok(out)
}

#[doc(hidden)]
pub fn write_best_sample_file(
    out_dir: &Path,
    ctrl: &AsteroSearchControls,
    s: &AsteroSampleResult,
    ratios_source: Option<&AsteroSampleResult>,
) -> Result<(), StarError> {
    fs::create_dir_all(out_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed creating astero_results_directory '{}': {e}",
            out_dir.display()
        ))
    })?;
    let num_str =
        format!("{:0width$}", s.sample_number, width = ctrl.num_digits);
    let fname = out_dir.join(format!(
        "{}{}{}",
        ctrl.sample_results_prefix.trim(),
        num_str,
        ctrl.sample_results_postfix.trim()
    ));
    let body = format_show_best_report_with_ratios(
        ctrl,
        s,
        ratios_source.unwrap_or(s),
    )?;
    fs::write(&fname, body).map_err(|e| {
        StarError::IoError(format!(
            "failed writing sample file '{}': {e}",
            fname.display()
        ))
    })
}

/// Writes `best_model_*` files (`save_best_info`,
/// `astero/private/extras_support.f90:780-858`) and, when
/// `write_profile_for_best_model` and `write_profiles_enabled` are true,
/// saves a priority-3 profile into `<output_root>/<log_directory>/` via
/// `save_profile(s% id, 3, ierr)` (`:840`).
pub(crate) fn write_best_model_artifacts(
    out_dir: &Path,
    output_root: &Path,
    ctrl: &AsteroSearchControls,
    model: &mut StarModel,
    case_dir: &Path,
    write_profiles_enabled: bool,
    star_extras: &dyn StarExtras,
) -> Result<(), StarError> {
    if !(ctrl.save_model_for_best_model
        || ctrl.write_fgong_for_best_model
        || ctrl.write_gyre_for_best_model
        || ctrl.write_profile_for_best_model)
    {
        return Ok(());
    }
    fs::create_dir_all(out_dir).map_err(|e| {
        StarError::IoError(format!(
            "failed creating astero_results_directory '{}': {e}",
            out_dir.display()
        ))
    })?;
    if ctrl.save_model_for_best_model {
        let p = out_dir.join(ctrl.best_model_save_model_filename.trim());
        star_write_model(model, &p)?;
    }
    if ctrl.write_fgong_for_best_model {
        let pulse_in = PulseDataInput::from_model(model)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let (gd, pd) = get_fgong_data(
            &pulse_in,
            ctrl.add_center_point,
            ctrl.keep_surface_point,
            ctrl.add_atmosphere,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let txt = write_fgong_data(
            &gd,
            &pd,
            &default_fgong_header(),
            model.controls.fgong_ivers,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let p = out_dir.join(ctrl.best_model_fgong_filename.trim());
        fs::write(&p, txt).map_err(|e| {
            StarError::IoError(format!(
                "failed writing best FGONG '{}': {e}",
                p.display()
            ))
        })?;
    }
    if ctrl.write_gyre_for_best_model {
        let (gd, pd) = star_get_pulse_data_gyre(
            model,
            ctrl.add_center_point,
            ctrl.keep_surface_point,
            ctrl.add_atmosphere,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let txt = write_gyre_data(&gd, &pd, model.controls.gyre_data_schema)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let p = out_dir.join(ctrl.best_model_gyre_filename.trim());
        fs::write(&p, txt).map_err(|e| {
            StarError::IoError(format!(
                "failed writing best GYRE '{}': {e}",
                p.display()
            ))
        })?;
    }
    if ctrl.write_profile_for_best_model {
        // `astero/private/extras_support.f90:825-842, 966-967`: disable
        // controls output only for `best_model_profile_filename`, restore it,
        // then call `save_profile(s% id, 3, ierr)`, forwarding active
        // `StarExtras` extra profile columns and header items to both.
        let saved_write_controls =
            model.controls.output.write_controls_info_with_profile;
        model.with_internal_controls_diff(
            "astero:save_best_info:disable_controls_output",
            "astero/private/extras_support.f90:825-842",
            |c| {
                c.output.write_controls_info_with_profile = false;
            },
        );
        let write_res = (|| -> Result<(), StarError> {
            let specs = resolve_star_profile_columns(model, Some(case_dir))?;
            let ctx = StepReportContext::compute_checked(model)?;
            let extra_hdr = star_extras.extra_profile_header_items(model)?;
            let extra_cols = star_extras.extra_profile_columns(model)?;
            let p = out_dir.join(ctrl.best_model_profile_filename.trim());
            star_write_profile_info(
                model,
                &p,
                &specs,
                &ctx,
                &extra_hdr,
                &extra_cols,
                &ProfileEvalExtras::default(),
            )?;
            Ok(())
        })();
        model.with_internal_controls_diff(
            "astero:save_best_info:restore_controls_output",
            "astero/private/extras_support.f90:825-842",
            |c| {
                c.output.write_controls_info_with_profile =
                    saved_write_controls;
            },
        );
        write_res?;
        if write_profiles_enabled {
            let specs = resolve_star_profile_columns(model, Some(case_dir))?;
            let ctx = StepReportContext::compute_checked(model)?;
            let extra_hdr = star_extras.extra_profile_header_items(model)?;
            let extra_cols = star_extras.extra_profile_columns(model)?;
            let log_dir =
                output_root.join(model.controls.output.log_directory.trim());
            let mut profiles_index = ProfilesIndex::default();
            let _ = save_profile(
                &mut profiles_index,
                model,
                3,
                &specs,
                &ctx,
                &log_dir,
                &extra_hdr,
                &extra_cols,
                &ProfileEvalExtras::default(),
            )?;
        }
    }
    Ok(())
}

pub(crate) fn param_slot_value(p: &AsteroParamSet, name: &str) -> Option<f64> {
    Some(match name.trim().to_ascii_lowercase().as_str() {
        "initial_mass" | "mass" => p.initial_mass,
        "initial_y" | "y" => p.initial_y,
        "initial_feh" | "feh" => p.initial_feh,
        "alpha" => p.alpha,
        "f_ov" => p.f_ov,
        "my_param1" | "semiconv" => p.my_param1,
        "my_param2" | "thermohal" => p.my_param2,
        "my_param3" | "diffusion" => p.my_param3,
        _ => return None,
    })
}
