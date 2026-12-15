// SPDX-License-Identifier: GPL-3.0-or-later
//! Radial `LOGS/profileN.data` formatter, `profiles.index` priority manager,
//! and pulse sidecar writer (`star/private/profile.f90`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{L_SUN, M_SUN, R_SUN, SECYER};

use super::columns::ProfileColumnSpec;
use super::eval::{species_mass_msun, ProfileEvalExtras, ProfilePrefixCache};
use crate::controls::output::OutputControls;
use crate::controls::StarError;
use crate::io::history::{validate_extra_header_items, MesaCellValue};
use crate::io::profile_getval_extra::{
    build_expanded_profile_layout, eval_profile_spec_cell, net_for_rate_columns,
};
use crate::io::report::log_formats::{LogHeaderValue, StarLogFormats};
use crate::io::report::{
    center_avg_x_by_name, StepReportContext, MESA_REF_VERSION_NUMBER,
};
use crate::state::model::StarModel;

pub(crate) fn validate_extra_profile_inputs(
    nz: usize,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
) -> Result<(), StarError> {
    validate_extra_header_items("profile", extra_header_items)?;
    // Upstream accepts any name, blank included (`star/private/profile.f90:415-424`
    // only warns about names left at 'unknown'); `vals(nz, n)` always has
    // `nz` rows, so a Rust column of another length is an interface error.
    for (name, vals) in extra_cols {
        if vals.len() != nz {
            return Err(StarError::InvalidInput(format!(
                "extra profile column '{}' has length {}, expected nz={nz}",
                name.trim(),
                vals.len()
            )));
        }
    }
    Ok(())
}

/// Formats a complete MESA `26.4.1` `profileN.data` snapshot from `model` and
/// `specs` (`do_profile_info` in `star/private/profile.f90:519-660`),
/// propagating `StepReportContext::compute_checked` errors.
///
/// # Errors
/// Returns [`StarError`] when `StepReportContext::compute_checked` rejects an
/// unmeasured `RSP` `burn_zone_mass` read (`#169`, `#991`) or model
/// array lengths are invalid.
pub fn format_star_profile_text_checked(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
) -> Result<String, StarError> {
    format_star_profile_text_with_extras(model, specs, &[], &[])
}

/// Formats a complete MESA `26.4.1` `profileN.data` snapshot from `model` and
/// `specs` (`do_profile_info` in `star/private/profile.f90:519-660`).
///
/// Convenience test wrapper around [`format_star_profile_text_checked`];
/// library callers should use [`format_star_profile_text_checked`].
#[must_use]
pub fn format_star_profile_text(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
) -> String {
    format_star_profile_text_checked(model, specs)
        .expect("format_star_profile_text: invalid model state")
}

/// Formats a complete MESA `26.4.1` `profileN.data` snapshot including
/// `extra_profile_header_items` (`star/private/profile.f90:590-592`) and
/// `extra_profile_columns` (`profile.f90:653-656`).
pub fn format_star_profile_text_with_extras(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
) -> Result<String, StarError> {
    validate_extra_profile_inputs(model.nz, extra_header_items, extra_cols)?;
    let ctx = StepReportContext::compute_checked(model)?;
    let (hdr, body) = format_star_profile_parts_with_extras_impl(
        model,
        specs,
        &ctx,
        extra_header_items,
        extra_cols,
    )?;
    let mut out = String::with_capacity(hdr.len() + body.len());
    out.push_str(&hdr);
    out.push_str(&body);
    Ok(out)
}

fn push_hdr_str<'a>(
    hdr: &mut Vec<(&'a str, LogHeaderValue)>,
    label: &'a str,
    val: &str,
) {
    hdr.push((label, LogHeaderValue::Str(val.to_owned())));
}

fn push_hdr_int<'a>(
    hdr: &mut Vec<(&'a str, LogHeaderValue)>,
    label: &'a str,
    val: i64,
) {
    hdr.push((label, LogHeaderValue::Int(val)));
}

fn push_hdr_val<'a>(
    hdr: &mut Vec<(&'a str, LogHeaderValue)>,
    label: &'a str,
    val: f64,
    stop_for_bad_nums: bool,
) -> Result<(), StarError> {
    let checked = if val.is_finite() {
        val
    } else {
        if stop_for_bad_nums {
            return Err(StarError::InvalidInput(format!(
                "bad value for {label}: {val} \
                 (star/private/profile.f90:768-771)"
            )));
        }
        0.0
    };
    hdr.push((label, LogHeaderValue::Dbl(checked)));
    Ok(())
}

pub(crate) fn format_star_profile_parts_with_extras_impl(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    ctx: &StepReportContext,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
) -> Result<(String, String), StarError> {
    format_star_profile_parts_with_eval_extras_impl(
        model,
        specs,
        ctx,
        extra_header_items,
        extra_cols,
        &ProfileEvalExtras::default(),
    )
}

/// Formats profile header and body strings with caller-supplied [`ProfileEvalExtras`]
/// (`do_profile_info` in `star/private/profile.f90:358-941`).
pub fn format_star_profile_text_with_eval_extras(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
    eval_extras: &ProfileEvalExtras<'_>,
) -> Result<String, StarError> {
    validate_extra_profile_inputs(model.nz, extra_header_items, extra_cols)?;
    let ctx = StepReportContext::compute_checked(model)?;
    let (hdr, body) = format_star_profile_parts_with_eval_extras_impl(
        model,
        specs,
        &ctx,
        extra_header_items,
        extra_cols,
        eval_extras,
    )?;
    let mut out = String::with_capacity(hdr.len() + body.len());
    out.push_str(&hdr);
    out.push_str(&body);
    Ok(out)
}

pub(crate) fn format_star_profile_parts_with_eval_extras_impl(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    ctx: &StepReportContext,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
    eval_extras: &ProfileEvalExtras<'_>,
) -> Result<(String, String), StarError> {
    // Rate columns read the run's net (`s% net_handle`,
    // `star/private/profile_getval.f90:312-323`).
    let model_net = net_for_rate_columns(model, specs, eval_extras)?;
    let eval_extras = &ProfileEvalExtras {
        net: model_net.as_deref().or(eval_extras.net),
        ..*eval_extras
    };
    let nz = model.nz;
    let o = &model.controls.output;
    let stop_bad = model.controls.stop_for_bad_nums;
    let star_mass = model.mstar / M_SUN;
    let star_mdot = model.mstar_dot / (M_SUN / SECYER);

    // 1. Header items (`profile.f90:520-589`).
    // `dbl_fmt`, `int_fmt`, `txt_fmt` (`star/private/profile.f90:390-392`).
    let fmts = StarLogFormats::profile(&model.controls)?;
    let mut hdr: Vec<(&str, LogHeaderValue)> = Vec::with_capacity(56);
    push_hdr_int(&mut hdr, "model_number", model.model_number as i64);
    push_hdr_int(&mut hdr, "num_zones", nz as i64);
    push_hdr_val(
        &mut hdr,
        "initial_mass",
        model.controls.initial_mass,
        stop_bad,
    )?;
    push_hdr_val(&mut hdr, "initial_z", model.controls.initial_z, stop_bad)?;
    push_hdr_val(&mut hdr, "star_age", model.star_age, stop_bad)?;
    // `call do_val(i, 'time_step', s% time_step)` (`profile.f90:526`).
    push_hdr_val(&mut hdr, "time_step", model.aux.time_step_yr, stop_bad)?;
    if model.m_center != 0.0 {
        push_hdr_val(&mut hdr, "M_center", model.m_center, stop_bad)?;
    }
    if model.v_center != 0.0 {
        push_hdr_val(&mut hdr, "v_center", model.v_center, stop_bad)?;
    }
    if model.r_center != 0.0 {
        push_hdr_val(&mut hdr, "R_center", model.r_center, stop_bad)?;
    }
    if model.l_center != 0.0 {
        push_hdr_val(&mut hdr, "L_center", model.l_center, stop_bad)?;
    }
    push_hdr_val(&mut hdr, "Teff", model.teff, stop_bad)?;
    push_hdr_val(&mut hdr, "photosphere_L", ctx.phot.l_lsun, stop_bad)?;
    push_hdr_val(&mut hdr, "photosphere_r", ctx.phot.r_rsun, stop_bad)?;
    // `call do_val(i, 'center_eta', s% center_degeneracy)`
    // (`star/private/profile.f90:541`), stored by `do_report`
    // (`star/private/report.f90:177`; `#1727`).
    let center_degeneracy = model.aux.center_degeneracy.ok_or_else(|| {
        StarError::InvalidInput(String::from(
            "profile header `center_eta`: `center_degeneracy` is unset; \
             no do_report has populated it (star/private/report.f90:177, \
             profile.f90:541)",
        ))
    })?;
    push_hdr_val(&mut hdr, "center_eta", center_degeneracy, stop_bad)?;
    for (label, iso) in [
        ("center_h1", "h1"),
        ("center_he3", "he3"),
        ("center_he4", "he4"),
        ("center_c12", "c12"),
        ("center_n14", "n14"),
        ("center_o16", "o16"),
        ("center_ne20", "ne20"),
    ] {
        push_hdr_val(
            &mut hdr,
            label,
            center_avg_x_by_name(model, iso)?,
            stop_bad,
        )?;
    }
    push_hdr_val(&mut hdr, "star_mass", star_mass, stop_bad)?;
    push_hdr_val(&mut hdr, "star_mdot", star_mdot, stop_bad)?;
    for (label, iso) in [
        ("star_mass_h1", "h1"),
        ("star_mass_he3", "he3"),
        ("star_mass_he4", "he4"),
        ("star_mass_c12", "c12"),
        ("star_mass_n14", "n14"),
        ("star_mass_o16", "o16"),
        ("star_mass_ne20", "ne20"),
    ] {
        push_hdr_val(&mut hdr, label, species_mass_msun(model, iso), stop_bad)?;
    }
    push_hdr_val(&mut hdr, "he_core_mass", ctx.cores.he_core_mass, stop_bad)?;
    push_hdr_val(&mut hdr, "co_core_mass", ctx.cores.co_core_mass, stop_bad)?;
    push_hdr_val(&mut hdr, "fe_core_mass", ctx.cores.fe_core_mass, stop_bad)?;
    push_hdr_val(
        &mut hdr,
        "neutron_rich_core_mass",
        ctx.cores.neutron_rich_core_mass,
        stop_bad,
    )?;
    push_hdr_val(&mut hdr, "dynamic_time", ctx.dynamic_timescale_s, stop_bad)?;
    push_hdr_val(&mut hdr, "kh_timescale", ctx.kh_timescale_yr, stop_bad)?;
    push_hdr_val(&mut hdr, "nuc_timescale", ctx.nuc_timescale_yr, stop_bad)?;
    // The stored `s% power_*` (`star/private/profile.f90:566-568`): `-1`
    // from `init.f90:375-377` until the first `set_power_info`
    // (`evolve.f90:715`, `relax.f90:3510`) or a `.mod` header sets them.
    let sh = &model.aux.step_hist;
    push_hdr_val(&mut hdr, "power_nuc_burn", sh.power_nuc_burn, stop_bad)?;
    push_hdr_val(&mut hdr, "power_h_burn", sh.power_h_burn, stop_bad)?;
    push_hdr_val(&mut hdr, "power_he_burn", sh.power_he_burn, stop_bad)?;
    push_hdr_val(&mut hdr, "power_neu", ctx.powers.power_neutrinos, stop_bad)?;
    push_hdr_val(&mut hdr, "burn_min1", o.burn_min1, stop_bad)?;
    push_hdr_val(&mut hdr, "burn_min2", o.burn_min2, stop_bad)?;
    // `s% time` (`star/private/profile.f90:574`).
    push_hdr_val(&mut hdr, "time_seconds", model.time_sec, stop_bad)?;
    push_hdr_str(&mut hdr, "version_number", MESA_REF_VERSION_NUMBER);
    if o.profile_header_include_sys_details {
        for (name, value) in crate::io::report::header_provenance() {
            push_hdr_str(&mut hdr, name, value);
        }
    }
    push_hdr_val(&mut hdr, "msun", M_SUN, stop_bad)?;
    push_hdr_val(&mut hdr, "rsun", R_SUN, stop_bad)?;
    push_hdr_val(&mut hdr, "lsun", L_SUN, stop_bad)?;
    for (name, val) in extra_header_items {
        push_hdr_val(&mut hdr, name.trim(), *val, stop_bad)?;
    }

    // 2. Expand column names (`star/private/profile.f90:633-656`) and pre-resolve slots.
    let prefixes = ProfilePrefixCache::build(model, ctx, specs)?;
    let layout = build_expanded_profile_layout(
        model,
        ctx,
        &prefixes,
        specs,
        eval_extras,
    )?;
    let mut col_names_owned = layout.names;
    for (name, _) in extra_cols {
        col_names_owned.push(name.trim().to_owned());
    }
    let col_refs: Vec<&str> =
        col_names_owned.iter().map(String::as_str).collect();
    let mut hdr_text =
        String::with_capacity(hdr.len() * 128 + col_refs.len() * 84);
    fmts.push_header(&mut hdr_text, &hdr, &col_refs);

    let n_rows = if o.max_num_profile_zones > 1 {
        nz.min(o.max_num_profile_zones as usize)
    } else {
        nz
    };
    let mut body = String::with_capacity(n_rows * col_refs.len() * 41);

    for row_idx in 0..n_rows {
        // `kk = floor(1.5d0 + dble(nz-1)*dble(k-1)/dble(n-1))`, 1-based
        // (`star/private/profile.f90:625-626`).
        let kk = if n_rows > 1 && n_rows < nz {
            let kk1 = (1.5
                + ((nz - 1) as f64) * (row_idx as f64) / ((n_rows - 1) as f64))
                .floor() as usize;
            kk1 - 1
        } else {
            row_idx
        };
        for (sp, &slot) in specs.iter().zip(&layout.spec_slots) {
            // `do_abundance_col` writes `xa` (or `safe_log10(xa)`) with no
            // bad-value substitution (`star/private/profile.f90:931-939`);
            // `do_col` writes `1d99` for a bad value (`:890`).
            let raw = matches!(
                sp,
                ProfileColumnSpec::AddAbundances
                    | ProfileColumnSpec::AddLogAbundances
            );
            eval_profile_spec_cell(
                sp,
                slot,
                model,
                ctx,
                &prefixes,
                kk,
                eval_extras,
                |cell| match cell {
                    MesaCellValue::Int(v) => fmts.int(&mut body, v),
                    MesaCellValue::Float(v) if raw => fmts.dbl(&mut body, v),
                    MesaCellValue::Float(v) => {
                        // `if (is_bad(val)) val = 1d99` (`star/private/profile.f90:890`).
                        let clean = if v.is_finite() { v } else { 1.0e99 };
                        fmts.dbl(&mut body, clean);
                    }
                },
            )?;
        }
        // `do_extra_col` writes `extra_col_vals(k, j)` as is
        // (`star/private/profile.f90:791-792`); lengths were checked
        // against `nz` by `validate_extra_profile_inputs`.
        for (_, vals) in extra_cols {
            fmts.dbl(&mut body, vals[kk]);
        }
        let _ = writeln!(body);
    }
    Ok((hdr_text, body))
}

/// Single entry in `LOGS/profiles.index` (`star/private/profile.f90:1024-1160`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ProfilesIndexEntry {
    /// Stellar `model_number` of the saved profile.
    pub model_number: usize,
    /// Retention priority (`1` = `delta_priority`, `2` = `phase_priority`, `3` = termination/explicit).
    pub priority: i32,
    /// 1-based profile slot number (`profile<profile_number>.data`).
    pub profile_number: usize,
}

/// Priority-evicting `LOGS/profiles.index` manager (`do_save_profiles` in
/// `star/private/profile.f90:944-1184`).
#[derive(Debug, Clone, Default)]
pub struct ProfilesIndex {
    /// Ordered entries currently recorded in `profiles.index`.
    pub entries: Vec<ProfilesIndexEntry>,
    /// `s% model_controls_filename` and `s% model_data_filename` from the
    /// last `get_model_profile_filename` (`star/private/profile.f90:1179-1182`);
    /// `None` before the first profile.
    pub sidecar_filenames: Option<(PathBuf, PathBuf)>,
}

impl ProfilesIndex {
    /// Formats `self` in exact MESA `profiles.index` list-directed layout
    /// (`write_profiles_list` in `star/private/profile.f90:1024-1049`).
    #[must_use]
    pub fn format_text(&self) -> String {
        let n = self.entries.len();
        let noun = if n == 1 { "model." } else { "models." };
        let mut out = format!(
            "{n:12} {noun}    lines hold model number, priority, and profile number.\n"
        );
        for e in &self.entries {
            let _ = writeln!(
                out,
                "{:12}{:12}{:12}",
                e.model_number, e.priority, e.profile_number
            );
        }
        out
    }

    /// Writes `self` to `path` in MESA `profiles.index` format
    /// (`write_profiles_list` in `star/private/profile.f90:1024-1049`).
    ///
    /// # Errors
    /// Returns [`StarError::IoError`] if writing `path` fails.
    pub fn write_profiles_list(&self, path: &Path) -> Result<(), StarError> {
        fs::write(path, self.format_text()).map_err(|e| {
            StarError::IoError(format!(
                "failed to write {}: {e}",
                path.display()
            ))
        })
    }

    /// Evicts entries at or after `model_number` and, if at capacity
    /// `max_num_mods`, removes the lowest-priority (oldest on tie) entry
    /// (`make_room_for_profile_info` in `star/private/profile.f90:1080-1135`).
    pub fn make_room_for_profile_info(
        &mut self,
        model_number: usize,
        max_num_mods: usize,
    ) {
        self.entries.retain(|e| {
            e.model_number < model_number && e.profile_number <= max_num_mods
        });
        if self.entries.len() >= max_num_mods && max_num_mods > 0 {
            let mut drop_idx = 0_usize;
            for i in 1..self.entries.len() {
                let cur = self.entries[i];
                let best = self.entries[drop_idx];
                if cur.priority < best.priority
                    || (cur.priority == best.priority
                        && cur.model_number < best.model_number)
                {
                    drop_idx = i;
                }
            }
            self.entries.remove(drop_idx);
        }
    }

    /// Selects the lowest free `1..=max_num_mods` profile slot
    /// (`pick_model_profile_number` in `star/private/profile.f90:1052-1077`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `max_num_mods == 0` or every
    /// `1..=max_num_mods` slot is occupied.
    pub fn pick_model_profile_number(
        &self,
        max_num_mods: usize,
    ) -> Result<usize, StarError> {
        let mut in_use = vec![false; max_num_mods + 1];
        for e in &self.entries {
            if e.profile_number <= max_num_mods {
                in_use[e.profile_number] = true;
            }
        }
        (1..=max_num_mods).find(|&n| !in_use[n]).ok_or_else(|| {
            StarError::InvalidInput(String::from(
                "model_profile_number == 0, cannot happen? \
                 (star/private/profile.f90:1072-1075)",
            ))
        })
    }

    /// Saves a radial profile for `model` into `log_dir` with `priority`,
    /// writing `profileN.data` **before** updating `profiles.index` so an
    /// interrupted write never corrupts the index (`profile.f90:999-1010`).
    pub fn save_profile(
        &mut self,
        model: &StarModel,
        specs: &[ProfileColumnSpec],
        log_dir: &Path,
        priority: i32,
    ) -> Result<PathBuf, StarError> {
        let ctx = StepReportContext::compute_checked(model)?;
        self.save_profile_with_ctx(model, specs, &ctx, log_dir, priority)
    }

    /// Saves a radial profile reusing `ctx` (also honoring `profile_data_header_suffix`
    /// per `star/private/profile.f90:484-488, 613-620`).
    pub fn save_profile_with_ctx(
        &mut self,
        model: &StarModel,
        specs: &[ProfileColumnSpec],
        ctx: &StepReportContext,
        log_dir: &Path,
        priority: i32,
    ) -> Result<PathBuf, StarError> {
        self.save_profile_with_ctx_and_extras(
            model,
            specs,
            ctx,
            log_dir,
            priority,
            &[],
            &[],
        )
    }

    /// Saves a radial profile reusing `ctx` together with `extra_profile_header_items`
    /// and `extra_profile_columns` (`star/private/profile.f90:590-592, 653-656`).
    pub fn save_profile_with_ctx_and_extras(
        &mut self,
        model: &StarModel,
        specs: &[ProfileColumnSpec],
        ctx: &StepReportContext,
        log_dir: &Path,
        priority: i32,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, Vec<f64>)],
    ) -> Result<PathBuf, StarError> {
        self.save_profile_with_ctx_and_eval_extras(
            model,
            specs,
            ctx,
            log_dir,
            priority,
            extra_header_items,
            extra_cols,
            &ProfileEvalExtras::default(),
        )
    }

    /// Saves a radial profile reusing `ctx`, custom extra headers/columns, and
    /// [`ProfileEvalExtras`] (`do_save_profiles` and `write_profile_info` in
    /// `star/private/profile.f90:339-355, 944-1021`).
    #[allow(clippy::too_many_arguments)]
    pub fn save_profile_with_ctx_and_eval_extras(
        &mut self,
        model: &StarModel,
        specs: &[ProfileColumnSpec],
        ctx: &StepReportContext,
        log_dir: &Path,
        priority: i32,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, Vec<f64>)],
        eval_extras: &ProfileEvalExtras<'_>,
    ) -> Result<PathBuf, StarError> {
        validate_extra_profile_inputs(
            model.nz,
            extra_header_items,
            extra_cols,
        )?;
        fs::create_dir_all(log_dir).map_err(|e| {
            StarError::IoError(format!(
                "failed to create log directory {}: {e}",
                log_dir.display()
            ))
        })?;
        let o = &model.controls.output;
        let max_mods = max_num_profile_mods(model)?;

        self.make_room_for_profile_info(model.model_number, max_mods);
        let prof_num = self.pick_model_profile_number(max_mods)?;

        let prof_path = get_model_profile_filename(log_dir, o, prof_num);
        self.sidecar_filenames =
            Some(get_model_sidecar_filenames(log_dir, o, prof_num));
        write_profile_info(
            model,
            specs,
            ctx,
            &prof_path,
            extra_header_items,
            extra_cols,
            eval_extras,
        )?;
        // `do_profile_info` returns before the save lines and the files
        // written with the profile when there are no profile columns
        // (`star/private/profile.f90:411-414`).
        if !specs.is_empty() {
            // `s% model_profile_filename` as `get_model_profile_filename`
            // spells it (`star/private/profile.f90:1170-1178`).
            let fname = format!(
                "{}/{}{}{}",
                o.log_directory.trim_end(),
                o.profile_data_prefix.trim_end(),
                prof_num,
                o.profile_data_suffix.trim_end()
            );
            crate::io::terminal::write_profile_save_lines(
                model,
                &profile_fname1(o, &fname),
            );
            write_profile_sidecars(
                model,
                &prof_path,
                self.sidecar_filenames.as_ref(),
            )?;
        }

        self.entries.push(ProfilesIndexEntry {
            model_number: model.model_number,
            priority,
            profile_number: prof_num,
        });
        let index_path = log_dir.join(o.profiles_index_name.trim());
        self.write_profiles_list(&index_path)?;
        Ok(prof_path)
    }

    /// Reloads `profiles.index` from disk (`read_profiles_info`), makes room,
    /// picks a profile slot, writes the profile, and updates `profiles.index`
    /// (`do_save_profiles` in `star/private/profile.f90:944-1021`).
    ///
    /// Returns `Ok(None)` immediately when `write_profiles_flag` is `false`.
    #[allow(clippy::too_many_arguments)]
    pub fn do_save_profiles(
        &mut self,
        model: &mut StarModel,
        specs: &[ProfileColumnSpec],
        ctx: &StepReportContext,
        log_dir: &Path,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, Vec<f64>)],
        eval_extras: &ProfileEvalExtras<'_>,
    ) -> Result<Option<PathBuf>, StarError> {
        if !model.controls.output.write_profiles_flag {
            return Ok(None);
        }
        zero_unused_velocity_and_omega(model);
        let priority = model.aux.step_hist.save_profiles_model_priority;
        // `s% save_profiles_model_priority = delta_priority`
        // (`star/private/profile.f90:1000`).
        model.aux.step_hist.save_profiles_model_priority = DELTA_PRIORITY;
        let path = self.save_profile_reading_index(
            model,
            specs,
            ctx,
            log_dir,
            priority,
            extra_header_items,
            extra_cols,
            eval_extras,
        )?;
        Ok(Some(path))
    }

    /// The body of `do_save_profiles` after its `write_profiles_flag` test
    /// (`star/private/profile.f90:964-1010`): reads `profiles.index` from
    /// `log_dir` as it is on disk (`read_profiles_info`, `:972-975`), so
    /// entries written by an earlier run into the same `LOGS` directory are
    /// kept or dropped by `make_room_for_profile_info` exactly as upstream,
    /// then saves the profile with `priority`.
    ///
    /// # Errors
    /// As [`Self::save_profile_with_ctx_and_eval_extras`].
    #[allow(clippy::too_many_arguments)]
    pub fn save_profile_reading_index(
        &mut self,
        model: &StarModel,
        specs: &[ProfileColumnSpec],
        ctx: &StepReportContext,
        log_dir: &Path,
        priority: i32,
        extra_header_items: &[(String, f64)],
        extra_cols: &[(String, Vec<f64>)],
        eval_extras: &ProfileEvalExtras<'_>,
    ) -> Result<PathBuf, StarError> {
        let o = &model.controls.output;
        let max_mods = max_num_profile_mods(model)?;
        let index_path = log_dir.join(o.profiles_index_name.trim());
        *self =
            crate::io::log_reader::read_profiles_info(&index_path, max_mods);
        self.save_profile_with_ctx_and_eval_extras(
            model,
            specs,
            ctx,
            log_dir,
            priority,
            extra_header_items,
            extra_cols,
            eval_extras,
        )
    }
}

/// `max_num_mods` of `do_save_profiles` (`star/private/profile.f90:964-965`):
/// `max_num_profile_models`, or `model_number` when that is negative.
///
/// # Errors
/// With `max_num_mods = 0` upstream allocates empty index arrays and then
/// stores the new profile at `model_numbers(1)`, out of bounds (`:968-998`;
/// `#169`).
fn max_num_profile_mods(model: &StarModel) -> Result<usize, StarError> {
    let o = &model.controls.output;
    let max_num_mods = if o.max_num_profile_models < 0 {
        model.model_number as i64
    } else {
        o.max_num_profile_models as i64
    };
    if max_num_mods <= 0 {
        return Err(StarError::InvalidInput(format!(
            "do_save_profiles: max_num_mods = {max_num_mods} leaves no room in \
             the profile index, so storing the new profile writes out of \
             bounds (star/private/profile.f90:964-998; #169)"
        )));
    }
    Ok(max_num_mods as usize)
}

/// `delta_priority` (`star/private/profile.f90:38`).
pub(crate) const DELTA_PRIORITY: i32 = 1;

/// `if (.not. s% v_flag) s% v(1:nz) = 0`, the same for `u` and, without
/// rotation, `omega`, before a profile is saved
/// (`star/private/profile.f90:960-962`).
pub fn zero_unused_velocity_and_omega(model: &mut StarModel) {
    let nz = model.nz;
    if !model.controls.v_flag {
        model.v[..nz].fill(0.0);
    }
    if !model.controls.u_flag {
        model.u[..nz].fill(0.0);
    }
    if !model.controls.rotation_flag {
        model.omega[..nz].fill(0.0);
    }
}

/// `s% model_controls_filename` and `s% model_data_filename` for profile
/// slot `prof_num` (`star/private/profile.f90:1171-1182`).
#[must_use]
pub fn get_model_sidecar_filenames(
    log_dir: &Path,
    o: &OutputControls,
    prof_num: usize,
) -> (PathBuf, PathBuf) {
    (
        log_dir.join(format!(
            "{}{}{}",
            o.controls_data_prefix.trim(),
            prof_num,
            o.controls_data_suffix.trim()
        )),
        log_dir.join(format!(
            "{}{}{}",
            o.model_data_prefix.trim(),
            prof_num,
            o.model_data_suffix.trim()
        )),
    )
}

/// Resolves the output path for profile slot `prof_num` inside `log_dir`
/// (`get_model_profile_filename` in `star/private/profile.f90:1163-1184`).
#[must_use]
pub fn get_model_profile_filename(
    log_dir: &Path,
    o: &OutputControls,
    prof_num: usize,
) -> PathBuf {
    log_dir.join(format!(
        "{}{}{}",
        o.profile_data_prefix.trim(),
        prof_num,
        o.profile_data_suffix.trim()
    ))
}

/// `fname1` of `do_profile_info`: `fname`, or `trim(fname) //
/// profile_data_header_suffix` when the suffix is set
/// (`star/private/profile.f90:484-488`).
pub(crate) fn profile_fname1(o: &OutputControls, fname: &str) -> String {
    let suffix = o.profile_data_header_suffix.trim_end();
    if suffix.is_empty() {
        String::from(fname)
    } else {
        format!("{}{suffix}", fname.trim_end())
    }
}

/// Writes `profileN.data` (and optional separate `profile_data_header_suffix`
/// header file) to disk (`write_profile_info` in
/// `star/private/profile.f90:339-355, 613-620`).
///
/// # Errors
/// Returns [`StarError`] if formatting fails or writing either file fails.
pub fn write_profile_info(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    ctx: &StepReportContext,
    prof_path: &Path,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
    eval_extras: &ProfileEvalExtras<'_>,
) -> Result<(), StarError> {
    // `star/private/profile.f90:411-414`: no file without profile columns.
    if specs.is_empty() {
        println!(" WARNING: do not have any output specified for profiles.");
        return Ok(());
    }
    let o = &model.controls.output;
    let (hdr_text, body_text) =
        format_star_profile_parts_with_eval_extras_impl(
            model,
            specs,
            ctx,
            extra_header_items,
            extra_cols,
            eval_extras,
        )?;
    let hdr_suffix = o.profile_data_header_suffix.trim();
    if hdr_suffix.is_empty() {
        let mut full = String::with_capacity(hdr_text.len() + body_text.len());
        full.push_str(&hdr_text);
        full.push_str(&body_text);
        fs::write(prof_path, full).map_err(|e| {
            StarError::IoError(format!(
                "failed to write profile {}: {e}",
                prof_path.display()
            ))
        })?;
    } else {
        let fname = prof_path
            .file_name()
            .and_then(|s| s.to_str())
            .unwrap_or("profile.data");
        let hdr_path = prof_path.with_file_name(format!("{fname}{hdr_suffix}"));
        fs::write(&hdr_path, hdr_text).map_err(|e| {
            StarError::IoError(format!(
                "failed to write profile header {}: {e}",
                hdr_path.display()
            ))
        })?;
        fs::write(prof_path, body_text).map_err(|e| {
            StarError::IoError(format!(
                "failed to write profile {}: {e}",
                prof_path.display()
            ))
        })?;
    }
    Ok(())
}

/// The files `write_profile_info` writes after a profile
/// (`star/private/profile.f90:675-708`): the pulsation data when
/// `write_pulse_data_with_profile`, the model when `write_model_with_profile`
/// (to `s% model_data_filename`) and the controls when
/// `write_controls_info_with_profile` (to `s% model_controls_filename`).
/// `filenames` are those of the last `get_model_profile_filename`; `None`
/// stands for upstream's blank names, which fail to open. Each failure is
/// reported and ignored (`ierr = 0`).
#[allow(clippy::unnecessary_wraps)]
pub(crate) fn write_profile_sidecars(
    model: &StarModel,
    profile_path: &Path,
    filenames: Option<&(PathBuf, PathBuf)>,
) -> Result<(), StarError> {
    if model.controls.write_pulse_data_with_profile {
        let fmt = model.job.pulse_data_format.trim();
        let pulse_path =
            PathBuf::from(format!("{}.{}", profile_path.display(), fmt));
        if crate::pulse::pulse::export_pulse_data(
            model,
            &model.job.pulse_data_format,
            &pulse_path,
            model.controls.add_center_point_to_pulse_data,
            model.controls.output.keep_surface_point_for_pulse_data,
            model.controls.add_atmosphere_to_pulse_data,
        )
        .is_err()
        {
            println!(
                " save_pulsation_info failed to open {}",
                pulse_path.display()
            );
        }
    }
    if model.controls.output.write_model_with_profile {
        // `star/private/profile.f90:688-697`.
        let ok = filenames.is_some_and(|(_, model_path)| {
            crate::state::star_lib::star_write_model(model, model_path).is_ok()
        });
        if !ok {
            println!(
                " failed to open {}",
                filenames
                    .map_or_else(String::new, |(_, p)| p.display().to_string())
            );
        }
    }
    if model.controls.output.write_controls_info_with_profile {
        // `star/private/profile.f90:699-708`.
        let ok = filenames.is_some_and(|(controls_path, _)| {
            crate::state::star_lib_namelist::write_controls(
                model,
                &controls_path.display().to_string(),
            )
            .is_ok()
        });
        if !ok {
            println!(
                " failed to write {}",
                filenames
                    .map_or_else(String::new, |(p, _)| p.display().to_string())
            );
        }
    }
    Ok(())
}
