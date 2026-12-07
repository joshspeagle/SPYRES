// SPDX-License-Identifier: GPL-3.0-or-later
//! Radial `LOGS/profileN.data` formatter, `profiles.index` priority manager,
//! and pulse sidecar writer (`star/private/profile.f90`).

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_chem::category_name;
use spyres_const::{L_SUN, M_SUN, R_SUN, SECYER};

use super::columns::ProfileColumnSpec;
use super::eval::{eval_profile_scalar, species_mass_msun, ProfilePrefixCache};
use crate::controls::StarError;
use crate::io::history::{validate_extra_header_items, MesaCellValue};
use crate::io::report::{
    center_avg_x_by_name, center_value, format_mesa_dbl,
    format_mesa_header_str, format_mesa_int, iso_slot_for_chem_id,
    push_mesa_6line_header, safe_log10, write_mesa_dbl_width,
    write_mesa_int_width, StepReportContext, MESA_REF_VERSION_NUMBER,
    STAR_LOG_COL_WIDTH,
};
use crate::state::model::StarModel;

pub(crate) fn validate_extra_profile_inputs(
    nz: usize,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
) -> Result<(), StarError> {
    validate_extra_header_items("profile", extra_header_items)?;
    for (idx, (name, vals)) in extra_cols.iter().enumerate() {
        if name.trim().is_empty() {
            return Err(StarError::InvalidInput(format!(
                "extra profile column #{idx} has an empty name"
            )));
        }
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

pub(crate) fn format_star_profile_parts_with_extras_impl(
    model: &StarModel,
    specs: &[ProfileColumnSpec],
    ctx: &StepReportContext,
    extra_header_items: &[(String, f64)],
    extra_cols: &[(String, Vec<f64>)],
) -> Result<(String, String), StarError> {
    let nz = model.nz;
    let o = &model.controls.output;
    let star_mass = model.mstar / M_SUN;
    let star_mdot = model.mstar_dot / (M_SUN / SECYER);
    let star_age = if model.model_number == 0 {
        0.0
    } else {
        model.star_age
    };

    // 1. Header items (`profile.f90:520-589`).
    let mut hdr: Vec<(&str, String)> = Vec::with_capacity(56);
    hdr.push(("model_number", format_mesa_int(model.model_number as i64)));
    hdr.push(("num_zones", format_mesa_int(nz as i64)));
    hdr.push(("initial_mass", format_mesa_dbl(model.controls.initial_mass)));
    hdr.push(("initial_z", format_mesa_dbl(model.controls.initial_z)));
    hdr.push(("star_age", format_mesa_dbl(star_age)));
    hdr.push(("time_step", format_mesa_dbl(model.dt / SECYER)));
    if model.m_center != 0.0 {
        hdr.push(("M_center", format_mesa_dbl(model.m_center)));
    }
    if model.v_center != 0.0 {
        hdr.push(("v_center", format_mesa_dbl(model.v_center)));
    }
    if model.r_center != 0.0 {
        hdr.push(("R_center", format_mesa_dbl(model.r_center)));
    }
    if model.l_center != 0.0 {
        hdr.push(("L_center", format_mesa_dbl(model.l_center)));
    }
    hdr.push(("Teff", format_mesa_dbl(model.teff)));
    hdr.push(("photosphere_L", format_mesa_dbl(ctx.phot.l_lsun)));
    hdr.push(("photosphere_r", format_mesa_dbl(ctx.phot.r_rsun)));
    hdr.push((
        "center_eta",
        format_mesa_dbl(center_value(model, &model.eta)?),
    ));
    for (label, iso) in [
        ("center_h1", "h1"),
        ("center_he3", "he3"),
        ("center_he4", "he4"),
        ("center_c12", "c12"),
        ("center_n14", "n14"),
        ("center_o16", "o16"),
        ("center_ne20", "ne20"),
    ] {
        hdr.push((label, format_mesa_dbl(center_avg_x_by_name(model, iso)?)));
    }
    hdr.push(("star_mass", format_mesa_dbl(star_mass)));
    hdr.push(("star_mdot", format_mesa_dbl(star_mdot)));
    for (label, iso) in [
        ("star_mass_h1", "h1"),
        ("star_mass_he3", "he3"),
        ("star_mass_he4", "he4"),
        ("star_mass_c12", "c12"),
        ("star_mass_n14", "n14"),
        ("star_mass_o16", "o16"),
        ("star_mass_ne20", "ne20"),
    ] {
        hdr.push((label, format_mesa_dbl(species_mass_msun(model, iso))));
    }
    hdr.push(("he_core_mass", format_mesa_dbl(ctx.cores.he_core_mass)));
    hdr.push(("co_core_mass", format_mesa_dbl(ctx.cores.co_core_mass)));
    hdr.push(("fe_core_mass", format_mesa_dbl(ctx.cores.fe_core_mass)));
    hdr.push((
        "neutron_rich_core_mass",
        format_mesa_dbl(ctx.cores.neutron_rich_core_mass),
    ));
    hdr.push(("dynamic_time", format_mesa_dbl(ctx.dynamic_timescale_s)));
    hdr.push(("kh_timescale", format_mesa_dbl(ctx.kh_timescale_yr)));
    hdr.push(("nuc_timescale", format_mesa_dbl(ctx.nuc_timescale_yr)));
    hdr.push(("power_nuc_burn", format_mesa_dbl(ctx.powers.power_nuc_burn)));
    hdr.push(("power_h_burn", format_mesa_dbl(ctx.powers.power_h_burn)));
    hdr.push(("power_he_burn", format_mesa_dbl(ctx.powers.power_he_burn)));
    hdr.push(("power_neu", format_mesa_dbl(ctx.powers.power_neutrinos)));
    hdr.push(("burn_min1", format_mesa_dbl(o.burn_min1)));
    hdr.push(("burn_min2", format_mesa_dbl(o.burn_min2)));
    // `s% time` (`star/private/profile.f90:574`).
    hdr.push(("time_seconds", format_mesa_dbl(model.time_sec)));
    hdr.push((
        "version_number",
        format_mesa_header_str(MESA_REF_VERSION_NUMBER),
    ));
    if o.profile_header_include_sys_details {
        hdr.push(("compiler", format_mesa_header_str("rustc")));
        hdr.push(("build", format_mesa_header_str("spyres")));
        hdr.push(("MESA_SDK_version", format_mesa_header_str("spyres-0.1")));
        hdr.push((
            "math_backend",
            format_mesa_header_str(spyres_math::numerics_mode().as_str()),
        ));
        hdr.push(("date", format_mesa_header_str("20260401")));
    }
    hdr.push(("msun", format_mesa_dbl(M_SUN)));
    hdr.push(("rsun", format_mesa_dbl(R_SUN)));
    hdr.push(("lsun", format_mesa_dbl(L_SUN)));
    for (name, val) in extra_header_items {
        hdr.push((name.trim(), format_mesa_dbl(*val)));
    }

    // 2. Expand column names (`profile.f90:633-656`) and pre-resolve nuclide slots.
    let mut col_names_owned: Vec<String> = Vec::new();
    let mut spec_slots: Vec<Option<usize>> = Vec::with_capacity(specs.len());
    for sp in specs {
        match sp {
            ProfileColumnSpec::Scalar(name) => {
                col_names_owned.push((*name).to_owned());
                spec_slots.push(None);
            }
            ProfileColumnSpec::AddAbundances => {
                for iso in &model.iso_names {
                    col_names_owned.push(iso.clone());
                }
                spec_slots.push(None);
            }
            ProfileColumnSpec::AddLogAbundances => {
                for iso in &model.iso_names {
                    col_names_owned.push(format!("log_{iso}"));
                }
                spec_slots.push(None);
            }
            ProfileColumnSpec::Nuclide(cid, iso) => {
                col_names_owned.push(iso.clone());
                spec_slots.push(iso_slot_for_chem_id(model, *cid));
            }
            ProfileColumnSpec::LogNuclide(cid, iso) => {
                col_names_owned.push(format!("log_{iso}"));
                spec_slots.push(iso_slot_for_chem_id(model, *cid));
            }
            ProfileColumnSpec::CategoryEps(cid) => {
                col_names_owned
                    .push(category_name(*cid).unwrap_or("unknown").to_owned());
                spec_slots.push(None);
            }
        }
    }
    for (name, _) in extra_cols {
        col_names_owned.push(name.trim().to_owned());
    }
    let col_refs: Vec<&str> =
        col_names_owned.iter().map(String::as_str).collect();
    let mut hdr_text =
        String::with_capacity(hdr.len() * 128 + col_refs.len() * 84);
    push_mesa_6line_header(&mut hdr_text, &hdr, &col_refs, STAR_LOG_COL_WIDTH);

    let n_rows = if o.max_num_profile_zones > 1 {
        nz.min(o.max_num_profile_zones as usize)
    } else {
        nz
    };
    let prefixes = ProfilePrefixCache::build(model, ctx, specs);
    let mut body = String::with_capacity(n_rows * col_refs.len() * 41);

    for row_idx in 0..n_rows {
        let kk = if n_rows > 1 && n_rows < nz {
            ((0.5
                + ((nz - 1) as f64) * (row_idx as f64) / ((n_rows - 1) as f64))
                .floor() as usize)
                .min(nz - 1)
        } else {
            row_idx
        };
        for (sp, &slot) in specs.iter().zip(&spec_slots) {
            match sp {
                ProfileColumnSpec::Scalar(name) => {
                    // `kap_frac_*` of a cell `get_kap` left unset (#907).
                    crate::micro::op_mono::check_kap_frac_column(
                        name, model, kk,
                    )?;
                    match eval_profile_scalar(name, model, ctx, &prefixes, kk) {
                        MesaCellValue::Int(v) => {
                            write_mesa_int_width(
                                &mut body,
                                v,
                                STAR_LOG_COL_WIDTH,
                            );
                        }
                        MesaCellValue::Float(v) => {
                            write_mesa_dbl_width(
                                &mut body,
                                v,
                                STAR_LOG_COL_WIDTH,
                            );
                        }
                    }
                }
                ProfileColumnSpec::AddAbundances => {
                    for &x in model.cell_xa(kk) {
                        write_mesa_dbl_width(&mut body, x, STAR_LOG_COL_WIDTH);
                    }
                }
                ProfileColumnSpec::AddLogAbundances => {
                    for &x in model.cell_xa(kk) {
                        write_mesa_dbl_width(
                            &mut body,
                            safe_log10(x),
                            STAR_LOG_COL_WIDTH,
                        );
                    }
                }
                ProfileColumnSpec::Nuclide(_, _) => {
                    let v = slot.map_or(0.0, |j| model.cell_xa(kk)[j]);
                    write_mesa_dbl_width(&mut body, v, STAR_LOG_COL_WIDTH);
                }
                ProfileColumnSpec::LogNuclide(_, _) => {
                    let v = slot
                        .map_or(-99.0, |j| safe_log10(model.cell_xa(kk)[j]));
                    write_mesa_dbl_width(&mut body, v, STAR_LOG_COL_WIDTH);
                }
                ProfileColumnSpec::CategoryEps(cid) => {
                    let v = model
                        .aux
                        .eps_nuc_categories
                        .get(kk)
                        .map_or(0.0, |c| c[cid - 1]);
                    write_mesa_dbl_width(&mut body, v, STAR_LOG_COL_WIDTH);
                }
            }
        }
        for (_, vals) in extra_cols {
            let v = vals.get(kk).copied().unwrap_or(f64::NAN);
            write_mesa_dbl_width(&mut body, v, STAR_LOG_COL_WIDTH);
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
        let max_mods = if o.max_num_profile_models < 0 {
            model.model_number.max(self.entries.len() + 1).max(1)
        } else {
            o.max_num_profile_models.max(1) as usize
        };

        // `make_room_for_profile_info` (`profile.f90:1080-1135`).
        self.entries.retain(|e| {
            e.model_number < model.model_number && e.profile_number <= max_mods
        });
        if self.entries.len() >= max_mods {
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

        // `pick_model_profile_number` (`profile.f90:1052-1077`).
        let mut in_use = vec![false; max_mods + 1];
        for e in &self.entries {
            if e.profile_number <= max_mods {
                in_use[e.profile_number] = true;
            }
        }
        let prof_num = (1..=max_mods)
            .find(|&n| !in_use[n])
            .unwrap_or(self.entries.len() + 1);

        let prof_filename = format!(
            "{}{}{}",
            o.profile_data_prefix.trim(),
            prof_num,
            o.profile_data_suffix.trim()
        );
        let prof_path = log_dir.join(&prof_filename);
        let (hdr_text, body_text) = format_star_profile_parts_with_extras_impl(
            model,
            specs,
            ctx,
            extra_header_items,
            extra_cols,
        )?;
        let hdr_suffix = o.profile_data_header_suffix.trim();
        if hdr_suffix.is_empty() {
            let mut full =
                String::with_capacity(hdr_text.len() + body_text.len());
            full.push_str(&hdr_text);
            full.push_str(&body_text);
            fs::write(&prof_path, full).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write profile {}: {e}",
                    prof_path.display()
                ))
            })?;
        } else {
            let hdr_path = log_dir.join(format!("{prof_filename}{hdr_suffix}"));
            fs::write(&hdr_path, hdr_text).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write profile header {}: {e}",
                    hdr_path.display()
                ))
            })?;
            fs::write(&prof_path, body_text).map_err(|e| {
                StarError::IoError(format!(
                    "failed to write profile {}: {e}",
                    prof_path.display()
                ))
            })?;
        }
        write_pulse_data_sidecar(model, &prof_path)?;

        self.entries.push(ProfilesIndexEntry {
            model_number: model.model_number,
            priority,
            profile_number: prof_num,
        });
        let index_path = log_dir.join(o.profiles_index_name.trim());
        fs::write(&index_path, self.format_text()).map_err(|e| {
            StarError::IoError(format!(
                "failed to write {}: {e}",
                index_path.display()
            ))
        })?;
        Ok(prof_path)
    }
}

/// Writes `<profile_path>.<pulse_data_format>` alongside a saved profile when
/// `write_pulse_data_with_profile` is enabled (`star/private/profile.f90:675-686`).
pub(crate) fn write_pulse_data_sidecar(
    model: &StarModel,
    profile_path: &Path,
) -> Result<(), StarError> {
    if !model.controls.write_pulse_data_with_profile {
        return Ok(());
    }
    let fmt = model.job.pulse_data_format.trim();
    let text = crate::pulse::exporters::export_pulse_with_controls(model)?;
    let pulse_path =
        PathBuf::from(format!("{}.{}", profile_path.display(), fmt));
    fs::write(&pulse_path, text).map_err(|e| {
        StarError::IoError(format!(
            "failed to write pulsation data {}: {e}",
            pulse_path.display()
        ))
    })?;
    Ok(())
}
