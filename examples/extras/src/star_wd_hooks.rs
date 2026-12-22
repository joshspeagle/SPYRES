// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of white-dwarf accretion, AIC electron-capture, and CO/ONe
//! WD `StarExtras` handlers (`#1834`):
//! - `star/wd_acc_small_dm`
//! - `star/wd_aic`
//! - `star/make_o_ne_wd`
//! - `star/make_co_wd`

use std::path::PathBuf;

use spyres_const::{M_SUN, SECYER};
use spyres_star::mesh::remove_surface_cut::remove_surface_at_cell_k;
use spyres_star::state::core_boundaries::compute_power_categories;
use spyres_star::{
    safe_log10, DefaultStarExtras, ExtrasDirective, StarError, StarExtras,
    StarModel,
};

use crate::star_core_collapse::{
    fdiv, iso_slot_1based, zbar_div_abar_profile_column,
};

/// `l_by_category` index of carbon burning (`icc = 17` 1-based in MESA).
const CATEGORY_ICC: usize = 16;

/// Reads a zone-major species slice `xa(iso, 0..nz)` from `model`.
fn species_vec(model: &StarModel, iso: &str) -> Result<Vec<f64>, StarError> {
    let slot = iso_slot_1based(model, iso);
    if slot == 0 {
        return Err(StarError::InvalidInput(format!(
            "species '{iso}' not found in model net"
        )));
    }
    let j = slot - 1;
    let species = model.species;
    Ok((0..model.nz)
        .map(|k| model.xa[k * species + j])
        .collect::<Vec<_>>())
}

/// Computes the central `dq`-weighted isotope average
/// (`star/test_suite/wd_aic/src/run_star_extras.f90:38-57`).
#[must_use]
pub fn center_avg_x(
    dq_arr: &[f64],
    xa_iso: &[f64],
    center_avg_value_dq: f64,
) -> f64 {
    let mut sum_x = 0.0_f64;
    let mut sum_dq = 0.0_f64;
    for k in (0..dq_arr.len()).rev() {
        let dq = dq_arr[k];
        let dx = xa_iso[k] * dq;
        if sum_dq + dq >= center_avg_value_dq {
            sum_x += dx * (center_avg_value_dq - sum_dq) / dq;
            sum_dq = center_avg_value_dq;
            break;
        }
        sum_x += dx;
        sum_dq += dq;
    }
    fdiv(sum_x, sum_dq)
}

/// Locates the 1-based envelope cut cell for `star/make_co_wd`
/// (`star/test_suite/make_co_wd/src/run_star_extras.f90:191-218`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when no cell has
/// `X(k) > he_core_boundary_h1_fraction` because upstream leaves `bottom_mass`
/// unset (`#169`, deferred `#810`).
pub fn make_co_wd_envelope_cut_cell(
    x_h: &[f64],
    m: &[f64],
    nz: usize,
    he_core_boundary_h1_fraction: f64,
    h_env_limit: f64,
) -> Result<Option<usize>, StarError> {
    let mut kbot = 1_usize;
    let mut bottom_mass: Option<f64> = None;
    for k in (1..=nz).rev() {
        if x_h[k - 1] > he_core_boundary_h1_fraction {
            bottom_mass = Some(m[k - 1]);
            kbot = k;
            break;
        }
    }
    let Some(bottom_mass) = bottom_mass else {
        return Err(StarError::InvalidInput(String::from(
            "make_co_wd: no cell has X > he_core_boundary_h1_fraction, so \
             upstream bottom_mass is unset \
             (star/test_suite/make_co_wd/src/run_star_extras.f90:183, \
             196-204; #169; deferred issue #810)",
        )));
    };
    let threshold = bottom_mass + h_env_limit * M_SUN;
    for k in (1..=kbot).rev() {
        if m[k - 1] > threshold {
            return Ok(Some(k));
        }
    }
    Ok(None)
}

/// Handler for `star/wd_acc_small_dm` checking hydrogen accretion mass buildup
/// and surface abundance layers.
#[derive(Debug, Clone)]
pub struct WdAccSmallDmExtras {
    initial_h1_mass: f64,
    h1_acc_abund: f64,
    h1_init_surf_abund: f64,
    /// Tracks whether every accretion check passed.
    pub all_ok: bool,
}

impl Default for WdAccSmallDmExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl WdAccSmallDmExtras {
    /// Constructs a new [`WdAccSmallDmExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            initial_h1_mass: 0.0,
            h1_acc_abund: 0.0,
            h1_init_surf_abund: 0.0,
            all_ok: true,
        }
    }

    fn compute_h1_mass_added(&self, dm: &[f64], xa_h1: &[f64]) -> f64 {
        let mut h1_mass = 0.0_f64;
        for k in 0..dm.len() {
            h1_mass += dm[k] * xa_h1[k];
        }
        h1_mass /= M_SUN;
        h1_mass - self.initial_h1_mass / M_SUN
    }

    /// Checks that `h1_mass_added` agrees with `accreted_mass * h1_acc_abund`
    /// within 0.5% (`wd_acc_small_dm/src/run_star_extras.f90:238-271`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] on mismatch exceeding 0.5%.
    pub fn check_initial_accretion_ok(
        &self,
        dm: &[f64],
        xa_h1: &[f64],
        accreted_mass: f64,
    ) -> Result<bool, StarError> {
        let added = self.compute_h1_mass_added(dm, xa_h1);
        let expected = accreted_mass * self.h1_acc_abund;
        if fdiv((added - expected).abs(), expected) > 0.005 {
            return Err(StarError::InvalidInput(String::from(
                "check_initial_accretion_ok",
            )));
        }
        Ok(true)
    }

    /// Checks accreted and underlying `H1` abundance layers
    /// (`wd_acc_small_dm/src/run_star_extras.f90:273-321`).
    #[must_use]
    pub fn check_accretion_profile_ok(
        &self,
        dm: &[f64],
        xa_h1: &[f64],
        accreted_mass: f64,
    ) -> bool {
        let accreted_mass_g = accreted_mass * M_SUN;
        let mut prof_all_ok = true;
        let mut k = 0_usize;
        let mut xm = 0.0_f64;
        while xm < 0.8 * accreted_mass_g && k < dm.len() {
            if (xa_h1[k] - self.h1_acc_abund).abs() > 0.005 {
                prof_all_ok = false;
            }
            xm += dm[k];
            k += 1;
        }
        while xm < 1.2 * accreted_mass_g && k < dm.len() {
            xm += dm[k];
            k += 1;
        }
        while xm < 2.0 * accreted_mass_g && k < dm.len() {
            if (xa_h1[k] - self.h1_init_surf_abund).abs() > 0.001 {
                prof_all_ok = false;
            }
            xm += dm[k];
            k += 1;
        }
        prof_all_ok
    }
}

impl StarExtras for WdAccSmallDmExtras {
    fn other_photo_read(
        &mut self,
        _model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        if records.len() != 1 || records[0].len() != 16 {
            return Err(StarError::InvalidInput(format!(
                "wd_acc_small_dm: expected 1 16-byte photo record, got {} \
                 record(s)",
                records.len()
            )));
        }
        let rec = &records[0];
        let mut b0 = [0_u8; 8];
        let mut b1 = [0_u8; 8];
        b0.copy_from_slice(&rec[0..8]);
        b1.copy_from_slice(&rec[8..16]);
        self.initial_h1_mass = f64::from_le_bytes(b0);
        self.h1_init_surf_abund = f64::from_le_bytes(b1);
        Ok(())
    }

    fn other_photo_write(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let mut rec = Vec::with_capacity(16);
        rec.extend_from_slice(&self.initial_h1_mass.to_le_bytes());
        rec.extend_from_slice(&self.h1_init_surf_abund.to_le_bytes());
        Ok(vec![rec])
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        self.h1_acc_abund = model.controls.accretion_h1;
        if restart {
            return Ok(());
        }
        let xa_h1 = species_vec(model, "h1")?;
        let mut total_h1 = 0.0_f64;
        for k in 0..model.nz {
            total_h1 += xa_h1[k] * model.dm[k];
        }
        self.initial_h1_mass = total_h1;
        self.h1_init_surf_abund = xa_h1[0];
        Ok(())
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let xa_h1 = species_vec(model, "h1")?;
        let added = self.compute_h1_mass_added(&model.dm[..model.nz], &xa_h1);
        Ok(vec![(String::from("h1_mass_added"), added)])
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        zbar_div_abar_profile_column(model)
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let Ok(xa_h1) = species_vec(model, "h1") else {
            return ExtrasDirective::Error(String::from(
                "wd_acc_small_dm: h1 missing from model net",
            ));
        };
        // `model.mstar_dot` is g/s and `model.star_age` is yr; upstream
        // multiplies `star_age * star_mdot` with `star_mdot` in Msun/yr
        // (`wd_acc_small_dm/src/run_star_extras.f90:229`).
        let accreted_mass =
            model.star_age * (model.mstar_dot / (M_SUN / SECYER));
        match self.check_initial_accretion_ok(
            &model.dm[..model.nz],
            &xa_h1,
            accreted_mass,
        ) {
            Ok(ok) => {
                self.all_ok = self.all_ok && ok;
                ExtrasDirective::KeepGoing
            }
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let xa_h1 = species_vec(model, "h1")?;
        // `model.mstar_dot` is g/s and `model.star_age` is yr; upstream
        // multiplies `star_age * star_mdot` with `star_mdot` in Msun/yr
        // (`wd_acc_small_dm/src/run_star_extras.f90:123`).
        let accreted_mass =
            model.star_age * (model.mstar_dot / (M_SUN / SECYER));
        let ok = self.check_accretion_profile_ok(
            &model.dm[..model.nz],
            &xa_h1,
            accreted_mass,
        );
        self.all_ok = self.all_ok && ok;
        Ok(())
    }
}

/// Handler for `star/wd_aic` checking `A=24` and `A=20` electron-capture
/// thresholds (`wd_aic/src/run_star_extras.f90:38-243`).
#[derive(Debug, Default, Clone)]
pub struct WdAicExtras;

impl WdAicExtras {
    /// Constructs a new [`WdAicExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StarExtras for WdAicExtras {
    #[allow(clippy::similar_names)]
    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part <= 0 {
            return ExtrasDirective::KeepGoing;
        }
        let nz = model.nz;
        let dq = &model.dq[..nz];
        let c_dq = model.controls.output.center_avg_value_dq;
        let (Ok(xa_mg24), Ok(xa_na24), Ok(xa_ne20)) = (
            species_vec(model, "mg24"),
            species_vec(model, "na24"),
            species_vec(model, "ne20"),
        ) else {
            return ExtrasDirective::Error(String::from(
                "wd_aic: mg24, na24, or ne20 missing from model net",
            ));
        };
        let center_mg24 = center_avg_x(dq, &xa_mg24, c_dq);
        let center_na24 = center_avg_x(dq, &xa_na24, c_dq);
        let center_ne20 = center_avg_x(dq, &xa_ne20, c_dq);
        let log_rho_c = model.lnd[nz - 1] / spyres_const::LN10;
        let log_t_c = model.ln_t[nz - 1] / spyres_const::LN10;

        if log_rho_c >= 9.7 && (center_mg24 + center_na24) > 0.01 {
            return ExtrasDirective::Terminate(String::from(
                "FAIL: A=24 electron captures should have occurred by now",
            ));
        }
        if log_t_c > 8.8 {
            if (0.45 - center_ne20) < 0.02 {
                return ExtrasDirective::Terminate(String::from(
                    "FAIL: A=20 electron captures should have occurred by now",
                ));
            }
            return ExtrasDirective::Terminate(String::from(
                "PASS: A=20 electron captures have started a thermal runaway \
                 in the core",
            ));
        }
        if log_rho_c >= 10.0 {
            return ExtrasDirective::Terminate(String::from(
                "FAIL: electron captures should have occurred by now",
            ));
        }
        ExtrasDirective::KeepGoing
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        zbar_div_abar_profile_column(model)
    }
}

/// Handler for `star/make_o_ne_wd` terminating once `L/Lsun`, `Teff`, and
/// `safe_log10(power_he_burn)` pass `x_ctrl(1:3)` in part 2.
#[derive(Debug, Default, Clone)]
pub struct MakeONeWdExtras;

impl MakeONeWdExtras {
    /// Constructs a new [`MakeONeWdExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }
}

impl StarExtras for MakeONeWdExtras {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 2 {
            let xc = &model.controls.x_ctrl;
            let (Some(&l_max), Some(&teff_min), Some(&log_he_max)) =
                (xc.first(), xc.get(1), xc.get(2))
            else {
                return ExtrasDirective::Error(String::from(
                    "make_o_ne_wd: x_ctrl(1:3) required in part 2",
                ));
            };
            let power_he = compute_power_categories(model)
                .map_or(model.aux.step_hist.power_he_burn, |p| p.power_he_burn);
            if model.surface_l_lsun() < l_max
                && model.teff > teff_min
                && safe_log10(power_he) < log_he_max
            {
                return ExtrasDirective::Terminate(String::new());
            }
        }
        ExtrasDirective::KeepGoing
    }
}

/// Handler for `star/make_co_wd` checking carbon ignition, toggling part-3
/// element diffusion via `apply_extras_controls_diff`, and removing the part-2
/// envelope at `make_co_wd_envelope_cut_cell`.
#[derive(Debug, Default, Clone)]
pub struct MakeCoWdExtras {
    lxtra1: bool,
    lxtra2: bool,
    case_dir: Option<PathBuf>,
}

impl MakeCoWdExtras {
    /// Constructs a new [`MakeCoWdExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            lxtra1: false,
            lxtra2: false,
            case_dir: None,
        }
    }
}

impl StarExtras for MakeCoWdExtras {
    fn set_staged_case_dir(&mut self, case_dir: &std::path::Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        self.lxtra1 = false;
        self.lxtra2 = restart;
        model.aux.step_hist.lxtra[0] = false;
        model.aux.step_hist.lxtra[1] = restart;
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 3 {
            let power_he = compute_power_categories(model)?.power_he_burn;
            let do_diff = power_he.partial_cmp(&1.0e3)
                != Some(std::cmp::Ordering::Greater);
            model.apply_extras_controls_diff("extras:make_co_wd", |c| {
                c.do_element_diffusion = do_diff;
            });
        }
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let powers = match compute_power_categories(model) {
            Ok(p) => p,
            Err(err) => return ExtrasDirective::Error(err.to_string()),
        };
        let ignited = powers.l_by_category_lsun[CATEGORY_ICC] > 1.0e4;
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 3 {
            let do_diff = powers.power_he_burn.partial_cmp(&1.0e3)
                != Some(std::cmp::Ordering::Greater);
            model.apply_extras_controls_diff("extras:make_co_wd", |c| {
                c.do_element_diffusion = do_diff;
            });
        }
        if ignited {
            // `star/test_suite/make_co_wd/src/run_star_extras.f90:110-118` sets
            // `s% termination_code = t_extras_check_model`.
            eprintln!(
                "extras_check_model: Carbon has ignited in the interior and \
                 will produce an ONe WD."
            );
            return ExtrasDirective::Terminate(String::from(
                "extras_check_model",
            ));
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let part = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if part == 2 {
            let h_env_limit =
                model.controls.x_ctrl.first().copied().unwrap_or(0.0);
            let lx1 = model.aux.step_hist.lxtra[0] || self.lxtra1;
            let lx2 = model.aux.step_hist.lxtra[1] || self.lxtra2;
            if !(lx1 || lx2) {
                let x_h = match species_vec(model, "h1") {
                    Ok(v) => v,
                    Err(err) => return ExtrasDirective::Error(err.to_string()),
                };
                match make_co_wd_envelope_cut_cell(
                    &x_h,
                    &model.m[..model.nz],
                    model.nz,
                    model.controls.ts_stop.he_core_boundary_h1_fraction,
                    h_env_limit,
                ) {
                    Ok(Some(k_cut)) => {
                        let m_k = model.m[k_cut - 1] / M_SUN;
                        println!(
                            "call star_remove_surface_at_cell_k {k_cut} {m_k}"
                        );
                        self.lxtra1 = true;
                        model.aux.step_hist.lxtra[0] = true;
                        if let Err(err) = remove_surface_at_cell_k(
                            model,
                            k_cut,
                            self.case_dir.as_deref(),
                            &mut DefaultStarExtras,
                        ) {
                            return ExtrasDirective::Error(err.to_string());
                        }
                    }
                    Ok(None) => {}
                    Err(err) => return ExtrasDirective::Error(err.to_string()),
                }
            }
        }
        ExtrasDirective::KeepGoing
    }
}
