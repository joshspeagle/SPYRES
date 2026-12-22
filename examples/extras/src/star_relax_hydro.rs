// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the five relaxation, angular-momentum, sdB envelope, and
//! Riemann-shock `StarExtras` handlers from
//! `tests/case_extras/star_relax_hydro.py` (`#1834`):
//! - `star/relax_composition_j_entropy`
//! - `star/accreted_material_j`
//! - `star/make_sdb`
//! - `star/conserve_angular_momentum`
//! - `star/hse_riemann`

use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{AVO, KERG, M_SUN, R_SUN, SECYER};
use spyres_math::{log10, pow};
use spyres_star::inlist::runner::install_star_aux_hooks;
use spyres_star::io::report::{
    cached_photosphere_info, center_avg_x_slot, resolve_iso_slot,
};
use spyres_star::{
    total_angular_momentum, ExtrasDirective, StarError, StarExtras, StarModel,
};

use crate::rsp_format::fmt_d;

type ZoneRelaxTables = (Vec<String>, Vec<String>, Vec<String>);

/// Exact IEEE-754 single-precision literal `1e-5` promoted to `f64`
/// (`star/test_suite/accreted_material_j/src/run_star_extras.f90:125`).
const REAL4_1E_MINUS_5: f64 = 1.0e-5_f32 as f64;

/// Parses a Fortran real token (`1.0d0`, `3.5D+33`) into `f64`.
fn parse_fortran_float(raw: &str) -> Result<f64, StarError> {
    let first = raw.split_whitespace().next().ok_or_else(|| {
        StarError::InvalidInput(format!("empty Fortran real token: {raw:?}"))
    })?;
    let normalized = first.replace(['D', 'd'], "E");
    normalized.parse::<f64>().map_err(|err| {
        StarError::InvalidInput(format!(
            "invalid Fortran real token {raw:?}: {err}"
        ))
    })
}

/// Computes `s% center_h1` without erroring when `h1` is absent from the net.
fn center_h1(model: &StarModel) -> Result<f64, StarError> {
    let slot = resolve_iso_slot(model, "h1").ok().and_then(|(_, s)| s);
    center_avg_x_slot(model, slot)
}

/// Returns `s% total_angular_momentum`, falling back to direct summation when
/// `step_hist.total_angular_momentum` has not yet been cached.
fn current_total_angular_momentum(model: &StarModel) -> f64 {
    model
        .aux
        .step_hist
        .total_angular_momentum
        .unwrap_or_else(|| total_angular_momentum(model))
}

/// Relaxation-profile generator and `(Teff, L)` tolerance checker for
/// `star/test_suite/relax_composition_j_entropy/src/run_star_extras.f90`.
#[derive(Debug, Default, Clone)]
pub struct RelaxCompositionJEntropyStarExtras {
    /// Target effective temperature in K loaded from `target_vals.dat`.
    pub target_teff: f64,
    /// Target surface luminosity in $\mathrm{erg\,s^{-1}}$ loaded from
    /// `target_vals.dat`.
    pub target_l: f64,
    /// `initial_mass` in $M_\odot$ loaded from `initial_mass.dat` during
    /// part 2.
    pub loaded_initial_mass: Option<f64>,
    /// Outcome of the 0.5% part-2 `(Teff, L)` tolerance check, once evaluated.
    pub within_tolerance: Option<bool>,
    case_dir: Option<PathBuf>,
}

impl RelaxCompositionJEntropyStarExtras {
    /// Constructs a new `star/relax_composition_j_entropy` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            target_teff: 0.0,
            target_l: 0.0,
            loaded_initial_mass: None,
            within_tolerance: None,
            case_dir: None,
        }
    }

    /// Reads `initial_mass.dat` and `target_vals.dat` from `case_dir`
    /// (`run_star_extras.f90:69-103`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if either file is unreadable,
    /// malformed, or missing `target_Teff` / `target_L`.
    pub fn load_part2_targets(
        &mut self,
        case_dir: &Path,
    ) -> Result<f64, StarError> {
        let mass_path = case_dir.join("initial_mass.dat");
        let mass_text = fs::read_to_string(&mass_path).map_err(|err| {
            StarError::InvalidInput(format!(
                "relax_composition_j_entropy: failed reading '{}': {err}",
                mass_path.display()
            ))
        })?;
        let init_mass = parse_fortran_float(&mass_text)?;
        let targets_path = case_dir.join("target_vals.dat");
        let targets_text =
            fs::read_to_string(&targets_path).map_err(|err| {
                StarError::InvalidInput(format!(
                    "relax_composition_j_entropy: failed reading '{}': {err}",
                    targets_path.display()
                ))
            })?;
        let t_lines: Vec<&str> = targets_text
            .lines()
            .map(str::trim)
            .filter(|ln| !ln.is_empty())
            .collect();
        if t_lines.len() < 2 {
            return Err(StarError::InvalidInput(String::from(
                "target_vals.dat requires target_Teff and target_L",
            )));
        }
        self.loaded_initial_mass = Some(init_mass);
        self.target_teff = parse_fortran_float(t_lines[0])?;
        self.target_l = parse_fortran_float(t_lines[1])?;
        Ok(init_mass)
    }

    fn build_zone_relax_tables(
        model: &StarModel,
    ) -> Result<ZoneRelaxTables, StarError> {
        let nz = model.nz;
        let species = model.species;
        if model.q.len() < nz
            || model.dq.len() < nz
            || model.entropy.len() < nz
            || model.j_rot.len() < nz
            || model.xa.len() < nz.saturating_mul(species)
        {
            return Err(StarError::InvalidInput(format!(
                "relax_composition_j_entropy: model arrays shorter than \
                 nz={nz}, species={species}"
            )));
        }
        let mut ent_lines = Vec::with_capacity(nz + 1);
        let mut ang_lines = Vec::with_capacity(nz + 1);
        let mut comp_lines = Vec::with_capacity(nz + 1);
        ent_lines.push(format!(" {nz}"));
        ang_lines.push(format!(" {nz}"));
        comp_lines.push(format!(" {nz} {species}"));
        for k in 0..nz {
            let q_k = model.q[k];
            let dq_k = model.dq[k];
            let xq_mid = 1.0 - (q_k - dq_k / 2.0);
            let s_cgs = (model.entropy[k] * AVO) * KERG;
            ent_lines.push(format!(
                "{}{}",
                fmt_d(xq_mid, 26, 18),
                fmt_d(s_cgs, 26, 18)
            ));
            ang_lines.push(format!(
                "{}{}",
                fmt_d(1.0 - q_k, 26, 18),
                fmt_d(model.j_rot[k], 26, 18)
            ));
            let mut comp_row = fmt_d(xq_mid, 26, 18);
            let row_start = k * species;
            for &x_val in &model.xa[row_start..row_start + species] {
                comp_row.push_str(&fmt_d(x_val, 26, 18));
            }
            comp_lines.push(comp_row);
        }
        Ok((ent_lines, ang_lines, comp_lines))
    }

    fn write_relax_files(
        model: &StarModel,
        case_dir: &Path,
    ) -> Result<(), StarError> {
        let Some(&l1) = model.lum.first() else {
            return Err(StarError::InvalidInput(String::from(
                "relax_composition_j_entropy: model.lum is empty",
            )));
        };
        let (ent_lines, ang_lines, comp_lines) =
            Self::build_zone_relax_tables(model)?;
        let write_file =
            |name: &str, mut content: String| -> Result<(), StarError> {
                content.push('\n');
                let path = case_dir.join(name);
                fs::write(&path, content).map_err(|err| {
                    StarError::InvalidInput(format!(
                    "relax_composition_j_entropy: failed writing '{}': {err}",
                    path.display()
                ))
                })
            };
        write_file("entropy.dat", ent_lines.join("\n"))?;
        write_file("angular_momentum.dat", ang_lines.join("\n"))?;
        write_file("composition.dat", comp_lines.join("\n"))?;
        let star_mass = model.aux.step_hist.report_star_mass;
        write_file("initial_mass.dat", fmt_d(star_mass, 26, 18))?;
        write_file(
            "target_vals.dat",
            format!("{}\n{}", fmt_d(model.teff, 26, 18), fmt_d(l1, 26, 18)),
        )?;
        Ok(())
    }
}

impl StarExtras for RelaxCompositionJEntropyStarExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        let mode = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if mode != 2 {
            return Ok(());
        }
        let Some(case_dir) = self.case_dir.clone() else {
            return Err(StarError::InvalidInput(String::from(
                "relax_composition_j_entropy: cannot load initial_mass.dat \
                 and target_vals.dat because set_staged_case_dir was not \
                 called (trait/runner gap tracked in #1833)",
            )));
        };
        let init_mass = self.load_part2_targets(&case_dir)?;
        model.apply_extras_controls_diff(
            "extras:relax_composition_j_entropy",
            |c| {
                c.initial_mass = init_mass;
            },
        );
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let mode = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if mode == 2 {
            let Some(&l_surf_erg) = model.lum.first() else {
                return ExtrasDirective::Error(String::from(
                    "relax_composition_j_entropy: model.lum is empty",
                ));
            };
            let teff = model.teff;
            let bad_teff = teff > self.target_teff * 1.005
                || teff < self.target_teff * 0.995;
            let bad_l = l_surf_erg > self.target_l * 1.005
                || l_surf_erg < self.target_l * 0.995;
            if bad_teff || bad_l {
                self.within_tolerance = Some(false);
                return ExtrasDirective::Terminate(String::from(
                    "Relaxed model does not match input",
                ));
            }
            self.within_tolerance = Some(true);
            return ExtrasDirective::Terminate(String::from(
                "Values for Teff and L are within tolerance",
            ));
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let mode = model.controls.x_integer_ctrl.first().copied().unwrap_or(0);
        if mode == 1 && model.teff < 8000.0 {
            let Some(case_dir) = self.case_dir.clone() else {
                return ExtrasDirective::Error(String::from(
                    "relax_composition_j_entropy: cannot write relax .dat \
                     files because set_staged_case_dir was not called \
                     (trait/runner gap tracked in #1833)",
                ));
            };
            if let Err(err) = Self::write_relax_files(model, &case_dir) {
                return ExtrasDirective::Error(err.to_string());
            }
            return ExtrasDirective::Terminate(String::from(
                "produced files for relax",
            ));
        }
        ExtrasDirective::KeepGoing
    }
}

/// Keplerian `accreted_material_j` hook and angular-momentum budget check for
/// `star/test_suite/accreted_material_j/src/run_star_extras.f90:37-246`.
#[derive(Debug, Default, Clone, Copy)]
pub struct AccretedMaterialJStarExtras {
    /// Whether `lxtra(1)` observed a switch from accretion to mass loss before
    /// `center_h1 < 1e-6`.
    pub wind_switch_ok: Option<bool>,
}

impl AccretedMaterialJStarExtras {
    /// Constructs a new `star/accreted_material_j` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            wind_switch_ok: None,
        }
    }

    /// Computes `(accreted_material_j, mstar_dot)` in
    /// $(\mathrm{cm^2\,s^{-1}}, \mathrm{g\,s^{-1}})$ matching
    /// `accretor_adjust_mdot` (`run_star_extras.f90:63-74`).
    ///
    /// # Errors
    /// Returns [`StarError`] if photosphere cache is unset or `model.cgrav` is
    /// empty.
    pub fn compute_accretor_adjust_mdot(
        model: &StarModel,
        current_mdot: f64,
    ) -> Result<(f64, f64), StarError> {
        let r_phot = cached_photosphere_info(model)?.r_rsun;
        let Some(&cgrav0) = model.cgrav.first() else {
            return Err(StarError::InvalidInput(String::from(
                "accreted_material_j: model.cgrav is empty",
            )));
        };
        let x0 = model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        let x1 = model.controls.x_ctrl.get(1).copied().unwrap_or(0.0);
        // Left-to-right Fortran product `cgrav(1) * mstar * photosphere_r * Rsun` (`:69`).
        let j_acc = x0 * (((cgrav0 * model.mstar) * r_phot) * R_SUN).sqrt();
        let mdot_new = current_mdot + (pow(10.0, x1) * M_SUN) / SECYER;
        Ok((j_acc, mdot_new))
    }
}

impl StarExtras for AccretedMaterialJStarExtras {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        model.aux.step_hist.lxtra[0] = false;
        model.aux.step_hist.lxtra[1] = false;
        self.wind_switch_ok = None;
        Ok(())
    }

    fn other_adjust_mdot(
        &mut self,
        model: &mut StarModel,
        current_mdot: f64,
    ) -> Result<Option<f64>, StarError> {
        let (j_acc, mdot_new) =
            Self::compute_accretor_adjust_mdot(model, current_mdot)?;
        model.apply_extras_controls_diff("extras:accreted_material_j", |c| {
            c.mix_wind.accreted_material_j = j_acc;
        });
        Ok(Some(mdot_new))
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let mut result = ExtrasDirective::KeepGoing;
        let model_number = model.model_number;
        let mstar_dot = model.mstar_dot;
        if model_number > 1 && mstar_dot > 0.0 {
            let expected_dj = model.controls.mix_wind.accreted_material_j
                * mstar_dot
                * model.dt;
            let j_cur = current_total_angular_momentum(model);
            let j_old = model
                .aux
                .step_hist
                .total_angular_momentum_old
                .unwrap_or(0.0);
            let am_error = (expected_dj - (j_cur - j_old)) / expected_dj;
            if am_error.abs() > 1.0e-5 && expected_dj > REAL4_1E_MINUS_5 * j_cur
            {
                // `star/test_suite/accreted_material_j/src/run_star_extras.f90:125-128`
                // leaves `s% termination_code` unset.
                eprintln!(
                    "extras_check_model: Error in accreted J is too high!"
                );
                result = ExtrasDirective::Terminate(String::new());
            }
        }

        if model_number > 1 && model.generations > 1 {
            let mstar_dot_old = model.aux.step_hist.mstar_dot_old;
            if mstar_dot < 0.0 && mstar_dot_old > 0.0 {
                model.aux.step_hist.lxtra[0] = true;
            }
            if mstar_dot > 0.0 && mstar_dot_old < 0.0 {
                model.aux.step_hist.lxtra[1] = true;
            }
        }

        let xh1_center = match center_h1(model) {
            Ok(val) => val,
            Err(err) => return ExtrasDirective::Error(err.to_string()),
        };
        if xh1_center < 1.0e-6 {
            let switched = model.aux.step_hist.lxtra[0];
            self.wind_switch_ok = Some(switched);
            // `star/test_suite/accreted_material_j/src/run_star_extras.f90:140-147`.
            if switched {
                eprintln!(
                    "extras_check_model: Test has finished with no problems."
                );
                return ExtrasDirective::Terminate(String::from(
                    "xa_central_lower_limit",
                ));
            }
            eprintln!(
                "extras_check_model: Apparent problem with implicit wind."
            );
            return ExtrasDirective::Terminate(String::from(
                "extras_check_model",
            ));
        }

        result
    }
}

/// Hydrogen-envelope retry and wind-shutoff controller for
/// `star/test_suite/make_sdb/src/run_star_extras.f90:38-180`.
#[derive(Debug, Default, Clone, Copy)]
pub struct MakeSdbStarExtras;

impl MakeSdbStarExtras {
    /// Constructs a new `star/make_sdb` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self
    }

    fn zero_wind_scalings(model: &mut StarModel) {
        model.apply_extras_controls_diff("extras:make_sdb", |c| {
            c.reimers_scaling_factor = 0.0;
            c.blocker_scaling_factor = 0.0;
        });
    }
}

impl StarExtras for MakeSdbStarExtras {
    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        _restart: bool,
    ) -> Result<(), StarError> {
        let h_upper_limit =
            model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        let h_env_mass = model.aux.step_hist.report_star_mass
            - model.aux.step_hist.he_core_mass;
        if h_env_mass < h_upper_limit {
            Self::zero_wind_scalings(model);
        }
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let h_upper_limit =
            model.controls.x_ctrl.first().copied().unwrap_or(0.0);
        let x1 = model.controls.x_ctrl.get(1).copied().unwrap_or(0.0);
        let h_lower_limit = (1.0 - x1) * h_upper_limit;
        let h_env_mass = model.aux.step_hist.report_star_mass
            - model.aux.step_hist.he_core_mass;
        if h_env_mass > h_upper_limit {
            return ExtrasDirective::KeepGoing;
        }
        if h_env_mass < h_lower_limit
            && model.controls.reimers_scaling_factor > 0.0
        {
            return ExtrasDirective::Retry;
        }
        Self::zero_wind_scalings(model);
        ExtrasDirective::KeepGoing
    }
}

/// Total angular-momentum conservation monitor (`1e-9` relative tolerance) for
/// `star/test_suite/conserve_angular_momentum/src/run_star_extras.f90:32-177`.
#[derive(Debug, Default, Clone, Copy)]
pub struct ConserveAngularMomentumStarExtras {
    ref_total_angular_momentum: f64,
    /// Relative drift `(J_ref - J_final) / J_ref` recorded in
    /// `extras_after_evolve`.
    pub rel_err_total_j: Option<f64>,
}

impl ConserveAngularMomentumStarExtras {
    /// Constructs a new `star/conserve_angular_momentum` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ref_total_angular_momentum: 0.0,
            rel_err_total_j: None,
        }
    }
}

impl StarExtras for ConserveAngularMomentumStarExtras {
    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        install_star_aux_hooks(self, model);
        self.ref_total_angular_momentum = 0.0;
        self.rel_err_total_j = None;
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        if model.job.create_pre_ms_model {
            return ExtrasDirective::KeepGoing;
        }
        let j_cur = current_total_angular_momentum(model);
        if self.ref_total_angular_momentum == 0.0 {
            self.ref_total_angular_momentum = j_cur;
            return ExtrasDirective::KeepGoing;
        }
        if (self.ref_total_angular_momentum - j_cur).abs()
            > 1.0e-9 * self.ref_total_angular_momentum
        {
            // `star/test_suite/conserve_angular_momentum/src/run_star_extras.f90:107-111`
            // leaves `s% termination_code` unset.
            eprintln!(
                "extras_check_model: failed to keep constant total angular \
                 momentum"
            );
            return ExtrasDirective::Terminate(String::new());
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if !model.job.create_pre_ms_model {
            let j_cur = current_total_angular_momentum(model);
            self.rel_err_total_j = Some(
                (self.ref_total_angular_momentum - j_cur)
                    / self.ref_total_angular_momentum,
            );
        }
        Ok(())
    }
}

/// Hydrostatic Riemann shock-reach stop and Mach-number check for
/// `star/test_suite/hse_riemann/src/run_star_extras.f90:37-216`.
#[derive(Debug, Default, Clone, Copy)]
pub struct HseRiemannStarExtras {
    /// Maximum `|v| / cs` across all cells recorded in `extras_after_evolve`.
    pub max_abs_v_div_cs: Option<f64>,
    /// Whether `max_abs_v_div_cs <= 0.1` and `time >= 0.99e5 s`.
    pub within_tolerance: Option<bool>,
}

impl HseRiemannStarExtras {
    /// Constructs a new `star/hse_riemann` handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            max_abs_v_div_cs: None,
            within_tolerance: None,
        }
    }

    /// Evaluates `data_for_extra_history_columns` (`run_star_extras.f90:106-163`),
    /// returning an empty vector when `n == 0`.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if `n > 0` and `model.nz < 2` or
    /// required model profile arrays are shorter than `model.nz`.
    pub fn compute_pmax_history_columns(
        model: &StarModel,
        n: usize,
    ) -> Result<Vec<(String, f64)>, StarError> {
        if n == 0 {
            return Ok(Vec::new());
        }
        let nz = model.nz;
        if nz < 2
            || model.peos.len() < nz
            || model.r.len() < nz
            || model.v.len() < nz
            || model.rho.len() < nz
            || model.t.len() < nz
            || model.m.len() < nz
        {
            return Err(StarError::InvalidInput(format!(
                "hse_riemann: compute_pmax_history_columns requires nz >= 2 \
                 and full arrays (got nz={nz})"
            )));
        }
        let mut k = 0_usize;
        let mut best_p = model.peos[0];
        for (idx, &p_val) in model.peos.iter().enumerate().take(nz).skip(1) {
            if p_val > best_p {
                best_p = p_val;
                k = idx;
            }
        }
        if k == nz - 1 {
            k = nz - 2;
        }
        let p_k = model.peos[k];
        let r_mid = f64::midpoint(model.r[k], model.r[k + 1]);
        let v_mid = f64::midpoint(model.v[k], model.v[k + 1]);
        let rho_k = model.rho[k];
        let t_k = model.t[k];
        Ok(vec![
            (String::from("Pmax_P"), p_k),
            (String::from("Pmax_r_1m13"), r_mid * 1.0e-13),
            (String::from("Pmax_v"), v_mid),
            (String::from("Pmax_rho"), rho_k),
            (String::from("Pmax_T"), t_k),
            (String::from("log_Pmax_P"), log10(p_k)),
            (String::from("log_Pmax_r"), log10(r_mid)),
            (String::from("log_Pmax_v"), log10(v_mid)),
            (String::from("log_Pmax_rho"), log10(rho_k)),
            (String::from("log_Pmax_T"), log10(t_k)),
            (String::from("Pmax_r_div_t"), r_mid / model.time_sec),
            (String::from("Pmax_m_div_Msun"), model.m[k] / M_SUN),
        ])
    }
}

impl StarExtras for HseRiemannStarExtras {
    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let x9 = model.controls.x_ctrl.get(8).copied().unwrap_or(0.0);
        if x9 <= 0.0 {
            return ExtrasDirective::KeepGoing;
        }
        let r_target = x9 * R_SUN;
        let nz = model.nz;
        for k in 0..nz {
            if model.v[k] > model.csound[k] && model.r[k] > r_target {
                // `star/test_suite/hse_riemann/src/run_star_extras.f90:209-213`
                // leaves `s% termination_code` unset.
                eprintln!(
                    "extras_finish_step: shock has reached target location"
                );
                return ExtrasDirective::Terminate(String::new());
            }
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let vel = if model.controls.u_flag {
            &model.u
        } else {
            &model.v
        };
        let mut max_mach = 0.0_f64;
        for k in 0..model.nz {
            let mach = (vel[k] / model.csound[k]).abs();
            if mach > max_mach {
                max_mach = mach;
            }
        }
        self.max_abs_v_div_cs = Some(max_mach);
        // Matches Fortran NaN semantics: `.not. (x > 0.1)` is true on NaN.
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        let within = !(max_mach > 0.1) && !(model.time_sec < 0.99e5);
        self.within_tolerance = Some(within);
        Ok(())
    }
}
