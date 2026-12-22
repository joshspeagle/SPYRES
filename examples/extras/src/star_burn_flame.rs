// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of the six `tests/case_extras/star_burn_flame.py` handlers
//! (`#1834`):
//!
//! - `star/5M_cepheid_blue_loop`
//! - `star/adjust_net`
//! - `star/carbon_kh`
//! - `star/cburn_inward`
//! - `star/conductive_flame`
//! - `star/pisn`

use std::collections::BTreeMap;
use std::sync::{Arc, Mutex};

use spyres_chem::NuclideCatalog;
use spyres_const::{MSUN, PI, SECYER};
use spyres_eos::{
    eos_dt_get, HelmTable, I_DE_DRHO, I_FRAC_CMS, I_FRAC_FREE_EOS, I_FRAC_HELM,
    I_FRAC_OPAL_SCVH, I_FRAC_PC, I_FRAC_SKYE, I_LN_PGAS,
};
use spyres_math::{exp, log10, pow, safe_log, safe_log10};
use spyres_star::micro::micro::get_or_load_net;
use spyres_star::state::aux_hooks::{OtherSurfacePtHandle, OtherSurfacePtHook};
use spyres_star::state::core_boundaries::compute_core_masses;
use spyres_star::state::model::SurfPt;
use spyres_star::{
    get_ejecta_mass, ExtrasDirective, InlistBundle, StarError, StarExtras,
    StarModel,
};

use crate::star_agb_hb::{iso_column, push_f64, x_int_1, RecordReader};

const FOUR_THIRDS: f64 = 4.0 / 3.0;

fn signed_log(val: f64) -> f64 {
    let sgn = if val.is_sign_negative() { -1.0 } else { 1.0 };
    sgn * log10(val.abs().max(1.0))
}

/// Instability-strip 3rd-crossing detector for
/// `star/test_suite/5M_cepheid_blue_loop`
/// (`star/test_suite/5M_cepheid_blue_loop/src/run_star_extras.f90:38-318`).
#[derive(Debug, Default, Clone)]
pub struct CepheidBlueLoopStarExtras {
    have_crossed_red_edge: bool,
    have_crossed_blue_edge: bool,
    stored_iwork: Option<[i32; 2]>,
}

impl CepheidBlueLoopStarExtras {
    /// Constructs a new [`CepheidBlueLoopStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            have_crossed_red_edge: false,
            have_crossed_blue_edge: false,
            stored_iwork: None,
        }
    }
}

impl StarExtras for CepheidBlueLoopStarExtras {
    fn supports_photo_xtra(&self) -> bool {
        true
    }

    fn extra_info(
        &self,
        _model: &StarModel,
    ) -> Result<(Vec<i32>, Vec<f64>), StarError> {
        let Some(iwork) = self.stored_iwork else {
            return Err(StarError::InvalidInput(String::from(
                "5M_cepheid_blue_loop: s% extra_iwork read before \
                 store_extra_info set it",
            )));
        };
        Ok((iwork.to_vec(), Vec::new()))
    }

    fn extras_startup(
        &mut self,
        model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.have_crossed_red_edge = false;
            self.have_crossed_blue_edge = false;
            self.stored_iwork = None;
            return Ok(());
        }
        let raw_iwork = model
            .aux
            .restart_photo
            .as_ref()
            .map_or(&[][..], |rp| rp.extra_info.0.as_slice());
        if raw_iwork.len() < 2 {
            return Err(StarError::InvalidInput(format!(
                "5M_cepheid_blue_loop: extras_startup(restart=True) requires \
                 at least 2 extra_iwork entries, got {}",
                raw_iwork.len()
            )));
        }
        let iwork = [raw_iwork[0], raw_iwork[1]];
        self.have_crossed_red_edge = iwork[0] != 0;
        self.have_crossed_blue_edge = iwork[1] != 0;
        self.stored_iwork = Some(iwork);
        Ok(())
    }

    fn extras_check_model(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let x_ctrl = &model.controls.x_ctrl;
        if x_ctrl.len() < 9 {
            return ExtrasDirective::Error(format!(
                "5M_cepheid_blue_loop: expected len(x_ctrl)>=9, got {}",
                x_ctrl.len()
            ));
        }
        let (blue_teff_1, blue_lum_1) = (x_ctrl[1], x_ctrl[2]);
        let (blue_teff_2, blue_lum_2) = (x_ctrl[3], x_ctrl[4]);
        let (red_teff_3, red_lum_3) = (x_ctrl[5], x_ctrl[6]);
        let (red_teff_4, red_lum_4) = (x_ctrl[7], x_ctrl[8]);
        let log_t = log10(model.teff);
        let log_l = log10(model.surface_l_lsun());

        let red_log_t = if red_lum_3 - red_lum_4 > 0.0 {
            red_teff_4
                + (log_l - red_lum_4) * (red_teff_3 - red_teff_4)
                    / (red_lum_3 - red_lum_4)
        } else {
            -1.0e99
        };
        let blue_log_t = if (blue_lum_1 - blue_lum_2).abs() > 1.0e-10 {
            blue_teff_2
                + (log_l - blue_lum_2) * (blue_teff_1 - blue_teff_2)
                    / (blue_lum_1 - blue_lum_2)
        } else {
            // Exact upstream else-branch constant at :138 (`1d-99`).
            1.0e-99
        };

        if log_t > red_log_t && !self.have_crossed_red_edge {
            self.have_crossed_red_edge = true;
        }
        if log_t > blue_log_t && !self.have_crossed_blue_edge {
            self.have_crossed_blue_edge = true;
        }
        if log_t < blue_log_t && self.have_crossed_blue_edge {
            // `star/test_suite/5M_cepheid_blue_loop/src/run_star_extras.f90:125-128`
            // sets `extras_check_model = terminate` and leaves
            // `s% termination_code` unset (0), so
            // `termination_code_string_okay` allows termination saves.
            return ExtrasDirective::Terminate(String::new());
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_finish_step(
        &mut self,
        _model: &mut StarModel,
    ) -> ExtrasDirective {
        self.stored_iwork = Some([
            i32::from(self.have_crossed_red_edge),
            i32::from(self.have_crossed_blue_edge),
        ]);
        ExtrasDirective::KeepGoing
    }
}

/// Tests carbon-flame ignition at 0-based cell `k`
/// (`star/test_suite/cburn_inward/src/run_star_extras.f90:229-255`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if required isotopes are absent.
pub fn has_ignited(model: &StarModel, k: usize) -> Result<bool, StarError> {
    let co_core_mass = compute_core_masses(model).co_core_mass;
    if co_core_mass <= 0.0 {
        return Ok(false);
    }
    if model.m[k] / MSUN >= co_core_mass {
        return Ok(false);
    }
    let net_nuc = signed_log(model.eps_nuc[k] - model.non_nuc_neu[k]);
    if net_nuc < 0.0 {
        return Ok(false);
    }
    let neon = iso_column(model, "ne20")?;
    let sodium = iso_column(model, "na23")?;
    let magnesium = iso_column(model, "mg24")?;
    let helium = iso_column(model, "he4")?;
    Ok(neon[k] > sodium[k] && sodium[k] > magnesium[k] && helium[k] < 1.0e-8)
}

/// Inward carbon-flame tracker for `star/test_suite/cburn_inward`
/// (`star/test_suite/cburn_inward/src/run_star_extras.f90:39-288`).
#[derive(Debug, Clone)]
pub struct CburnInwardStarExtras {
    ign_mass: f64,
    ign_density: f64,
    ign_co_core_mass: f64,
    flame_mass: f64,
    /// `TestHub` summary quantities populated in `extras_after_evolve`.
    pub testhub_extras: BTreeMap<String, f64>,
}

impl Default for CburnInwardStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl CburnInwardStarExtras {
    /// Constructs a new [`CburnInwardStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            ign_mass: -1.0,
            ign_density: -1.0,
            ign_co_core_mass: -1.0,
            flame_mass: -1.0,
            testhub_extras: BTreeMap::new(),
        }
    }
}

impl StarExtras for CburnInwardStarExtras {
    fn other_photo_read(
        &mut self,
        model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        let part = x_int_1(model, "cburn_inward")?;
        if part == 2 {
            let mut r = RecordReader::expect_one(
                "cburn_inward part 2",
                records,
                4 * 8,
            )?;
            self.ign_mass = r.read_f64()?;
            self.ign_density = r.read_f64()?;
            self.ign_co_core_mass = r.read_f64()?;
            self.flame_mass = r.read_f64()?;
        } else {
            RecordReader::expect_none(
                &format!("cburn_inward part {part}"),
                records,
            )?;
        }
        Ok(())
    }

    fn other_photo_write(
        &self,
        model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        if x_int_1(model, "cburn_inward")? != 2 {
            return Ok(Vec::new());
        }
        let mut buf = Vec::with_capacity(32);
        push_f64(&mut buf, self.ign_mass);
        push_f64(&mut buf, self.ign_density);
        push_f64(&mut buf, self.ign_co_core_mass);
        push_f64(&mut buf, self.flame_mass);
        Ok(vec![buf])
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.ign_mass = -1.0;
            self.ign_density = -1.0;
            self.ign_co_core_mass = -1.0;
            self.flame_mass = -1.0;
        }
        Ok(())
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let res = x_int_1(model, "cburn_inward").and_then(|part| {
            if part == 2 {
                let mut flame_cell: Option<usize> = None;
                for k in (0..model.nz).rev() {
                    if has_ignited(model, k)? {
                        flame_cell = Some(k);
                        break;
                    }
                }
                if let Some(k) = flame_cell {
                    let m_flame = model.m[k];
                    if self.ign_mass < 0.0 {
                        self.ign_mass = m_flame;
                        self.ign_density = model.rho[k];
                        self.ign_co_core_mass =
                            compute_core_masses(model).co_core_mass;
                    }
                    self.flame_mass = m_flame;
                    if self.ign_mass > 0.0 && m_flame < 0.5 * self.ign_mass {
                        // `star/test_suite/cburn_inward/src/run_star_extras.f90:217-221`
                        // sets `extras_finish_step = terminate`, prints the
                        // message, and sets
                        // `s% termination_code = t_extras_finish_step`.
                        eprintln!(
                            "extras_finish_step: Terminate as flame reached half way"
                        );
                        return Ok(ExtrasDirective::Terminate(String::from(
                            "extras_finish_step",
                        )));
                    }
                }
            }
            Ok(ExtrasDirective::KeepGoing)
        });
        match res {
            Ok(dir) => dir,
            Err(err) => ExtrasDirective::Error(err.to_string()),
        }
    }

    fn extra_history_columns(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(vec![
            (String::from("ign_mass"), self.ign_mass / MSUN),
            (String::from("log(ign_den)"), safe_log10(self.ign_density)),
            (String::from("ign_co_core_mass"), self.ign_co_core_mass),
            (String::from("flame_mass"), self.flame_mass / MSUN),
        ])
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if x_int_1(model, "cburn_inward")? == 2 {
            self.testhub_extras.clear();
            self.testhub_extras
                .insert(String::from("ign_mass"), self.ign_mass / MSUN);
            self.testhub_extras.insert(
                String::from("ign_log_density"),
                safe_log10(self.ign_density),
            );
            self.testhub_extras.insert(
                String::from("ign_co_core_mass"),
                self.ign_co_core_mass,
            );
        }
        Ok(())
    }
}

/// Computes `(position, width)` in cm for a conductive burning front
/// (`star/test_suite/conductive_flame/src/run_star_extras.f90:260-287`).
#[must_use]
pub fn flame_properties(eps_nuc: &[f64], r_arr: &[f64]) -> (f64, f64) {
    let nz = eps_nuc.len().min(r_arr.len());
    if nz == 0 {
        return (0.0, 0.0);
    }
    let mut kmax = 0_usize;
    let mut eps_max = eps_nuc[0];
    for (idx, &val) in eps_nuc.iter().take(nz).enumerate().skip(1) {
        if val > eps_max {
            eps_max = val;
            kmax = idx;
        }
    }
    let thresh = 0.1 * eps_max;
    let mut rtop = 0.0_f64;
    for k in (0..=kmax).rev() {
        if eps_nuc[k] < thresh {
            rtop = r_arr[k];
            break;
        }
    }
    let mut rbot = 0.0_f64;
    for k in kmax..nz {
        if eps_nuc[k] < thresh {
            rbot = r_arr[k];
            break;
        }
    }
    (r_arr[kmax], (rtop - rbot).max(0.0))
}

struct ConstantSurfacePt {
    pinned: Arc<Mutex<(f64, f64)>>,
}

impl OtherSurfacePtHook for ConstantSurfacePt {
    fn eval(
        &self,
        _model: &StarModel,
        _skip_partials: bool,
    ) -> Result<SurfPt, StarError> {
        let guard = self.pinned.lock().map_err(|_| {
            StarError::InvalidInput(String::from(
                "conductive_flame: surface PT lock poisoned",
            ))
        })?;
        let (ln_p, ln_t) = *guard;
        Ok(SurfPt {
            ln_t,
            ln_p,
            ..SurfPt::default()
        })
    }
}

/// Conductive deflagration-wave tracker for `star/test_suite/conductive_flame`
/// (`star/test_suite/conductive_flame/src/run_star_extras.f90:39-542`).
#[derive(Debug, Clone)]
pub struct ConductiveFlameStarExtras {
    pinned_surface: Arc<Mutex<(f64, f64)>>,
    flame_r0: f64,
    flame_t0: f64,
    /// `TestHub` summary quantities populated in `extras_after_evolve`.
    pub testhub_extras: BTreeMap<String, f64>,
    /// Whether flame speed and width fell within 10% of `x_ctrl(9:10)`.
    pub within_tolerance: Option<bool>,
}

impl Default for ConductiveFlameStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl ConductiveFlameStarExtras {
    /// Constructs a new [`ConductiveFlameStarExtras`] handler.
    #[must_use]
    pub fn new() -> Self {
        Self {
            pinned_surface: Arc::new(Mutex::new((0.0, 0.0))),
            flame_r0: -1.0,
            flame_t0: -1.0,
            testhub_extras: BTreeMap::new(),
            within_tolerance: None,
        }
    }

    /// Reads the pinned `(lnP_surf, lnT_surf)` pair.
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] if the internal lock is poisoned.
    pub fn pinned_surface_lnp_lnt(&self) -> Result<(f64, f64), StarError> {
        self.pinned_surface.lock().map(|g| *g).map_err(|_| {
            StarError::InvalidInput(String::from(
                "conductive_flame: surface PT lock poisoned",
            ))
        })
    }

    fn set_pinned_surface(
        &self,
        ln_p: f64,
        ln_t: f64,
    ) -> Result<(), StarError> {
        let mut guard = self.pinned_surface.lock().map_err(|_| {
            StarError::InvalidInput(String::from(
                "conductive_flame: surface PT lock poisoned",
            ))
        })?;
        *guard = (ln_p, ln_t);
        Ok(())
    }
}

impl StarExtras for ConductiveFlameStarExtras {
    fn other_surface_pt_handle(&self) -> Option<OtherSurfacePtHandle> {
        Some(OtherSurfacePtHandle::new(ConstantSurfacePt {
            pinned: Arc::clone(&self.pinned_surface),
        }))
    }

    fn other_photo_write(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let (ln_p, ln_t) = self.pinned_surface_lnp_lnt()?;
        let mut buf = Vec::with_capacity(32);
        push_f64(&mut buf, ln_p);
        push_f64(&mut buf, ln_t);
        push_f64(&mut buf, self.flame_r0);
        push_f64(&mut buf, self.flame_t0);
        Ok(vec![buf])
    }

    fn other_photo_read(
        &mut self,
        _model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        let mut r =
            RecordReader::expect_one("conductive_flame", records, 4 * 8)?;
        let ln_p = r.read_f64()?;
        let ln_t = r.read_f64()?;
        self.set_pinned_surface(ln_p, ln_t)?;
        self.flame_r0 = r.read_f64()?;
        self.flame_t0 = r.read_f64()?;
        Ok(())
    }

    #[allow(clippy::cast_precision_loss, clippy::too_many_lines)]
    fn other_build_initial_model(
        &mut self,
        model: &mut StarModel,
        bundle: &InlistBundle,
    ) -> Result<bool, StarError> {
        let x_ctrl = &bundle.controls.x_ctrl;
        let x_int = &bundle.controls.x_integer_ctrl;
        if x_int.is_empty() || x_ctrl.len() < 8 {
            return Err(StarError::InvalidInput(format!(
                "build_isothermal_ball: expected len(x_integer_ctrl)>=1 and \
                 len(x_ctrl)>=8; got {}, {}",
                x_int.len(),
                x_ctrl.len()
            )));
        }
        let nz = usize::try_from(x_int[0]).map_err(|_| {
            StarError::InvalidInput(format!(
                "build_isothermal_ball: negative nz={}",
                x_int[0]
            ))
        })?;
        let mstar = x_ctrl[0];
        let rho_c = x_ctrl[1];
        let t_c = x_ctrl[2];
        if nz < 2 || mstar <= 0.0 || rho_c <= 0.0 || t_c <= 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "build_isothermal_ball requires nz >= 2 and positive mstar, \
                 rho_c, t_c",
            )));
        }

        let net_name = if bundle.job.change_net
            && !bundle.job.new_net_name.trim().is_empty()
        {
            bundle.job.new_net_name.trim()
        } else {
            "basic.net"
        };
        let net = get_or_load_net(net_name, Some(&bundle.case_dir))?;
        let catalog = NuclideCatalog::builtin_ref();
        let mut xa_uni = vec![0.0_f64; net.chem_id.len()];
        for (iso_name, idx_1) in [("c12", 5_usize), ("o16", 6), ("ne20", 7)] {
            let pos = net.chem_id.iter().position(|&cid| {
                catalog
                    .get_by_id(cid)
                    .is_some_and(|n| n.name.eq_ignore_ascii_case(iso_name))
            });
            let Some(pos) = pos else {
                return Err(StarError::InvalidInput(format!(
                    "build_isothermal_ball: isotope '{iso_name}' missing from \
                     initial network"
                )));
            };
            xa_uni[pos] = x_ctrl[idx_1];
        }

        let ht = HelmTable::builtin()
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let eos = eos_dt_get(
            ht,
            rho_c,
            t_c,
            &net.chem_id,
            &xa_uni,
            &bundle.eos_config,
        )
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let bg_ln_t = safe_log(t_c);
        let bg_ln_p = eos.res[I_LN_PGAS];
        self.set_pinned_surface(bg_ln_p, bg_ln_t)?;

        let lnd_val = safe_log(rho_c);
        let lnd = vec![lnd_val; nz];
        let mut ln_t = vec![bg_ln_t; nz];

        let r0 = pow(3.0 / (4.0 * PI) * mstar / rho_c, 1.0 / 3.0);
        let dr = r0 / (nz as f64);
        let ln_r: Vec<f64> =
            (0..nz).map(|k| safe_log(((nz - k) as f64) * dr)).collect();

        let mut dq = vec![0.0_f64; nz];
        let mut q = vec![0.0_f64; nz];
        dq[nz - 1] = 4.0 * PI * pow(dr, 3.0) / 3.0 * rho_c / mstar;
        q[nz - 1] = dq[nz - 1];
        for k in (0..(nz - 1)).rev() {
            let rp = exp(ln_r[k]);
            let rm = exp(ln_r[k + 1]);
            dq[k] =
                4.0 * PI * (pow(rp, 3.0) - pow(rm, 3.0)) / 3.0 * rho_c / mstar;
            q[k] = q[k + 1] + dq[k];
        }

        let q_bump = x_ctrl[3];
        let ln_t_bump = safe_log(x_ctrl[4]);
        for k in (0..nz).rev() {
            if q[k] < q_bump {
                ln_t[k] = ln_t_bump;
            }
        }

        let mut xa_flat = Vec::with_capacity(nz * net.chem_id.len());
        for _ in 0..nz {
            xa_flat.extend_from_slice(&xa_uni);
        }

        let mut controls = bundle.controls.clone();
        if controls.initial_y < 0.0 {
            controls.initial_y =
                (0.24 + 2.0 * controls.initial_z).clamp(0.0, 1.0);
        }
        controls.v_flag = false;
        controls.u_flag = false;
        controls.rotation_flag = false;
        let mut job = bundle.job.clone();
        job.net_name.clone_from(&net.net_filename);

        let mut built = StarModel::new(nz, net.chem_id.clone(), job, controls);
        built.restore_controls_snapshot(
            "stage_1",
            "extras:conductive_flame",
            None,
            None,
            Some(bundle.eos_config),
            Some(bundle.kap_config.clone()),
        );
        built.m_center = 0.0;
        built.r_center = 0.0;
        built.l_center = 0.0;
        built.v_center = 0.0;
        built.mstar = mstar;
        built.xmstar = mstar;
        built.mstar_start = mstar;
        built.mstar_old = mstar;
        built.lnd = lnd;
        built.ln_t = ln_t;
        built.ln_r = ln_r;
        built.lum = vec![0.0_f64; nz];
        built.dq = dq;
        built.xa = xa_flat;
        built.model_number = 0;
        built.star_age = 0.0;
        let mut resolved_dt = 1.0e-5 * SECYER;
        if built.controls.max_years_for_timestep > 0.0 {
            resolved_dt =
                resolved_dt.min(SECYER * built.controls.max_years_for_timestep);
        }
        built.dt = resolved_dt;
        built.dt_next = resolved_dt;
        built.dt_old = 0.0;
        built.finish_init_model()?;
        *model = built;
        Ok(true)
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.flame_r0 = -1.0;
            self.flame_t0 = -1.0;
        }
        Ok(())
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let nz = model.nz;
        let (pos, width) =
            flame_properties(&model.eps_nuc[..nz], &model.r[..nz]);
        Ok(vec![
            (String::from("r_flame"), pos),
            (String::from("l_flame"), width),
        ])
    }

    fn extra_history_header_items(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let x_ctrl = &model.controls.x_ctrl;
        if x_ctrl.len() < 5 {
            return Err(StarError::InvalidInput(format!(
                "conductive_flame: expected len(x_ctrl)>=5, got {}",
                x_ctrl.len()
            )));
        }
        Ok((0..5)
            .map(|i| (format!("x_ctrl({})", i + 1), x_ctrl[i]))
            .collect())
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let nz = model.nz;
        if nz == 0 {
            return ExtrasDirective::KeepGoing;
        }
        let r_arr = &model.r[..nz];
        let (pos, _) = flame_properties(&model.eps_nuc[..nz], r_arr);
        let r_surf = r_arr[0];
        if self.flame_r0 < 0.0 && pos > 0.3 * r_surf {
            self.flame_r0 = pos;
            self.flame_t0 = model.star_age;
        }
        if pos > 0.5 * r_surf {
            return ExtrasDirective::Terminate(String::from(
                "flame reached halfway point",
            ));
        }
        ExtrasDirective::KeepGoing
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        let nz = model.nz;
        let (pos, width) =
            flame_properties(&model.eps_nuc[..nz], &model.r[..nz]);
        let dt_sec = (model.star_age - self.flame_t0) * SECYER;
        let speed = (pos - self.flame_r0) / dt_sec;
        self.testhub_extras.clear();
        self.testhub_extras
            .insert(String::from("flame_speed"), speed);
        self.testhub_extras
            .insert(String::from("flame_width"), width);
        let x_ctrl = &model.controls.x_ctrl;
        if x_ctrl.len() < 10 {
            return Err(StarError::InvalidInput(format!(
                "conductive_flame: expected len(x_ctrl)>=10, got {}",
                x_ctrl.len()
            )));
        }
        let exp_speed = x_ctrl[8];
        let exp_width = x_ctrl[9];
        self.within_tolerance = Some(
            !((speed - exp_speed).abs() > 0.1 * exp_speed
                || (width - exp_width).abs() > 0.1 * exp_width),
        );
        Ok(())
    }
}

#[allow(clippy::manual_midpoint)]
fn cell_eos_energy_diff(model: &StarModel, k: usize) -> (f64, f64) {
    let de = model.energy[k] - model.energy_start[k];
    let t_start_k = exp(model.ln_t_start[k]);
    let rho_start_k = exp(model.lnd_start[k]);
    let term_t = 0.5
        * (t_start_k * model.aux.cv_start[k] + model.t[k] * model.cv[k])
        * model.aux.dxh_lnt[k];
    let term_rho = 0.5
        * (rho_start_k * model.aux.de_drho_start[k]
            + model.rho[k] * model.eos_res[k][I_DE_DRHO])
        * model.aux.dxh_lnd[k];
    ((de - term_t) - term_rho, -term_t - term_rho)
}

/// Tests whether 0-based cell `k` lies in an EOS component blend
/// (`star/test_suite/carbon_kh/src/run_star_extras.f90:262-274`).
#[must_use]
pub fn in_eos_blend(model: &StarModel, k: usize) -> bool {
    let row = &model.eos_res[k];
    [
        row[I_FRAC_OPAL_SCVH],
        row[I_FRAC_HELM],
        row[I_FRAC_SKYE],
        row[I_FRAC_PC],
        row[I_FRAC_CMS],
        row[I_FRAC_FREE_EOS],
    ]
    .into_iter()
    .any(|v| v > 0.0 && v < 1.0)
}

/// Kelvin-Helmholtz EOS-blend energy residual tracker for
/// `star/test_suite/carbon_kh`
/// (`star/test_suite/carbon_kh/src/run_star_extras.f90:40-275`).
#[derive(Debug, Default, Clone)]
pub struct CarbonKhStarExtras {
    res_err_step: f64,
    res_err_run: f64,
    eos_err_step: f64,
    eos_err_run: f64,
    eos_err_step_blend: f64,
    eos_err_run_blend: f64,
}

impl CarbonKhStarExtras {
    /// Constructs a zero-initialized [`CarbonKhStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            res_err_step: 0.0,
            res_err_run: 0.0,
            eos_err_step: 0.0,
            eos_err_run: 0.0,
            eos_err_step_blend: 0.0,
            eos_err_run_blend: 0.0,
        }
    }
}

impl StarExtras for CarbonKhStarExtras {
    fn other_photo_write(
        &self,
        _model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        let mut buf = Vec::with_capacity(48);
        push_f64(&mut buf, self.res_err_step);
        push_f64(&mut buf, self.res_err_run);
        push_f64(&mut buf, self.eos_err_step);
        push_f64(&mut buf, self.eos_err_run);
        push_f64(&mut buf, self.eos_err_step_blend);
        push_f64(&mut buf, self.eos_err_run_blend);
        Ok(vec![buf])
    }

    fn other_photo_read(
        &mut self,
        _model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        let mut r = RecordReader::expect_one("carbon_kh", records, 6 * 8)?;
        self.res_err_step = r.read_f64()?;
        self.res_err_run = r.read_f64()?;
        self.eos_err_step = r.read_f64()?;
        self.eos_err_run = r.read_f64()?;
        self.eos_err_step_blend = r.read_f64()?;
        self.eos_err_run_blend = r.read_f64()?;
        Ok(())
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.res_err_step = 0.0;
            self.res_err_run = 0.0;
            self.eos_err_step = 0.0;
            self.eos_err_run = 0.0;
            self.eos_err_step_blend = 0.0;
            self.eos_err_run_blend = 0.0;
        }
        Ok(())
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let mut e_res = 0.0_f64;
        let mut e_eos = 0.0_f64;
        let mut e_eos_blend = 0.0_f64;
        for k in 0..model.nz {
            e_res += model.aux.ergs_error[k];
            let (diff_k, _) = cell_eos_energy_diff(model, k);
            let cell_err = model.dm[k] * diff_k;
            e_eos += cell_err;
            if in_eos_blend(model, k) {
                e_eos_blend += cell_err;
            }
        }
        self.res_err_step = e_res;
        self.eos_err_step = e_eos;
        self.eos_err_step_blend = e_eos_blend;
        self.res_err_run += e_res;
        self.eos_err_run += e_eos;
        self.eos_err_run_blend += e_eos_blend;
        ExtrasDirective::KeepGoing
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        let e_end = model.aux.step_hist.total_energy_end;
        Ok(vec![
            (
                String::from("rel_e_res_err_step"),
                self.res_err_step / e_end,
            ),
            (String::from("rel_e_res_err_run"), self.res_err_run / e_end),
            (
                String::from("rel_e_eos_err_step"),
                self.eos_err_step / e_end,
            ),
            (String::from("rel_e_eos_err_run"), self.eos_err_run / e_end),
            (
                String::from("rel_e_eos_err_step_blend"),
                self.eos_err_step_blend / e_end,
            ),
            (
                String::from("rel_e_eos_err_run_blend"),
                self.eos_err_run_blend / e_end,
            ),
        ])
    }

    fn extra_profile_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, Vec<f64>)>, StarError> {
        let nz = model.nz;
        let dt = model.dt;
        let mut helm = Vec::with_capacity(nz);
        let mut free_eos = Vec::with_capacity(nz);
        let mut eps_eos = Vec::with_capacity(nz);
        let mut rse_grav = Vec::with_capacity(nz);
        for k in 0..nz {
            helm.push(model.eos_res[k][I_FRAC_HELM]);
            free_eos.push(model.eos_res[k][I_FRAC_FREE_EOS]);
            let (diff_k, rse_k) = cell_eos_energy_diff(model, k);
            eps_eos.push(diff_k * dt);
            rse_grav.push(rse_k * dt);
        }
        Ok(vec![
            (String::from("eos_frac_HELM"), helm),
            (String::from("eos_frac_FreeEOS"), free_eos),
            (String::from("eps_eos"), eps_eos),
            (String::from("rse_eps_grav"), rse_grav),
        ])
    }
}

/// Computes the pressure-weighted `<Gamma_1 - 4/3>` integral
/// (`star/test_suite/pisn/src/run_star_extras.f90:161-177`).
#[must_use]
pub fn gamma1_integral(model: &StarModel) -> f64 {
    let mut integral_norm = 0.0_f64;
    let mut gamma1_int = 0.0_f64;
    for k in 0..model.nz {
        integral_norm += model.peos[k] * model.dm[k] / model.rho[k];
        gamma1_int +=
            (model.gamma1[k] - FOUR_THIRDS) * model.peos[k] * model.dm[k]
                / model.rho[k];
    }
    gamma1_int / integral_norm.max(1.0e-99)
}

/// Pair-instability pressure-weighted `<Gamma_1 - 4/3>` and
/// unbinding handler for `star/test_suite/pisn`
/// (`star/test_suite/pisn/src/run_star_extras.f90:30-272`).
#[derive(Debug, Clone)]
pub struct PisnStarExtras {
    gamma1_cntr_pulse_start: f64,
    /// `TestHub` summary quantities populated in `extras_after_evolve`.
    pub testhub_extras: BTreeMap<String, f64>,
}

impl Default for PisnStarExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl PisnStarExtras {
    /// Constructs a new [`PisnStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            gamma1_cntr_pulse_start: f64::MAX,
            testhub_extras: BTreeMap::new(),
        }
    }
}

impl StarExtras for PisnStarExtras {
    fn other_photo_read(
        &mut self,
        model: &mut StarModel,
        records: &[Vec<u8>],
    ) -> Result<(), StarError> {
        let part = x_int_1(model, "pisn")?;
        if part == 7 {
            let mut r = RecordReader::expect_one("pisn part 7", records, 8)?;
            self.gamma1_cntr_pulse_start = r.read_f64()?;
        } else {
            RecordReader::expect_none(&format!("pisn part {part}"), records)?;
        }
        Ok(())
    }

    fn other_photo_write(
        &self,
        model: &StarModel,
    ) -> Result<Vec<Vec<u8>>, StarError> {
        if x_int_1(model, "pisn")? != 7 {
            return Ok(Vec::new());
        }
        let mut buf = Vec::with_capacity(8);
        push_f64(&mut buf, self.gamma1_cntr_pulse_start);
        Ok(vec![buf])
    }

    fn extras_controls(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if model.controls.use_other_remove_surface {
            return Err(StarError::InvalidInput(String::from(
                "pisn: extras_controls registers other_remove_surface (:56), \
                 which remove_ejecta_one_cell_per_step does not implement (#153)",
            )));
        }
        Ok(())
    }

    fn other_remove_surface(
        &mut self,
        model: &mut StarModel,
    ) -> Result<usize, StarError> {
        if get_ejecta_mass(model) > 0.1 * MSUN {
            return Err(StarError::InvalidInput(String::from(
                "pisn: remove_ejecta_one_cell_per_step (:65-77) calls \
                 star_remove_surface_at_cell_k, which spyres-star does not \
                 implement (#153)",
            )));
        }
        Ok(0)
    }

    fn extras_startup(
        &mut self,
        _model: &mut StarModel,
        restart: bool,
    ) -> Result<(), StarError> {
        if !restart {
            self.gamma1_cntr_pulse_start = f64::MAX;
        }
        Ok(())
    }

    fn extra_history_columns(
        &self,
        model: &StarModel,
    ) -> Result<Vec<(String, f64)>, StarError> {
        Ok(vec![(
            String::from("integral_gamma1"),
            gamma1_integral(model),
        )])
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        let mut result = ExtrasDirective::KeepGoing;
        if model.aux.total_energy > 0.0 {
            result =
                ExtrasDirective::Terminate(String::from("Star is unbound"));
        }
        match x_int_1(model, "pisn") {
            Ok(7) => {
                if self.gamma1_cntr_pulse_start > 1.0e50
                    && gamma1_integral(model) < 0.0
                    && model.nz > 0
                {
                    self.gamma1_cntr_pulse_start =
                        model.gamma1[model.nz - 1] - FOUR_THIRDS;
                }
            }
            Ok(_) => {}
            Err(err) => return ExtrasDirective::Error(err.to_string()),
        }
        result
    }

    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if x_int_1(model, "pisn")? == 7 {
            self.testhub_extras.insert(
                String::from("gamma1_cntr_pulse_start"),
                self.gamma1_cntr_pulse_start,
            );
        }
        Ok(())
    }
}

/// Post-evolution network species recorder for `star/test_suite/adjust_net`
/// (`star/test_suite/adjust_net/src/run_star_extras.f90:38-172`).
#[derive(Debug, Default, Clone)]
pub struct AdjustNetStarExtras {
    /// `TestHub` summary quantities populated in `extras_after_evolve`.
    pub testhub_extras: BTreeMap<String, f64>,
}

impl AdjustNetStarExtras {
    /// Constructs a new [`AdjustNetStarExtras`] handler.
    #[must_use]
    pub const fn new() -> Self {
        Self {
            testhub_extras: BTreeMap::new(),
        }
    }
}

impl StarExtras for AdjustNetStarExtras {
    #[allow(clippy::cast_precision_loss)]
    fn extras_after_evolve(
        &mut self,
        model: &mut StarModel,
    ) -> Result<(), StarError> {
        if x_int_1(model, "adjust_net")? == 2 {
            self.testhub_extras
                .insert(String::from("num_isos"), model.species as f64);
        }
        Ok(())
    }
}

/// Constructs the `star/5M_cepheid_blue_loop` [`StarExtras`] handler.
#[must_use]
pub const fn cepheid_blue_loop_extras() -> CepheidBlueLoopStarExtras {
    CepheidBlueLoopStarExtras::new()
}

/// Constructs the `star/adjust_net` [`StarExtras`] handler.
#[must_use]
pub const fn adjust_net_extras() -> AdjustNetStarExtras {
    AdjustNetStarExtras::new()
}

/// Constructs the `star/carbon_kh` [`StarExtras`] handler.
#[must_use]
pub fn carbon_kh_extras() -> CarbonKhStarExtras {
    CarbonKhStarExtras::new()
}

/// Constructs the `star/cburn_inward` [`StarExtras`] handler.
#[must_use]
pub const fn cburn_inward_extras() -> CburnInwardStarExtras {
    CburnInwardStarExtras::new()
}

/// Constructs the `star/conductive_flame` [`StarExtras`] handler.
#[must_use]
pub fn conductive_flame_extras() -> ConductiveFlameStarExtras {
    ConductiveFlameStarExtras::new()
}

/// Constructs the `star/pisn` [`StarExtras`] handler.
#[must_use]
pub const fn pisn_extras() -> PisnStarExtras {
    PisnStarExtras::new()
}
