// SPDX-License-Identifier: GPL-3.0-or-later
//! High-level clean-slate `RSP` driver (`RspRunner`) chaining envelope build,
//! `LINA` mode analysis, velocity kick, nonlinear `HYD` stepping, energy
//! conservation, and cycle termination (`#2407`).

use std::path::Path;
use std::sync::Arc;
use std::time::Instant;

use spyres_chem::NuclideCatalog;
use spyres_const::{CRAD, M_SUN, SECYER};
use spyres_math::{f_min_mesa, Quad};

use crate::envelope::{
    build_envelope, DerivedConsts, EnvelopeError, MesaRanmar,
};
use crate::hyd::{copy_results, hyd_step, init_hyd};
use crate::lina::{apply_velocity_kick, run_lina, LinaOutput};
use crate::micro::RspMicro;
use crate::mod_io::{write_rsp_mod, RspModData};
use crate::params::RspParams;
use crate::state::{HydTimings, RspState, RspWorkspace, RunReport, StepReport};
use crate::stats::{
    calculate_energies, gather_pulse_statistics, rsp_set_teff,
    update_energy_conservation,
};

/// Owns all state, pre-allocated workspace, microphysics, and RNG for one
/// clean-slate nonlinear `RSP1` evolution run (zero heap allocations per step).
pub struct RspRunner {
    params: RspParams,
    micro: Arc<RspMicro>,
    dc: DerivedConsts,
    state: RspState,
    ws: RspWorkspace,
    rng: MesaRanmar,
    lina: LinaOutput,
    min_dr_div_cs: f64,
}

impl RspRunner {
    /// Constructs a runner from `params` and `micro`, building the static
    /// hydrostatic envelope, running `init_hyd`, running `LINA`, and seeding
    /// the initial velocity kick.
    ///
    /// # Errors
    /// Propagates envelope build, `LINA`, `init_hyd`, or kick errors.
    pub fn new(
        params: RspParams,
        micro: RspMicro,
    ) -> Result<Self, EnvelopeError> {
        Self::with_shared_micro(params, Arc::new(micro))
    }

    /// Constructs a runner sharing an existing [`Arc<RspMicro>`] across runs.
    ///
    /// # Errors
    /// Propagates envelope build, `LINA`, `init_hyd`, or kick errors.
    pub fn with_shared_micro(
        params: RspParams,
        micro: Arc<RspMicro>,
    ) -> Result<Self, EnvelopeError> {
        type NoHook = fn(
            &RspState,
            &RspMicro,
            &RspParams,
        )
            -> Result<Option<(Vec<f64>, f64)>, EnvelopeError>;
        Self::with_shared_micro_and_linear_analysis::<NoHook>(
            params, micro, None,
        )
    }

    /// Constructs a runner sharing `micro`, optionally delegating linear
    /// pulsation analysis (`other_rsp_linear_analysis`) to `linear_analysis`.
    ///
    /// When `linear_analysis` returns `Ok(Some((v, period_sec)))`, the
    /// built-in `LINA` solver and velocity kick are skipped and `state.v`,
    /// `state.period`, `state.period_lin`, and `state.dt` are initialized from
    /// the returned profile and period (leaving [`LinaOutput`] empty).
    ///
    /// # Errors
    /// Propagates envelope build, `linear_analysis`, validation, `LINA`,
    /// `init_hyd`, or kick errors.
    pub fn with_shared_micro_and_linear_analysis<F>(
        params: RspParams,
        micro: Arc<RspMicro>,
        linear_analysis: Option<F>,
    ) -> Result<Self, EnvelopeError>
    where
        F: FnOnce(
            &RspState,
            &RspMicro,
            &RspParams,
        ) -> Result<Option<(Vec<f64>, f64)>, EnvelopeError>,
    {
        let env = build_envelope(&params, &micro)?;
        let dc = DerivedConsts::from_params(&params, env.nz);
        let rng = env.rng.clone();
        let mut state = RspState::from_envelope(&env);
        state.tau_base = 2.0 / 3.0;
        state.tau_factor = params.surface_tau / state.tau_base;
        if params.fixed_psurf {
            state.psurf = env.psurf_from_atm;
        }
        let mut ws = RspWorkspace::new(env.nz);

        let custom = match linear_analysis {
            Some(f) => f(&state, &micro, &params)?,
            None => None,
        };
        #[allow(clippy::cast_precision_loss)]
        let steps_per_cycle = params.target_steps_per_cycle as f64;
        let lina = if let Some((v_star, period_lin)) = custom {
            Self::install_external_linear_analysis(
                &mut state,
                &params,
                v_star,
                period_lin,
                steps_per_cycle,
            )?
        } else {
            let lina = run_lina(&env, &micro, &params, &dc)?;
            let mode_idx = params.mode_for_setting_periodlin;
            let period_lin =
                lina.periods_sec.get(mode_idx).copied().ok_or_else(|| {
                    EnvelopeError::InvalidInput(format!(
                        "mode_for_setting_periodlin={mode_idx} >= nmodes={}",
                        lina.periods_sec.len()
                    ))
                })?;
            state.period = period_lin;
            state.period_lin = period_lin;
            // Velocities set at build (rsp_build.f90:246): rsp.f90:419-472 is
            // skipped and rsp_setup_part2 (:326) applies RSP_initial_dt_factor.
            state.dt = initial_step_dt(
                period_lin,
                steps_per_cycle,
                params.initial_dt_factor,
                true,
            );
            if params.max_dt > 0.0 && state.dt > params.max_dt {
                state.dt = params.max_dt;
            }
            apply_velocity_kick(&mut state, &lina, &params)?;
            lina
        };

        init_hyd(&mut state, &micro, &params, &dc, &mut ws)?;
        copy_results(&mut state, &dc)?;
        rsp_set_teff(&mut state);
        let _ = calculate_energies(&mut state, &params, &dc, &ws.hyd.w);
        state.total_energy_old = state.etot;

        Ok(Self {
            params,
            micro,
            dc,
            state,
            ws,
            rng,
            lina,
            min_dr_div_cs: 1.0e99,
        })
    }

    fn install_external_linear_analysis(
        state: &mut RspState,
        params: &RspParams,
        v_star: Vec<f64>,
        period_lin: f64,
        steps_per_cycle: f64,
    ) -> Result<LinaOutput, EnvelopeError> {
        if v_star.len() != state.nz {
            return Err(EnvelopeError::InvalidInput(format!(
                "external linear analysis returned {} velocities for nz={}",
                v_star.len(),
                state.nz
            )));
        }
        if v_star.iter().any(|x| !x.is_finite()) {
            return Err(EnvelopeError::InvalidInput(
                "external linear analysis returned non-finite velocity"
                    .to_owned(),
            ));
        }
        if !(period_lin.is_finite() && period_lin > 0.0) {
            return Err(EnvelopeError::InvalidInput(format!(
                "external linear analysis returned invalid period_sec={period_lin}"
            )));
        }
        state.v = v_star;
        state.v_center = 0.0;
        state.have_set_velocities = true;
        state.just_set_velocities = true;
        state.period = period_lin;
        state.period_lin = period_lin;
        // Velocities set after loading (e.g. other_rsp_linear_analysis):
        // MESA rsp.f90:471-472 sets s% dt = s% rsp_dt without RSP_initial_dt_factor.
        state.dt = initial_step_dt(
            period_lin,
            steps_per_cycle,
            params.initial_dt_factor,
            false,
        );
        if params.max_dt > 0.0 && state.dt > params.max_dt {
            state.dt = params.max_dt;
        }
        Ok(LinaOutput {
            periods_sec: Vec::new(),
            growth_rates: Vec::new(),
            q_days: Vec::new(),
            kinetic_energies: Vec::new(),
            vel_modes: Vec::new(),
        })
    }

    /// Validates that `micro`'s composition matches `mod_data`'s species and
    /// mass fractions within `1e-10`.
    fn validate_mod_micro(
        micro: &RspMicro,
        mod_data: &RspModData,
    ) -> Result<(), EnvelopeError> {
        let comp = micro.composition();
        if mod_data.xa.is_empty()
            || mod_data.chem_names.len() != comp.chem_id.len()
            || mod_data.xa[0].len() != comp.chem_id.len()
        {
            return Err(EnvelopeError::InvalidInput(format!(
                "RSP .mod species count ({} names, {} xa) != micro species {}",
                mod_data.chem_names.len(),
                mod_data.xa.first().map_or(0, Vec::len),
                comp.chem_id.len()
            )));
        }
        let catalog = NuclideCatalog::builtin_ref();
        for (i, name) in mod_data.chem_names.iter().enumerate() {
            let cid = catalog.get_nuclide_index(name).ok_or_else(|| {
                EnvelopeError::InvalidInput(format!(
                    "RSP .mod unknown isotope {name:?}"
                ))
            })?;
            if cid != comp.chem_id[i] {
                return Err(EnvelopeError::InvalidInput(format!(
                    "RSP .mod species[{i}]={name} (id={cid}) != micro \
                     chem_id[{i}]={}",
                    comp.chem_id[i]
                )));
            }
            let diff = (comp.xa[i] - mod_data.xa[0][i]).abs();
            if diff > 1.0e-10 || !diff.is_finite() {
                return Err(EnvelopeError::InvalidInput(format!(
                    "RSP .mod abundance mismatch for {name}: micro={:.12e} \
                     mod={:.12e} (diff={diff:.3e} > 1e-10)",
                    comp.xa[i], mod_data.xa[0][i]
                )));
            }
        }
        Ok(())
    }

    /// Constructs a runner directly from a saved `RSP` `.mod` file
    /// (`rsp.f90:255-330`, `rsp_def.f90:582-622`), without rebuilding the
    /// envelope or re-running `LINA`.
    ///
    /// # Errors
    /// Returns [`EnvelopeError`] on inconsistent model dimensions, mismatched
    /// `micro` composition, invalid mass/radius values, or failed
    /// initialization (`init_hyd`/`copy_results`).
    #[allow(clippy::too_many_lines)]
    pub fn from_mod(
        mut params: RspParams,
        micro: Arc<RspMicro>,
        mod_data: &RspModData,
        reset_age_yr: Option<f64>,
        reset_model_number: Option<u64>,
        reset_cum_e_err: Option<f64>,
    ) -> Result<Self, EnvelopeError> {
        Self::validate_mod_micro(&micro, mod_data)?;
        let comp = micro.composition();
        params.x = comp.x;
        params.z = comp.z;
        let nz = mod_data.n_shells;
        if nz < 2
            || mod_data.lnd.len() != nz
            || mod_data.lnt.len() != nz
            || mod_data.lnr.len() != nz
            || mod_data.et_rsp.len() != nz
            || mod_data.erad_rsp.len() != nz
            || mod_data.fr_rsp.len() != nz
            || mod_data.lum.len() != nz
            || mod_data.dq.len() != nz
            || mod_data.v.len() != nz
        {
            return Err(EnvelopeError::InvalidInput(format!(
                "RSP .mod inconsistent shell count nz={nz}"
            )));
        }
        let dc = DerivedConsts::from_params(&params, nz);
        let mstar = mod_data.m_msun * M_SUN;
        let xmstar = mod_data.xmstar;
        let m_center = mstar - xmstar;
        let r_center = mod_data.r_center;
        let l_center = mod_data.l_center;

        let mut dm = vec![0.0_f64; nz];
        let mut m = vec![0.0_f64; nz];
        let mut dm_bar = vec![0.0_f64; nz];
        let mut r = vec![0.0_f64; nz];
        let mut rmid = vec![0.0_f64; nz];
        let mut rho = vec![0.0_f64; nz];
        let mut vol = vec![0.0_f64; nz];
        let mut t = vec![0.0_f64; nz];
        let mut m_enc = m_center;

        for k in (0..nz).rev() {
            let dm_k = mod_data.dq[k] * xmstar;
            if dm_k <= 0.0 || !dm_k.is_finite() {
                return Err(EnvelopeError::InvalidInput(format!(
                    "RSP .mod invalid dm={dm_k} at zone k={}",
                    k + 1
                )));
            }
            dm[k] = dm_k;
            m_enc += dm_k;
            m[k] = m_enc;
            let r_k = spyres_math::exp(mod_data.lnr[k]);
            let r_in = if k + 1 < nz { r[k + 1] } else { r_center };
            let q_r = Quad::from_f64(r_k);
            let q_ri = Quad::from_f64(r_in);
            let q_thickness = q_r - q_ri;
            let q_t1 = Quad::from_f64(dc.p43 / dm_k);
            let v_k =
                (q_t1 * q_thickness * (q_r * q_r + q_r * q_ri + q_ri * q_ri))
                    .to_f64();
            r[k] = r_k;
            rmid[k] = f64::midpoint(r_k, r_in);
            vol[k] = v_k;
            rho[k] = spyres_math::exp(mod_data.lnd[k]);
            t[k] = spyres_math::exp(mod_data.lnt[k]);
        }
        for k in 0..nz {
            dm_bar[k] = if k == 0 {
                0.5 * dm[0]
            } else {
                f64::midpoint(dm[k - 1], dm[k])
            };
        }

        let zero = vec![0.0_f64; nz];
        let w_init: Vec<f64> =
            mod_data.et_rsp.iter().map(|e| e.max(0.0).sqrt()).collect();
        let psurf = if params.use_prad_for_psurf {
            CRAD * spyres_math::powi_f90(t[0], 4) / 3.0
        } else if params.fixed_psurf {
            params.psurf.max(0.0)
        } else {
            0.0
        };
        #[allow(clippy::cast_precision_loss)]
        let steps_per_cycle = params.target_steps_per_cycle as f64;
        let mut rsp_dt = mod_data.dt_next_sec;
        if params.max_dt > 0.0 && rsp_dt > params.max_dt {
            rsp_dt = params.max_dt;
        }
        let rsp_period = rsp_dt * steps_per_cycle;
        let model_number = reset_model_number
            .map_or(mod_data.model_number, |mn| {
                usize::try_from(mn).unwrap_or(usize::MAX)
            });
        let time_sec = reset_age_yr.unwrap_or(mod_data.star_age_yr) * SECYER;
        let cum_e_err =
            reset_cum_e_err.unwrap_or(mod_data.cumulative_energy_error);

        let mut state = RspState {
            nz,
            ibotom: dc.ibotom,
            mstar,
            xmstar,
            m_center,
            r_center,
            r_center_start: r_center,
            v_center: 0.0,
            l_center,
            tau_base: 2.0 / 3.0,
            tau_factor: mod_data.tau_factor,
            teff: mod_data.teff,
            psurf,
            g_edd: 0.5,
            min_k_for_turbulent_flux: 0,
            time_sec,
            time_old_sec: time_sec,
            dt: rsp_dt,
            model_number,
            id_step: 0,
            total_iters: 0,
            total_retries: mod_data.num_retries,
            have_set_velocities: true,
            just_set_velocities: false,
            num_periods: 0,
            period_lin: 0.0,
            period: rsp_period,
            delta_r: 0.0,
            delta_mag: 0.0,
            grekm: 0.0,
            grekm_avg_abs: 0.0,
            rmax: -1.0e50,
            rmin: 1.0e50,
            lmax: -1.0e50,
            lmin: 1.0e50,
            ekmax: -10.0e50,
            ekmaxl: 0.0,
            ekmin: 10.0e50,
            ekdel: 0.0,
            vmax: 0.0,
            un: 0.0,
            ull: 0.0,
            te_start: time_sec,
            t0: time_sec,
            tt1: time_sec,
            first: 0,
            inside: 0,
            ethe: 0.0,
            egrv: 0.0,
            ekin: 0.0,
            econ: 0.0,
            etot: mod_data.total_energy,
            total_energy_old: mod_data.total_energy,
            cumulative_energy_error: cum_e_err,
            rel_e_err: 0.0,
            rel_run_e_err: 0.0,
            m,
            dm,
            dm_bar,
            rmid,
            t: t.clone(),
            r: r.clone(),
            v: mod_data.v.clone(),
            rho,
            vol: vol.clone(),
            pgas: zero.clone(),
            prad: zero.clone(),
            pvsc: zero.clone(),
            egas: zero.clone(),
            erad: mod_data.erad_rsp.clone(),
            et: mod_data.et_rsp.clone(),
            cp: zero.clone(),
            qq: zero.clone(),
            opacity: zero.clone(),
            csound: zero.clone(),
            lum: mod_data.lum.clone(),
            fr: mod_data.fr_rsp.clone(),
            lc: zero.clone(),
            lt: zero.clone(),
            f_edd: vec![crate::envelope::F_EDD_ISOTROPIC; nz],
            ptrb: zero.clone(),
            chi: zero.clone(),
            eq: zero.clone(),
            coupl: zero.clone(),
            hp_face: zero.clone(),
            y_face: zero.clone(),
            pii_face: zero.clone(),
            t_start: t,
            r_start: r,
            pgas_start: zero.clone(),
            prad_start: zero.clone(),
            pvsc_start: zero.clone(),
            vol_start: vol,
            csound_start: zero.clone(),
            opacity_start: zero.clone(),
            egas_start: zero.clone(),
            erad_start: mod_data.erad_rsp.clone(),
            w_start: w_init,
            ptrb_start: zero.clone(),
            chi_start: zero.clone(),
            v_start: mod_data.v.clone(),
            fr_start: mod_data.fr_rsp.clone(),
            lc_start: zero.clone(),
            lt_start: zero.clone(),
            coupl_start: zero.clone(),
            lum_start: zero,
        };
        let mut ws = RspWorkspace::new(nz);
        init_hyd(&mut state, &micro, &params, &dc, &mut ws)?;
        copy_results(&mut state, &dc)?;
        rsp_set_teff(&mut state);
        let _ = calculate_energies(&mut state, &params, &dc, &ws.hyd.w);
        state.total_energy_old = state.etot;
        state.cumulative_energy_error = cum_e_err;
        state.rel_run_e_err = if state.etot == 0.0 {
            0.0
        } else {
            cum_e_err / state.etot
        };
        if rsp_period > 0.0 {
            state.dt =
                (rsp_period / steps_per_cycle) * params.initial_dt_factor;
            if params.max_dt > 0.0 && state.dt > params.max_dt {
                state.dt = params.max_dt;
            }
        }
        let lina = LinaOutput {
            periods_sec: Vec::new(),
            growth_rates: Vec::new(),
            q_days: Vec::new(),
            kinetic_energies: Vec::new(),
            vel_modes: Vec::new(),
        };
        Ok(Self {
            params,
            micro,
            dc,
            state,
            ws,
            rng: MesaRanmar::new(),
            lina,
            min_dr_div_cs: 1.0e99,
        })
    }

    /// Saves the current state to a MESA `r26.4.1` ASCII `RSP` `.mod` file
    /// (`file_type = 32780`).
    ///
    /// # Errors
    /// Propagates errors from [`write_rsp_mod`] or unknown species IDs.
    pub fn save_mod(
        &self,
        path: &Path,
        net_name: &str,
    ) -> Result<(), EnvelopeError> {
        let comp = self.micro.composition();
        let catalog = NuclideCatalog::builtin_ref();
        let mut names = Vec::with_capacity(comp.chem_id.len());
        for &cid in &comp.chem_id {
            let iso = catalog.get_by_id(cid).ok_or_else(|| {
                EnvelopeError::InvalidInput(format!("unknown chem_id {cid}"))
            })?;
            names.push(iso.name.as_str());
        }
        write_rsp_mod(
            path,
            &self.state,
            &self.params,
            net_name,
            &names,
            &comp.xa,
        )
    }

    /// Constructs a runner directly from an already-initialized [`RspState`],
    /// [`LinaOutput`], and [`MesaRanmar`] (for exact-input oracle testing).
    #[must_use]
    pub fn from_initialized_state(
        params: RspParams,
        micro: RspMicro,
        state: RspState,
        lina: LinaOutput,
        rng: MesaRanmar,
    ) -> Self {
        let dc = DerivedConsts::from_params(&params, state.nz);
        let ws = RspWorkspace::new(state.nz);
        Self {
            params,
            micro: Arc::new(micro),
            dc,
            state,
            ws,
            rng,
            lina,
            min_dr_div_cs: 1.0e99,
        }
    }

    /// Enables optional per-phase wall-clock timing accumulation on the step
    /// workspace.
    pub fn enable_timings(&mut self) {
        self.ws.timings = Some(HydTimings::default());
    }

    /// Returns accumulated phase timings when enabled via
    /// [`Self::enable_timings`].
    #[must_use]
    pub const fn timings(&self) -> Option<HydTimings> {
        self.ws.timings
    }

    /// Returns a cloned handle to the shared [`RspMicro`] provider.
    #[must_use]
    pub fn shared_micro(&self) -> Arc<RspMicro> {
        Arc::clone(&self.micro)
    }

    /// Borrows the current evolving [`RspState`].
    #[must_use]
    pub const fn state(&self) -> &RspState {
        &self.state
    }

    /// Borrows the [`LinaOutput`] computed at initialization.
    #[must_use]
    pub const fn lina(&self) -> &LinaOutput {
        &self.lina
    }

    /// Borrows the active [`RspParams`].
    #[must_use]
    pub const fn params(&self) -> &RspParams {
        &self.params
    }

    /// Borrows the derived constants [`DerivedConsts`].
    #[must_use]
    pub const fn dc(&self) -> &DerivedConsts {
        &self.dc
    }

    /// Advances the run by one nonlinear `HYD` timestep (`do1_step` in
    /// `star/private/rsp.f90:645-765`).
    ///
    /// # Errors
    /// Propagates timestep, `HYD`, `copy_results`, or cycle-detection errors.
    pub fn step(&mut self) -> Result<StepReport, EnvelopeError> {
        let nz = self.state.nz;
        self.state.model_number += 1;
        self.state.id_step += 1;
        self.state.time_old_sec = self.state.time_sec;

        if self.state.model_number == 1 {
            self.state.time_sec = 0.0;
            self.state.time_old_sec = 0.0;
        }
        #[allow(clippy::cast_precision_loss)]
        let mut target_dt = f_min_mesa(
            self.state.period / (self.params.target_steps_per_cycle as f64),
            self.state.dt * self.params.max_timestep_factor,
        );
        if self.params.max_dt > 0.0 {
            target_dt = f_min_mesa(target_dt, self.params.max_dt);
        }
        let max_dt =
            self.min_dr_div_cs * self.params.max_dt_times_min_dr_div_cs;
        if target_dt > max_dt {
            target_dt = max_dt;
        }
        self.state.dt = target_dt;
        if !self.state.dt.is_finite() || self.state.dt <= 0.0 {
            return Err(EnvelopeError::InvalidInput(format!(
                "RSP step non-positive dt = {}",
                self.state.dt
            )));
        }

        let (iters, retries) = hyd_step(
            &mut self.state,
            &self.micro,
            &self.params,
            &self.dc,
            &mut self.ws,
            &mut self.rng,
        )?;
        self.state.time_sec = self.state.time_old_sec + self.state.dt;
        self.state.total_iters += iters;
        self.state.total_retries += retries;

        let mut min_dr_cs = 1.0e99_f64;
        let mut r_in = self.state.r_center;
        for i in 1..=nz {
            let k0 = nz - i;
            let r_out = self.state.r[k0];
            if self.state.v[k0].abs() / self.state.csound[k0]
                >= self.params.v_div_cs_threshold_for_dt_limit
            {
                let dr_cs = (r_out - r_in) / self.state.csound[k0];
                if dr_cs < min_dr_cs {
                    min_dr_cs = dr_cs;
                }
            }
            r_in = r_out;
        }
        self.min_dr_div_cs = min_dr_cs;

        let t_post = self.ws.timings.is_some().then(Instant::now);
        copy_results(&mut self.state, &self.dc)?;
        rsp_set_teff(&mut self.state);
        let total_radiation = calculate_energies(
            &mut self.state,
            &self.params,
            &self.dc,
            &self.ws.hyd.w,
        );
        update_energy_conservation(&mut self.state, total_radiation);
        let _ =
            gather_pulse_statistics(&mut self.state, &self.params, &self.dc)?;
        self.state.just_set_velocities = false;
        if let (Some(tm), Some(t0)) = (self.ws.timings.as_mut(), t_post) {
            tm.post_step_ns = tm.post_step_ns.saturating_add(
                u64::try_from(t0.elapsed().as_nanos()).unwrap_or(u64::MAX),
            );
        }

        Ok(StepReport {
            model_number: self.state.model_number,
            iters,
            retries,
            dt: self.state.dt,
            time_sec: self.state.time_sec,
            teff: self.state.teff,
            rel_e_err: self.state.rel_e_err,
            rel_run_e_err: self.state.rel_run_e_err,
            num_periods: self.state.num_periods,
        })
    }

    /// Runs until `num_periods >= target_periods` or `max_steps` steps complete.
    ///
    /// # Errors
    /// Propagates any error from [`Self::step`].
    pub fn run_to_period(
        &mut self,
        target_periods: usize,
        max_steps: usize,
    ) -> Result<RunReport, EnvelopeError> {
        for _ in 0..max_steps {
            let _ = self.step()?;
            if self.state.num_periods >= target_periods {
                break;
            }
        }
        Ok(RunReport {
            steps: self.state.model_number,
            total_iters: self.state.total_iters,
            total_retries: self.state.total_retries,
            num_periods: self.state.num_periods,
            period_sec: self.state.period,
            growth: self.state.grekm_avg_abs,
            delta_r: self.state.delta_r,
            delta_mag: self.state.delta_mag,
            rel_run_e_err: self.state.rel_run_e_err,
            rel_e_err: self.state.rel_e_err,
        })
    }
}

/// First step `dt` (s): when velocities are set during model build
/// (`rsp_build.f90:246`), MESA skips `rsp.f90:419-472` and keeps
/// `rsp_setup_part2`'s `RSP_initial_dt_factor` (`rsp.f90:326`). When
/// velocities are set after loading, `rsp.f90:471-472` sets `dt = rsp_dt`
/// without `RSP_initial_dt_factor`.
#[must_use]
fn initial_step_dt(
    period_lin: f64,
    steps_per_cycle: f64,
    initial_dt_factor: f64,
    velocities_set_at_build: bool,
) -> f64 {
    let rsp_dt = period_lin / steps_per_cycle;
    if velocities_set_at_build {
        rsp_dt * initial_dt_factor
    } else {
        rsp_dt
    }
}

#[cfg(test)]
mod first_step_tests {
    use super::initial_step_dt;

    #[test]
    fn first_step_phase_matches_mesa_row1_for_built_and_loaded_velocities() {
        let period = 3.923_05 * 86_400.0;
        let built = initial_step_dt(period, 500.0, 1.0e-2, true);
        assert!(((built / period) - 2.0e-5).abs() < 1.0e-18);

        let built_t2 = initial_step_dt(period, 1000.0, 1.0e-2, true);
        assert!(((built_t2 / period) - 1.0e-5).abs() < 1.0e-18);

        let loaded = initial_step_dt(period, 600.0, 1.0e-2, false);
        assert!(((loaded / period) - (1.0 / 600.0)).abs() < 1.0e-18);
    }
}
