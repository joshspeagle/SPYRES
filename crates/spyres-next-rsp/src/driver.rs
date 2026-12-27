// SPDX-License-Identifier: GPL-3.0-or-later
//! High-level clean-slate `RSP` driver (`RspRunner`) chaining envelope build,
//! `LINA` mode analysis, velocity kick, nonlinear `HYD` stepping, energy
//! conservation, and cycle termination (`#2407`).

use std::sync::Arc;
use std::time::Instant;

use spyres_math::f_min_mesa;

use crate::envelope::{
    build_envelope, DerivedConsts, EnvelopeError, MesaRanmar,
};
use crate::hyd::{copy_results, hyd_step, init_hyd};
use crate::lina::{apply_velocity_kick, run_lina, LinaOutput};
use crate::micro::RspMicro;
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
        #[allow(clippy::cast_precision_loss)]
        let steps_per_cycle = params.target_steps_per_cycle as f64;
        state.dt = (period_lin / steps_per_cycle) * params.initial_dt_factor;
        if params.max_dt > 0.0 && state.dt > params.max_dt {
            state.dt = params.max_dt;
        }
        apply_velocity_kick(&mut state, &lina, &params)?;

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

    /// Builds a runner using MESA `26.4.1` `rsp_Cepheid` defaults.
    ///
    /// # Errors
    /// Propagates microphysics initialization or [`Self::new`] errors.
    pub fn cepheid_default() -> Result<Self, EnvelopeError> {
        let params = RspParams::cepheid_default();
        let micro = RspMicro::cepheid_default()?;
        Self::new(params, micro)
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
