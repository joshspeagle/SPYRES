// SPDX-License-Identifier: GPL-3.0-or-later
//! A relax phase (`#2225`, rotation slice S2 step 6b): MESA `26.4.1`'s
//! `do_internal_evolve` (`star/private/relax.f90:3905-4286`) as a general
//! piece of the engine, with the operation that drives it behind
//! [`RelaxOp`].
//!
//! MESA relaxes a model by evolving it under changed controls until the
//! operation's `check_model` says it is done, and then puts the age, the
//! model number and the next step back (`restore_stuff`), so the relaxed
//! model starts the run where the unrelaxed one would have. The changes
//! a relax makes are [`RelaxControls`]: `setup_before_relax`
//! (`:3878-3903`: no composition change by burning, no age limit,
//! `max_timestep_factor = 2`, winds off) and `do_internal_evolve` itself
//! (`:76-138`: no history, `relax_max_number_retries`, `'TDC'` run as
//! `'Cox'`). The operation makes its own changes in
//! [`RelaxOp::configure`] (MESA's `before_evolve`), judges each accepted
//! model in [`RelaxOp::check`] (MESA's `check_model`), and may change the
//! accepted state or cap the next step there.
//!
//! The run is this crate's [`crate::run::evolve_hooked`] loop in its relax
//! mode: none of the run's stop conditions apply, since the relax
//! `check_model` calls only `do_bare_bones_check_model`
//! (`do_one_utils.f90:539-551`). After the relax MESA zeroes `dt`,
//! `dt_old` and `timestep_hold` (`:209-212`), so a caller builds a fresh
//! engine on [`RelaxOutput::final_state`].
//!
//! Not provided yet, refused by name when an operation asks: a per-try
//! `adjust_model` (only `relax_composition` has one), an extra energy or
//! torque term inside the step (`relax_entropy`,
//! `relax_angular_momentum`), control changes during the relax that the
//! engine would have to be rebuilt for (`relax_tau_factor`,
//! `relax_irradiation`, `relax_core`), a prescribed mass-loss rate
//! (`relax_mass`).

use spyres_next_engine::engine::RetryCounts;
use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, State};
use spyres_next_num::MathPolicy;

use crate::consts::{M_SUN, YEAR};
use crate::error::ToyError as StarError;
use crate::hooks::{Declaration, FinishView, StarHooks, StepAction, StepEdit};
use crate::mlt::MltOption;
use crate::recipe::{CorrectorPass, StarConfig};
use crate::run::{HistoryRow, StepRecord, StopKind};
use crate::species::Species;

/// What MESA's relax loop changes for its own run, before the operation's
/// [`RelaxOp::configure`].
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct RelaxControls {
    /// A limit on the relax's models, counted from its own model `0`;
    /// `None` (default) for none, which is MESA's. MESA's operations set
    /// `max_model_number`, but only `do_check_limits` reads it
    /// (`do_one_utils.f90:798`) and the relax `check_model` calls
    /// `do_bare_bones_check_model` alone (`:539-551`), so a relax ends only
    /// by its operation. `Some(n)` is the caller's guard: reaching it
    /// before the operation is done fails the relax, as any end other than
    /// `t_relax_finished_okay` does (`relax.f90:202-203`).
    pub max_steps: Option<u64>,
    /// `max_timestep` (s), and `max_years_for_timestep` with it; `None`
    /// keeps the run's.
    pub max_dt: Option<f64>,
    /// The first step (s), MESA's `dt_next`; `None` keeps the start's.
    pub dt_next: Option<f64>,
    /// `max_timestep_factor` (`2`, `setup_before_relax`).
    pub max_timestep_factor: f64,
    /// Composition changes by burning (`dxdt_nuc_factor`, `0` in
    /// `setup_before_relax`, so `false`;
    /// [`StarConfig::burn_composition`]). With `false`, `eps_nuc` still
    /// heats the structure.
    pub burn_composition: bool,
    /// Mixing changes the composition (`mix_factor`; the operation's
    /// choice, `true` by default; [`StarConfig::mix_composition`]).
    pub mixing: bool,
    /// `relax_max_number_retries` (`controls.defaults`, `300`): the relax
    /// fails on the model whose rejected tries take the relax's count past
    /// it; `None` (negative value in MESA, `relax.f90:3990`,
    /// `evolve.f90:2259`) means no limit. MESA's other `relax_*` solver
    /// controls (tolerances, gold tolerances) set its own Newton targets,
    /// which this engine does not share, so they are not taken.
    pub max_retries: Option<u64>,
    /// `restore_at_end`: the age, model number and next step are put back.
    pub restore_at_end: bool,
    /// Whether the operation's `before_evolve` calls `setup_before_relax`
    /// (`relax.f90:3878-3887`); `true` by default. Without it
    /// (`relax_tau_factor`, `relax_irradiation`: `:1442-1451`,
    /// `:1800-1809`) the run's `dxdt_nuc_factor` and
    /// `max_timestep_factor` stay, and [`RelaxControls::burn_composition`]
    /// and [`RelaxControls::max_timestep_factor`] are not applied; winds
    /// are off either way (`turn_off_winds`).
    pub setup_before_relax: bool,
}

impl RelaxControls {
    /// `setup_before_relax` and `do_internal_evolve`'s settings.
    #[must_use]
    pub const fn mesa() -> Self {
        Self {
            max_steps: None,
            max_dt: None,
            dt_next: None,
            max_timestep_factor: 2.0,
            burn_composition: false,
            mixing: true,
            max_retries: Some(300),
            restore_at_end: true,
            setup_before_relax: true,
        }
    }
}

/// An accepted model of the relax, as its `check_model` sees it.
#[derive(Debug, Clone, Copy)]
pub struct RelaxView<'a> {
    /// The accepted state; its `model_number` counts the relax's models
    /// from `1`.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its equation of state, opacity and the quantities derived from them.
    pub derived: &'a Derived,
    /// Its nuclear network output.
    pub net: &'a NetOut,
    /// Its history quantities.
    pub row: &'a HistoryRow,
    /// The relax run's controls.
    pub cfg: &'a StarConfig,
}

/// What [`RelaxOp::check`] changes before the next step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RelaxEdit {
    /// The accepted state to carry on from (same cells and species).
    pub state: Option<State>,
    /// A cap on the next step (s).
    pub max_dt: Option<f64>,
    /// External mass-change rate (`Msun yr^-1`, positive for accretion,
    /// negative for loss; `0.0` clears it).
    pub mass_change_msun_yr: Option<f64>,
    /// New values of the relax run's live controls for the next step
    /// ([`RelaxControls::live`]).
    pub live: Option<crate::irradiation::LiveValues>,
}

/// What [`RelaxOp::check`] decides.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RelaxAction {
    /// Carry on (`keep_going`).
    KeepGoing,
    /// Done (`terminate` with `t_relax_finished_okay`).
    Finished,
    /// Failed (`terminate` with any other code), with the reason.
    Fail(String),
}

/// One relax operation: MESA's `before_evolve`, `check_model` and the
/// end actions of a `do_relax_*` routine.
pub trait RelaxOp {
    /// The operation's name for the run's output (`relax_num_steps`).
    fn name(&self) -> &'static str;

    /// A reason MESA's `do_relax_*` returns at once without relaxing
    /// (`relax_num_steps` with no steps, `relax_to_radiative_core` below
    /// its mass); [`relax`] then hands back the start unchanged.
    fn skip(&self, start: &State) -> Option<String> {
        let _ = start;
        None
    }

    /// MESA's `before_evolve`: the operation's own control changes, on the
    /// relax run's copy of the controls, and the state it starts from.
    ///
    /// # Errors
    /// A start the operation refuses.
    fn configure(
        &mut self,
        cfg: &mut StarConfig,
        ctl: &mut RelaxControls,
        start: &State,
    ) -> Result<(), String>;

    /// MESA's `check_model`, on each accepted model.
    ///
    /// # Errors
    /// A measurement the operation cannot make.
    fn check(
        &mut self,
        view: &RelaxView<'_>,
        edit: &mut RelaxEdit,
    ) -> Result<RelaxAction, String>;

    /// The end actions that set a control of the run rather than restore it
    /// (`relax_tau_factor`'s `force_tau_factor`), on the run's controls.
    ///
    /// # Errors
    /// A change the operation cannot make.
    fn finish(&mut self, cfg: &mut StarConfig) -> Result<(), String> {
        let _ = cfg;
        Ok(())
    }

    /// Called once on the starting state `s0` right before the relax loop
    /// begins.
    ///
    /// # Errors
    /// Returns an error if the starting adjustment fails.
    fn adjust_start(&mut self, _state: &mut State) -> Result<(), String> {
        Ok(())
    }

    /// Whether this operation overrides [`Self::adjust_try`].
    fn has_adjust_try(&self) -> bool {
        false
    }

    /// Adjusts the restored start state before each try of a step, matching
    /// `relax.f90:4066-4086` (`adjust_model` inside `step_loop`).
    ///
    /// # Errors
    /// Returns an error if the adjustment fails.
    fn adjust_try(
        &mut self,
        _state: &mut State,
        _dt_s: f64,
        _next_model: u64,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// The next step (`dt_next`, s) restored after the relax ends when
    /// `restore_at_end` is true; defaults to `start_dt`.
    fn post_dt(&self, _relax_dt: f64, start_dt: f64) -> f64 {
        start_dt
    }

    /// Records receipts consumed by this operation on the relax fork's handle.
    fn record_op_receipts(&self, _rc: &crate::receipts::ReceiptHandle) {}

    /// Optional `other_torque` rule supplied by this relax operation (e.g.
    /// [`crate::relax_ops::RelaxAngularMomentum`]).
    fn other_torque(&self) -> Option<crate::hooks::OtherTorqueRule> {
        None
    }

    /// Target stellar mass (`Msun`) for progress reporting, if this relax
    /// targets a specific mass.
    fn progress_target(&self) -> Option<f64> {
        None
    }

    /// Physics MESA has during this relax that this engine leaves out,
    /// named in the run's output.
    fn missing(&self) -> &[&'static str] {
        &[]
    }
}

/// What a relax produced.
#[derive(Debug, Clone)]
pub struct RelaxOutput {
    /// The relaxed state; with `restore_at_end`, the start's age, model
    /// number and next step.
    pub final_state: State,
    /// Models the relax took.
    pub steps: u64,
    /// Its rejected tries by cause.
    pub retries: RetryCounts,
    /// Total recoverable Newton iterate evaluation back-offs during the relax.
    pub eval_backoffs: u64,
    /// Newton second attempts with backtracking during the relax, and how
    /// many converged (`#2382`).
    pub second_attempts: (u64, u64),
    /// Why it stopped.
    pub stop: String,
    /// [`RelaxOp::missing`].
    pub missing: Vec<&'static str>,
    /// The run's settings the relax replaced on its own copy of the
    /// configuration, one line each (also printed); the caller's
    /// configuration keeps them.
    pub swapped: Vec<String>,
    /// Progress lines emitted during the relax (`step == 1` and every 20
    /// steps).
    pub progress_lines: Vec<String>,
    /// Wall time (s).
    pub wall_s: f64,
}

/// The declaration of the relax driver: no case extras.
static RELAX_DECLARATION: Declaration = Declaration {
    extras_sha256: "",
    controls: &[],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// The relax operation as the evolve loop's hook: the operation's check
/// runs as the loop's `check_model`, its edit is handed over in
/// `edit_step`.
struct Driver<'o> {
    op: &'o mut dyn RelaxOp,
    cfg: StarConfig,
    max_steps: Option<u64>,
    max_retries: Option<u64>,
    retries: u64,
    pending: StepEdit,
    end: Option<Result<(), String>>,
}

impl StarHooks for Driver<'_> {
    fn declaration(&self) -> &Declaration {
        &RELAX_DECLARATION
    }

    fn has_adjust_try(&self) -> bool {
        self.op.has_adjust_try()
    }

    fn adjust_try(
        &mut self,
        state: &mut State,
        dt_s: f64,
        next_model: u64,
    ) -> Result<bool, String> {
        self.op.adjust_try(state, dt_s, next_model)
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let v = RelaxView {
            state: view.state,
            species: view.species,
            derived: view.derived,
            net: view.net,
            row: view.row,
            cfg: &self.cfg,
        };
        self.retries += view.row.num_retries;
        if let Some(max) = self.max_retries {
            if self.retries > max {
                self.end = Some(Err(format!(
                    "{} rejected tries, more than relax_max_number_retries {max}",
                    self.retries
                )));
                return Ok(StepAction::Terminate(RELAX_END.to_owned()));
            }
        }
        let mut edit = RelaxEdit::default();
        let action = self.op.check(&v, &mut edit)?;
        self.pending = StepEdit {
            state: edit.state,
            max_dt: edit.max_dt,
            mass_change_msun_yr: edit.mass_change_msun_yr,
            live: edit.live,
            t_tau_relation: None,
            t_tau_opacity: None,
            diffusion_enabled: None,
            star_cut_k: None,
            star_cut_flags: None,
            hydro_mode: None,
        };
        let end = match action {
            RelaxAction::KeepGoing
                if self
                    .max_steps
                    .is_some_and(|n| view.state.model_number >= n) =>
            {
                // The caller's step guard reached before the operation is done.
                Err(format!(
                    "max_steps {} reached",
                    self.max_steps.unwrap_or(0)
                ))
            }
            RelaxAction::KeepGoing => return Ok(StepAction::Continue),
            RelaxAction::Finished => Ok(()),
            RelaxAction::Fail(why) => Err(why),
        };
        self.end = Some(end);
        Ok(StepAction::Terminate(RELAX_END.to_owned()))
    }

    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        let _ = view;
        Ok(std::mem::take(&mut self.pending))
    }

    fn other_torque(&self) -> Option<crate::hooks::OtherTorqueRule> {
        self.op.other_torque()
    }
}

/// The reason the driver ends the evolve loop with.
const RELAX_END: &str = "relax ended";

/// The relax run's controls: `cfg` with `ctl` applied.
fn relax_config(
    cfg: &StarConfig,
    ctl: &RelaxControls,
) -> (StarConfig, Vec<String>) {
    use crate::receipts::{ReceiptHandle, ReceiptValue};
    let mut c = cfg.clone();
    c.receipts = cfg.receipts.as_ref().map(ReceiptHandle::fork_for_relax);
    if let Some(rc) = &c.receipts {
        let at = concat!(file!(), ":", line!());
        let why = "evolution after relax";
        rc.wait(
            "years_for_initial_dt",
            "evolution start after relax (relax.f90:188)",
            "relax_config",
            at,
        );
        for cond in c.stops.conditions() {
            rc.wait(cond.control(), why, "relax_config", at);
        }
        for key in [
            "max_model_number",
            "max_number_retries",
            "when_to_stop_rtol",
            "when_to_stop_atol",
            "xa_central_lower_limit",
            "xa_central_lower_limit_species",
            "xa_central_upper_limit",
            "xa_central_upper_limit_species",
            "power_he_burn_upper_limit",
            "power_nuc_burn_upper_limit",
            "max_abs_rel_run_e_err",
            "stop_at_phase_c_burn",
            "stop_at_phase_ne_burn",
            "stop_at_phase_o_burn",
            "stop_at_phase_tp_agb",
            "stop_near_zams",
        ] {
            rc.wait(key, why, "relax_config", at);
        }
    }
    let mut swapped = Vec::new();
    // A relax keeps the form it asks for, with or without a mass change
    // (the accretion form is for evolution, `crate::physics::accretion_form`).
    c.accrete_total_energy = false;
    // The relax counts its own retries against `relax_max_number_retries`
    // in place of `max_number_retries` (`relax.f90:3990`, `Driver`).
    c.max_number_retries = None;
    // `mix_factor = 0` (`relax.f90:372`, `:605`): no face mixes the
    // composition, and with the burn off the composition limits skip.
    c.mix_composition = ctl.mixing;
    if !ctl.mixing {
        c.mesa_controls.mix_factor = 0.0;
    }
    // `dxdt_nuc_factor = 0d0` (`:3880`): the composition solve and the
    // `dX_nuc_drop` limit both read it. Without `setup_before_relax` the
    // run's burning stays.
    let burn = if ctl.setup_before_relax {
        ctl.burn_composition
    } else {
        c.burn_composition
    };
    c.burn_composition = burn;
    // Both switches act in the coupled composition solve.
    if (!burn || !ctl.mixing) && !c.coupled_composition {
        c.coupled_composition = true;
        swapped.push("coupled_composition false -> true".to_owned());
    }
    if !burn {
        c.mesa_controls.dxdt_nuc_factor = 0.0;
        // The settings that carry burning outside the coupled solve
        // ([`StarConfig::burn_composition`]) give way for the relax: the
        // coupled solve, backward Euler and no corrector (`#2225`).
        let split_from_settings = c.op_split.take().map(|s| s.min_t);
        let split_from_legacy = c.op_split_burn_min_t.take();
        if let Some(t) = split_from_settings.or(split_from_legacy) {
            swapped.push(format!("op_split_burn (min T {t:e}) -> off"));
            if let Some(rc) = &c.receipts {
                let at = "crates/spyres-next-star/src/relax.rs:378";
                let reason = "relax disables op_split_burn (relax.f90:3880)";
                rc.record_override(
                    "op_split_burn",
                    ReceiptValue::Bool(true),
                    ReceiptValue::Bool(false),
                    reason,
                    at,
                );
                rc.take(
                    "op_split_burn",
                    ReceiptValue::Bool(false),
                    "relax_config",
                    at,
                );
                rc.record_override(
                    "op_split_burn_min_t",
                    ReceiptValue::Float(t),
                    ReceiptValue::Float(0.0),
                    reason,
                    at,
                );
                rc.take(
                    "op_split_burn_min_t",
                    ReceiptValue::Float(0.0),
                    "relax_config",
                    at,
                );
            }
        }
        if c.bdf2_burn {
            c.bdf2_burn = false;
            c.bdf2_burn_core_h = false;
            c.bdf2_fuel_heat = false;
            swapped.push("bdf2_burn true -> false (backward Euler)".into());
        }
        if c.core_edge {
            c.core_edge = false;
            swapped.push("core_edge true -> false".into());
        }
        c.core_edge_guard = None;
        c.core_edge_use = crate::recipe::CoreEdgeUse::Off;
        if matches!(c.corrector, CorrectorPass::Response(_)) {
            c.corrector = CorrectorPass::Off;
            c.burn_row_compose = false;
            c.burn_row_coupled = false;
            swapped.push("corrector response -> off".to_owned());
        }
    }
    // `turn_off_winds` (`:3890-3903`): the scaling factors and
    // `mass_change` zeroed, `use_other_wind` off; the super-Eddington
    // wind, which it leaves, stays.
    let old_w = c.effective_winds();
    let keep = c.winds.super_eddington_scaling_factor;
    if let Some(rc) = &c.receipts {
        record_turn_off_winds_receipts(rc, &old_w, keep);
    }
    c.winds = crate::winds::WindControls {
        super_eddington_scaling_factor: keep,
        super_eddington_wind_ledd_factor: c
            .winds
            .super_eddington_wind_ledd_factor,
        ..crate::winds::WindControls::default()
    };
    c.reimers_eta = 0.0;
    // `max_age` 1d50 and no stop conditions: the relax mode of the loop.
    c.stops = crate::stops::Stops::default();
    if ctl.setup_before_relax {
        let old_mtf = c.mesa_controls.max_timestep_factor;
        c.mesa_controls.max_timestep_factor = ctl.max_timestep_factor;
        if old_mtf.to_bits() != ctl.max_timestep_factor.to_bits() {
            if let Some(rc) = &c.receipts {
                rc.record_override(
                    "max_timestep_factor",
                    ReceiptValue::Float(old_mtf),
                    ReceiptValue::Float(ctl.max_timestep_factor),
                    "setup_before_relax overrides max_timestep_factor",
                    concat!(file!(), ":", line!()),
                );
            }
        }
        c.max_growth = ctl
            .max_timestep_factor
            .max(c.mesa_controls.max_timestep_factor_at_high_t);
    }
    if let Some(dt) = ctl.max_dt {
        c.mesa_controls.max_timestep = dt;
        c.mesa_controls.max_years_for_timestep = dt / YEAR;
        c.max_dt_yr = dt / YEAR;
    }
    // `no_dedt_form_during_relax`: a run in the `dedt` form relaxes in the
    // `eps_grav` form (`hydro_energy.f90:400-403`), with face velocities
    // too (its `dwork_dm` without `P`, no `dke_dt`, `:102-104`). During
    // `relax_mass`, `eps_mdot_factor == 0`, so MESA's unremapped
    // `dxh_lnd = lnd - xh_start(i_lnd)` / `dxh_lnT = lnT - xh_start(i_lnT)`
    // (`adjust_mass.f90:163`, `eps_grav.f90:152-153`) matches directly;
    // keep `dedt` only when `external_mass_change && eps_mdot_factor != 0`.
    #[allow(clippy::float_cmp)]
    if c.relax_eps_grav_form
        && c.energy_form == crate::physics::EnergyForm::TotalEnergy
    {
        if c.external_mass_change && c.eps_mdot_factor != 0.0 {
            swapped.push(
                "energy stays dedt with eps_mdot_factor != 0 and a mass \
                 change in the step, where MESA takes the eps_grav form \
                 (no_dedt_form_during_relax, hydro_energy.f90:400-403)"
                    .to_owned(),
            );
        } else {
            c.energy_form = crate::physics::EnergyForm::EpsGrav;
            if let Some(rc) = &c.receipts {
                rc.record_override(
                    "energy_eqn_option",
                    ReceiptValue::Str("dedt".to_owned()),
                    ReceiptValue::Str("eps_grav".to_owned()),
                    "no_dedt_form_during_relax (hydro_energy.f90:400-403)",
                    "crates/spyres-next-star/src/relax.rs:475",
                );
            }
            swapped.push(
                "energy dedt -> eps_grav (no_dedt_form_during_relax, \
                 hydro_energy.f90:400-403), without the latent-heat and \
                 composition terms (eps_grav.f90:164-166, :186-190): the \
                 burn is off, and a note follows where a composition change \
                 or a cell above Gamma_lnS_eps_grav_full_off is met"
                    .to_owned(),
            );
        }
    }
    // MESA disables time-centred eps_grav during relax (`eps_grav.f90:173`,
    // `.not. doing_relax`).
    if c.time_centered_local_work {
        c.time_centered_local_work = false;
        if let Some(rc) = &c.receipts {
            let at = "crates/spyres-next-star/src/relax.rs:495";
            rc.record_override(
                "use_time_centered_eps_grav",
                ReceiptValue::Bool(true),
                ReceiptValue::Bool(false),
                "relax disables time-centered eps_grav (eps_grav.f90:173)",
                at,
            );
            rc.take(
                "use_time_centered_eps_grav",
                ReceiptValue::Bool(false),
                "relax_config",
                at,
            );
        }
        swapped.push(
            "time_centered_local_work true -> false (eps_grav.f90:173)"
                .to_owned(),
        );
    }
    // `:86-88`.
    if matches!(c.conv.option, MltOption::Tdc(_)) {
        c.conv.option = MltOption::Cox;
        if let Some(rc) = &c.receipts {
            rc.record_override(
                "mlt_option",
                ReceiptValue::Str("tdc".to_owned()),
                ReceiptValue::Str("cox".to_owned()),
                "relax MLT_option TDC -> Cox (relax.f90:86-88)",
                "crates/spyres-next-star/src/relax.rs:519",
            );
        }
        swapped.push("MLT_option TDC -> Cox (relax.f90:86-88)".to_owned());
    }
    // The face work option acts only in the total-energy form; a relax in
    // another form (its own or the one swapped in above) takes MESA's end
    // pressure (`#2398`).
    if c.energy_form != crate::physics::EnergyForm::TotalEnergy {
        c.total_work = crate::physics::TotalWork::EndPressure;
    }
    (c, swapped)
}

/// Records explicit overrides and disabled claims for every wind control
/// cleared by `turn_off_winds` (`relax.f90:3890-3903`) on the relax's forked
/// receipt handle. Super-Eddington controls stay untouched when active.
fn record_turn_off_winds_receipts(
    rc: &crate::receipts::ReceiptHandle,
    old_w: &crate::winds::WindControls,
    keep_super_eddington: f64,
) {
    use crate::receipts::ReceiptValue;
    use crate::winds::{DutchLowTScheme, WindControls, WindScheme};
    let def = WindControls::default();
    let at = "crates/spyres-next-star/src/relax.rs:416";
    let reason = "relax turn_off_winds (relax.f90:3890-3903)";
    let scheme_name = |s: WindScheme| match s {
        WindScheme::None => "",
        WindScheme::Reimers => "reimers",
        WindScheme::Blocker => "blocker",
        WindScheme::Vink => "vink",
        WindScheme::Nieuwenhuijzen => "nieuwenhuijzen",
        WindScheme::DeJager => "de jager",
        WindScheme::VanLoon => "van loon",
        WindScheme::Bjorklund => "bjorklund",
        WindScheme::Dutch => "dutch",
        WindScheme::Other => "other",
    };
    let lowt_name = |s: DutchLowTScheme| match s {
        DutchLowTScheme::DeJager => "de jager",
        DutchLowTScheme::VanLoon => "van loon",
        DutchLowTScheme::Nieuwenhuijzen => "nieuwenhuijzen",
        DutchLowTScheme::Unknown => "unknown",
    };
    let ov_scheme = |key: &str, old: WindScheme| {
        if old != WindScheme::None {
            let from = ReceiptValue::Str(scheme_name(old).to_owned());
            let to = ReceiptValue::Str(String::new());
            rc.record_override(key, from, to.clone(), reason, at);
            rc.take(key, to, "relax_config", at);
        }
    };
    let ov_float = |key: &str, old: f64, new: f64| {
        let to = ReceiptValue::Float(new);
        if old.to_bits() != new.to_bits() {
            rc.record_override(
                key,
                ReceiptValue::Float(old),
                to.clone(),
                reason,
                at,
            );
        }
        rc.take(key, to, "relax_config", at);
    };
    ov_scheme("cool_wind_rgb_scheme", old_w.cool_wind_rgb_scheme);
    ov_scheme("cool_wind_agb_scheme", old_w.cool_wind_agb_scheme);
    ov_scheme("hot_wind_scheme", old_w.hot_wind_scheme);
    let dutch_active = old_w.cool_wind_rgb_scheme == WindScheme::Dutch
        || old_w.cool_wind_agb_scheme == WindScheme::Dutch
        || old_w.hot_wind_scheme == WindScheme::Dutch;
    if old_w.dutch_wind_lowt_scheme != def.dutch_wind_lowt_scheme
        || dutch_active
    {
        let from =
            ReceiptValue::Str(lowt_name(old_w.dutch_wind_lowt_scheme).into());
        let to =
            ReceiptValue::Str(lowt_name(def.dutch_wind_lowt_scheme).into());
        rc.record_override(
            "dutch_wind_lowt_scheme",
            from,
            to.clone(),
            reason,
            at,
        );
        rc.take("dutch_wind_lowt_scheme", to, "relax_config", at);
    }
    if old_w.rgb_to_agb_wind_switch.to_bits()
        != def.rgb_to_agb_wind_switch.to_bits()
    {
        ov_float(
            "rgb_to_agb_wind_switch",
            old_w.rgb_to_agb_wind_switch,
            def.rgb_to_agb_wind_switch,
        );
    } else if old_w.cool_wind_rgb_scheme != old_w.cool_wind_agb_scheme {
        rc.wait("rgb_to_agb_wind_switch", reason, "relax_config", at);
    }
    ov_float("reimers_scaling_factor", old_w.reimers_scaling_factor, 0.0);
    ov_float("blocker_scaling_factor", old_w.blocker_scaling_factor, 0.0);
    ov_float("vink_scaling_factor", old_w.vink_scaling_factor, 0.0);
    ov_float(
        "de_jager_scaling_factor",
        old_w.de_jager_scaling_factor,
        0.0,
    );
    ov_float(
        "van_loon_scaling_factor",
        old_w.van_loon_scaling_factor,
        0.0,
    );
    ov_float(
        "nieuwenhuijzen_scaling_factor",
        old_w.nieuwenhuijzen_scaling_factor,
        0.0,
    );
    ov_float(
        "bjorklund_scaling_factor",
        old_w.bjorklund_scaling_factor,
        0.0,
    );
    ov_float("dutch_scaling_factor", old_w.dutch_scaling_factor, 0.0);
    ov_float("mass_change", old_w.mass_change, 0.0);
    ov_float("max_wind", old_w.max_wind, 0.0);
    ov_float("min_wind", old_w.min_wind, 0.0);
    ov_float(
        "cool_wind_full_on_t",
        old_w.cool_wind_full_on_t,
        def.cool_wind_full_on_t,
    );
    ov_float(
        "hot_wind_full_on_t",
        old_w.hot_wind_full_on_t,
        def.hot_wind_full_on_t,
    );
    if old_w.max_t_center_for_any_mass_loss.to_bits()
        != def.max_t_center_for_any_mass_loss.to_bits()
    {
        ov_float(
            "max_t_center_for_any_mass_loss",
            old_w.max_t_center_for_any_mass_loss,
            def.max_t_center_for_any_mass_loss,
        );
    } else if keep_super_eddington <= 0.0 {
        rc.wait("max_t_center_for_any_mass_loss", reason, "relax_config", at);
    }
    if old_w.max_t_center_for_full_mass_loss.to_bits()
        != def.max_t_center_for_full_mass_loss.to_bits()
    {
        ov_float(
            "max_t_center_for_full_mass_loss",
            old_w.max_t_center_for_full_mass_loss,
            def.max_t_center_for_full_mass_loss,
        );
    } else if keep_super_eddington <= 0.0 {
        rc.wait(
            "max_t_center_for_full_mass_loss",
            reason,
            "relax_config",
            at,
        );
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `no_dedt_form_during_relax` (`hydro_energy.f90:400-403`): by
    /// default a run in the `dedt` form relaxes in the `eps_grav` form,
    /// with or without face velocities, except with a mass change, which
    /// keeps `dedt` and says so; without the setting, or in another form, the run's form
    /// stays.
    #[test]
    fn a_relax_keeps_its_asked_energy_form_when_it_adds_mass() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(!cfg.accrete_total_energy);
        cfg.accrete_total_energy = true;
        let ctl = RelaxControls::mesa();
        assert!(!relax_config(&cfg, &ctl).0.accrete_total_energy);
    }

    #[test]
    fn relax_config_takes_the_eps_grav_form_by_default_without_mass_change() {
        use crate::physics::EnergyForm;
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(cfg.relax_eps_grav_form);
        cfg.energy_form = EnergyForm::TotalEnergy;
        let ctl = RelaxControls::mesa();
        let form = |cfg: &StarConfig| relax_config(cfg, &ctl).0.energy_form;
        assert_eq!(form(&cfg), EnergyForm::EpsGrav);
        cfg.external_mass_change = true;
        cfg.eps_mdot_factor = 0.0;
        assert_eq!(form(&cfg), EnergyForm::EpsGrav);
        cfg.eps_mdot_factor = 1.0;
        let (out, lines) = relax_config(&cfg, &ctl);
        assert_eq!(out.energy_form, EnergyForm::TotalEnergy);
        assert!(lines
            .iter()
            .any(|l| l.contains("stays dedt with eps_mdot_factor != 0")));
        cfg.external_mass_change = false;
        cfg.eps_mdot_factor = 0.0;
        cfg.relax_eps_grav_form = false;
        assert_eq!(form(&cfg), EnergyForm::TotalEnergy);
        cfg.relax_eps_grav_form = true;
        cfg.energy_form = EnergyForm::LocalWork;
        assert_eq!(form(&cfg), EnergyForm::LocalWork);
    }

    #[test]
    fn relax_config_disables_time_centered_local_work() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.time_centered_local_work = true;
        let ctl = RelaxControls::mesa();
        let (out, swapped) = relax_config(&cfg, &ctl);
        assert!(!out.time_centered_local_work);
        assert!(
            swapped
                .iter()
                .any(|s| s.starts_with("time_centered_local_work")),
            "expected time_centered_local_work in swapped, got {swapped:?}"
        );
    }

    #[test]
    fn relax_config_waits_for_inactive_phase_and_zams_stops() {
        use crate::receipts::{Expectation, ReceiptHandle, ReceiptValue};
        let exps = [
            "stop_at_phase_c_burn",
            "stop_at_phase_ne_burn",
            "stop_at_phase_o_burn",
            "stop_at_phase_tp_agb",
            "stop_near_zams",
        ]
        .into_iter()
        .map(|name| Expectation {
            group: "controls",
            name: name.to_owned(),
            value: ReceiptValue::Bool(false),
            source: "inlist:1".to_owned(),
            waiting_on: None,
        })
        .collect();
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        cfg.receipts = Some(ReceiptHandle::new(exps));
        let (out, _) = relax_config(&cfg, &RelaxControls::mesa());
        assert!(out.receipts.unwrap().verify_after_step1().is_ok());
    }

    #[test]
    fn format_relax_progress_prints_target_or_none() {
        let with_target = format_relax_progress(
            "relax_mass",
            20,
            150.123_456,
            Some(120.5),
            1.23e8,
            2,
            5,
            7,
            12.345,
        );
        assert_eq!(
            with_target,
            "relax relax_mass progress: step=20 mass=150.123456 \
             target=120.500000 dt=1.230e8 tries=2 retries=5 rounds=7 wall=12.35s"
        );
        let no_target = format_relax_progress(
            "relax_num_steps",
            1,
            2.0,
            None,
            1.0e5,
            1,
            0,
            4,
            0.12,
        );
        assert!(no_target.contains("target=none"));
    }
}

#[allow(clippy::too_many_arguments)]
fn format_relax_progress(
    name: &str,
    step: u64,
    mass_msun: f64,
    target_msun: Option<f64>,
    dt_s: f64,
    tries: u64,
    retries: u64,
    rounds: u64,
    wall_s: f64,
) -> String {
    let target =
        target_msun.map_or_else(|| "none".to_owned(), |t| format!("{t:.6}"));
    format!(
        "relax {name} progress: step={step} mass={mass_msun:.6} \
         target={target} dt={dt_s:.3e} tries={tries} retries={retries} \
         rounds={rounds} wall={wall_s:.2}s"
    )
}

fn append_line_flushed(path: &std::path::Path, line: &str) {
    use std::io::Write as _;
    if let Some(parent) = path.parent() {
        let _ = std::fs::create_dir_all(parent);
    }
    if let Ok(mut f) = std::fs::OpenOptions::new()
        .create(true)
        .append(true)
        .open(path)
    {
        let _ = writeln!(f, "{line}");
        let _ = f.flush();
    }
}

/// Relaxes `start` by `op` under `cfg` (MESA's `do_internal_evolve`).
/// Returns what the relax produced and the run's controls after the
/// operation's end actions.
///
/// # Errors
/// An operation that refuses its start or fails, a relax that reaches
/// `max_steps` or `max_retries` first, a control [`RelaxControls`] cannot
/// provide yet, and any error of the evolve loop.
pub fn relax<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    op: &mut dyn RelaxOp,
) -> Result<(RelaxOutput, StarConfig), StarError> {
    relax_live::<P>(cfg, start, op, None, None)
}

/// [`relax`], also appending and flushing each progress line (`step == 1`
/// and every 20 steps) to `run_txt` and checking `stop_flag` between relax
/// steps so timed-out or interrupted relaxes retain their progress.
///
/// # Errors
/// As [`relax`], and when `stop_flag` interrupts the relax before completion.
pub fn relax_live<P: MathPolicy>(
    cfg: &StarConfig,
    start: State,
    op: &mut dyn RelaxOp,
    run_txt: Option<&std::path::Path>,
    stop_flag: Option<&std::sync::atomic::AtomicBool>,
) -> Result<(RelaxOutput, StarConfig), StarError> {
    crate::run::guard_inner_boundary(&start.inner, 0.0)?;
    let name = op.name();
    if let Some(why) = op.skip(&start) {
        return Ok((
            RelaxOutput {
                final_state: start,
                steps: 0,
                retries: RetryCounts::default(),
                eval_backoffs: 0,
                second_attempts: (0, 0),
                stop: format!("{name} skipped: {why}"),
                missing: Vec::new(),
                swapped: Vec::new(),
                progress_lines: Vec::new(),
                wall_s: 0.0,
            },
            cfg.clone(),
        ));
    }
    let mut ctl = RelaxControls::mesa();
    ctl.max_retries = cfg.relax_max_number_retries;
    let mut run_cfg = cfg.clone();
    run_cfg.receipts = cfg
        .receipts
        .as_ref()
        .map(crate::receipts::ReceiptHandle::fork_for_relax);
    op.configure(&mut run_cfg, &mut ctl, &start)
        .map_err(|e| StarError::Model(format!("{name}: {e}")))?;
    let (mut run_cfg, swapped) = relax_config(&run_cfg, &ctl);
    if let Some(rc) = &run_cfg.receipts {
        op.record_op_receipts(rc);
    }
    if let Some(rc) = &cfg.receipts {
        op.record_op_receipts(rc);
    }
    for line in &swapped {
        eprintln!("relax {name}: {line}");
    }
    let target = op.progress_target();
    let (age, model, dt) = (start.age, start.model_number, start.dt);
    let mut s0 = start;
    s0.model_number = 0;
    if let Some(dt) = ctl.dt_next {
        s0.dt = dt;
    }
    op.adjust_start(&mut s0)
        .map_err(|e| StarError::Model(format!("{name}: {e}")))?;
    let mut driver = Driver {
        op,
        cfg: run_cfg.clone(),
        max_steps: ctl.max_steps,
        max_retries: ctl.max_retries,
        retries: 0,
        pending: StepEdit::default(),
        end: None,
    };
    let mut progress_lines = Vec::new();
    let mut step = 0_u64;
    let mut cum_retries = 0_u64;
    let t0 = std::time::Instant::now();
    let on_step = |row: &HistoryRow, _rec: &StepRecord, state: &State| {
        step += 1;
        cum_retries += row.num_retries;
        if step == 1 || step.is_multiple_of(20) {
            let mass_msun =
                (state.inner.m + state.dm.iter().sum::<f64>()) / M_SUN;
            let line = format_relax_progress(
                name,
                step,
                mass_msun,
                target,
                row.dt,
                row.num_retries + 1,
                cum_retries,
                row.num_iters,
                t0.elapsed().as_secs_f64(),
            );
            eprintln!("{line}");
            if let Some(p) = run_txt {
                append_line_flushed(p, &line);
            }
            progress_lines.push(line);
        }
    };
    let deferred_remeshes =
        std::sync::Arc::new(std::sync::atomic::AtomicU64::new(0));
    run_cfg.relax_deferred_remeshes =
        Some(crate::recipe::RelaxDeferredCounter(std::sync::Arc::clone(
            &deferred_remeshes,
        )));
    let out = crate::run::evolve_core_stoppable(
        &run_cfg,
        s0,
        (0.0, u64::MAX),
        |_| {},
        on_step,
        Some(&mut driver),
        true,
        stop_flag,
    )?;
    let n_deferred =
        deferred_remeshes.load(std::sync::atomic::Ordering::Relaxed);
    if n_deferred > 0 {
        let line = format!(
            "relax {name}: deferred {n_deferred} remesh(es) while \
             |dE_grav| > |L * dt|; final remesh applied at end of relax"
        );
        if let Some(p) = run_txt {
            append_line_flushed(p, &line);
        }
        progress_lines.push(line);
    }
    let missing = driver.op.missing().to_vec();
    match driver.end.take() {
        Some(Ok(())) if out.stop_kind == StopKind::CaseHook => {}
        Some(Err(why)) => {
            return Err(StarError::Model(format!("{name}: {why}")));
        }
        _ => {
            return Err(StarError::Model(format!(
                "{name}: the relax stopped before it was done: {}",
                out.stop
            )));
        }
    }
    // An operation that ends with a change to the state (as
    // `relax_mass_scale` sets the mass exactly, `relax.f90:2307-2310`).
    let out_dt = out.final_state.dt;
    let mut final_state =
        driver.pending.state.take().unwrap_or(out.final_state);
    // If an end-of-relax remesh (`run.rs:8629`) or op finish edit changed
    // `nz` without a following mixing solve, clear any stale shared face
    // tables so the next relax starts cleanly instead of failing a length
    // check (`prems_relax.rs:170`).
    let final_nz = final_state.n_zones();
    if let Some(mf) = &cfg.mesa_faces {
        if let Ok(mut v) = mf.0.lock() {
            if !v.is_empty() && v.len() != final_nz {
                v.clear();
            }
        }
    }
    if let Some(mx) = &cfg.mixed_faces {
        if let Ok(mut v) = mx.0.lock() {
            if !v.is_empty() && v.len() != final_nz + 1 {
                v.clear();
            }
        }
    }
    if ctl.restore_at_end {
        final_state.age = age;
        final_state.model_number = model;
        final_state.dt = driver.op.post_dt(out_dt, dt);
    }
    let mut end_cfg = cfg.clone();
    driver
        .op
        .finish(&mut end_cfg)
        .map_err(|e| StarError::Model(format!("{name}: {e}")))?;
    Ok((
        RelaxOutput {
            final_state,
            steps: out.steps.len() as u64,
            retries: out.retries,
            eval_backoffs: out.eval_backoffs,
            second_attempts: out.second_attempts,
            stop: out.stop,
            missing,
            swapped,
            progress_lines,
            wall_s: out.wall_s,
        },
        end_cfg,
    ))
}
