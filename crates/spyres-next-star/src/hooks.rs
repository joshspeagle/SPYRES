// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks (`#2225`): the star's side of a MESA case's
//! `run_star_extras.f90`.
//!
//! A case's extras do one or more of four things: write output, stop the
//! run, change controls or state between steps, and change physics through
//! `other_*` routines. A [`StarHooks`] set is case-side code (it lives
//! outside the library crates, which hold no case names) that declares
//! what the case's extras do and runs the parts this crate can call:
//!
//! - its [`Declaration`] names, for every `x_ctrl`, `x_integer_ctrl`,
//!   `x_logical_ctrl` and `x_character_ctrl` entry the case sets, how the
//!   extras use it ([`ControlUse`], with the upstream `file:line` of each
//!   read), and the outputs MESA writes that the run does not; the case
//!   intake takes these instead of refusing the entries, and the run
//!   record lists what is not written;
//! - [`StarHooks::check_model`] and [`StarHooks::finish_step`] are MESA's
//!   `extras_check_model` and `extras_finish_step`, called after each
//!   accepted step in MESA's order: built-in stop conditions, then
//!   `check_model` if none stopped, then `finish_step` always
//!   (`star/job/run_star_support.f90:211-212, 733-737`);
//! - [`StarHooks::startup`] and [`StarHooks::after_evolve`] are MESA's
//!   `extras_startup`, once before the first step, and
//!   `extras_after_evolve`, once after the last
//!   (`run_star_support.f90:478-480, 880-881`);
//! - [`StarHooks::alpha_mlt`] hands the engine a rule for MESA's
//!   `other_alpha_mlt` ([`AlphaRule`]), and [`Declaration::other_hooks`]
//!   says what the extras do with each `use_other_*` switch the case
//!   sets.
//!
//! The engine-level [`spyres_next_engine::extras::Extras`] keeps the
//! per-zone and per-try hooks (`extra_heat`, and its own per-try
//! `check_model` for hooks that need no species or report quantities).

use spyres_next_engine::micro::NetOut;
use spyres_next_engine::state::{Derived, State};

use crate::report::Report;
use crate::run::HistoryRow;
use crate::species::Species;

/// How a case's extras use one `x_*ctrl` entry.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ControlUse {
    /// Read by the named hook of this set, which reproduces what upstream
    /// does with it.
    Hook(&'static str),
    /// Read only to form output; the text says which output, which the
    /// run does not write.
    OutputOnly(&'static str),
    /// Read by nothing in the case's extras.
    Unread,
    /// Has an effect the engine does not do yet; the intake keeps the
    /// entry refused with this reason so the scoreboard shows why.
    Refused(&'static str),
}

/// One `x_*ctrl` entry of a case and its use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ControlDecl {
    /// The entry as the intake names it, lower case: `x_ctrl(2)`.
    pub name: &'static str,
    /// How the extras use it.
    pub usage: ControlUse,
    /// Every upstream read, as `file:line` at MESA `26.4.1` (empty for
    /// [`ControlUse::Unread`]).
    pub reads: &'static str,
}

/// What a case's extras do, as its hook set declares it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct Declaration {
    /// SHA-256 (lower-case hex) of the case's `src/run_star_extras.f90` at
    /// MESA `26.4.1`, which the declaration was written from; the intake
    /// refuses the declaration for any other file.
    pub extras_sha256: &'static str,
    /// Every `x_*ctrl` entry the case's inlists set, and any the hooks
    /// read at their default.
    pub controls: &'static [ControlDecl],
    /// Outputs MESA writes for this case that the run does not, each with
    /// its upstream `file:line`.
    pub not_written: &'static [&'static str],
    /// Every upstream `file:line` where the extras ask MESA to redo or
    /// retry a step (`extras_check_model = redo` or `retry`) that the
    /// hooks do not reproduce; the intake refuses a declaration that lists
    /// any.
    pub redo_or_retry: &'static [&'static str],
    /// Every upstream `file:line` where the extras ask MESA to redo a step
    /// (`extras_check_model = redo`) that [`StarHooks::check_try`]
    /// reproduces.
    pub redo: &'static [&'static str],
    /// Every `use_other_*` switch the case's inlists set to `.true.`,
    /// and what the extras do with it.
    pub other_hooks: &'static [OtherDecl],
}

/// What a case's extras do with one `use_other_*` switch.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum OtherUse {
    /// `extras_controls` points the routine at the case's own, which the
    /// named method of this set reproduces (such as
    /// [`StarHooks::alpha_mlt`]).
    Hook(&'static str),
    /// `extras_controls` never points the routine, so MESA's default
    /// runs; the text says why that default changes nothing, citing it.
    NotPointed(&'static str),
}

/// One `use_other_*` switch of a case and its use.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OtherDecl {
    /// The switch as the intake names it, lower case:
    /// `use_other_alpha_mlt`.
    pub name: &'static str,
    /// What the extras do with it.
    pub usage: OtherUse,
    /// Upstream `file:line` of the routine that runs (the case's, or
    /// MESA's default).
    pub reads: &'static str,
}

impl Declaration {
    /// The declaration of entry `name` (lower case), if any.
    #[must_use]
    pub fn control(&self, name: &str) -> Option<&ControlDecl> {
        self.controls.iter().find(|c| c.name == name)
    }
}

/// What `s% termination_code` a hook sets when it returns
/// [`StepAction::Terminate`] (`star/job/run_star_support.f90:831`,
/// `star/private/star_private_def.f90:212-222`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum HookTerminationCode {
    /// Hook leaves `s% termination_code == 0`, so MESA skips
    /// `required_termination_code_string` (`run_star_support.f90:831`).
    Unset,
    /// Hook sets a fixed `termination_code_str` such as
    /// `"extras_check_model"` or `"extras_finish_step"`.
    Fixed(&'static str),
    /// Hook sets a custom `t_xtra*` string matching its
    /// [`StepAction::Terminate`] message.
    #[default]
    FromMessage,
}

/// What a step hook asks for after an accepted step. A redo is asked on
/// the try, before acceptance ([`TryAction`]); there is no retry (see
/// [`Declaration::redo_or_retry`]).
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum StepAction {
    /// Carry on.
    Continue,
    /// Stop the run after this step, with the reason for the run record.
    Terminate(String),
}

/// What [`StarHooks::check_try`] asks for a try the engine would accept.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum TryAction {
    /// Accept the try.
    Keep,
    /// MESA's `redo`: abandon the try and take the same step again, with
    /// the same length (`star/job/run_star_support.f90:224-226`,
    /// `star/private/evolve.f90:2148-2173`). The engine leaves no trace of
    /// the abandoned try
    /// ([`spyres_next_engine::engine::Engine::repeat_try`]).
    Redo,
}

/// What [`StarHooks::check_try`] sees: the try that the engine would
/// accept.
#[derive(Debug, Clone, Copy)]
pub struct TryView<'a> {
    /// The trial state (its `model_number` is still the start's; the
    /// engine counts the model at acceptance).
    pub state: &'a State,
    /// The number of the model the try would make, MESA's
    /// `s% model_number` during the step (`evolve.f90:2011`).
    pub model_number: u64,
}

/// Opt-in GYRE pulsation inputs computed only when
/// [`StarHooks::wants_gyre_step`] returns `true` for the accepted model.
#[derive(Debug, Clone, Copy)]
pub struct GyreAux<'a> {
    /// Smoothed Ledoux composition term `brunt_B` (dimensionless, surface
    /// first, length `nz`).
    pub brunt_b: &'a [f64],
    /// Active convection / MLT settings used for `grad_T` and `brunt_N2`.
    pub conv: crate::mlt::Convection,
    /// Photospheric radius `R_phot` (`cm`).
    pub r_phot_cm: f64,
    /// Gravothermal energy generation rate `eps_grav` (`erg g^-1 s^-1`,
    /// surface first, length `nz`) when `dt > 0` and a start state on the
    /// accepted mesh is available (either `prev` on same-mesh steps or
    /// `engine.remeshed_start()` on remeshed steps); `None` otherwise.
    pub eps_grav: Option<&'a [f64]>,
    /// Angular velocity profile `omega` (`rad s^-1`, surface first, length
    /// `nz`) when the accepted state carries `j_rot`; `None` for non-rotating
    /// stars.
    pub omega_rot: Option<&'a [f64]>,
}

/// What [`StarHooks::check_model`] and [`StarHooks::finish_step`] see:
/// the accepted state, its species, its history row and its report
/// quantities.
#[derive(Debug, Clone, Copy)]
pub struct FinishView<'a> {
    /// The accepted state.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its equation of state and the quantities derived from it.
    pub derived: &'a Derived,
    /// Its nuclear network output.
    pub net: &'a NetOut,
    /// Its history row.
    pub row: &'a HistoryRow,
    /// Its report quantities, formed on demand.
    pub report: &'a Report<'a>,
    /// Its pulsation data with the atmosphere, formed on demand, under a
    /// `T_tau` boundary whose microphysics is at hand
    /// ([`crate::pulse_atm`]); `None` otherwise.
    pub pulse: Option<crate::pulse_atm::PulseSource<'a>>,
    /// Opt-in GYRE pulsation inputs computed only when
    /// [`StarHooks::wants_gyre_step`] returns `true` for the accepted model.
    pub gyre_aux: Option<GyreAux<'a>>,
    /// Total drag dissipation rate `sum_{q >= min_q_for_drag}
    /// FdotV_drag_energy(k) * dm(k)` (`erg s^-1`) on the accepted step when
    /// face velocities, positive `drag_coefficient`, and `use_drag_energy` are
    /// active; `None` otherwise.
    pub drag_energy_total: Option<f64>,
}

/// What [`StarHooks::startup`] sees: the model the run starts from.
#[derive(Debug, Clone, Copy)]
pub struct StartView<'a> {
    /// The starting state.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its report quantities, formed on demand, without the network's
    /// category powers (the burning powers return an error).
    pub report: &'a Report<'a>,
}

/// End-of-run mixing/gradient snapshot recorded only when a hook installs
/// `other_adjust_mlt_gradt_fraction` (zero overhead on other runs).
#[derive(Debug, Clone, Default)]
pub struct EndMixDiag {
    /// Face diffusion coefficient `D_mix` (`cm^2 s^-1`, surface first).
    pub d_mix: Vec<f64>,
    /// Face temperature gradient `gradT` after `gradt_fraction` and radiative
    /// switching (surface first).
    pub grad_t: Vec<f64>,
    /// Adiabatic temperature gradient `grada_face` (surface first).
    pub grad_ad: Vec<f64>,
    /// Radiative temperature gradient `gradr` (surface first).
    pub grad_rad: Vec<f64>,
    /// Convective boundary face indices (`conv_bdy_loc`, 0-based, before
    /// overshooting overwrites `class`).
    pub conv_bdy_loc: Vec<usize>,
    /// `adjust_mlt_gradT_fraction` values applied at each face (`-1.0` where
    /// unset, surface first).
    pub gradt_fraction: Vec<f64>,
}

/// Optional end-of-run diagnostic arrays computed only once when
/// `after_evolve` runs (zero per-step overhead on non-hooked runs).
#[derive(Debug, Clone, Default)]
pub struct EndDiags {
    /// Eddington-Sweet diffusion coefficient `D_ES` per face (cm^2 s^-1).
    pub d_es: Option<Vec<f64>>,
    /// Spruit-Tayler diffusion coefficient `D_ST` per face (cm^2 s^-1).
    pub d_st: Option<Vec<f64>>,
    /// Spruit-Tayler viscosity `nu_ST` per face (cm^2 s^-1).
    pub nu_st: Option<Vec<f64>>,
    /// End-of-run mixing classification per cell (`mixing_type`).
    pub mixing_type: Option<Vec<crate::mlt::MixClass>>,
    /// End-of-run `e E / (amu g)` at `m = 0.5 Msun` from element diffusion.
    pub core_e_over_amu_g: Option<f64>,
    /// End-of-run mixing/gradient snapshot (populated when a hook installs
    /// `other_adjust_mlt_gradt_fraction`).
    pub mix_diag: Option<EndMixDiag>,
    /// Surface-averaged angular velocity `omega_avg_surf` (`rad s^-1`), when
    /// rotation is active at end of run.
    pub omega_avg_surf: Option<f64>,
    /// Surface-averaged rotational velocity `v_rot_avg_surf` (`cm s^-1`), when
    /// rotation is active at end of run.
    pub v_rot_avg_surf: Option<f64>,
    /// Photospheric radius `r_phot` (`cm`) at end of run, when rotation is
    /// active.
    pub r_phot_cm: Option<f64>,
    /// Maximum `|v| / c_s` across all zones at end of run (`vel`, or `u`
    /// when `u_flag` is active).
    pub max_abs_v_div_cs: Option<f64>,
    /// End-of-run adiabatic sound speed per cell (`cm s^-1`, surface first),
    /// populated only when [`StarHooks::wants_csound`] is `true`.
    pub csound: Option<Vec<f64>>,
    /// Sum of `burn_num_iters` over the last accepted step's `op_split_burn`
    /// cells; `None` when `op_split_burn` is inactive.
    pub total_burn_solver_steps: Option<u64>,
}

/// A namelist control override supplied by a case's extras before intake
/// classification (for example, a calibration driver overriding initial
/// composition, mass, MLT alpha, and overshoot from its own namelist).
/// Every applied override is recorded in the intake report with its `source`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ControlOverride {
    /// Namelist group (`"star_job"`, `"controls"`, `"eos"`, or `"kap"`).
    pub group: &'static str,
    /// Lower-case member name without array subscript.
    pub name: String,
    /// Optional 1-based array subscript (`None` for scalars).
    pub subscript: Option<usize>,
    /// Raw Fortran namelist literal (e.g. `".true."`, `"1.9446893445d0"`,
    /// `"'exponential'"`).
    pub value: String,
    /// Provenance recorded verbatim in `intake.txt` (e.g. file and line).
    pub source: String,
}

/// What [`StarHooks::after_evolve`] sees: the last state of the run and
/// why the run stopped.
#[derive(Debug, Clone, Copy)]
pub struct EndView<'a> {
    /// The last state: the last accepted step's, or the starting state
    /// when no step was accepted.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// Its report quantities, formed on demand, without the network's
    /// category powers (the burning powers return an error).
    pub report: &'a Report<'a>,
    /// Why the run stopped, as the run record gives it.
    pub stop: &'a str,
    /// End-of-run `brunt_N2_composition_term` (`s^-2`, surface first), when
    /// available (non-relax runs where the EOS evaluation succeeded).
    pub brunt_n2_comp: Option<&'a [f64]>,
    /// Optional end-of-run diagnostics (rotation mixing, `mixing_type`,
    /// diffusion core `eE/(amu g)`).
    pub end_diags: Option<&'a EndDiags>,
}

/// Structured verdict of a hook's own end-of-run check (never inferred
/// from free text).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CheckVerdict {
    /// Hook reported info, tables, or written files without comparing
    /// values against limits.
    #[default]
    None,
    /// Hook compared values against its limits and passed.
    Passed,
    /// Hook compared values against its limits and failed.
    Failed,
}

/// What [`StarHooks::after_evolve`] reports: the values upstream writes
/// at the end of the run, for the run record, and the lines it prints.
#[derive(Debug, Clone, PartialEq, Default)]
pub struct Ending {
    /// Named values, in upstream's order.
    pub values: Vec<(&'static str, f64)>,
    /// The lines upstream prints about them, such as the outcome of its
    /// own check against expected values.
    pub lines: Vec<String>,
    /// Structured pass/fail/none verdict set explicitly by the hook.
    pub verdict: CheckVerdict,
}

/// What an [`AlphaRule`] sees: the start state of a try, after the
/// remesh and the mass change, as MESA's `set_vars` at the start of the
/// step (`evolve.f90:569-632`).
#[derive(Debug, Clone, Copy)]
pub struct AlphaView<'a> {
    /// The state, surface first.
    pub state: &'a State,
    /// Its species, in the order of `state.x`.
    pub species: &'a Species,
    /// `mixing_length_alpha`, which every face takes without the rule.
    pub mixing_length_alpha: f64,
}

/// MESA's `other_alpha_mlt` (`hydro_vars.f90:571-573`) as a rule the
/// engine evaluates on each try's start state ([`AlphaView`]) and holds
/// through the iterations. `Ok(None)`: every face keeps
/// `mixing_length_alpha` (upstream's fill at `:571`). `Ok(Some(v))`:
/// `v[k]` is the alpha of the outer face of cell `k`, MESA's
/// `alpha_mlt(k+1)`; check it with [`alpha_per_face`]. `Err`: the step
/// fails with the text.
pub type AlphaRule = std::sync::Arc<
    dyn Fn(&AlphaView<'_>) -> Result<Option<Vec<f64>>, String> + Send + Sync,
>;

/// Shared end-of-run verdict gate used by `star_run` and case hooks.
///
/// Rejects any `BAD`, `"bad value"`, `"Test failed"`, `"0 checked"`, or blank
/// verdict line, and rejects a missing verdict (`None`) on any stop other than
/// `max_steps`.
///
/// # Errors
/// Returns a descriptive error string naming `context` and the failing or
/// missing verdict.
pub fn require_good_verdict(
    context: &str,
    stop: &str,
    verdict: Option<&str>,
) -> Result<(), String> {
    let Some(line) = verdict else {
        if stop.starts_with("max_steps") {
            return Ok(());
        }
        return Err(format!(
            "{context}: BAD (no verdict produced on stop '{stop}')"
        ));
    };
    let low = line.to_ascii_lowercase();
    if line.trim().is_empty()
        || line.contains("BAD")
        || low.contains("bad value")
        || low.contains("test failed")
        || low.contains("0 checked")
    {
        return Err(format!("{context}: {line}"));
    }
    Ok(())
}

/// Evaluates `rule` on `view` and checks its result: one value per cell,
/// each finite and positive.
///
/// # Errors
/// The rule's own error, or a result of the wrong length or with a value
/// that is not finite and positive, naming the cell.
pub fn alpha_per_face(
    rule: &AlphaRule,
    view: &AlphaView<'_>,
) -> Result<Option<Vec<f64>>, String> {
    let Some(v) = rule(view)? else {
        return Ok(None);
    };
    let nz = view.state.n_zones();
    if v.len() != nz {
        return Err(format!(
            "other_alpha_mlt gave {} values for {nz} cells",
            v.len()
        ));
    }
    if let Some((k, a)) = v
        .iter()
        .enumerate()
        .find(|(_, a)| !(a.is_finite() && **a > 0.0))
    {
        return Err(format!(
            "other_alpha_mlt gave alpha {a:e} at cell {k} (surface first): \
             it must be finite and positive"
        ));
    }
    Ok(Some(v))
}

/// Read-only view of one convective boundary passed to
/// [`OtherOvershootRule`] (`other_overshooting_scheme`).
#[derive(Debug, Clone, Copy)]
pub struct OtherOvershootView<'a> {
    /// Boundary radius `r_cb` (cm).
    pub r_cb: f64,
    /// Pressure scale height `Hp_cb` at the boundary (cm).
    pub hp_cb: f64,
    /// Overshoot start cell index `k_ob` (surface-first).
    pub k_ob: usize,
    /// Overshoot start radius `r_ob` (cm).
    pub r_ob: f64,
    /// Interpolated diffusion coefficient `D_ob` (cm^2 s^-1).
    pub d_ob: f64,
    /// Interpolated convective speed `vc_ob` (cm s^-1).
    pub vc_ob: f64,
    /// `true` for a top boundary (walks outward toward `k = 0`).
    pub outward: bool,
    /// Face radii `r(k)` (cm, surface-first).
    pub r: &'a [f64],
    /// Overshoot parameter set `overshoot_*(j)`.
    pub set: crate::overshoot::OvershootSet,
    /// `overshoot_D_min` (cm^2 s^-1).
    pub d_min: f64,
}

/// Custom overshoot profile callback returning `(ks, d, vc)` walked away
/// from the convective boundary (`other_overshooting_scheme`).
pub type OtherOvershootRule = std::sync::Arc<
    dyn Fn(
            &OtherOvershootView<'_>,
        ) -> Result<(Vec<usize>, Vec<f64>, Vec<f64>), String>
        + Send
        + Sync,
>;

/// Cloneable/Debug wrapper around [`OtherOvershootRule`].
#[derive(Clone)]
pub struct OtherOvershootSlot(pub OtherOvershootRule);

impl std::fmt::Debug for OtherOvershootSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherOvershootSlot")
    }
}

impl PartialEq for OtherOvershootSlot {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Read-only view passed to [`OtherGradTFractionRule`]
/// (`other_adjust_mlt_gradT_fraction`).
#[derive(Debug, Clone, Copy)]
pub struct OtherGradTFractionView<'a> {
    /// Post-mixing diffusion coefficient `D_mix(k)` (cm^2 s^-1).
    pub d_mix: &'a [f64],
    /// Post-mixing convective velocity `conv_vel(k)` (cm s^-1).
    pub conv_vel: &'a [f64],
    /// Cell temperatures `T(k)` (K).
    pub t: &'a [f64],
    /// Cell densities `rho(k)` (g cm^-3).
    pub rho: &'a [f64],
    /// Cell pressures `P(k)` (dyn cm^-2).
    pub p: &'a [f64],
    /// Cell opacities `opacity(k)` (cm^2 g^-1).
    pub opacity: &'a [f64],
    /// Cell specific heats `cp(k)` (erg g^-1 K^-1).
    pub cp: &'a [f64],
    /// Face radii `r(k)` (cm, surface-first).
    pub r: &'a [f64],
    /// Mass inside face `k` (`m_center + xmstar * q(k)`, g).
    pub m_face: &'a [f64],
    /// Gravitational constant of each face (cm^3 g^-1 s^-2; MESA's
    /// `cgrav(k)`, read with [`crate::cgrav::at`]); empty:
    /// [`crate::consts::G`] at every face.
    pub cgrav: &'a [f64],
    /// Mixing-length parameter `mixing_length_alpha`.
    pub alpha: f64,
    /// Active `min_D_mix` floor (cm^2 s^-1; `0.0` when unset).
    pub min_d_mix: f64,
}

/// Callback returning per-face `adjust_mlt_gradT_fraction` values
/// (`[0, 1]` blends `f * grad_ad + (1 - f) * grad_rad`; negative leaves
/// the face unadjusted).
pub type OtherGradTFractionRule = std::sync::Arc<
    dyn Fn(&OtherGradTFractionView<'_>) -> Result<Vec<f64>, String>
        + Send
        + Sync,
>;

/// Shared slot holding the latest per-face `adjust_mlt_gradT_fraction`
/// values formed by mixing and read by structure rows.
#[derive(Clone)]
pub struct OtherGradTFractionSlot {
    rule: OtherGradTFractionRule,
    faces: std::sync::Arc<std::sync::Mutex<Vec<f64>>>,
}

impl std::fmt::Debug for OtherGradTFractionSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherGradTFractionSlot")
    }
}

impl OtherGradTFractionSlot {
    /// Creates an empty slot for `rule`.
    #[must_use]
    pub fn new(rule: OtherGradTFractionRule) -> Self {
        Self {
            rule,
            faces: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Evaluates `rule` and stores the per-face fractions.
    ///
    /// # Errors
    /// Propagates the rule's error or a wrong vector length.
    pub fn form(
        &self,
        view: &OtherGradTFractionView<'_>,
    ) -> Result<(), String> {
        let nz = view.d_mix.len();
        let vals = (self.rule)(view)?;
        if vals.len() != nz {
            return Err(format!(
                "other_adjust_mlt_gradt_fraction returned {} values for {nz} \
                 faces",
                vals.len()
            ));
        }
        *self
            .faces
            .lock()
            .map_err(|_| "gradt_fraction slot: poisoned lock".to_owned())? =
            vals;
        Ok(())
    }

    /// Returns the stored fraction at face `k` when in `[0, 1]`.
    #[must_use]
    pub fn get(&self, k: usize) -> Option<f64> {
        let g = self.faces.lock().ok()?;
        let v = *g.get(k)?;
        (v.is_finite() && (0.0..=1.0).contains(&v)).then_some(v)
    }
}

/// Read-only view passed to [`OtherMeshDeltaFactorRule`]
/// (`other_mesh_delta_coeff_factor`).
#[derive(Debug, Clone, Copy)]
pub struct OtherMeshDeltaFactorView<'a> {
    /// Current state (`ln_r`, `ln_rho`, `dm`, `x`, `inner.m`).
    pub state: &'a State,
    /// Species indices (including `he4`).
    pub species: &'a Species,
    /// Latest per-face mixing classifications (surface-first).
    pub mixing_type: &'a [crate::mlt::MixClass],
    /// Cell `ln P` (P in dyn cm^-2).
    pub ln_p: &'a [f64],
    /// Cell nuclear heating `eps_nuc` (erg g^-1 s^-1).
    pub eps_nuc: &'a [f64],
    /// Cell nuclear heating by reaction category (erg g^-1 s^-1),
    /// `NUM_EPS_CATEGORIES` per cell, zone-major (may be empty).
    pub eps_cats: &'a [f64],
    /// Base per-cell `delta_gval_max` factors (length `nz`).
    pub base_factor: &'a [f64],
}

/// Callback returning adjusted per-cell `delta_gval_max` factors
/// (`other_mesh_delta_coeff_factor`; length `nz`).
pub type OtherMeshDeltaFactorRule = std::sync::Arc<
    dyn Fn(&OtherMeshDeltaFactorView<'_>) -> Result<Vec<f64>, String>
        + Send
        + Sync,
>;

/// Shared slot connecting post-mixing classes to `StarMesh` for
/// [`OtherMeshDeltaFactorRule`].
#[derive(Clone)]
pub struct OtherMeshDeltaFactorSlot {
    rule: OtherMeshDeltaFactorRule,
    species: std::sync::Arc<Species>,
    /// Shared per-face mixing classes written by `ConvectiveMixing`.
    pub mixing_type:
        std::sync::Arc<std::sync::Mutex<Vec<crate::mlt::MixClass>>>,
}

impl std::fmt::Debug for OtherMeshDeltaFactorSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherMeshDeltaFactorSlot")
    }
}

impl OtherMeshDeltaFactorSlot {
    /// Creates a new slot for `rule`.
    #[must_use]
    pub fn new(
        rule: OtherMeshDeltaFactorRule,
        species: std::sync::Arc<Species>,
    ) -> Self {
        Self {
            rule,
            species,
            mixing_type: std::sync::Arc::new(std::sync::Mutex::new(Vec::new())),
        }
    }

    /// Evaluates `rule` against the current state and base factors.
    ///
    /// # Errors
    /// Propagates the rule's error or a wrong vector length.
    pub fn apply(
        &self,
        state: &State,
        ln_p: &[f64],
        eps_nuc: &[f64],
        eps_cats: &[f64],
        base_factor: &[f64],
    ) -> Result<Vec<f64>, String> {
        let mix = self
            .mixing_type
            .lock()
            .map_err(|_| "mesh_delta_factor slot: poisoned lock".to_owned())?
            .clone();
        let view = OtherMeshDeltaFactorView {
            state,
            species: &self.species,
            mixing_type: &mix,
            ln_p,
            eps_nuc,
            eps_cats,
            base_factor,
        };
        let out = (self.rule)(&view)?;
        if out.len() != base_factor.len() {
            return Err(format!(
                "other_mesh_delta_coeff_factor returned {} values for {} cells",
                out.len(),
                base_factor.len()
            ));
        }
        Ok(out)
    }
}

/// What an [`OtherAdjustMdotRule`] sees: MESA's `other_adjust_mdot` inputs
/// (`star/other/mod_other_adjust_mdot.f90`), in CGS units except
/// `photosphere_r_rsun` (`Rsun`).
#[derive(Debug, Clone, Copy)]
pub struct OtherAdjustMdotView<'a> {
    /// Total stellar mass `s% mstar` (`g`).
    pub mstar_g: f64,
    /// Photospheric radius `s% photosphere_r` (`Rsun`).
    pub photosphere_r_rsun: f64,
    /// Surface gravitational constant `s% cgrav(1)` (`cm^3 g^-1 s^-2`).
    pub cgrav: f64,
    /// Current `s% mstar_dot` before adjustment (`g s^-1`).
    pub mstar_dot: f64,
    /// Current `s% accreted_material_j` before adjustment (`cm^2 s^-1`).
    pub accreted_material_j: f64,
    /// Phantom lifetime marker for future state references.
    pub state: &'a State,
}

/// Output of [`OtherAdjustMdotRule`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct OtherAdjustMdotOut {
    /// Adjusted `s% mstar_dot` (`g s^-1`).
    pub mstar_dot: f64,
    /// Adjusted `s% accreted_material_j` (`cm^2 s^-1`).
    pub accreted_material_j: f64,
}

/// MESA's `other_adjust_mdot` hook (`star/private/evolve.f90`,
/// `star/other/mod_other_adjust_mdot.f90`).
pub type OtherAdjustMdotRule = std::sync::Arc<
    dyn Fn(&OtherAdjustMdotView<'_>) -> Result<OtherAdjustMdotOut, String>
        + Send
        + Sync,
>;

/// What an [`OtherWindRule`] sees: MESA's `other_wind` surface inputs
/// (`star/private/winds.f90:319`), in CGS units.
#[derive(Debug, Clone, Copy)]
pub struct OtherWindView<'a> {
    /// Stellar surface and core values for wind evaluation.
    pub star: &'a crate::winds::WindStarInputs,
}

/// MESA's `other_wind` hook returning `w` in `Msun yr^-1` (`>= 0.0`), or
/// `Ok(None)` when the hook declines to supply a wind rate.
pub type OtherWindRule = std::sync::Arc<
    dyn Fn(&OtherWindView<'_>) -> Result<Option<f64>, String> + Send + Sync,
>;

/// Evaluates `rule` on `star` and checks that any returned mass-loss rate
/// (`Msun yr^-1`) is finite and non-negative.
///
/// # Errors
/// The rule's own error, or a returned rate that is non-finite or negative.
pub fn check_other_wind(
    rule: &OtherWindRule,
    star: &crate::winds::WindStarInputs,
) -> Result<Option<f64>, String> {
    let Some(w) = rule(&OtherWindView { star })? else {
        return Ok(None);
    };
    if !(w.is_finite() && w >= 0.0) {
        return Err(format!(
            "other_wind gave mass-loss rate {w:e} Msun/yr: \
             it must be finite and non-negative"
        ));
    }
    Ok(Some(w))
}

/// What an [`OtherTorqueRule`] sees: MESA's `other_torque` inputs on the
/// state entering `do_solve_omega_mix` (`solve_omega_mix.f90:82-89`).
#[derive(Debug, Clone, Copy)]
pub struct OtherTorqueView<'a> {
    /// Current state (surface first).
    pub state: &'a State,
    /// Angular velocity `omega` per face (`rad s^-1`).
    pub omega: &'a [f64],
    /// Specific moment of inertia `i_rot` per face (`cm^2`).
    pub i_rot: &'a [f64],
    /// Specific angular momentum `j_rot` per face (`cm^2 s^-1`).
    pub j_rot: &'a [f64],
    /// Face mass `dm_bar` per face (`g`).
    pub dm_bar: &'a [f64],
    /// Duration of the angular-momentum transport call (`s`).
    pub dt_total: f64,
    /// Current mass-change rate `mstar_dot` (`g s^-1`; negative for loss,
    /// positive for accretion).
    pub mstar_dot: f64,
    /// Surface-averaged angular velocity `omega_avg_surf` (`rad s^-1`,
    /// `set_surf_avg_rotation_info`).
    pub omega_avg_surf: f64,
    /// Surface-averaged rotational velocity `v_rot_avg_surf` (`cm s^-1`,
    /// `set_surf_avg_rotation_info`).
    pub v_rot_avg_surf: f64,
    /// Photospheric radius `r_phot` (`cm`).
    pub r_phot_cm: f64,
}

/// MESA's `other_torque` hook, writing specific torque `extra_jdot`
/// (`cm^2 s^-2`, surface first, zero-initialized before call).
pub type OtherTorqueRule = std::sync::Arc<
    dyn Fn(&OtherTorqueView<'_>, &mut [f64]) -> Result<(), String>
        + Send
        + Sync,
>;

/// Cloneable, `Debug`-printable wrapper around [`OtherTorqueRule`].
#[derive(Clone)]
pub struct OtherTorqueSlot(pub OtherTorqueRule);

impl std::fmt::Debug for OtherTorqueSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherTorqueRule")
    }
}

/// Evaluates `rule` on `view` into a zero-initialized `extra_jdot` buffer
/// (`cm^2 s^-2`) and checks that every entry is finite.
///
/// # Errors
/// The rule's own error, or a non-finite `extra_jdot` value naming the face.
pub fn check_other_torque(
    rule: &OtherTorqueRule,
    view: &OtherTorqueView<'_>,
) -> Result<Vec<f64>, String> {
    let nz = view.omega.len();
    let mut extra_jdot = vec![0.0; nz];
    rule(view, &mut extra_jdot)?;
    if let Some((k, v)) =
        extra_jdot.iter().enumerate().find(|(_, v)| !v.is_finite())
    {
        return Err(format!(
            "other_torque gave non-finite extra_jdot {v:e} cm^2/s^2 \
             at face {k} (surface first)"
        ));
    }
    Ok(extra_jdot)
}

/// What an [`OtherTimestepRule`] sees: MESA's `other_timestep_limit` inputs.
#[derive(Debug, Clone, Copy)]
pub struct OtherTimestepView<'a> {
    /// Trial or accepted state (surface first).
    pub state: &'a State,
    /// Species table matching `state.x`.
    pub species: &'a Species,
    /// Start-of-step `ln T` per cell (length `nz`, matching `s% lnT_start`).
    pub ln_t_start: &'a [f64],
    /// Current step duration (`s`).
    pub dt: f64,
    /// Proposed next step duration (`s`).
    pub dt_next: f64,
    /// Cumulative retries already taken in the run (`s% num_retries`).
    pub num_retries: u64,
    /// Current mass-loss/gain rate `s% mstar_dot` (`g s^-1`).
    pub mdot: f64,
    /// Previous step mass-loss/gain rate `s% mstar_dot_old` (`g s^-1`).
    pub mdot_old: f64,
    /// Rotation solver substeps on this step (`s% num_rotation_solver_steps`).
    pub num_rotation_solver_steps: u64,
    /// Whether hard-limit retries are suppressed (`skip_hard_limit`).
    pub skip_hard_limit: bool,
    /// Surface-averaged rotational velocity `v_rot_avg_surf` (`cm s^-1`), when
    /// rotation is active.
    pub v_rot_avg_surf: Option<f64>,
}

/// Outcome of MESA's `other_timestep_limit` hook with forced-retry support.
#[derive(Debug, Clone, PartialEq)]
pub enum OtherTimestepDecision {
    /// Keep going with no extra timestep cap.
    KeepGoing,
    /// Cap the next timestep to `cap_s` (`s`, finite and positive).
    Cap(f64),
    /// Force a retry of the current step with a smaller timestep.
    Retry(String),
}

/// MESA's `other_timestep_limit` hook returning an optional cap (`s`, finite
/// and positive) on the next timestep.
pub type OtherTimestepRule = std::sync::Arc<
    dyn Fn(&OtherTimestepView<'_>) -> Result<Option<f64>, String> + Send + Sync,
>;

/// Full `other_timestep_limit` hook returning an [`OtherTimestepDecision`],
/// supporting both timestep caps and forced retries.
pub type OtherTimestepFullRule = std::sync::Arc<
    dyn Fn(&OtherTimestepView<'_>) -> Result<OtherTimestepDecision, String>
        + Send
        + Sync,
>;

/// What an [`OtherMeshRule`] sees: MESA's `other_mesh_functions` inputs.
#[derive(Debug, Clone, Copy)]
pub struct OtherMeshView<'a> {
    /// State to evaluate custom mesh spacing functions on (surface first).
    pub state: &'a State,
    /// Species table matching `state.x`.
    pub species: &'a Species,
    /// Radiative temperature gradient `gradr` per face (surface first, `nz`).
    pub gradr: &'a [f64],
    /// Adiabatic temperature gradient `grada` per cell (surface first, `nz`).
    pub grada: &'a [f64],
}

/// MESA's `other_mesh_functions` hook, adding custom spacing gradients to
/// the caller's per-cell buffer (surface first).
pub type OtherMeshRule = std::sync::Arc<
    dyn Fn(&OtherMeshView<'_>, &mut [f64]) -> Result<(), String> + Send + Sync,
>;

/// What an [`OtherKapRule`] sees: MESA's `other_kap` inputs at cell `k`.
#[derive(Debug, Clone, Copy)]
pub struct OtherKapView {
    /// Cell index (0-based from surface).
    pub k: usize,
    /// Whether cell-velocity hydrodynamics (`u_flag`) is active.
    pub u_flag: bool,
    /// Cell velocity at the start of the step (`cm s^-1`).
    pub u: f64,
    /// Gravitational constant at cell `k` (`cm^3 g^-1 s^-2`).
    pub cgrav: f64,
    /// Enclosed mass at outer face `k` (`g`).
    pub m: f64,
    /// Outer radius of cell `k` at the start of the step (`cm`).
    pub r: f64,
    /// Cell hydrogen mass fraction `X(h1)`.
    pub x_h1: f64,
}

/// Optional opacity override `(kap, dln_kap_dln_rho, dln_kap_dln_t)` from
/// MESA's `other_kap` (`kap` in `cm^2 g^-1`); `None` keeps the table opacity.
pub type OtherKapRule = std::sync::Arc<
    dyn Fn(&OtherKapView) -> Option<(f64, f64, f64)> + Send + Sync,
>;

/// Cloneable/Debug wrapper around [`OtherKapRule`].
#[derive(Clone)]
pub struct OtherKapSlot(pub OtherKapRule);

impl std::fmt::Debug for OtherKapSlot {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str("OtherKapSlot")
    }
}

/// A case's hook set.
pub trait StarHooks {
    /// What the case's extras do.
    fn declaration(&self) -> &Declaration;

    /// What `s% termination_code` this hook sets when it returns
    /// [`StepAction::Terminate`]. Defaults to
    /// [`HookTerminationCode::FromMessage`].
    fn termination_code(&self) -> HookTerminationCode {
        HookTerminationCode::FromMessage
    }

    /// The model a case's `extras_controls` builds before the run loads
    /// its starting model (`star/job/run_star_support.f90`, where
    /// `extras_controls` runs before the star job loads
    /// `load_model_filename`), with `cfg` the case's settings and
    /// `overrides` the star job's changes to the loaded model; `None`
    /// (the default) when the case builds none and the file is read. The
    /// run goes on from the returned model exactly as from one read from
    /// the file ([`crate::model_build::BuiltModel::into_loaded`]).
    ///
    /// # Errors
    /// When the model cannot be built.
    fn start_model(
        &mut self,
        cfg: &crate::recipe::StarConfig,
        overrides: &crate::init_mod::StartOverrides,
    ) -> Result<Option<crate::init_mod::LoadedModel>, String> {
        let _ = (cfg, overrides);
        Ok(None)
    }

    /// Whether [`Self::start_model`] builds the starting model, so the
    /// file it replaces need not exist before the run.
    fn builds_start_model(&self) -> bool {
        false
    }

    /// Whether [`Self::startup`] needs network category burning powers on the
    /// starting model (default `false`, avoiding an extra startup evaluation
    /// for runs that do not read them).
    fn wants_startup_net(&self) -> bool {
        false
    }

    /// Whether [`Self::after_evolve`] needs [`EndDiags::csound`] populated
    /// (`false` by default, so other runs pay zero extra evaluation cost).
    fn wants_csound(&self) -> bool {
        false
    }

    /// Optional namelist overrides applied before intake classification and
    /// recorded in `intake.txt` with their provenance (empty by default).
    fn control_overrides(&self) -> Vec<ControlOverride> {
        Vec::new()
    }

    /// Whether [`Self::finish_step`] needs [`FinishView::gyre_aux`] computed
    /// for `model_number` (`false` by default, so non-GYRE stars and unsampled
    /// steps pay zero overhead).
    fn wants_gyre_step(&self, model_number: u64) -> bool {
        let _ = model_number;
        false
    }

    /// Optional runtime toggle for element diffusion evaluated on the
    /// starting model right after [`Self::startup`] (`Ok(None)` leaves the
    /// inlist setting unchanged).
    ///
    /// # Errors
    /// When the toggle cannot be evaluated from the starting view.
    fn startup_diffusion_enabled(
        &mut self,
        _view: &StartView<'_>,
    ) -> Result<Option<bool>, String> {
        Ok(None)
    }

    /// MESA's `extras_startup`, once before the first step, on the model
    /// the run starts from (`run_star_support.f90:478-480`, after the
    /// model is loaded and the star-job changes are made).
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn startup(&mut self, view: &StartView<'_>) -> Result<(), String> {
        let _ = view;
        Ok(())
    }

    /// MESA's `extras_after_evolve`, once after the evolution loop
    /// however the run stopped (`run_star_support.f90:880-881`); not
    /// called when the run ends with an error.
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let _ = view;
        Ok(None)
    }

    /// Extra history columns appended after [`crate::run::history_columns`]
    /// on each accepted step, mirroring MESA's
    /// `data_for_extra_history_columns`. Empty by default so runs without
    /// custom columns emit none.
    fn extra_history_columns(&self) -> Vec<(&'static str, f64)> {
        Vec::new()
    }

    /// The rule for MESA's `other_alpha_mlt`, asked once before the first
    /// step; `None` when the case's extras do not point it (declared in
    /// [`Declaration::other_hooks`]).
    fn alpha_mlt(&self) -> Option<AlphaRule> {
        None
    }

    /// Optional custom overshoot profile callback
    /// (`other_overshooting_scheme`), used when an overshoot set has
    /// `overshoot_scheme = 'other'`.
    fn other_overshooting_scheme(&self) -> Option<OtherOvershootRule> {
        None
    }

    /// Optional per-face `adjust_mlt_gradT_fraction` callback
    /// (`other_adjust_mlt_gradT_fraction`), evaluated after mixing and read
    /// by the temperature-gradient row.
    fn other_adjust_mlt_gradt_fraction(
        &self,
    ) -> Option<OtherGradTFractionRule> {
        None
    }

    /// Optional per-cell `mesh_delta_coeff_factor` callback
    /// (`use_other_mesh_delta_coeff_factor`), applied in remesh planning.
    fn other_mesh_delta_coeff_factor(
        &self,
    ) -> Option<OtherMeshDeltaFactorRule> {
        None
    }

    /// The rule for MESA's `other_wind` (`winds.f90:319`), returning mass-loss
    /// rate in `Msun yr^-1`; `None` when the case's extras do not point it.
    fn other_wind(&self) -> Option<OtherWindRule> {
        None
    }

    /// The rule for MESA's `other_adjust_mdot`
    /// (`star/other/mod_other_adjust_mdot.f90`), adjusting `mstar_dot` and
    /// `accreted_material_j`; `None` when the case's extras do not point it.
    fn other_adjust_mdot(&self) -> Option<OtherAdjustMdotRule> {
        None
    }

    /// The rule for MESA's `other_torque` (`solve_omega_mix.f90:82-89`),
    /// writing specific torque `extra_jdot` in `cm^2 s^-2`; `None` when the
    /// case's extras do not point it.
    fn other_torque(&self) -> Option<OtherTorqueRule> {
        None
    }

    /// The rule for MESA's `other_kap`, invoked on the surface cell under
    /// `u_flag`; `None` keeps the table opacity.
    fn other_kap(&self) -> Option<OtherKapRule> {
        None
    }

    /// The rule for MESA's `other_timestep_limit`, returning an optional next
    /// timestep cap (`s`); `None` when the case's extras do not point it.
    fn other_timestep_limit(&self) -> Option<OtherTimestepRule> {
        None
    }

    /// Full `other_timestep_limit` callback supporting forced retries
    /// ([`OtherTimestepDecision::Retry`]). Defaults to wrapping
    /// [`Self::other_timestep_limit`] when present.
    fn other_timestep_limit_full(&self) -> Option<OtherTimestepFullRule> {
        let r = self.other_timestep_limit()?;
        Some(std::sync::Arc::new(move |view| match r(view)? {
            Some(cap) => Ok(OtherTimestepDecision::Cap(cap)),
            None => Ok(OtherTimestepDecision::KeepGoing),
        }))
    }

    /// Whether the case's `other_screening` disables plasma screening
    /// (`screen = 1`, zero derivatives).
    fn disable_screening(&self) -> bool {
        false
    }

    /// Optional constant `(ln P, ln T)` outer boundary installed for
    /// `use_other_surface_PT` (called after [`Self::start_model`]).
    fn other_surface_pt(&self) -> Option<(f64, f64)> {
        None
    }

    /// Extra Fortran `&namelist` groups (lower-case, without `&`) outside
    /// MESA's standard groups that this hook set reads from companion `inlist*`
    /// files in the case directory.
    fn extra_namelists(&self) -> &'static [&'static str] {
        &[]
    }

    /// Optional per-species multiplicative opacity factors
    /// (`set_op_mono_factors`, length `species.n()`).
    ///
    /// # Errors
    /// When a required species is missing or a factor is invalid.
    fn op_mono_factors(
        &self,
        species: &Species,
    ) -> Result<Option<Vec<f64>>, String> {
        let _ = species;
        Ok(None)
    }

    /// The rule for MESA's `other_mesh_functions`; `None` when the case's
    /// extras do not point it.
    fn other_mesh_functions(&self) -> Option<OtherMeshRule> {
        None
    }

    /// The rule for MESA's `other_cgrav`, asked once before the first
    /// step ([`crate::cgrav`]); `None` when the case's extras do not point
    /// it (declared in [`Declaration::other_hooks`]).
    fn cgrav(&self) -> Option<crate::cgrav::CgravRule> {
        None
    }

    /// Optional binary Roche tidal deformation slot
    /// ([`crate::rotation::TidalSlot`]); `None` for single stars.
    fn tidal_deformation(&self) -> Option<crate::rotation::TidalSlot> {
        None
    }

    /// MESA's `extras_check_model`, on each accepted step when no built-in
    /// stop condition has ended the run (`run_star_support.f90:211-212`).
    /// Upstream calls it on every converged try, before the timestep
    /// limits judge the try; here it sees only accepted steps, since the
    /// engine's tries are not MESA's. That is enough for a hook that only
    /// stops the run; the redo branch of a case's `extras_check_model` is
    /// [`Self::check_try`], and a retry is refused
    /// ([`Declaration::redo_or_retry`]).
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let _ = view;
        Ok(StepAction::Continue)
    }

    /// Whether this hook overrides [`Self::adjust_try`].
    fn has_adjust_try(&self) -> bool {
        false
    }

    /// Adjusts the restored start state before each try of a step, matching
    /// MESA's `adjust_model` inside `step_loop` (`relax.f90:4066-4086`).
    ///
    /// Returns `true` when `state` was modified.
    ///
    /// # Errors
    /// Returns an error message to abort the run.
    fn adjust_try(
        &mut self,
        _state: &mut spyres_next_engine::state::State,
        _dt_s: f64,
        _next_model: u64,
    ) -> Result<bool, String> {
        Ok(false)
    }

    /// Whether [`Self::check_try`] can ask for a redo; `false` (the
    /// default) lets the run skip the per-try call.
    fn redoes(&self) -> bool {
        false
    }

    /// The redo branch of MESA's `extras_check_model`, on each try the
    /// engine would accept, after the built-in stop conditions have let it
    /// through (`run_star_support.f90:210-226`). Called only when
    /// [`Self::redoes`] is true.
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn check_try(&mut self, view: &TryView<'_>) -> Result<TryAction, String> {
        let _ = view;
        Ok(TryAction::Keep)
    }

    /// MESA's `extras_finish_step`, after each accepted step, after the
    /// built-in stop conditions and [`Self::check_model`]. `stopping` is
    /// true when one of those has already ended the run: upstream still
    /// calls the hook once and keeps the stop
    /// (`run_star_support.f90:733-737`).
    ///
    /// # Errors
    /// A hook that meets a branch it does not reproduce returns an error
    /// rather than carrying on.
    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        stopping: bool,
    ) -> Result<StepAction, String> {
        let _ = (view, stopping);
        Ok(StepAction::Continue)
    }

    /// A change to the accepted state before the next step, asked after
    /// [`Self::finish_step`] on a step that did not stop the run. Case
    /// extras have none; the relax operations ([`crate::relax`]) set the
    /// rotation or cap the next step here, as MESA's relax `check_model`
    /// does on the model it accepts (`relax.f90:1309-1371`).
    ///
    /// # Errors
    /// As [`Self::finish_step`].
    fn edit_step(&mut self, view: &FinishView<'_>) -> Result<StepEdit, String> {
        let _ = view;
        Ok(StepEdit::default())
    }

    /// Whether [`Self::edit_step`] may change the run's live values
    /// ([`StepEdit::t_tau_relation`]), so the run must hold them; `false`
    /// (the default) for a hook that never does.
    fn sets_live(&self) -> bool {
        false
    }

    /// Star-library rotation call names matched by static scanning of
    /// `src/run_star_extras.f90` that are guarded off in the current part
    /// of a multi-part test (so intake does not treat them as active
    /// rotation triggers).
    fn inactive_extras_calls(&self) -> &'static [&'static str] {
        &[]
    }

    /// Whether [`Self::start_step_edit`] may modify the state before a step
    /// begins (MESA's `extras_start_step`); `false` (the default) skips
    /// start-of-step opacity evaluation and snapshotting.
    fn edits_start_step(&self) -> bool {
        false
    }

    /// Optional state mutation applied before the step begins (MESA's
    /// `extras_start_step`). Only called when [`Self::edits_start_step`] is
    /// `true`.
    ///
    /// # Errors
    /// Returns an error message when computing the edit fails.
    fn start_step_edit(
        &mut self,
        view: &StartStepView<'_>,
    ) -> Result<StartStepEdit, String> {
        let _ = view;
        Ok(StartStepEdit::default())
    }

    /// Optional external linear pulsation analysis replacing `LINA` on a fresh
    /// `RSP` model (`other_rsp_linear_analysis`).
    ///
    /// Returns `Ok(None)` (the default) to run the built-in `LINA` solver, or
    /// `Ok(Some((v_cm_s, period_sec)))` to install the returned surface-first
    /// velocity profile (`len == req.nz`) and linear period (`s`).
    ///
    /// # Errors
    /// Returns an error message when the external analysis fails.
    fn rsp_linear_analysis(
        &mut self,
        req: &RspLinearAnalysisRequest<'_>,
    ) -> Result<Option<(Vec<f64>, f64)>, String> {
        let _ = req;
        Ok(None)
    }

    /// Whether [`Self::rsp_linear_analysis`] replaces the built-in `LINA`
    /// solver, so the runner should export pulsation data before invoking it.
    fn uses_rsp_linear_analysis(&self) -> bool {
        false
    }

    /// Optional end-of-run RSP period/energy verdict text for `stdout` and
    /// `run.txt`, evaluated by the case's extras (`extras_finish_step`).
    ///
    /// `period_days` is the final pulsation period in days,
    /// `target_period_days` is the optional target period in days (from
    /// `x_ctrl(1)`), and `rel_run_e_err` is the cumulative relative energy
    /// error. Returns `None` (the default) when the hook does not judge an
    /// RSP run.
    fn rsp_verdict(
        &self,
        period_days: f64,
        target_period_days: Option<f64>,
        rel_run_e_err: f64,
    ) -> Option<String> {
        let _ = (period_days, target_period_days, rel_run_e_err);
        None
    }

    /// Optional custom `RSP` envelope builder (`use_other_rsp_build_model`).
    ///
    /// `build_one(teff, lum_lsun)` builds a single static `RSP` envelope and
    /// runs `LINA`, returning `(period_sec, growth_rate)` of mode 0.
    /// Returning `Ok(Some(lines))` emits `lines` to `stdout` and `run.txt`
    /// and ends the run before time evolution (matching MESA `ierr = -1`).
    ///
    /// # Errors
    /// Propagates errors from the hook's custom build scan or I/O.
    fn rsp_build_model(
        &mut self,
        case_dir: Option<&std::path::Path>,
        out_dir: &std::path::Path,
        build_one: &mut dyn FnMut(f64, f64) -> Result<(f64, f64), String>,
    ) -> Result<Option<Vec<String>>, String> {
        let _ = (case_dir, out_dir, build_one);
        Ok(None)
    }

    /// Additional deterministic text files `(relative_path, contents)` to
    /// write under the run's output directory at end-of-run (for example
    /// per-call GYRE mode tables). Empty by default.
    fn extra_output_files(&self) -> Vec<(String, String)> {
        Vec::new()
    }
}

/// Inputs handed to [`StarHooks::rsp_linear_analysis`] when a case supplies
/// its own linear pulsation analysis in place of the built-in `LINA` solver.
#[derive(Debug, Clone, Copy)]
pub struct RspLinearAnalysisRequest<'a> {
    /// Directory containing the case's inlists and auxiliary inputs (such as
    /// `gyre.in`).
    pub case_dir: Option<&'a std::path::Path>,
    /// Output directory where analysis diagnostics may be written.
    pub out_dir: &'a std::path::Path,
    /// Total envelope zone count `nz` (velocity vector length).
    pub nz: usize,
    /// Global pulsation data `[M, R_phot, L]` in cgs units.
    pub global_data: &'a [f64],
    /// Exported point rows in center-to-surface order (`point_data[j][c]`).
    pub point_data: &'a [Vec<f64>],
    /// Pulsation data schema identifier (`101` or `120`).
    pub schema: i32,
    /// Zero-based mode index selecting `period_lin`
    /// (`RSP_mode_for_setting_PERIODLIN`).
    pub mode_for_setting_periodlin: usize,
}

/// Runtime switch of hydrodynamics, outer boundary, AMR, MLT, and step-limit
/// controls between steps (used when a case hook toggles between hydrostatic
/// and cell-velocity Riemann modes or updates per-step limits).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct HydroModeEdit {
    /// Sets `u_flag` (and clears `vel` when turning `u_flag` on).
    pub u_flag: Option<bool>,
    /// Sets `v_flag` (and clears `u` when turning `v_flag` on).
    pub v_flag: Option<bool>,
    /// Sets `use_momentum_outer_bc`.
    pub momentum_outer_bc: Option<bool>,
    /// Sets `fixed_vsurf` (`Some(Some(v_cm_s))` enables fixed-vsurf BC,
    /// `Some(None)` clears it).
    pub fixed_vsurf: Option<Option<f64>>,
    /// Sets `use_dprad_dm_form_of_T_gradient_eqn`.
    pub dprad_form: Option<bool>,
    /// Sets `use_split_merge_amr`.
    pub use_split_merge_amr: Option<bool>,
    /// Sets `split_merge_amr_dq_min`.
    pub split_merge_amr_dq_min: Option<f64>,
    /// Sets `MLT_option` (`Some(opt)` switches it).
    pub mlt_option: Option<crate::mlt::MltOption>,
    /// Sets `max_timestep` (`s`; `> 0` caps every step).
    pub max_timestep: Option<f64>,
    /// Sets `max_years_for_timestep`.
    pub max_years_for_timestep: Option<f64>,
    /// Sets `(delta_lgL_nuc_limit, delta_lgL_nuc_hard_limit)`.
    pub lg_lnuc_limits: Option<(f64, f64)>,
    /// Sets `(delta_lgL_power_photo_limit, delta_lgL_power_photo_hard_limit)`.
    pub lg_lphoto_limits: Option<(f64, f64)>,
    /// Sets `delta_lgRho_cntr_hard_limit`.
    pub lg_rho_cntr_hard_limit: Option<f64>,
}

/// What [`StarHooks::edit_step`] changes before the next step.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepEdit {
    /// The accepted state to carry on from, replacing the engine's (same
    /// cells and species; put in by the engine's snapshot and restore).
    pub state: Option<State>,
    /// A cap on the next step (s).
    pub max_dt: Option<f64>,
    /// An external mass-change rate (`Msun yr^-1`, positive for accretion,
    /// negative for loss; `0.0` clears it), applied via
    /// `Engine::set_mass_rate` without triggering a state restore.
    pub mass_change_msun_yr: Option<f64>,
    /// New values of the run's [`crate::irradiation::LiveControls`] for
    /// the next step (a relax's `check_model` changing `tau_factor` or the
    /// irradiation); refused in a run without them.
    pub live: Option<crate::irradiation::LiveValues>,
    /// A new `T(tau)` relation of the `T_tau` boundary for the next step,
    /// as a case's `extras_check_model` sets `s% atm_T_tau_relation`;
    /// applied after [`Self::live`] and needs [`StarHooks::sets_live`].
    pub t_tau_relation: Option<crate::surface::TTauRelation>,
    /// A new opacity choice of the `T_tau` boundary for the next step, as a
    /// case's `extras_check_model` sets `s% atm_T_tau_opacity`; as
    /// [`Self::t_tau_relation`].
    pub t_tau_opacity: Option<crate::surface::TTauOpacity>,
    /// Enables or disables element diffusion for the next step without
    /// changing component snapshot layout (`Some(false)` skips
    /// `diffuse_step`; `Some(true)` re-enables it).
    pub diffusion_enabled: Option<bool>,
    /// Requests MESA's `do_relax_to_star_cut` keeping cells `k..nz`
    /// (`star/private/remove_shells.f90:1156-1404`).
    pub star_cut_k: Option<usize>,
    /// Optional per-call `(do_jrot, do_entropy, turn_off_energy_sources_and_sinks)`
    /// override for [`Self::star_cut_k`], matching the arguments of
    /// `star_relax_to_star_cut` (`star/private/remove_shells.f90:1156-1157`).
    pub star_cut_flags: Option<(bool, bool, bool)>,
    /// Optional runtime hydrodynamics / boundary / AMR / step-limit switch.
    pub hydro_mode: Option<HydroModeEdit>,
}

impl StepEdit {
    /// Whether the edit changes nothing.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.state.is_none()
            && self.max_dt.is_none()
            && self.mass_change_msun_yr.is_none()
            && self.live.is_none()
            && self.t_tau_relation.is_none()
            && self.t_tau_opacity.is_none()
            && self.diffusion_enabled.is_none()
            && self.star_cut_k.is_none()
            && self.star_cut_flags.is_none()
            && self.hydro_mode.is_none()
    }
}

/// Inputs handed to [`StarHooks::start_step_edit`] at the start of a step
/// (MESA's `extras_start_step`).
#[derive(Debug, Clone, Copy)]
pub struct StartStepView<'a> {
    /// Current model state before the step.
    pub state: &'a State,
    /// Network species table.
    pub species: &'a Species,
    /// Next step size `dt` (`s`).
    pub dt: f64,
    /// Previous accepted step's size `dt` (`s`, MESA's `s% dt` when
    /// `extras_start_step` runs at `run_star_support.f90:194` before
    /// `prepare_for_new_step`). On step 1 this is `start.dt`.
    pub prev_dt: f64,
    /// Opacity of the innermost cell (`cm^2 g^-1`, MESA's `s% opacity(s% nz)`).
    pub kap_base: f64,
}

/// What [`StarHooks::start_step_edit`] changes before the step begins.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct StartStepEdit {
    /// Updated inner-boundary mass `inner.m` (`g`); must be finite and `> 0`.
    pub inner_m: Option<f64>,
    /// When `true` and `inner_m` is set, hold total star mass
    /// `mstar = inner.m + sum(dm)` constant by rescaling envelope cell masses
    /// to `xmstar = mstar - inner_m` (preserving `q`, matching
    /// `s% xmstar = s% mstar - s% M_center`).
    pub keep_mstar: bool,
    /// Updated inner-boundary luminosity `inner.l` (`erg s^-1`); must be
    /// finite and `> 0`.
    pub inner_l: Option<f64>,
    /// Optional change to the face velocity flag (`Some(true)` enables `v_flag`
    /// with zero initial velocities if absent; `Some(false)` clears it).
    pub v_flag: Option<bool>,
}

impl StartStepEdit {
    /// Whether the edit changes nothing.
    #[must_use]
    pub const fn is_empty(&self) -> bool {
        self.inner_m.is_none()
            && self.inner_l.is_none()
            && self.v_flag.is_none()
    }
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};

    use super::{
        check_other_torque, check_other_wind, Declaration, OtherTorqueRule,
        OtherTorqueView, OtherWindRule, StarHooks, StepEdit,
    };
    use crate::winds::WindStarInputs;

    struct DefaultHooks(Declaration);

    impl StarHooks for DefaultHooks {
        fn declaration(&self) -> &Declaration {
            &self.0
        }
    }

    fn sample_star_inputs() -> WindStarInputs {
        WindStarInputs {
            l_surf: 1e38,
            m_surf: 2e33,
            r_surf: 7e10,
            t_surf: 1e4,
            cgrav_surf: crate::consts::G,
            surface_h1: 0.7,
            surface_he4: 0.28,
            z_surf: 0.02,
            center_h1: 0.5,
            center_he4: 0.48,
            prev_ledd: 1e39,
            starting_t_center: 2e7,
            dt: 1e10,
            star_mass_msun: 1.0,
            he_core_mass_msun: 0.0,
            co_core_mass_msun: 0.0,
        }
    }

    fn empty_state(nz: usize) -> State {
        State {
            dm: vec![1.0; nz],
            ln_rho: vec![0.0; nz],
            ln_t: vec![0.0; nz],
            ln_r: vec![0.0; nz],
            lum: vec![0.0; nz],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, nz),
            age: 0.0,
            dt: 1.0,
            model_number: 0,
            inner: InnerBoundary::default(),
            fields: Vec::new(),
        }
    }

    #[test]
    fn step_edit_diffusion_enabled_is_not_empty() {
        assert!(StepEdit::default().is_empty());
        let off = StepEdit {
            diffusion_enabled: Some(false),
            ..StepEdit::default()
        };
        assert!(!off.is_empty());
    }

    #[test]
    fn gradt_fraction_slot_filters_out_of_range_values() {
        let slot =
            super::OtherGradTFractionSlot::new(std::sync::Arc::new(|_| {
                Ok(vec![-1.0, 0.25, 1.0, f64::NAN])
            }));
        let view = super::OtherGradTFractionView {
            d_mix: &[0.0; 4],
            conv_vel: &[0.0; 4],
            t: &[1.0; 4],
            rho: &[1.0; 4],
            p: &[1.0; 4],
            opacity: &[1.0; 4],
            cp: &[1.0; 4],
            r: &[1.0; 4],
            m_face: &[1.0; 4],
            cgrav: &[1.0; 4],
            alpha: 1.5,
            min_d_mix: 0.0,
        };
        slot.form(&view).expect("form");
        assert_eq!(slot.get(0), None);
        assert_eq!(slot.get(1), Some(0.25));
        assert_eq!(slot.get(2), Some(1.0));
        assert_eq!(slot.get(3), None);
    }

    #[test]
    fn default_other_hooks_are_none() {
        let h = DefaultHooks(Declaration {
            extras_sha256: "",
            controls: &[],
            not_written: &[],
            redo_or_retry: &[],
            redo: &[],
            other_hooks: &[],
        });
        assert!(h.other_wind().is_none());
        assert!(h.other_torque().is_none());
        assert!(h.other_timestep_limit().is_none());
        assert!(h.other_mesh_functions().is_none());
    }

    #[test]
    fn check_other_wind_validates_non_negative_finite_rate() {
        let star = sample_star_inputs();
        let ok: OtherWindRule = Arc::new(|_| Ok(Some(1.5e-6)));
        assert_eq!(check_other_wind(&ok, &star).unwrap(), Some(1.5e-6));

        let neg: OtherWindRule = Arc::new(|_| Ok(Some(-1.0e-8)));
        assert!(check_other_wind(&neg, &star).is_err());

        let nan: OtherWindRule = Arc::new(|_| Ok(Some(f64::NAN)));
        assert!(check_other_wind(&nan, &star).is_err());
    }

    #[test]
    fn check_other_torque_validates_finite_entries() {
        let state = empty_state(3);
        let zeros = [0.0; 3];
        let ones = [1.0; 3];
        let view = OtherTorqueView {
            state: &state,
            omega: &zeros,
            i_rot: &ones,
            j_rot: &zeros,
            dm_bar: &ones,
            dt_total: 10.0,
            mstar_dot: 0.0,
            omega_avg_surf: 0.0,
            v_rot_avg_surf: 0.0,
            r_phot_cm: 1.0,
        };
        let ok: OtherTorqueRule = Arc::new(|_, out| {
            out.fill(-2.5);
            Ok(())
        });
        assert_eq!(check_other_torque(&ok, &view).unwrap(), vec![-2.5; 3]);

        let bad: OtherTorqueRule = Arc::new(|_, out| {
            out[1] = f64::INFINITY;
            Ok(())
        });
        assert!(check_other_torque(&bad, &view).is_err());
    }

    #[test]
    fn require_good_verdict_rejects_bad_and_missing_non_max_steps() {
        use super::require_good_verdict;
        assert!(require_good_verdict("rsp", "max_steps 2", None).is_ok());
        assert!(require_good_verdict("rsp", "period_limit", None).is_err());
        for bad in [
            "",
            "*** BAD *** 0.05 3.9 3.85",
            "*** BAD rel_run_E_error *** 1.0e-3",
            "bad value for max_c13: 1.0e-1, expected 2.0e-1",
            "Test failed: surf_avg_v_rot >= 1.0e5 cm/s",
            "check_pulse_atm: 0 checked, BAD",
        ] {
            assert!(
                require_good_verdict("case", "done", Some(bad)).is_err(),
                "{bad:?}"
            );
        }
        assert!(require_good_verdict(
            "rsp",
            "done",
            Some("good match for period 3.92 3.92")
        )
        .is_ok());
    }
}
