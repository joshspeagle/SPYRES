// SPDX-License-Identifier: GPL-3.0-or-later
//! The star's transport with element diffusion (`#2225`), in MESA's order
//! (`evolve.f90:632-644`): the convective mixing ([`ConvectiveMixing`])
//! forms its faces' mixing from the start state ([`ConvectiveMixing::form`],
//! MESA's mixing info at the start of the step); element diffusion
//! ([`super::star_step::diffuse`]) runs over the step with its region set by
//! those face coefficients; then the state is mixed (with the burn, by the
//! coupled composition solve) with the same faces
//! ([`ConvectiveMixing::apply`]), from the diffused composition as MESA's
//! `xa_start` (`struct_burn_mix.f90:344`). The mixing thus also mixes away
//! what diffusion leaves inside a mixed region, such as helium settled into
//! the region's innermost cell inside a convective core.
//!
//! What MESA does that this does not: it holds the mixing info fixed after
//! diffusion (`okay_to_set_mixing_info = .false.`) but solves the burn and
//! the mixing together with the structure in one Newton system, with the
//! mixing's composition terms re-evaluated in each iteration; here the
//! faces formed at the start of the step mix a composition whose structure
//! is solved afterwards. A corrector pass of the coupled composition solve
//! (same try) restarts from the step's start composition, which already
//! holds this try's diffusion, so diffusion runs once per try. Each call
//! starts its first sub-call at the length the operator proposed at the
//! end of the previous call (as a fraction of the step), not at the whole
//! step; that length is part of the component's snapshot. Without
//! diffusion every call goes to the mixing unchanged.
//!
//! With [`Diffusion::calls_per_step`] `n > 1` the diffusion runs in `n`
//! calls of `dt / n`, the convective core mixed to its mass-weighted mean
//! composition between calls ([`mix_convective_core`]), on steps whose
//! formed mixing has a convective core; a step without one makes MESA's
//! single call, bit for bit, so the setting costs nothing there (stars
//! without a core showed no gain from it). Departure from MESA
//! (`#2411`): MESA makes one call per step (`n = 1`, the default), so over
//! a step the diffusion works against the core's edge composition of the
//! step's start while the core mixes in what reaches it only afterwards.
//! On a growing hydrogen-burning core with settling (the 1.5 Msun case)
//! that one call carries most of the main-sequence age error at the case's
//! step: eight calls cut it about 4 times (2.2 times by the run's own
//! two-step estimate) at the same steps, for the cost of eight diffusion
//! calls in place of one; judged by the converged answer, not by MESA.

use std::ops::{Deref, DerefMut};
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::{Arc, Mutex};

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::dial::Fidelity;
use spyres_next_engine::error::{EngineError, SolveError};
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::{
    CarryFn, CarryXFn, Transport, TransportMode,
};
use spyres_next_engine::Component;
use spyres_next_eos::FastEos;
use spyres_next_num::{CostCounters, MathPolicy};

use super::operator::StepError;
use super::star_step::{
    diffuse_with_op_mono, DiffuseError, DiffusionCall, DiffusionSetup,
};
use crate::mixing::{ConvectiveMixing, Formed};
use crate::mlt::MixClass;
use crate::phase_separation::PhaseSeparation;

/// What diffusion needs besides the mixing.
#[derive(Debug, Clone)]
pub struct Diffusion {
    /// The case's controls.
    pub setup: DiffusionSetup,
    /// The EOS for `eta` and `free_e`.
    pub eos: Arc<FastEos>,
    /// Species mass numbers, state order.
    pub species_a: Vec<f64>,
    /// Species charge numbers, state order.
    pub species_z: Vec<f64>,
    /// `(A, Z)` of each class's representative. MESA reads only its
    /// nuclide data (`star/private/element_diffusion.f90:226-235`), so the
    /// representative need not be in the network.
    pub rep: Vec<(f64, f64)>,
    /// The calls since the last accepted step (every try), for the run's
    /// diagnostics.
    pub calls: Arc<Mutex<Vec<DiffusionCall>>>,
    /// Last accepted step's `e E / (amu g)` at `m = 0.5 Msun`, preserved
    /// across `on_accept`'s clear of `calls` for end-of-run checks.
    pub last_core_e_over_amu_g: Arc<Mutex<Option<f64>>>,
    /// Form MESA's `eps_diffusion` ([`eps_diffusion`]) after each call,
    /// for the products: set when the structure needs it
    /// ([`crate::physics::StarStructure::diffusion_heat`] not zero).
    pub form_eps: bool,
    /// Calls per step (`1`, MESA's one call, by default): with `n > 1`,
    /// `n` calls of `dt / n` with the convective core mixed between them,
    /// on steps with a convective core only (`#2411`, a departure; module
    /// docs).
    pub calls_per_step: usize,
    /// Runtime toggle (`true` by default) allowing hooks to pause or resume
    /// element diffusion without altering component snapshot layout.
    pub enabled: Arc<AtomicBool>,
    /// Shared OP mono runtime for radiative levitation (`None` when off).
    pub op_mono: Option<Arc<spyres_next_micro::OpMonoRuntime>>,
    /// Per-class `op_mono_factors` matching `rep` order (empty: all `1.0`).
    pub op_mono_class_factors: Vec<f64>,
}

/// Whether the formed mixing has a convective core: the innermost face
/// (`class[nz - 1]`, per face, `nz`) classed convective.
#[must_use]
pub fn has_convective_core(class: &[MixClass]) -> bool {
    class.len() >= 2 && class.last() == Some(&MixClass::Convective)
}

/// Mixes the convective core of `state` to its mass-weighted mean
/// composition: the cells below the innermost face, walking out from the
/// centre, that the formed mixing does not class convective (`class`,
/// per face, `nz`; MESA's `convective_mixing`). No core (the innermost
/// face not convective): nothing. Conserves each species' mass in the
/// core up to rounding (`#2411`).
pub fn mix_convective_core(state: &mut State, class: &[MixClass]) {
    let nz = state.n_zones();
    if class.len() != nz || !has_convective_core(class) {
        return;
    }
    let kb = (1..nz)
        .rev()
        .find(|&k| class[k] != MixClass::Convective)
        .unwrap_or(0);
    let mass: f64 = state.dm[kb..].iter().sum();
    for j in 0..state.x.n_species() {
        let mean = (kb..nz)
            .map(|k| state.dm[k] * state.x.get(j, k))
            .sum::<f64>()
            / mass;
        for k in kb..nz {
            state.x.set(j, k, mean);
        }
    }
}

/// MESA's `eps_diffusion` (`star/private/element_diffusion.f90:577`, with
/// `energy_start` set right before the call, `:76-80`): per cell, the
/// specific energy at the cell's density and temperature with the mass
/// fractions `before` the diffusion call less that with the state's, over
/// `dt` (erg g^-1 s^-1). Cells whose mass fractions the call left
/// unchanged give 0 without an EOS call.
///
/// # Errors
/// The EOS's failure at a cell, naming it.
pub fn eps_diffusion(
    eos: &FastEos,
    state: &State,
    before: &spyres_next_engine::state::SpeciesMajor,
    n_species: usize,
    dt: f64,
) -> Result<Vec<f64>, String> {
    let nz = state.n_zones();
    let mut out = vec![0.0; nz];
    let (mut xb, mut xa) = (vec![0.0; n_species], vec![0.0; n_species]);
    for (k, eps) in out.iter_mut().enumerate() {
        let mut same = true;
        for j in 0..n_species {
            xb[j] = before.get(j, k);
            xa[j] = state.x.get(j, k);
            same &= xb[j].to_bits() == xa[j].to_bits();
        }
        if same {
            continue;
        }
        let (ln_rho, ln_t) = (state.ln_rho[k], state.ln_t[k]);
        let e = |x: &[f64]| -> Result<f64, String> {
            let z = eos.eval_zone(ln_rho, ln_t, x, k).map_err(|e| {
                format!("EOS for eps_diffusion at cell {k}: {e}")
            })?;
            Ok(spyres_next_micro::finish_zone(&z, ln_rho, ln_t, x).0[1][0])
        };
        *eps = (e(&xb)? - e(&xa)?) / dt;
    }
    Ok(out)
}

/// Convective mixing, then element diffusion when it is on.
#[derive(Debug, Clone)]
pub struct MixingAndDiffusion {
    /// The convective mixing.
    pub mixing: ConvectiveMixing,
    /// Element diffusion (`None`: off).
    pub diffusion: Option<Diffusion>,
    /// `(age, dt)` of the try this diffusion already ran in.
    diffused: Option<(f64, f64)>,
    /// The operator's proposed first sub-call of the next call, as a
    /// fraction of the step ([`super::operator::Stepped::next`]; `None`:
    /// the whole step).
    carry: Option<f64>,
    /// [`eps_diffusion`] of this try's call (empty: not formed).
    eps: Vec<f64>,
    /// The sedimentation heating of this try's call
    /// ([`super::star_step::DiffusionCall::eps_wd_sedimentation`]).
    eps_wd: Vec<f64>,
    /// Phase separation on crystallisation, run at the premix stage
    /// (MESA's order, `evolve.f90:609-630`; `None`: off).
    pub phase_separation: Option<PhaseSeparation>,
}

impl MixingAndDiffusion {
    /// The mixing with `diffusion`.
    #[must_use]
    pub const fn new(
        mixing: ConvectiveMixing,
        diffusion: Option<Diffusion>,
    ) -> Self {
        Self {
            mixing,
            diffusion,
            diffused: None,
            carry: None,
            eps: Vec::new(),
            eps_wd: Vec::new(),
            phase_separation: None,
        }
    }

    /// With phase separation `ps` at the premix stage.
    #[must_use]
    pub fn with_phase_separation(
        mut self,
        ps: Option<PhaseSeparation>,
    ) -> Self {
        self.phase_separation = ps;
        self
    }

    /// Whether element diffusion is configured and currently enabled.
    #[must_use]
    pub fn is_diffusion_enabled(&self) -> bool {
        self.diffusion
            .as_ref()
            .is_some_and(|d| d.enabled.load(Ordering::Relaxed))
    }
}

/// Maps a diffusion failure to the engine's error classification.
///
/// Sub-call exhaustion ([`StepError::SubCalls`]), singular advance blocks
/// ([`StepError::Advance`]), and singular Burgers face solves
/// ([`StepError::Face`]) return a recoverable [`SolveError::NotConverged`]
/// so the engine retries with a shorter star step, matching MESA's retry on
/// `do_solve_diffusion` failure (`element_diffusion.f90:345-359`,
/// `diffusion.f90:395-403, 1005-1007`). Non-finite operator states and
/// setup, EOS, opacity, or normalization errors stay hard component errors.
pub(super) fn diffuse_error_to_engine(err: DiffuseError) -> EngineError {
    match err {
        DiffuseError::Operator(StepError::SubCalls(n)) => {
            EngineError::Solve(SolveError::NotConverged {
                iterations: u32::try_from(n).unwrap_or(u32::MAX),
                detail: Some(format!(
                    "element diffusion exceeded {n} accepted sub-calls"
                )),
            })
        }
        DiffuseError::Operator(StepError::Rejected(n)) => {
            EngineError::Solve(SolveError::NotConverged {
                iterations: u32::try_from(n).unwrap_or(u32::MAX),
                detail: Some(format!(
                    "element diffusion exceeded {n} rejected sub-calls"
                )),
            })
        }
        DiffuseError::Operator(StepError::Advance(e)) => {
            EngineError::Solve(SolveError::NotConverged {
                iterations: 0,
                detail: Some(format!("element diffusion advance: {}", e.0)),
            })
        }
        DiffuseError::Operator(StepError::Face(e)) => {
            EngineError::Solve(SolveError::NotConverged {
                iterations: 0,
                detail: Some(format!("element diffusion face solve: {}", e.0)),
            })
        }
        other => EngineError::Component {
            component: "star-element-diffusion",
            message: other.to_string(),
        },
    }
}

impl MixingAndDiffusion {
    /// The step's element diffusion (none when off or disabled at runtime)
    /// over `dt` of `state` (microphysics `derived`) with the faces `formed`
    /// at the step's start:
    /// [`Diffusion::calls_per_step`] calls of `dt / n`, the convective core
    /// mixed between them ([`mix_convective_core`]). Sets the products'
    /// `eps_diffusion` (the sum of the calls' own composition changes, as a
    /// rate over the step) and marks the try diffused.
    ///
    /// # Errors
    ///
    /// When a call fails.
    pub fn diffuse_step<P: MathPolicy>(
        &mut self,
        state: &mut State,
        derived: &Derived,
        formed: &Formed,
        dt: f64,
    ) -> Result<(), EngineError> {
        let Some(d) = &self.diffusion else {
            return Ok(());
        };
        if !d.enabled.load(Ordering::Relaxed) {
            self.eps.clear();
            self.eps_wd.clear();
            return Ok(());
        }
        let fail = |message: String| EngineError::Component {
            component: "star-element-diffusion",
            message,
        };
        // Without a convective core: MESA's one call and untouched path.
        let has_core = has_convective_core(&formed.class);
        let n = if has_core { d.calls_per_step.max(1) } else { 1 };
        let core_merge = has_core.then(|| {
            let nz = formed.class.len();
            let kb = (1..nz)
                .rev()
                .find(|&k| formed.class[k] != MixClass::Convective)
                .unwrap_or(0);
            let m_edge =
                self.mixing.edge.as_ref().and_then(|e| e.core_mass_mid());
            (kb, m_edge)
        });
        #[allow(clippy::cast_precision_loss)]
        let dt_call = dt / n as f64;
        let mut first = self.carry.unwrap_or(1.0);
        let mut stepped = false;
        if d.form_eps {
            self.eps.clear();
        }
        for i in 0..n {
            if i > 0 {
                // The core mixes what the last call brought to it.
                mix_convective_core(state, &formed.class);
            }
            let before = d.form_eps.then(|| state.x.clone());
            let mut call = diffuse_with_op_mono::<P>(
                &d.setup,
                state,
                derived,
                &formed.d_face,
                &formed.grad_t,
                &d.eos,
                &d.species_a,
                &d.species_z,
                &d.rep,
                dt_call,
                first,
                core_merge,
                d.op_mono.as_deref(),
                &d.op_mono_class_factors,
            )
            .map_err(diffuse_error_to_engine)?;
            // The heat of each call's own composition change, as a rate
            // over the step (the core's mixing between calls is not
            // diffusion's).
            if let Some(before) = &before {
                let e =
                    eps_diffusion(&d.eos, state, before, d.species_a.len(), dt)
                        .map_err(fail)?;
                if self.eps.is_empty() {
                    self.eps = e;
                } else {
                    for (a, b) in self.eps.iter_mut().zip(&e) {
                        *a += b;
                    }
                }
            }
            self.eps_wd = std::mem::take(&mut call.eps_wd_sedimentation);
            if let Some(s) = &call.stepped {
                first = s.next;
                stepped = true;
            }
            if let Ok(mut calls) = d.calls.lock() {
                let line = call.line();
                calls.push(call);
                let passes: usize = calls
                    .iter()
                    .filter_map(|c| c.stepped.as_ref().map(|s| s.passes))
                    .sum();
                let wall: f64 = calls.iter().map(|c| c.wall_s).sum();
                crate::diag::set(
                    "diffusion",
                    format!(
                        "{} calls this step, {passes} passes, {:.2} ms; last: {line}",
                        calls.len(),
                        wall * 1e3
                    ),
                );
            }
        }
        self.diffused = Some((state.age, dt));
        if stepped {
            self.carry = Some(first);
        }
        Ok(())
    }
}

impl Deref for MixingAndDiffusion {
    type Target = ConvectiveMixing;

    fn deref(&self) -> &ConvectiveMixing {
        &self.mixing
    }
}

impl DerefMut for MixingAndDiffusion {
    fn deref_mut(&mut self) -> &mut ConvectiveMixing {
        &mut self.mixing
    }
}

impl Component for MixingAndDiffusion {
    fn name(&self) -> &'static str {
        if self.diffusion.is_some() {
            "star-mixing-and-diffusion"
        } else {
            self.mixing.name()
        }
    }

    fn max_fidelity(&self) -> Fidelity {
        self.mixing.max_fidelity()
    }

    fn error_sources(&self) -> &'static [ErrorSource] {
        self.mixing.error_sources()
    }

    fn on_accept(&mut self, accepted: &State) {
        self.mixing.on_accept(accepted);
        self.diffused = None;
        self.eps.clear();
        if let Some(ps) = &mut self.phase_separation {
            ps.accept();
        }
        if let Some(d) = &self.diffusion {
            if let Ok(mut c) = d.calls.lock() {
                if let Some(val) =
                    c.iter().rev().find_map(|call| call.core_e_over_amu_g)
                {
                    if let Ok(mut last) = d.last_core_e_over_amu_g.lock() {
                        *last = Some(val);
                    }
                }
                c.clear();
            }
        }
    }

    fn on_remesh(&mut self) {
        self.mixing.on_remesh();
        self.mixing.no_mixing_faces.clear();
        self.diffused = None;
        self.eps.clear();
    }

    fn on_reject(&mut self) {
        self.mixing.on_reject();
        self.diffused = None;
        self.eps.clear();
        if let Some(ps) = &mut self.phase_separation {
            ps.reject();
        }
    }

    /// The mixing's snapshot; with diffusion on, the carried first
    /// sub-call (NaN: none) in front of it; with phase separation on, the
    /// accepted crystal core's boundary mass in front of those.
    fn snapshot(&self) -> Vec<f64> {
        let mixing = self.mixing.snapshot();
        if self.diffusion.is_none() && self.phase_separation.is_none() {
            return mixing;
        }
        let mut v = Vec::with_capacity(mixing.len() + 2);
        if let Some(ps) = &self.phase_separation {
            v.push(ps.boundary_accepted);
        }
        if self.diffusion.is_some() {
            v.push(self.carry.unwrap_or(f64::NAN));
        }
        v.extend(mixing);
        v
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        let mut data = data;
        if let Some(ps) = &mut self.phase_separation {
            let (&b, rest) = data
                .split_first()
                .ok_or("phase separation: the snapshot has no boundary mass")?;
            ps.restore(b);
            data = rest;
        }
        if self.diffusion.is_none() {
            return self.mixing.restore(data);
        }
        let (&c, rest) = data
            .split_first()
            .ok_or("diffusion: the snapshot has no carried sub-call")?;
        self.carry = (!c.is_nan()).then_some(c);
        self.mixing.restore(rest)
    }
}

impl<P: MathPolicy> RowContributor<P> for MixingAndDiffusion {
    type Scratch = ();
}

impl<P: MathPolicy> Transport<P> for MixingAndDiffusion {
    fn mode(&self) -> TransportMode {
        <ConvectiveMixing as Transport<P>>::mode(&self.mixing)
    }

    fn premix(
        &mut self,
        state: &mut State,
        derived: &Derived,
        dt: f64,
        _work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        self.mixing.premix::<P>(state, derived, dt)?;
        let Some(ps) = &mut self.phase_separation else {
            return Ok(());
        };
        if self.mixing.premix.is_some() {
            return Err(EngineError::Component {
                component: "star-phase-separation",
                message: "phase separation after premixing needs the microphysics after premixing, which is not built".to_owned(),
            });
        }
        let r = ps.run::<P>(state, derived, self.mixing.conv, dt).map_err(
            |message| EngineError::Component {
                component: "star-phase-separation",
                message,
            },
        )?;
        self.mixing.no_mixing_faces.clear();
        self.mixing.no_mixing_faces.extend_from_slice(ps.mask());
        crate::diag::set(
            "phase_separation",
            format!(
                "{} moved, {} mixed, boundary {:.6} Msun; {} solves (MESA's order {}), {} EOS and {} opacity calls; eps_phase_separation dm dt {:e} erg",
                r.moved,
                r.mixed,
                r.boundary_mass / crate::consts::M_SUN,
                r.solves,
                r.mesa_solves,
                r.eos_calls,
                r.kap_calls,
                r.energy
            ),
        );
        Ok(())
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        if self.diffusion.is_none() {
            return <ConvectiveMixing as Transport<P>>::split_step(
                &mut self.mixing,
                state,
                derived,
                products,
                dt,
                work,
            );
        }
        if let Some(c) = &self.mixing.composer {
            if c.trigger_skips(state, dt)? {
                return Ok(());
            }
        }
        self.mixing.choose_burn_scheme(state, products, dt);
        let mut formed = self.mixing.form::<P>(state, derived, dt, work)?;
        if let Some((mean_d_mix, _mean_d_rot)) =
            self.mixing.omega_first_half::<P>(state, dt)?
        {
            self.mixing.apply_species_d_follow::<P>(
                &mut formed,
                &mean_d_mix,
                state,
                dt,
            )?;
        }
        // A later pass of the same try restarts the coupled solve from the
        // try's start composition, already diffused.
        #[allow(clippy::float_cmp)]
        let again = self.diffused == Some((state.age, dt));
        if !again {
            self.diffuse_step::<P>(state, derived, &formed, dt)?;
        }
        self.mixing.apply::<P>(state, &formed, dt, work)
    }

    fn reads_derived(&self) -> bool {
        <ConvectiveMixing as Transport<P>>::reads_derived(&self.mixing)
    }

    fn estimate(&self) -> EstimatorTerm {
        <ConvectiveMixing as Transport<P>>::estimate(&self.mixing)
    }

    fn write_products(&self, out: &mut StepProducts) {
        <ConvectiveMixing as Transport<P>>::write_products(&self.mixing, out);
        if !self.eps.is_empty() {
            out.eps_diffusion.clone_from(&self.eps);
        }
        if !self.eps_wd.is_empty() {
            out.eps_wd_sedimentation.clone_from(&self.eps_wd);
        }
        if let Some(ps) = &self.phase_separation {
            if !ps.eps().is_empty() {
                out.eps_phase_separation.clear();
                out.eps_phase_separation.extend_from_slice(ps.eps());
            }
            if !ps.mask().is_empty() {
                out.no_mixing_faces.clear();
                out.no_mixing_faces.extend_from_slice(ps.mask());
            }
        }
    }

    fn carry_through_remesh(
        &mut self,
        new_dm: &[f64],
        carry: &mut CarryFn<'_>,
    ) -> Result<(), EngineError> {
        <ConvectiveMixing as Transport<P>>::carry_through_remesh(
            &mut self.mixing,
            new_dm,
            carry,
        )
    }

    fn carry_composition_through_remesh(
        &mut self,
        carry: &mut CarryXFn<'_>,
    ) -> Result<(), EngineError> {
        <ConvectiveMixing as Transport<P>>::carry_composition_through_remesh(
            &mut self.mixing,
            carry,
        )
    }

    fn after_structure(
        &mut self,
        trial: &mut State,
    ) -> Result<bool, EngineError> {
        <ConvectiveMixing as Transport<P>>::after_structure(
            &mut self.mixing,
            trial,
        )
    }

    fn skip_structure(&mut self) -> bool {
        <ConvectiveMixing as Transport<P>>::skip_structure(&mut self.mixing)
    }

    fn end_try(
        &mut self,
        trial: &mut State,
        dt: f64,
    ) -> Result<(), EngineError> {
        <ConvectiveMixing as Transport<P>>::end_try(&mut self.mixing, trial, dt)
    }
}

#[cfg(test)]
mod tests {
    use super::super::operator::AdvanceError;
    use super::super::FaceError;
    use super::*;

    #[test]
    fn sub_calls_exhaustion_maps_to_recoverable_solve_error() {
        let err = diffuse_error_to_engine(DiffuseError::Operator(
            StepError::SubCalls(64),
        ));
        match err {
            EngineError::Solve(se) => {
                assert!(se.is_recoverable());
                assert!(
                    se.to_string().contains("64 accepted sub-calls"),
                    "unexpected error text: {se}"
                );
            }
            other => {
                panic!("expected recoverable EngineError::Solve, got {other:?}")
            }
        }
    }

    #[test]
    fn rejected_sub_calls_exhaustion_maps_to_recoverable_solve_error() {
        let err = diffuse_error_to_engine(DiffuseError::Operator(
            StepError::Rejected(800),
        ));
        match err {
            EngineError::Solve(se) => {
                assert!(se.is_recoverable());
                assert!(
                    se.to_string().contains("800 rejected sub-calls"),
                    "unexpected error text: {se}"
                );
            }
            other => {
                panic!("expected recoverable EngineError::Solve, got {other:?}")
            }
        }
    }

    #[test]
    fn advance_and_face_operator_errors_map_to_recoverable_solve_error() {
        for op_err in [
            StepError::Advance(AdvanceError(
                "singular diffusion block at cell 3".to_owned(),
            )),
            StepError::Face(FaceError(
                "singular Burgers system (n = 4)".to_owned(),
            )),
        ] {
            match diffuse_error_to_engine(DiffuseError::Operator(op_err)) {
                EngineError::Solve(se) => assert!(se.is_recoverable()),
                other => {
                    panic!("expected recoverable EngineError::Solve, got {other:?}")
                }
            }
        }
    }

    #[test]
    fn non_finite_and_other_diffusion_errors_stay_hard_component_errors() {
        for err in [
            DiffuseError::Operator(StepError::NonFinite(
                "start composition: class 0 at cell 1 is NaN".to_owned(),
            )),
            DiffuseError::Other("EOS for diffusion at cell 2: bad".to_owned()),
        ] {
            assert!(matches!(
                diffuse_error_to_engine(err),
                EngineError::Component {
                    component: "star-element-diffusion",
                    ..
                }
            ));
        }
    }
}
