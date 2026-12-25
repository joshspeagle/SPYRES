// SPDX-License-Identifier: GPL-3.0-or-later
//! The star's transport with element diffusion (`#2225`): the convective
//! mixing ([`ConvectiveMixing`]), then, when the case turns it on, element
//! diffusion ([`super::star_step::diffuse`]) over the same step, with the
//! region set by the mixing's face coefficients of this step.
//!
//! MESA diffuses before its coupled burn, mix and structure solve
//! (`evolve.f90:634-644`), from the start of the step's mixing; here the
//! diffusion follows the mixing (or the coupled burn and mixing) within the
//! transport stage, so the order of the split operators differs from
//! MESA's. A corrector pass of the coupled composition solve restarts from
//! the step's start composition, so diffusion follows it again and only
//! the last pass's diffusion is kept. Without diffusion every call goes to
//! the mixing unchanged.

use std::ops::{Deref, DerefMut};
use std::sync::{Arc, Mutex};

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::dial::Fidelity;
use spyres_next_engine::error::EngineError;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::{
    CarryFn, CarryXFn, Transport, TransportMode,
};
use spyres_next_engine::Component;
use spyres_next_eos::FastEos;
use spyres_next_num::{CostCounters, MathPolicy};

use super::star_step::{diffuse, DiffusionCall, DiffusionSetup};
use crate::mixing::ConvectiveMixing;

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
    /// Species index of each class's representative.
    pub rep: Vec<usize>,
    /// The calls since the last accepted step (every transport pass of
    /// every try), for the run's diagnostics.
    pub calls: Arc<Mutex<Vec<DiffusionCall>>>,
}

/// Convective mixing, then element diffusion when it is on.
#[derive(Debug, Clone)]
pub struct MixingAndDiffusion {
    /// The convective mixing.
    pub mixing: ConvectiveMixing,
    /// Element diffusion (`None`: off).
    pub diffusion: Option<Diffusion>,
}

impl MixingAndDiffusion {
    /// The mixing with `diffusion`; the mixing then reports its face
    /// coefficients, which set the diffusion region.
    #[must_use]
    pub fn new(
        mut mixing: ConvectiveMixing,
        diffusion: Option<Diffusion>,
    ) -> Self {
        if diffusion.is_some() && mixing.face_d.is_none() {
            mixing.face_d = Some(Arc::new(Mutex::new(Vec::new())));
        }
        Self { mixing, diffusion }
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
        if let Some(d) = &self.diffusion {
            if let Ok(mut c) = d.calls.lock() {
                c.clear();
            }
        }
    }

    fn on_remesh(&mut self) {
        self.mixing.on_remesh();
    }

    fn on_reject(&mut self) {
        self.mixing.on_reject();
    }

    fn snapshot(&self) -> Vec<f64> {
        self.mixing.snapshot()
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        self.mixing.restore(data)
    }
}

impl<P: MathPolicy> RowContributor<P> for MixingAndDiffusion {
    type Scratch = ();
}

impl<P: MathPolicy> Transport<P> for MixingAndDiffusion {
    fn mode(&self) -> TransportMode {
        <ConvectiveMixing as Transport<P>>::mode(&self.mixing)
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        <ConvectiveMixing as Transport<P>>::split_step(
            &mut self.mixing,
            state,
            derived,
            products,
            dt,
            work,
        )?;
        let Some(d) = &self.diffusion else {
            return Ok(());
        };
        let fail = |message: String| EngineError::Component {
            component: "star-element-diffusion",
            message,
        };
        let d_face = self
            .mixing
            .face_d
            .as_ref()
            .and_then(|f| f.lock().ok().map(|v| v.clone()))
            .ok_or_else(|| {
                fail("the mixing reported no face coefficients".into())
            })?;
        let call = diffuse::<P>(
            &d.setup,
            state,
            derived,
            &d_face,
            &d.eos,
            &d.species_a,
            &d.species_z,
            &d.rep,
            dt,
        )
        .map_err(fail)?;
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
        Ok(())
    }

    fn reads_derived(&self) -> bool {
        <ConvectiveMixing as Transport<P>>::reads_derived(&self.mixing)
    }

    fn estimate(&self) -> EstimatorTerm {
        <ConvectiveMixing as Transport<P>>::estimate(&self.mixing)
    }

    fn write_products(&self, out: &mut StepProducts) {
        <ConvectiveMixing as Transport<P>>::write_products(&self.mixing, out);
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
}
