// SPDX-License-Identifier: GPL-3.0-or-later
//! A fixed mesh whose mass changes by rescaling a thick outer layer.
//!
//! A wind removes `|dm|` per step, typically `1e-8` of the star. The
//! engine's default ([`spyres_next_engine::mesh::redistribute_mass`])
//! rescales the fewest outer cells whose mass changes by a factor within
//! `[2/3, 3/2]`: on a mesh whose outer cells hold `1e-10` of the star that
//! compresses a handful of surface cells by tens of per cent each step, and
//! the structure solve then failed to converge (124 iterations, 5 tries on
//! the first step). The engine's remap with a bounded factor
//! (`redistribute_mass_within`, 1.001) fails too: it is conservative by
//! mass column from the base, so the new outer cells take the `rho`, `T`
//! of material from an exterior mass of about `|dm|`, thousands of times
//! deeper than their own, and the structure solve cannot recover from that
//! starting guess. Here the cells whose exterior mass is below
//! `depth * |dm|` (at least the outer cell) all have their mass multiplied
//! by `(M_layer + dm) / M_layer`, a factor within `1 / depth` of one, and
//! keep their composition, `ln rho`, `ln T`, `r` and `L` (a homologous
//! starting guess, as MESA's remap in relative mass coordinate does).
//!
//! Simplification (listed in [`crate::MISSING`]): the lost material leaves
//! from the whole layer, not from the surface, which is exact for a layer
//! of uniform composition; the layer's specific energy is unchanged, so
//! the step's `eps_grav` sees no mass-change term.

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorBudget, ErrorSource, EstimatorTerm};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::mesh::{
    redistribute_mass_mapped, MassMap, MassRate, Mesh, MeshPlan, StructureGuess,
};
use spyres_next_engine::state::State;
use spyres_next_engine::Component;
use spyres_next_num::{CostCounters, MathPolicy};

/// Fixed mesh with thick-layer mass change.
#[derive(Debug, Clone)]
pub struct WindMesh {
    /// Layer mass in units of the step's `|dm|`.
    pub depth: f64,
    /// Use the engine's conservative remap with a homologous starting
    /// guess ([`redistribute_mass_mapped`], factor `1 + 1/depth`) and hand
    /// the physics the [`MassMap`]; `false`: rescale the layer's cell masses
    /// keeping every value.
    pub engine_remap: bool,
    map: Option<MassMap>,
}

impl Default for WindMesh {
    fn default() -> Self {
        Self::new(false)
    }
}

impl WindMesh {
    /// Depth `1e3`, with or without the engine's remap.
    #[must_use]
    pub fn new(engine_remap: bool) -> Self {
        Self {
            depth: 1e3,
            engine_remap,
            map: None,
        }
    }
}

impl Component for WindMesh {
    fn name(&self) -> &'static str {
        "fixed-mesh-thick-layer-wind"
    }
}

impl<P: MathPolicy> RowContributor<P> for WindMesh {
    type Scratch = ();
}

impl<P: MathPolicy> Mesh<P> for WindMesh {
    fn plan(
        &mut self,
        _: &State,
        _: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        Ok(None)
    }

    fn remap(
        &mut self,
        _: &MeshPlan,
        _: &State,
        _: &mut State,
        _: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        Err(EngineError::Component {
            component: "fixed-mesh-thick-layer-wind",
            message: "never plans a remesh".to_owned(),
        })
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }

    fn take_mass_map(&mut self) -> Option<MassMap> {
        self.map.take()
    }

    fn change_mass(
        &mut self,
        state: &mut State,
        dm: f64,
        _rate: &MassRate,
        _work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        if self.engine_remap {
            let (term, map) = redistribute_mass_mapped(
                state,
                dm,
                _rate,
                1.0 + 1.0 / self.depth,
                StructureGuess::Homologous,
            )?;
            self.map = Some(map);
            return Ok(term);
        }
        let bad = |message: String| EngineError::Component {
            component: "fixed-mesh-thick-layer-wind",
            message,
        };
        if !dm.is_finite() || dm > 0.0 {
            return Err(bad(format!(
                "only losses are supported (dm = {dm:e})"
            )));
        }
        if dm == 0.0 {
            return Ok(EstimatorTerm::zero(ErrorSource::Remap));
        }
        let want = self.depth * dm.abs();
        let mut layer = 0.0;
        let mut n = 0;
        while n < state.n_zones() && (n == 0 || layer < want) {
            layer += state.dm[n];
            n += 1;
        }
        if layer + dm <= 0.0 || n == state.n_zones() {
            return Err(bad(format!(
                "loss {dm:e} g is not small against the star"
            )));
        }
        let f = (layer + dm) / layer;
        for v in &mut state.dm[..n] {
            *v *= f;
        }
        Ok(EstimatorTerm::zero(ErrorSource::Remap))
    }
}
