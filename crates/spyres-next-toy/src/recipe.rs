// SPDX-License-Identifier: GPL-3.0-or-later
//! The toy baseline recipe and its settings.
//!
//! [`ToyRecipe`] wires the toy components through the engine's
//! [`Recipe`] trait. [`ToyConfig`] holds the physical and numerical
//! settings of one run; its two resolution coefficients are the axes of
//! the convergence ladder: `mesh.coeff` scales every mesh limit and
//! `dt_coeff` scales every step-size target, so halving either about
//! halves the corresponding cell size or step.

use spyres_next_engine::budget::ErrorSource;
use spyres_next_engine::dial::SpeedPreset;
use spyres_next_engine::error::ConfigError;
use spyres_next_engine::newton::ModularNewton;
use spyres_next_engine::noop::{AlwaysRefresh, NoEvents, NoLimits};
use spyres_next_engine::time::Rails;
use spyres_next_engine::{Components, EngineSettings, Recipe};
use spyres_next_num::MathPolicy;

use crate::atm::ZeroNeutrino;
use crate::burn::SplitBurn;
use crate::consts::YEAR;
use crate::eos::ToyEos;
use crate::linear::BlockThomas;
use crate::mesh::{MeshControls, SplitMerge};
use crate::mixing::ConvectiveMixing;
use crate::mlt::{Convection, Criterion};
use crate::opacity::ToyOpacity;
use crate::physics::ToyStructure;
use crate::species::nuclides;
use crate::time::{
    BeVarcontrol, LieSplitting, MesaController, RemainingError, TrustRegion,
};

/// Default remap tolerance (see [`ToyConfig::remap_target`]).
pub const REMAP_TARGET: f64 = 1e-3;

/// Newton solver of the toy baseline: remaining-error termination,
/// a fresh Jacobian every iteration, trust region on the logarithms.
pub type ToyNewton =
    ModularNewton<BlockThomas, RemainingError, AlwaysRefresh, TrustRegion>;

/// The toy baseline recipe.
#[derive(Debug, Clone, Copy, Default)]
pub struct ToyRecipe;

impl<P: MathPolicy> Recipe<P> for ToyRecipe {
    const NAME: &'static str = "toy-baseline";
    type Eos = ToyEos;
    type Opacity = ToyOpacity;
    type Neutrino = ZeroNeutrino;
    type Physics = ToyStructure;
    type Mesh = SplitMerge;
    type Integrator = BeVarcontrol;
    type Controller = MesaController;
    type Limits = NoLimits;
    type Events = NoEvents;
    type Linear = BlockThomas;
    type Newton = ToyNewton;
    type Splitting = LieSplitting;
    type Burn = SplitBurn;
    type Transport = ConvectiveMixing;
}

/// Settings of one toy run.
#[derive(Debug, Clone, PartialEq)]
pub struct ToyConfig {
    /// Total mass (Msun).
    pub mass_msun: f64,
    /// Initial hydrogen mass fraction.
    pub x: f64,
    /// Initial metal mass fraction (helium-4 is `1 - x - z`).
    pub z: f64,
    /// Convection settings (mixing-length parameter and criterion).
    pub conv: Convection,
    /// Mesh resolution settings (`mesh.coeff` is the mesh ladder axis).
    pub mesh: MeshControls,
    /// Step-size coefficient (the time ladder axis); every target below
    /// is multiplied by it.
    pub dt_coeff: f64,
    /// Target of the mean weighted absolute change of the structure
    /// unknowns per step at `dt_coeff = 1` (MESA's default
    /// `varcontrol_target` is also `1e-4`).
    pub varcontrol_target: f64,
    /// Target of the largest relative change of the hydrogen and helium-4
    /// mass fractions per step at `dt_coeff = 1`.
    pub burn_target: f64,
    /// Newton remaining-error tolerance at `dt_coeff = 1`.
    pub newton_target: f64,
    /// Tolerance of the remap's relative total-energy change at
    /// `dt_coeff = 1` (the remap error estimate of [`crate::mesh`]).
    pub remap_target: f64,
    /// Floor of the relative abundance change (mass fraction).
    pub x_floor: f64,
    /// Largest step (yr).
    pub max_dt_yr: f64,
    /// Tries per step before the run fails.
    pub max_tries: u32,
    /// Newton iterations per solve before the try fails.
    pub max_newton_iterations: u32,
    /// Largest number of accepted steps before the run fails.
    pub max_steps: u64,
    /// Stop at the TAMS instead of `1.1 t_TAMS` (the convergence study,
    /// whose observables all lie at or before the TAMS).
    pub stop_at_tams: bool,
}

impl ToyConfig {
    /// The baseline settings for a star of `mass_msun` solar masses at
    /// `X = 0.70`, `Z = 0.02`, `alpha_MLT = 1.8`, the Ledoux criterion and
    /// resolution coefficients 1.
    #[must_use]
    pub fn baseline(mass_msun: f64) -> Self {
        Self {
            mass_msun,
            x: 0.70,
            z: 0.02,
            conv: Convection {
                alpha: 1.8,
                criterion: Criterion::Ledoux,
            },
            mesh: MeshControls::default(),
            dt_coeff: 1.0,
            varcontrol_target: 1e-3,
            burn_target: 0.02,
            newton_target: 1e-5,
            remap_target: REMAP_TARGET,
            x_floor: 0.01,
            max_dt_yr: 1e10,
            max_tries: 12,
            max_newton_iterations: 25,
            max_steps: 200_000,
            stop_at_tams: false,
        }
    }

    /// The same settings with resolution coefficients `mesh_coeff` and
    /// `dt_coeff`.
    #[must_use]
    pub fn with_resolution(mut self, mesh_coeff: f64, dt_coeff: f64) -> Self {
        self.mesh.coeff = mesh_coeff;
        self.dt_coeff = dt_coeff;
        self
    }

    /// Engine settings: the budget gives each source the tolerance
    /// `dt_coeff * target`, by setting the base tolerance to
    /// `dt_coeff * (sum of targets)` and each share to `target / sum`.
    ///
    /// # Errors
    ///
    /// Returns [`ConfigError::InvalidSetting`] when a coefficient or target
    /// is not positive, or the Newton tolerance falls below `1e-12`, where
    /// rounding in the residual would stop it from being met.
    pub fn engine_settings(&self) -> Result<EngineSettings, ConfigError> {
        let positive = [
            ("dt_coeff", self.dt_coeff),
            ("mesh.coeff", self.mesh.coeff),
            ("varcontrol_target", self.varcontrol_target),
            ("burn_target", self.burn_target),
            ("newton_target", self.newton_target),
            ("remap_target", self.remap_target),
            ("mass_msun", self.mass_msun),
        ];
        for (name, v) in positive {
            if !(v.is_finite() && v > 0.0) {
                return Err(ConfigError::InvalidSetting {
                    name,
                    value: v.to_string(),
                });
            }
        }
        if self.dt_coeff * self.newton_target < 1e-12 {
            return Err(ConfigError::InvalidSetting {
                name: "newton tolerance",
                value: format!("{:e}", self.dt_coeff * self.newton_target),
            });
        }
        let sum = self.varcontrol_target
            + self.burn_target
            + self.newton_target
            + self.remap_target;
        Ok(EngineSettings {
            dials: SpeedPreset::Full.dials(),
            base_tolerance: self.dt_coeff * sum,
            shares: vec![
                (ErrorSource::Time, self.varcontrol_target / sum),
                (ErrorSource::Burn, self.burn_target / sum),
                (ErrorSource::Newton, self.newton_target / sum),
                (ErrorSource::Remap, self.remap_target / sum),
            ],
            rails: Rails {
                min_dt: 1.0,
                max_dt: self.max_dt_yr * YEAR,
                max_growth: 2.0,
                limits: Vec::new(),
            },
            max_tries: self.max_tries,
            species: nuclides(),
        })
    }

    /// The components of the toy recipe; `frozen` freezes the composition
    /// (used while relaxing the starting model).
    #[must_use]
    pub fn components<P: MathPolicy>(
        &self,
        frozen: bool,
    ) -> Components<P, ToyRecipe> {
        Components {
            eos: ToyEos,
            opacity: ToyOpacity,
            neutrino: ZeroNeutrino,
            physics: ToyStructure::new(self.conv),
            mesh: SplitMerge::new(self.mesh, self.conv),
            integrator: BeVarcontrol,
            controller: MesaController::default(),
            limits: NoLimits,
            events: NoEvents,
            linear: BlockThomas,
            newton: ModularNewton::new(
                RemainingError::default(),
                AlwaysRefresh,
                TrustRegion::default(),
                self.max_newton_iterations,
            ),
            splitting: LieSplitting::default(),
            burn: SplitBurn::new(frozen, self.x_floor),
            transport: ConvectiveMixing::new(self.conv),
        }
    }
}
