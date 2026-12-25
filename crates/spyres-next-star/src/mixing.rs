// SPDX-License-Identifier: GPL-3.0-or-later
//! Convective mixing as a split operator: implicit diffusion of every
//! species with the mixing-length diffusion coefficient.
//!
//! In mass coordinates `dX/dt = d/dm (sigma dX/dm)` with
//! `sigma = (4 pi r^2 rho)^2 D` at each face. Backward Euler on the
//! staggered mesh gives, for cell `k`,
//!
//! `dm_k (X_k - X_k^n) / dt = a_k (X_{k-1} - X_k) - a_{k+1} (X_k - X_{k+1})`,
//! `a_k = sigma_k / dm_bar_k`, `dm_bar_k = (dm_{k-1} + dm_k) / 2`,
//!
//! a tridiagonal M-matrix shared by all species. The scheme conserves the
//! mass of every species (the fluxes telescope), keeps mass fractions in
//! `[0, 1]` and their sum at one by construction, and needs no clipping.
//! `D = max(D_MLT, D_min)`: `D_MLT` from the Henyey mixing-length theory
//! ([`crate::mlt::mlt`]) at each interior face (zero where radiative) and
//! an optional floor `D_min` (cm^2 s^-1). MESA applies `min_D_mix = 1d3`
//! only when `set_min_D_mix` is true, which is not its default
//! (`star/defaults/controls.defaults`), so the default floor is zero: a
//! floor of `1e3` on MESA's fine mesh at the core edge exchanges about 10%
//! of a cell per step. The coefficients are computed from the state the operator
//! receives and its microphysics (`Derived`).

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorSource, EstimatorTerm};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::products::StepProducts;
use spyres_next_engine::state::{Derived, State};
use spyres_next_engine::transport::{Corrector, Transport, TransportMode};
use spyres_next_engine::Component;
use spyres_next_num::{CostCounters, MathPolicy, Real, WorkEvent};

use crate::consts::FOUR_PI;
use crate::mlt::{Convection, FaceOut};
use crate::physics::{face_convection, face_masses, CellData};
use crate::species::N_SPECIES;
use spyres_next_num::Plain;

/// Default floor of the mixing coefficient (cm^2 s^-1): none, as MESA's
/// default `set_min_D_mix = .false.`.
pub const MIN_D_MIX: f64 = 0.0;

/// Convection at every face of `state` (entry 0, the surface, is unused),
/// with the face density.
#[must_use]
pub fn face_profile<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    conv: Convection,
) -> Vec<(f64, FaceOut<Plain<P>>)> {
    let nz = state.n_zones();
    let m = face_masses(&state.dm);
    let cells = CellData {
        trial: state,
        derived,
        net: None,
    };
    let mut out = Vec::with_capacity(nz);
    for k in 0..nz {
        let kk = k.max(1).min(nz - 1);
        let (o, own) = (cells.plain::<P>(kk - 1), cells.plain::<P>(kk));
        let (_, f) = face_convection(
            &o,
            &own,
            state.dm[kk - 1],
            state.dm[kk],
            m[kk],
            conv,
        );
        let (wo, wi) = (
            state.dm[kk] / (state.dm[kk - 1] + state.dm[kk]),
            state.dm[kk - 1] / (state.dm[kk - 1] + state.dm[kk]),
        );
        let rho =
            wo * P::exp(state.ln_rho[kk - 1]) + wi * P::exp(state.ln_rho[kk]);
        out.push((rho, f));
    }
    out
}

/// The convective-mixing transport component.
#[derive(Debug, Clone)]
pub struct ConvectiveMixing {
    /// Burns together with the mixing when set ([`crate::compose`]).
    pub composer: Option<crate::compose::Composer>,
    /// Burn error measure of the last coupled step.
    last_burn: f64,
    /// Mixing-length parameter (dimensionless).
    pub conv: Convection,
    /// Lab probe: the self-consistent core boundary
    /// ([`crate::boundary`]), with the microphysics it re-evaluates.
    pub self_consistent: Option<std::sync::Arc<crate::run::Micro>>,
    /// Lab probe: also test the trial cell's own top face (variant b).
    pub boundary_check_top_face: bool,
}

impl ConvectiveMixing {
    /// Mixing with convection settings `conv`.
    #[must_use]
    pub const fn new(conv: Convection) -> Self {
        Self {
            composer: None,
            last_burn: 0.0,
            conv,
            self_consistent: None,
            boundary_check_top_face: true,
        }
    }

    /// Mixing coupled with burning by `composer` in one implicit solve.
    #[must_use]
    pub const fn coupled(
        conv: Convection,
        composer: crate::compose::Composer,
    ) -> Self {
        Self {
            composer: Some(composer),
            last_burn: 0.0,
            conv,
            self_consistent: None,
            boundary_check_top_face: true,
        }
    }
}

impl Component for ConvectiveMixing {
    fn name(&self) -> &'static str {
        "star-convective-mixing"
    }
}

impl<P: MathPolicy> RowContributor<P> for ConvectiveMixing {
    type Scratch = ();
}

/// Solves the implicit-diffusion system (rows below) for each right-hand
/// side in `rhs`, in place. The matrix is a diagonally dominant M-matrix,
/// so elimination needs no pivoting.
fn thomas(lo: &[f64], up: &[f64], rhs: &mut [&mut [f64]]) {
    // Rows are `-lo_k x_{k-1} + (1 + lo_k + up_k) x_k - up_k x_{k+1}` with
    // `lo, up >= 0`. Gaussian elimination keeps the pivot as
    // `piv_k = up_k + ex_k` with the row excess `ex_k = 1 + lo_k ex_{k-1} /
    // piv_{k-1} > 0`, a sum of positive terms, so no cancellation occurs
    // however large the coefficients (fully mixed regions reach
    // `lo ~ 1e27`).
    let n = up.len();
    let mut c = vec![0.0; n];
    let mut d = vec![0.0; n];
    let mut ex_prev = 0.0;
    let mut piv_prev = 1.0;
    for k in 0..n {
        let ex = 1.0 + lo[k] * (ex_prev / piv_prev);
        let piv = up[k] + ex;
        d[k] = 1.0 / piv;
        c[k] = up[k] * d[k];
        ex_prev = ex;
        piv_prev = piv;
    }
    for b in rhs.iter_mut() {
        for k in 0..n {
            let prev = if k == 0 { 0.0 } else { lo[k] * b[k - 1] };
            b[k] = (b[k] + prev) * d[k];
        }
        for k in (0..n.saturating_sub(1)).rev() {
            b[k] += c[k] * b[k + 1];
        }
    }
}

impl<P: MathPolicy> Transport<P> for ConvectiveMixing {
    fn mode(&self) -> TransportMode {
        TransportMode::Split(Corrector::None)
    }

    fn split_step(
        &mut self,
        state: &mut State,
        derived: &Derived,
        _products: &StepProducts,
        dt: f64,
        work: &mut CostCounters,
    ) -> Result<(), EngineError> {
        let nz = state.n_zones();
        let mut prof = face_profile::<P>(state, derived, self.conv);
        if let Some(micro) = &self.self_consistent {
            crate::boundary::extend_core::<P>(
                state,
                micro,
                self.conv,
                self.boundary_check_top_face,
                &mut prof,
            )
            .map_err(|e| EngineError::Component {
                component: "star-convective-mixing",
                message: e.to_string(),
            })?;
        }
        work.record(WorkEvent::ProviderZones, 0);
        let mut a = vec![0.0; nz + 1];
        for k in 1..nz {
            let r = P::exp(state.ln_r[k]);
            let s = FOUR_PI * r * r * prof[k].0;
            let dm_bar = 0.5 * (state.dm[k - 1] + state.dm[k]);
            let d = prof[k].1.d_mix.val().max(MIN_D_MIX);
            a[k] = s * s * d / dm_bar;
        }
        if let Some(c) = &self.composer {
            self.last_burn = c.advance::<P>(state, &a, dt, work)?;
            return Ok(());
        }
        if a.iter().all(|v| *v == 0.0) {
            return Ok(());
        }
        let (mut lo, mut up) = (vec![0.0; nz], vec![0.0; nz]);
        for k in 0..nz {
            let f = dt / state.dm[k];
            lo[k] = a[k] * f;
            up[k] = a[k + 1] * f;
        }
        let mut cols: Vec<Vec<f64>> = (0..N_SPECIES)
            .map(|s| state.x.species(s).to_vec())
            .collect();
        let mut views: Vec<&mut [f64]> =
            cols.iter_mut().map(Vec::as_mut_slice).collect();
        thomas(&lo, &up, &mut views);
        for (s, col) in cols.iter().enumerate() {
            if let Some(k) = col.iter().position(|v| !v.is_finite()) {
                return Err(EngineError::Component {
                    component: "star-convective-mixing",
                    message: format!("non-finite abundance at zone {k}"),
                });
            }
            state.x.species_mut(s).copy_from_slice(col);
        }
        Ok(())
    }

    fn estimate(&self) -> EstimatorTerm {
        if self.composer.is_some() {
            EstimatorTerm {
                source: ErrorSource::Burn,
                value: self.last_burn,
            }
        } else {
            EstimatorTerm::zero(ErrorSource::Lag)
        }
    }
}
