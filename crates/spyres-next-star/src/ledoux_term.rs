// SPDX-License-Identifier: GPL-3.0-or-later
//! The Ledoux composition term as the mixing component holds it
//! (`#2225`, P3a): [`LedouxTerm`] (settings, EOS, held table) and
//! [`composition_term`] of a state, smoothed as MESA does
//! ([`crate::ledoux`]).

use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{Derived, State};
use spyres_next_num::MathPolicy;

use crate::consts::G;
use crate::ledoux::{FaceTerms, Smoothing};
use crate::mixing::FACE_CHUNK;
use crate::physics::face_masses;
use spyres_next_eos::FastEos;
use std::sync::Arc;

/// The Ledoux composition term of the mixing component (`#2225`, P3a):
/// its settings, the EOS it needs and the table it shares with the
/// structure equations.
#[derive(Debug, Clone)]
pub struct LedouxTerm {
    /// Smoothing of the term (MESA's
    /// `num_cells_for_smooth_gradL_composition_term` and
    /// `threshold_for_smooth_gradL_composition_term`).
    pub smoothing: Smoothing,
    /// Shared with the structure equations, which read it in
    /// `prepare_structure`.
    pub face_terms: FaceTerms,
    /// The equation of state of the star's species (network order).
    pub eos: Arc<FastEos>,
    /// `(model_number, age, dt, nz, glc)` of the try that computed the
    /// held term.
    held: Option<(u64, f64, f64, usize, Vec<f64>)>,
}

impl LedouxTerm {
    /// A composition term with `smoothing`, published in `face_terms`,
    /// with the EOS `eos`.
    #[must_use]
    pub const fn new(
        smoothing: Smoothing,
        face_terms: FaceTerms,
        eos: Arc<FastEos>,
    ) -> Self {
        Self {
            smoothing,
            face_terms,
            eos,
            held: None,
        }
    }

    /// The term for the try starting at `state` with step `dt`: computed
    /// from the state of the try's first pass (a fresh copy of the
    /// step's start state) and held for the try's later passes, which
    /// receive the same model number, age, step and zone count. A retry
    /// with another step computes it afresh; a retry with the same step
    /// starts from the same state, so the held term is the one it would
    /// compute. Nothing of it enters a snapshot: after a restore the first
    /// pass computes it from the restored state, bit for bit as before.
    pub(crate) fn term<P: MathPolicy>(
        &mut self,
        state: &State,
        derived: &Derived,
        dt: f64,
    ) -> Result<Vec<f64>, EngineError> {
        let nz = state.n_zones();
        #[allow(clippy::float_cmp)]
        if let Some((model, age, h, n, g)) = &self.held {
            if *model == state.model_number
                && *age == state.age
                && *h == dt
                && *n == nz
            {
                return Ok(g.clone());
            }
        }
        let glc =
            composition_term::<P>(state, derived, &self.eos, self.smoothing)
                .map_err(|message| EngineError::Component {
                    component: "star-convective-mixing",
                    message,
                })?;
        let stamp = (state.model_number, state.age, dt);
        self.face_terms
            .publish(stamp, glc.clone())
            .map_err(|message| EngineError::Component {
                component: "star-convective-mixing",
                message,
            })?;
        self.held = Some((state.model_number, state.age, dt, nz, glc.clone()));
        Ok(glc)
    }
}

/// Index of `ln P_gas` in the frozen EOS results (`spyres-eos`
/// `types.rs`, MESA's `i_lnPgas`).
pub(crate) const I_LN_PGAS: usize = 0;

/// The smoothed Ledoux composition term of `state` at every face
/// ([`crate::ledoux`]), with the EOS `eos` of the state's species.
///
/// # Errors
///
/// On an EOS failure or a non-finite `B` ([`crate::ledoux::brunt_b`]).
pub fn composition_term<P: MathPolicy>(
    state: &State,
    derived: &Derived,
    eos: &Arc<FastEos>,
    smoothing: Smoothing,
) -> Result<Vec<f64>, String> {
    let nz = state.n_zones();
    let ns = state.x.n_species();
    let t: Vec<f64> = state.ln_t.iter().map(|v| P::exp(*v)).collect();
    let rho: Vec<f64> = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
    let ln_peos = derived.eos.ln_p.val.clone();
    let peos: Vec<f64> = ln_peos.iter().map(|v| P::exp(*v)).collect();
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let m = face_masses(&state.dm);
    let dm_bar: Vec<f64> = (0..nz)
        .map(|k| {
            if k == 0 {
                0.5 * state.dm[0]
            } else {
                0.5 * (state.dm[k - 1] + state.dm[k])
            }
        })
        .collect();
    let mut xa = vec![0.0; nz * ns];
    for sp in 0..ns {
        for (k, v) in state.x.species(sp).iter().enumerate() {
            xa[k * ns + sp] = *v;
        }
    }
    let inp = crate::ledoux::BruntIn {
        dq: &state.dm,
        t: &t,
        rho: &rho,
        chi_t: &derived.eos.chi_t.val,
        peos: &peos,
        ln_peos: &ln_peos,
        m: &m,
        r: &r,
        dm_bar: &dm_bar,
        cgrav: G,
        xa: &xa,
        ns,
    };
    // First pass: record the EOS points; they are evaluated on the pool
    // and replayed in the same order by the second pass, so the result
    // does not depend on the thread count.
    let mut req: Vec<(f64, f64, Vec<f64>)> = Vec::new();
    crate::ledoux::brunt_b::<P, _>(&inp, |rho, t, x| {
        req.push((P::ln(rho), P::ln(t), x.to_vec()));
        Ok(0.0)
    })?;
    let n = req.len();
    let req = Arc::new(req);
    let job = {
        let req = Arc::clone(&req);
        let eos = Arc::clone(eos);
        move |c: usize| {
            (c * FACE_CHUNK..((c + 1) * FACE_CHUNK).min(n))
                .map(|i| {
                    let (ln_rho, ln_t, x) = &req[i];
                    eos.eval_zone(*ln_rho, *ln_t, x, i)
                        .map(|z| z.res[I_LN_PGAS])
                        .map_err(|e| format!("Ledoux term EOS: {e}"))
                })
                .collect::<Vec<_>>()
        }
    };
    let chunks = n.div_ceil(FACE_CHUNK);
    let pool = spyres_next_micro::pool::global();
    let parts = if pool.threads() < 2 || chunks <= 1 {
        (0..chunks).map(job).collect::<Vec<_>>()
    } else {
        spyres_next_micro::pool::map_chunks(pool, chunks, job)
    };
    let mut ln_pgas = Vec::with_capacity(n);
    for v in parts.into_iter().flatten() {
        ln_pgas.push(v?);
    }
    let mut next = ln_pgas.into_iter();
    let b = crate::ledoux::brunt_b::<P, _>(&inp, |_, _, _| {
        next.next()
            .ok_or_else(|| "Ledoux term: EOS replay ran out".to_owned())
    })?;
    Ok(crate::ledoux::composition_term(&b, smoothing))
}
