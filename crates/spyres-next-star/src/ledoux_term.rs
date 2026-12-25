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
    let ln_pgas = eval_requests(eos, req, FACE_CHUNK)?;
    let mut next = ln_pgas.into_iter();
    let b = crate::ledoux::brunt_b::<P, _>(&inp, |_, _, _| {
        next.next()
            .ok_or_else(|| "Ledoux term: EOS replay ran out".to_owned())
    })?;
    Ok(crate::ledoux::composition_term(&b, smoothing))
}

/// `ln P_gas` of each recorded EOS point `(ln rho, ln T, xa)`, evaluated
/// on the pool in tasks of `chunk` points and returned in order, so the
/// result does not depend on the thread count.
fn eval_requests(
    eos: &Arc<FastEos>,
    req: Vec<(f64, f64, Vec<f64>)>,
    chunk: usize,
) -> Result<Vec<f64>, String> {
    let n = req.len();
    let req = Arc::new(req);
    let job = {
        let req = Arc::clone(&req);
        let eos = Arc::clone(eos);
        move |c: usize| {
            (c * chunk..((c + 1) * chunk).min(n))
                .map(|i| {
                    let (ln_rho, ln_t, x) = &req[i];
                    eos.eval_zone(*ln_rho, *ln_t, x, i)
                        .map(|z| z.res[I_LN_PGAS])
                        .map_err(|e| format!("Ledoux term EOS: {e}"))
                })
                .collect::<Vec<_>>()
        }
    };
    let chunks = n.div_ceil(chunk);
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
    Ok(ln_pgas)
}

/// EOS points per pool task of [`WindowedTerm`]: its blocks are small, so
/// the tasks are too.
const WINDOW_CHUNK: usize = 8;

/// First and largest number of faces [`WindowedTerm::at_walking`] adds
/// beyond the smoothing window in the walk's direction.
const WALK_BLOCK: (usize, usize) = (8, 16);

/// The Ledoux composition term of a state face by face, as
/// [`composition_term`] gives it bit for bit, with the unsmoothed `B`
/// formed only on the faces a reader asks about and their smoothing
/// windows (`#2225`). The history row reads the term on the faces of its
/// two convective-boundary walks alone. An output that reads the term on
/// every face, such as a profile column of `B` or `grad_L`, needs the full
/// term ([`composition_term`]).
pub struct WindowedTerm<'a, P: MathPolicy> {
    state: &'a State,
    derived: &'a Derived,
    eos: &'a Arc<FastEos>,
    smoothing: Smoothing,
    weight: Vec<f64>,
    /// Mass inside each face (g), as [`composition_term`] forms it.
    m: Vec<f64>,
    /// Unsmoothed `B` per face; `NaN` where not yet formed.
    raw: Vec<f64>,
    /// Faces added beyond the window by the next walking block, outward
    /// and inward.
    block: [usize; 2],
    /// EOS calls made.
    pub eos_calls: u64,
    /// Faces whose `B` was formed.
    pub faces: u64,
    _policy: core::marker::PhantomData<P>,
}

impl<'a, P: MathPolicy> WindowedTerm<'a, P> {
    /// The term of `state` with its microphysics `derived`, the EOS `eos`
    /// and `smoothing`; forms nothing yet.
    #[must_use]
    pub fn new(
        state: &'a State,
        derived: &'a Derived,
        eos: &'a Arc<FastEos>,
        smoothing: Smoothing,
    ) -> Self {
        let nz = state.n_zones();
        let mut raw = vec![f64::NAN; nz];
        if let Some(b0) = raw.first_mut() {
            *b0 = 0.0;
        }
        Self {
            state,
            derived,
            eos,
            smoothing,
            weight: crate::ledoux::smoothing_weights(smoothing.num_cells),
            m: face_masses(&state.dm),
            raw,
            block: [WALK_BLOCK.0; 2],
            eos_calls: 0,
            faces: 0,
            _policy: core::marker::PhantomData,
        }
    }

    /// Faces whose `B` the smoothed term at face `k` reads.
    fn window(&self, k: usize) -> (usize, usize) {
        let ns = self.smoothing.num_cells;
        (k.saturating_sub(ns), (k + ns).min(self.raw.len() - 1))
    }

    /// The term at face `k`.
    ///
    /// # Errors
    /// As [`composition_term`], for the faces formed.
    pub fn at(&mut self, k: usize) -> Result<f64, String> {
        let (lo, hi) = self.window(k);
        self.ensure(lo, hi)?;
        Ok(self.value(k))
    }

    /// [`WindowedTerm::at`] for a reader walking outward (`outward`,
    /// towards the surface) or inward: when the window of `k` lacks a face,
    /// a block of faces beyond it in the walk's direction is formed with
    /// it, so the EOS calls go to the pool together; the block doubles each
    /// time, up to a limit.
    ///
    /// # Errors
    /// As [`WindowedTerm::at`].
    pub fn at_walking(
        &mut self,
        k: usize,
        outward: bool,
    ) -> Result<f64, String> {
        let (lo, hi) = self.window(k);
        if self.raw[lo..=hi].iter().any(|v| v.is_nan()) {
            let d = usize::from(!outward);
            let b = self.block[d];
            self.block[d] = (2 * b).min(WALK_BLOCK.1);
            let (lo, hi) = if outward {
                (lo.saturating_sub(b), hi)
            } else {
                (lo, (hi + b).min(self.raw.len() - 1))
            };
            self.ensure(lo, hi)?;
        }
        Ok(self.value(k))
    }

    fn value(&self, k: usize) -> f64 {
        crate::ledoux::composition_term_at(
            &self.raw,
            k,
            self.smoothing,
            &self.weight,
        )
    }

    /// Forms `B` on every face of `lo..=hi` that lacks it.
    fn ensure(&mut self, lo: usize, hi: usize) -> Result<(), String> {
        let missing: Vec<usize> =
            (lo.max(1)..=hi).filter(|&k| self.raw[k].is_nan()).collect();
        let (Some(&a), Some(&z)) = (missing.first(), missing.last()) else {
            return Ok(());
        };
        // Cells a-1 ..= z, local index c = cell - (a - 1), with the inputs
        // composition_term forms for them, by the same operations.
        let c0 = a - 1;
        let state = self.state;
        let d = self.derived;
        let ns = state.x.n_species();
        let cells = c0..=z;
        let t: Vec<f64> = state.ln_t[cells.clone()]
            .iter()
            .map(|v| P::exp(*v))
            .collect();
        let rho: Vec<f64> = state.ln_rho[cells.clone()]
            .iter()
            .map(|v| P::exp(*v))
            .collect();
        let ln_peos = &d.eos.ln_p.val[cells.clone()];
        let peos: Vec<f64> = ln_peos.iter().map(|v| P::exp(*v)).collect();
        let r: Vec<f64> = state.ln_r[cells.clone()]
            .iter()
            .map(|v| P::exp(*v))
            .collect();
        let dm_bar: Vec<f64> = cells
            .clone()
            .map(|k| {
                if k == 0 {
                    0.5 * state.dm[0]
                } else {
                    0.5 * (state.dm[k - 1] + state.dm[k])
                }
            })
            .collect();
        let nc = z + 1 - c0;
        let mut xa = vec![0.0; nc * ns];
        for sp in 0..ns {
            for (c, v) in state.x.species(sp)[cells.clone()].iter().enumerate()
            {
                xa[c * ns + sp] = *v;
            }
        }
        let inp = crate::ledoux::BruntIn {
            dq: &state.dm[cells.clone()],
            t: &t,
            rho: &rho,
            chi_t: &d.eos.chi_t.val[cells.clone()],
            peos: &peos,
            ln_peos,
            m: &self.m[cells],
            r: &r,
            dm_bar: &dm_bar,
            cgrav: G,
            xa: &xa,
            ns,
        };
        let face_err = |k: usize| {
            move |e: String| {
                format!("{e} (local face of the window at face {k})")
            }
        };
        let mut req: Vec<(f64, f64, Vec<f64>)> = Vec::new();
        for &k in &missing {
            crate::ledoux::brunt_b_face::<P, _>(
                &inp,
                k - c0,
                &mut |rho, t, x| {
                    req.push((P::ln(rho), P::ln(t), x.to_vec()));
                    Ok(0.0)
                },
            )
            .map_err(face_err(k))?;
        }
        self.eos_calls += req.len() as u64;
        self.faces += missing.len() as u64;
        let mut next = eval_requests(self.eos, req, WINDOW_CHUNK)?.into_iter();
        for &k in &missing {
            self.raw[k] = crate::ledoux::brunt_b_face::<P, _>(
                &inp,
                k - c0,
                &mut |_, _, _| {
                    next.next().ok_or_else(|| {
                        "Ledoux term: EOS replay ran out".to_owned()
                    })
                },
            )
            .map_err(face_err(k))?;
        }
        Ok(())
    }
}
