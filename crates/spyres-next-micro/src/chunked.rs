// SPDX-License-Identifier: GPL-3.0-or-later
//! Zone-parallel evaluation of a per-zone provider in fixed chunks
//! (`#2222`).
//!
//! The batch is cut into chunks of a fixed zone count, independent of the
//! thread count; each chunk is evaluated by the inner provider with its own
//! key (`BatchKey::chunk`) and warm-start hints, on the spinning pool
//! ([`crate::pool`]), and the
//! chunk outputs are copied into place. For a provider whose zones do not
//! interact (every provider here), the result is bit-identical for every
//! thread count; chunk size enters only the keys and the hints.

use std::sync::{Arc, Mutex};

use spyres_next_engine::dial::Fidelity;
use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{
    BatchKey, BatchOutput, Provider, ProviderKind, ThermoBatch,
};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_num::{CostCounters, MathPolicy};

/// Zones per chunk unless set otherwise.
pub const DEFAULT_CHUNK: usize = 16;

/// The zones `range` of `input` as a batch of its own (`first_zone` set).
#[must_use]
pub fn slice_batch(
    input: &ThermoBatch,
    range: std::ops::Range<usize>,
) -> ThermoBatch {
    let ns = input.x.n_species();
    let n = range.len();
    let mut x = SpeciesMajor::zeros(ns, n);
    for s in 0..ns {
        x.species_mut(s)
            .copy_from_slice(&input.x.species(s)[range.clone()]);
    }
    ThermoBatch {
        first_zone: input.first_zone + range.start,
        ln_rho: input.ln_rho[range.clone()].to_vec(),
        ln_t: input.ln_t[range.clone()].to_vec(),
        abar: input.abar[range.clone()].to_vec(),
        zbar: input.zbar[range.clone()].to_vec(),
        x,
        eta: if input.eta.is_empty() {
            Vec::new()
        } else {
            input.eta[range].to_vec()
        },
    }
}

/// Adds the counts of `b` to `a`.
pub fn add_counters(a: &mut CostCounters, b: &CostCounters) {
    a.steps += b.steps;
    a.tries += b.tries;
    a.iterations += b.iterations;
    a.zone_iterations += b.zone_iterations;
    a.residuals += b.residuals;
    a.jacobians += b.jacobians;
    a.factorizations += b.factorizations;
    a.solves += b.solves;
    a.provider_zones += b.provider_zones;
    a.burn_substeps += b.burn_substeps;
}

/// Evaluates `inner` over `input` in chunks of `chunk` zones on the
/// process-wide pool ([`crate::pool::global`]), with one hints entry per
/// chunk index in `hints` (grown as needed).
///
/// # Errors
///
/// The first error of a chunk, in chunk order.
pub fn eval_chunked<P, Q>(
    inner: &Arc<Q>,
    key: BatchKey,
    input: &ThermoBatch,
    out: &mut Q::Output,
    hints: &mut Vec<Q::Hints>,
    work: &mut CostCounters,
    chunk: usize,
) -> Result<(), MicroError>
where
    P: MathPolicy + 'static,
    Q: Provider<P, Input = ThermoBatch> + 'static,
    Q::Output: Clone + 'static,
    Q::Hints: 'static,
{
    eval_chunked_on::<P, Q>(
        crate::pool::global(),
        inner,
        key,
        input,
        out,
        hints,
        work,
        chunk,
    )
}

/// [`eval_chunked`] on a given pool.
///
/// # Errors
///
/// The first error of a chunk, in chunk order.
#[allow(clippy::too_many_arguments)]
pub fn eval_chunked_on<P, Q>(
    pool: &crate::pool::Pool,
    inner: &Arc<Q>,
    key: BatchKey,
    input: &ThermoBatch,
    out: &mut Q::Output,
    hints: &mut Vec<Q::Hints>,
    work: &mut CostCounters,
    chunk: usize,
) -> Result<(), MicroError>
where
    P: MathPolicy + 'static,
    Q: Provider<P, Input = ThermoBatch> + 'static,
    Q::Output: Clone + 'static,
    Q::Hints: 'static,
{
    let n = input.len();
    let chunk = chunk.max(1);
    let n_chunks = n.div_ceil(chunk);
    if n_chunks <= 1 || pool.threads() <= 1 {
        if hints.is_empty() {
            hints.push(Q::Hints::default());
        }
        return inner.eval_batch(key, input, out, &mut hints[0], work);
    }
    hints.resize_with(hints.len().max(n_chunks), Q::Hints::default);
    let hs: Arc<Vec<Mutex<Q::Hints>>> =
        Arc::new(hints.drain(..).map(Mutex::new).collect());
    let shared_input = Arc::new(input.clone());
    let (q, h2, inp) = (Arc::clone(inner), Arc::clone(&hs), shared_input);
    let results = crate::pool::map_chunks(pool, n_chunks, move |c| {
        let lo = c * chunk;
        let sub = slice_batch(&inp, lo..(lo + chunk).min(n));
        let mut o = Q::Output::default();
        let mut w = CostCounters::default();
        let k = BatchKey {
            model_number: key.model_number,
            chunk: u32::try_from(c).unwrap_or(u32::MAX),
        };
        let mut h = h2[c].lock().map_err(|_| MicroError::Oracle {
            provider: "chunked",
            message: "poisoned hints".into(),
        })?;
        q.eval_batch(k, &sub, &mut o, &mut h, &mut w)?;
        Ok::<_, MicroError>((o, w))
    });
    // Hints back to the caller (a late worker may still hold the job).
    hints.extend(hs.iter().map(|m| {
        m.lock().map_or_else(
            |_| Q::Hints::default(),
            |mut g| std::mem::take(&mut *g),
        )
    }));
    let mut first = true;
    for (c, r) in results.into_iter().enumerate() {
        let (o, w) = r?;
        if first {
            // The first chunk's output carries any shape the provider sets
            // (a network's species count) before the per-zone resize.
            *out = o.clone();
            out.resize(n);
            first = false;
        }
        o.copy_into(out, c * chunk);
        add_counters(work, &w);
    }
    Ok(())
}

/// A provider evaluated zone-parallel in fixed chunks ([`eval_chunked`]).
#[derive(Debug, Clone)]
pub struct Chunked<Q> {
    /// The per-zone provider.
    pub inner: Arc<Q>,
    /// Zones per chunk.
    pub chunk: usize,
}

impl<Q> Chunked<Q> {
    /// `inner` in chunks of [`DEFAULT_CHUNK`] zones.
    pub fn new(inner: Q) -> Self {
        Self {
            inner: Arc::new(inner),
            chunk: DEFAULT_CHUNK,
        }
    }
}

impl<P, Q> Provider<P> for Chunked<Q>
where
    P: MathPolicy + 'static,
    Q: Provider<P, Input = ThermoBatch> + 'static,
    Q::Output: Clone + 'static,
    Q::Hints: 'static,
{
    type Input = ThermoBatch;
    type Output = Q::Output;
    type Hints = Vec<Q::Hints>;

    fn name(&self) -> &'static str {
        self.inner.name()
    }

    fn kind(&self) -> ProviderKind {
        self.inner.kind()
    }

    fn max_fidelity(&self) -> Fidelity {
        self.inner.max_fidelity()
    }

    fn eval_batch(
        &self,
        key: BatchKey,
        input: &ThermoBatch,
        out: &mut Q::Output,
        hints: &mut Vec<Q::Hints>,
        work: &mut CostCounters,
    ) -> Result<(), MicroError> {
        input.check(self.inner.name())?;
        let _wall =
            crate::timers::guard(if self.inner.name().contains("kap") {
                crate::timers::Slot::KapWall
            } else {
                crate::timers::Slot::NeuWall
            });
        eval_chunked::<P, Q>(
            &self.inner,
            key,
            input,
            out,
            hints,
            work,
            self.chunk,
        )
    }
}
