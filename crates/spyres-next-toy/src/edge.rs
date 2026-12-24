// SPDX-License-Identifier: GPL-3.0-or-later
//! Probe (`#2226`, edge prototype): a convective-core boundary that moves
//! continuously through the cells instead of jumping from face to face.
//!
//! The central convective region is mixed instantly (its mixing
//! coefficients are of order `1e27` in the implicit-diffusion rows, so
//! diffusion already mixes it completely in any step) up to a boundary
//! mass `m_b` that lies inside a cell. That edge cell is mixed in
//! proportion to the part of its mass inside `m_b`: with `f = (m_b -
//! m_in) / dm`, the region below `m_b` takes the mean composition `X_mix`
//! of the fully mixed cells plus `f dm` of the edge cell, and the edge
//! cell becomes `f X_mix + (1 - f) X_edge`. Species mass is conserved, and
//! the result is continuous in `m_b` as the boundary crosses a face.
//!
//! The boundary is placed in one of two ways ([`EdgeMode`]):
//! - `Sub`: where the Ledoux discriminant, interpolated linearly in mass
//!   between the last convective and the first radiative face, crosses
//!   zero. The radiative face carries the composition jump, so this is
//!   still the face-based criterion, only with a sub-cell position.
//! - `Conv`: where `grad_rad - grad_ad`, extrapolated linearly in mass
//!   from two faces inside the mixed region, crosses zero. Inside a mixed
//!   region the composition term vanishes, so this is the boundary seen
//!   from the convective side; the composition jump at the edge does not
//!   enter. This departs from MESA's face-based evaluation.
//!
//! Selected by the environment variable `PTIME_EDGE` (`sub` or `conv`);
//! a probe switch, not an interface.

use spyres_next_engine::state::State;
use spyres_next_num::MathPolicy;

use crate::profile::FaceProfile;
use crate::species::N_SPECIES;

/// Where the boundary of the central convective region is placed.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum EdgeMode {
    /// Face-based mixing by diffusion (the toy's default).
    Off,
    /// Sub-cell position of the Ledoux zero crossing.
    Sub,
    /// Zero of `grad_rad - grad_ad` extrapolated from inside the core.
    Conv,
    /// `Conv` with a guard: the Ledoux crossing when fewer than four
    /// cells lie inside it, and at most one cell of motion per step from
    /// the carried boundary.
    ConvGuarded,
}

/// The mode selected by `PTIME_EDGE`.
#[must_use]
pub fn mode() -> EdgeMode {
    match std::env::var("PTIME_EDGE").as_deref() {
        Ok("sub") => EdgeMode::Sub,
        Ok("conv") => EdgeMode::Conv,
        Ok("convg") => EdgeMode::ConvGuarded,
        _ => EdgeMode::Off,
    }
}

thread_local! {
    /// Boundary mass (g) of the last core mixing on this thread, for the
    /// history output of the probe.
    pub static LAST_MB: std::cell::Cell<Option<f64>> = const { std::cell::Cell::new(None) };
}

/// Mass inside face `j` (g), with the centre as face `nz` at zero mass.
fn m_at(m_face: &[f64], j: usize) -> f64 {
    m_face.get(j).copied().unwrap_or(0.0)
}

/// Edge cell `p` and the fraction `f` of its mass inside `m_b`:
/// `m_at(p + 1) < m_b <= m_at(p)`.
fn edge_cell(m_face: &[f64], dm: &[f64], m_b: f64) -> (usize, f64) {
    let nz = dm.len();
    let mut p = 0;
    while p + 1 < nz && m_at(m_face, p + 1) >= m_b {
        p += 1;
    }
    (p, ((m_b - m_at(m_face, p + 1)) / dm[p]).clamp(0.0, 1.0))
}

/// The Ledoux crossing of the central convective run, interpolated
/// linearly in mass between its last convective and first radiative face.
fn ledoux_edge<P: MathPolicy>(run: &FaceProfile<P>) -> Option<f64> {
    let nz = run.y_conv.len();
    if nz < 4 || run.y_conv[nz - 1] <= 0.0 {
        return None;
    }
    let mut kc = nz - 1;
    while kc > 1 && run.y_conv[kc - 1] > 0.0 {
        kc -= 1;
    }
    let (y_in, y_out) = (run.y_conv[kc], run.y_conv[kc - 1]);
    let (m_in, m_out) = (m_at(&run.m_face, kc), m_at(&run.m_face, kc - 1));
    Some(if y_out > 0.0 {
        m_out
    } else {
        m_in + (m_out - m_in) * y_in / (y_in - y_out)
    })
}

/// Zero of `grad_rad - grad_ad` extrapolated linearly in mass from the
/// two faces inside the cell that holds the boundary, starting from
/// `m0`; `None` when the profile does not decrease outward there.
fn conv_edge<P: MathPolicy>(inner: &FaceProfile<P>, m0: f64) -> Option<f64> {
    let nz = inner.y_conv.len();
    let s = |j: usize| inner.grad_rad[j] - inner.grad_ad[j];
    let mut m_b = m0;
    for _ in 0..3 {
        let mut j1 = 1;
        while j1 < nz && m_at(&inner.m_face, j1) >= m_b {
            j1 += 1;
        }
        let (ja, jb) = (j1 + 1, j1 + 2);
        if jb >= nz {
            return None;
        }
        let (sa, sb) = (s(ja), s(jb));
        if !(sa < sb) || sa <= 0.0 {
            return None;
        }
        let (ma, mb) = (m_at(&inner.m_face, ja), m_at(&inner.m_face, jb));
        m_b = ma + (ma - mb) * sa / (sb - sa);
    }
    Some(m_b)
}

/// Sub-cell core edge carried between steps: the edge cell holds a mixed
/// inner part (fraction `f` of its mass) and an unmixed outer part, so
/// that the edge cell is not partly remixed again at every step.
#[derive(Debug, Clone, Default)]
pub struct EdgeTracker {
    /// Boundary mass (g) after the last accepted mixing.
    prev: Option<f64>,
}

impl EdgeTracker {
    /// A tracker with no previous boundary.
    #[must_use]
    pub const fn new() -> Self {
        Self { prev: None }
    }

    /// Mixes the central region of `state` up to the new boundary and
    /// zeroes the diffusion coefficients `a` (per face) of the faces it
    /// handles. `run` places the Ledoux crossing (start estimate and `Sub`
    /// mode); `inner` gives `grad_rad - grad_ad` for `Conv` mode. Does
    /// nothing in `Off` mode or without a central convective region.
    pub fn apply<P: MathPolicy>(
        &mut self,
        state: &mut State,
        run: &FaceProfile<P>,
        inner: &FaceProfile<P>,
        a: &mut [f64],
        mode: EdgeMode,
    ) {
        if mode == EdgeMode::Off {
            return;
        }
        let Some(sub) = ledoux_edge(run) else {
            self.prev = None;
            LAST_MB.with(|c| c.set(Some(0.0)));
            return;
        };
        let m_b = match mode {
            EdgeMode::Conv => {
                conv_edge(inner, self.prev.unwrap_or(sub)).unwrap_or(sub)
            }
            EdgeMode::ConvGuarded => {
                let (p_sub, _) = edge_cell(&run.m_face, &state.dm, sub);
                let cells_inside = state.n_zones().saturating_sub(p_sub + 1);
                if cells_inside < 4 {
                    sub
                } else {
                    let raw = conv_edge(inner, self.prev.unwrap_or(sub))
                        .unwrap_or(sub);
                    match self.prev {
                        Some(m0) => {
                            let (p0, _) = edge_cell(&run.m_face, &state.dm, m0);
                            let d = state.dm[p0];
                            raw.clamp(m0 - d, m0 + d)
                        }
                        None => raw,
                    }
                }
            }
            _ => sub,
        };
        let m_face = &run.m_face;
        let nz = state.n_zones();
        // Pre-mixing reconstruction: cells uniform, except the previous
        // edge cell, whose inner part (fraction f0) is taken to have the
        // composition of the cell inside it and whose outer part holds the
        // rest of its species mass.
        let prev = self.prev.map(|m| edge_cell(m_face, &state.dm, m));
        let (p1, f1) = edge_cell(m_face, &state.dm, m_b);
        for s in 0..N_SPECIES {
            let col = state.x.species(s).to_vec();
            // (inner composition, outer composition) of each cell.
            let part = |j: usize| -> (f64, f64) {
                match prev {
                    Some((p0, f0))
                        if j == p0 && f0 > 0.0 && f0 < 1.0 && j + 1 < nz =>
                    {
                        let xin = col[j + 1];
                        let xout = ((col[j] - f0 * xin) / (1.0 - f0)).max(0.0);
                        (xin, xout)
                    }
                    _ => (col[j], col[j]),
                }
            };
            let f0_of = |j: usize| match prev {
                Some((p0, f0)) if j == p0 => f0,
                _ => 0.0,
            };
            // Species mass of the material below m_b, and of the outer
            // part of the new edge cell.
            let mut below = 0.0;
            for j in (p1 + 1)..nz {
                below += state.dm[j] * col[j];
            }
            let dmp = state.dm[p1];
            let (xin, xout) = part(p1);
            let f0 = f0_of(p1);
            // Mass of the edge cell's inner sub-part below m_b, by layer.
            let in_low = f0.min(f1) * dmp;
            let out_low = (f1 - f0).max(0.0) * dmp;
            below += in_low * xin + out_low * xout;
            let mass_below = m_at(m_face, p1 + 1) + f1 * dmp;
            let x_mix = below / mass_below;
            let cell_total = dmp * col[p1];
            let edge_outer = cell_total - in_low * xin - out_low * xout;
            let col = state.x.species_mut(s);
            for v in col.iter_mut().skip(p1 + 1) {
                *v = x_mix;
            }
            col[p1] = (f1 * dmp * x_mix + edge_outer) / dmp;
        }
        for (j, v) in a.iter_mut().enumerate() {
            if j >= p1 {
                *v = 0.0;
            }
        }
        self.prev = Some(m_b);
        LAST_MB.with(|c| c.set(Some(m_b)));
    }
}
