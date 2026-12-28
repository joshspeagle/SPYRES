// SPDX-License-Identifier: GPL-3.0-or-later
//! Prototype (lab): the edge of a central mixed core as an unknown of the
//! step, at any mass inside a layer.
//!
//! The edge mass `M1` at the end of the step is where `gradr - grad_ad`
//! falls to zero on the convective side: mass, luminosity, pressure and
//! temperature of the face itself, opacity and `grad_ad` of the core. In the
//! first pass it is predicted from the last two accepted edges; the second
//! pass reads it from the structure the first one solved.
//!
//! Between the start edge `M0` and `M1` each cell gets a target hydrogen:
//! that of the core at the end of the step below `min(M0, M1)` and in
//! ground the core gains; in ground it leaves, that of the core when the
//! edge passed (linear in time and in mass); its own above. Conservation
//! turns the targets into one coefficient per face,
//! `a dt = sum_outer dm (X_old - T) / (T_out - T_in)`,
//! used for every species.

use spyres_next_engine::state::State;

use crate::mlt::MixClass;
use crate::snap::{Reader, Writer};

/// Spread of hydrogen inside the mixed core over the largest in the star.
const FLAT: f64 = 1e-6;
/// Below this central hydrogen the plain scheme runs.
const X_MIN: f64 = 1e-6;
/// Minimum `Δln T` span across the outer-core stencil before forming slopes.
const EDGE_SLOPE_DLNT_MIN: f64 = 1e-6;
/// Relative tolerance matching the accepted edge's end age to the next start.
const EDGE_AGE_MATCH_REL: f64 = 1e-9;
/// Caps step ratio `dt / dt_prev` in the linear edge predictor after a jump.
const EDGE_EXTRAP_RATIO_CAP: f64 = 2.0;
/// Falls back from trend extrapolation when the core moves more than 20%.
const EDGE_PREDICT_REL_GATE: f64 = 0.2;
/// Floors predicted end-of-step central hydrogen at 5% of its start value.
const EDGE_XC_FLOOR_FRAC: f64 = 0.05;
/// Initial fractional central-hydrogen drop guess with no accepted history.
const EDGE_INITIAL_DXC_FRAC: f64 = 1e-3;
/// Dimensionless inverse mixing timescale enforcing homogenization in the core.
const EDGE_FULL_MIX_RATE: f64 = 1e10;
/// Relative mass floor below which cumulative flux is treated as zero.
const EDGE_ZERO_FLUX_REL: f64 = 1e-14;
/// Relative target-gradient threshold above which opposite-sign fallback is counted.
const EDGE_FALLBACK_GRAD_REL: f64 = 1e-12;

/// An edge at the end of an accepted step.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Past {
    age: f64,
    dt: f64,
    m: f64,
    m_prev: f64,
    /// Change of central hydrogen over the step.
    dxc: f64,
}

/// The first pass's record within a try.
#[derive(Debug, Clone, PartialEq)]
struct Try {
    age: f64,
    dt: f64,
    x0: Vec<f64>,
    m0: f64,
    passes: usize,
    m1: f64,
    xc1: f64,
}

/// Memory of the edge between steps and passes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EdgeMem {
    past: Option<Past>,
    now: Option<Try>,
    /// Opposite-sign fallback faces counted in the most recent `apply` call.
    last_fallback_faces: usize,
    /// Opposite-sign fallback faces summed across all calls since start.
    fallback_faces_total: usize,
}

/// What the edge law reads: per face the radiative gradient, per cell the
/// opacity, `grad_ad` and `ln T`.
#[derive(Debug, Clone, Copy)]
pub struct EdgeInputs<'a> {
    /// `gradr` at each face (dimensionless).
    pub grad_rad: &'a [f64],
    /// Opacity of each cell (cm^2/g).
    pub kap: &'a [f64],
    /// `grad_ad` of each cell (dimensionless).
    pub grad_ad: &'a [f64],
    /// `ln T` of each cell (T in K).
    pub ln_t: &'a [f64],
}

impl EdgeInputs<'_> {
    /// `gradr - grad_ad` at each face with the core's composition on both
    /// sides. Mass, luminosity, pressure and temperature are continuous at
    /// the edge and are the face's own; a cell outside `flat..` takes the
    /// opacity and `grad_ad` of the core, continued in `ln T` from its
    /// outermost cells.
    fn excess(&self, dm: &[f64], flat: usize) -> Vec<f64> {
        let nz = dm.len();
        let (p, q) = (flat.min(nz - 1), (flat + 3).min(nz - 1));
        let dt = self.ln_t[q] - self.ln_t[p];
        let slope = |u: f64, v: f64| {
            if dt > EDGE_SLOPE_DLNT_MIN {
                (v - u) / dt
            } else {
                0.0
            }
        };
        let sk =
            slope(spyres_math::log(self.kap[p]), spyres_math::log(self.kap[q]));
        let sg = slope(self.grad_ad[p], self.grad_ad[q]);
        let core = |k: usize| {
            if k >= flat {
                return (self.kap[k], self.grad_ad[k]);
            }
            let d = self.ln_t[k] - self.ln_t[p];
            (
                self.kap[p] * spyres_math::exp(sk * d),
                self.grad_ad[p] + sg * d,
            )
        };
        let mut y = vec![-1.0; nz];
        for k in 1..nz {
            let w = dm[k] / (dm[k - 1] + dm[k]);
            let own = w * self.kap[k - 1] + (1.0 - w) * self.kap[k];
            let ((k0, g0), (k1, g1)) = (core(k - 1), core(k));
            y[k] = self.grad_rad[k] * (w * k0 + (1.0 - w) * k1) / own
                - (w * g0 + (1.0 - w) * g1);
        }
        y
    }
}

impl EdgeMem {
    /// The accepted step's edge becomes the start of the next.
    pub fn accept(&mut self) {
        if let Some(t) = self.now.take() {
            self.past = Some(Past {
                age: t.age + t.dt,
                dt: t.dt,
                m: t.m1,
                m_prev: t.m0,
                dxc: t.xc1 - t.x0[t.x0.len() - 1],
            });
        }
    }

    /// Whether the last call was a second or later pass of its try.
    #[must_use]
    pub fn later_pass(&self) -> bool {
        self.now.as_ref().is_some_and(|t| t.passes > 1)
    }

    /// Opposite-sign fallback faces counted in the most recent `apply` call.
    #[must_use]
    pub const fn last_fallback_faces(&self) -> usize {
        self.last_fallback_faces
    }

    /// Opposite-sign fallback faces summed across all calls.
    #[must_use]
    pub const fn fallback_faces_total(&self) -> usize {
        self.fallback_faces_total
    }

    /// A rejected try leaves the start as it was.
    pub fn reject(&mut self) {
        self.now = None;
        self.last_fallback_faces = 0;
    }

    /// Appends this edge memory to a restart snapshot.
    pub fn snapshot(&self, w: &mut Writer) {
        w.tag(self.past.is_some());
        if let Some(p) = &self.past {
            w.num(p.age).num(p.dt).num(p.m).num(p.m_prev).num(p.dxc);
        }
        w.tag(self.now.is_some());
        if let Some(t) = &self.now {
            w.num(t.age)
                .num(t.dt)
                .vec(&t.x0)
                .num(t.m0)
                .count(t.passes)
                .num(t.m1)
                .num(t.xc1);
        }
        w.count(self.last_fallback_faces)
            .count(self.fallback_faces_total);
    }

    /// Restores this edge memory from a restart snapshot.
    ///
    /// # Errors
    /// When the snapshot does not match [`EdgeMem::snapshot`].
    pub fn restore(&mut self, r: &mut Reader<'_>) -> Result<(), String> {
        let past = if r.tag()? {
            Some(Past {
                age: r.num()?,
                dt: r.num()?,
                m: r.num()?,
                m_prev: r.num()?,
                dxc: r.num()?,
            })
        } else {
            None
        };
        let now = if r.tag()? {
            Some(Try {
                age: r.num()?,
                dt: r.num()?,
                x0: r.vec()?,
                m0: r.num()?,
                passes: r.count()?,
                m1: r.num()?,
                xc1: r.num()?,
            })
        } else {
            None
        };
        let last_fallback_faces = r.count()?;
        let fallback_faces_total = r.count()?;
        self.past = past;
        self.now = now;
        self.last_fallback_faces = last_fallback_faces;
        self.fallback_faces_total = fallback_faces_total;
        Ok(())
    }

    /// Replaces the convective coefficients `a` (g/s, `nz + 1`) in the core's
    /// edge zone; `x` is hydrogen of `state`, `classes` is each face's
    /// [`MixClass`], and `inputs` is what the edge law reads. Non-convective
    /// faces outside the core are never cleared. Returns the edge (g), or
    /// `None` where the plain scheme stays.
    #[allow(clippy::too_many_lines)]
    pub fn apply(
        &mut self,
        state: &State,
        x: &[f64],
        classes: &[MixClass],
        inputs: EdgeInputs<'_>,
        dt: f64,
        a: &mut [f64],
    ) -> Option<f64> {
        self.last_fallback_faces = 0;
        let nz = x.len();
        if nz < 2 || classes.len() != nz {
            return None;
        }
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + state.dm[k];
        }
        #[allow(clippy::float_cmp)]
        let later = self
            .now
            .as_ref()
            .is_some_and(|t| t.age == state.age && t.dt == dt);
        let xc = x[nz - 1];
        if xc < X_MIN {
            self.past = None;
            self.now = None;
            return None;
        }
        let x_max = x.iter().fold(0.0_f64, |u, v| u.max(*v));
        // Innermost cell that does not have the core's composition.
        let flat = (0..nz)
            .rev()
            .find(|&k| (x[k] - xc).abs() > FLAT * x_max)
            .map_or(0, |k| k + 1);
        let excess = inputs.excess(&state.dm, flat);
        let law = edge_law(&m, &excess);
        if !later {
            let m0 = match &self.past {
                Some(p)
                    if (p.age - state.age).abs()
                        <= EDGE_AGE_MATCH_REL * (state.age.abs() + dt) =>
                {
                    p.m
                }
                _ => {
                    self.past = None;
                    law
                }
            };
            self.now = Some(Try {
                age: state.age,
                dt,
                x0: x.to_vec(),
                m0,
                passes: 0,
                m1: m0,
                xc1: xc,
            });
        }
        let past = self.past;
        let t = self.now.as_mut()?;
        t.passes += 1;
        let xc0 = t.x0[nz - 1];
        let (m1, xc1) = if later {
            (law, xc)
        } else if let Some(p) = past {
            let w = (dt / p.dt).min(EDGE_EXTRAP_RATIO_CAP);
            let m1 = if law > 0.0
                && (law - p.m).abs() < EDGE_PREDICT_REL_GATE * p.m
            {
                p.m + w * (p.m - p.m_prev)
            } else {
                law
            };
            (m1, (xc + w * p.dxc).max(EDGE_XC_FLOOR_FRAC * xc))
        } else {
            (law, xc * (1.0 - EDGE_INITIAL_DXC_FRAC))
        };
        let m1 = m1.clamp(0.0, m[0]);
        t.m1 = m1;
        t.xc1 = xc1;
        let top = m1.max(t.m0);
        // Outermost cell of the zone: the one holding `top`.
        let k_out = (0..nz).rev().find(|&k| m[k] >= top).unwrap_or(0);
        let (lo, retreat) = (m1.min(t.m0), t.m0 > m1);
        let mut target = vec![0.0; nz];
        for k in k_out..nz {
            let (i, o) = (m[k + 1], m[k]);
            let seg = |a: f64, b: f64| (b.min(o) - a.max(i)).max(0.0);
            // Hydrogen the cell held outside the start edge.
            let held = seg(0.0, t.m0);
            let own = (t.x0[k] * state.dm[k] - held * xc0).max(0.0);
            let out0 = seg(t.m0, f64::INFINITY);
            let out1 = seg(top, f64::INFINITY);
            let mut h = seg(0.0, lo) * xc1;
            if retreat {
                let (u, v) = (m1.max(i), t.m0.min(o));
                if v > u {
                    let s = (0.5 * (u + v) - m1) / (t.m0 - m1);
                    h += (v - u) * (xc1 + (xc0 - xc1) * s);
                }
            } else {
                h += seg(t.m0, m1) * xc1;
            }
            if out0 > 0.0 {
                h += own * out1 / out0;
            }
            target[k] = h / state.dm[k];
        }
        // Largest coefficient outside the core edge: skip rotational mixing
        // faces so external rotational diffusion is preserved, matching the
        // prototype on all non-rotating stars.
        let mut big: f64 = 0.0;
        for k in k_out + 1..nz {
            let conv_a = if classes[k] != MixClass::Rotation {
                a[k]
            } else {
                0.0
            };
            big = big.max(conv_a).max(EDGE_FULL_MIX_RATE * state.dm[k] / dt);
        }
        // Remove faces immediately outside the core edge; stop at any
        // rotational mixing face.
        let mut k = k_out;
        while k > 0 && classes[k] != MixClass::Rotation && a[k] > 0.0 {
            a[k] = 0.0;
            k -= 1;
        }
        let mut flux = 0.0;
        let mut fallback_faces = 0_usize;
        for k in k_out..nz - 1 {
            flux += state.dm[k] * (t.x0[k] - target[k]);
            if m[k + 1] <= lo && m[k] <= lo {
                // Both sides fully mixed.
                a[k + 1] =
                    a[k + 1].max(EDGE_FULL_MIX_RATE * state.dm[k + 1] / dt);
                continue;
            }
            let d = target[k] - target[k + 1];
            a[k + 1] = if flux.abs() <= EDGE_ZERO_FLUX_REL * state.dm[k] {
                0.0
            } else if d * flux > 0.0 && (flux / d).is_finite() {
                (flux / d / dt).min(big)
            } else {
                if d.abs() > EDGE_FALLBACK_GRAD_REL * x_max {
                    fallback_faces += 1;
                }
                big
            };
        }
        self.last_fallback_faces = fallback_faces;
        self.fallback_faces_total += fallback_faces;
        crate::diag::set(
            "edge",
            format!(
                "pass {} M0 {:.6e} M1 {:.6e} law {:.6e} k {k_out} \
                 flat {flat} fallback {fallback_faces}",
                t.passes, t.m0, m1, law
            ),
        );
        Some(m1)
    }
}

/// Mass (g) where the excess `y` first reaches zero going outward; `0`
/// without a convective centre.
fn edge_law(m: &[f64], y: &[f64]) -> f64 {
    let mut k = y.len() - 1;
    if y[k] <= 0.0 {
        return 0.0;
    }
    while k > 1 && y[k - 1] > 0.0 {
        k -= 1;
    }
    if k == 1 {
        return m[1];
    }
    m[k] + (m[k - 1] - m[k]) * y[k] / (y[k] - y[k - 1])
}

#[cfg(test)]
mod tests {
    use spyres_next_engine::state::SpeciesMajor;

    use super::*;

    fn state_of(dm: &[f64], x: &[f64], age: f64, dt: f64) -> State {
        let nz = dm.len();
        let mut comp = SpeciesMajor::zeros(1, nz);
        for (k, &v) in x.iter().enumerate() {
            comp.set(0, k, v);
        }
        State {
            dm: dm.to_vec(),
            ln_rho: vec![0.0; nz],
            ln_t: vec![16.0; nz],
            ln_r: vec![10.0; nz],
            lum: vec![1.0; nz],
            x: comp,
            age,
            dt,
            ..State::default()
        }
    }

    /// Implicit-diffusion solve `x - a*dt/dm * delta_x = x0` (tridiagonal).
    fn solve_implicit(dm: &[f64], a: &[f64], dt: f64, x0: &[f64]) -> Vec<f64> {
        let nz = dm.len();
        let mut lo = vec![0.0; nz];
        let mut up = vec![0.0; nz];
        for k in 1..nz {
            lo[k] = a[k] * dt / dm[k];
            up[k - 1] = a[k] * dt / dm[k - 1];
        }
        let mut c = vec![0.0; nz];
        let mut d = vec![0.0; nz];
        let mut ex_prev = 0.0;
        let mut piv_prev = 1.0;
        for k in 0..nz {
            let ex = 1.0 + lo[k] * (ex_prev / piv_prev);
            let piv = up[k] + ex;
            c[k] = up[k] / piv;
            let num = if k > 0 {
                x0[k] + lo[k] * d[k - 1]
            } else {
                x0[k]
            };
            d[k] = num / piv;
            ex_prev = ex;
            piv_prev = piv;
        }
        let mut x = vec![0.0; nz];
        x[nz - 1] = d[nz - 1];
        for k in (0..nz - 1).rev() {
            x[k] = d[k] + c[k] * x[k + 1];
        }
        x
    }

    fn linear_inputs(
        nz: usize,
        dm: &[f64],
        m_zero: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + dm[k];
        }
        let grad_ad = vec![0.4; nz];
        let kap = vec![1.0; nz];
        let ln_t: Vec<f64> = (0..nz).map(|k| 15.0 + 0.1 * k as f64).collect();
        // `grad_rad = 0.4 + (m_zero - m[k]) / m[0]` crosses `grad_ad` at `m_zero`.
        let grad_rad: Vec<f64> =
            (0..nz).map(|k| 0.4 + (m_zero - m[k]) / m[0]).collect();
        (grad_rad, kap, grad_ad, ln_t)
    }

    #[test]
    fn edge_law_finds_exact_zero_of_synthetic_profile() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + dm[k];
        }
        let m_star = 4.37;
        let y: Vec<f64> = (0..nz).map(|k| m_star - m[k]).collect();
        let got = edge_law(&m, &y);
        assert!(
            (got - m_star).abs() <= 1e-12 * m_star,
            "got {got} vs {m_star}"
        );
    }

    #[test]
    fn hydrogen_mass_is_conserved_to_rounding_over_step() {
        let nz = 10;
        let dm = vec![1.0e32; nz];
        let x_old = vec![0.7, 0.7, 0.65, 0.55, 0.45, 0.3, 0.3, 0.3, 0.3, 0.3];
        let dt = 1.0e13;
        let total = 1.0e33;

        for m_zero in [6.3e32, 3.4e32] {
            let s = state_of(&dm, &x_old, 0.0, dt);
            let (gr, kap, gad, lt) = linear_inputs(nz, &dm, m_zero);
            let inputs = EdgeInputs {
                grad_rad: &gr,
                kap: &kap,
                grad_ad: &gad,
                ln_t: &lt,
            };
            let classes = vec![MixClass::Convective; nz];
            let mut a = vec![1.0e30; nz + 1];
            let mut edge = EdgeMem::default();
            let got = edge.apply(&s, &x_old, &classes, inputs, dt, &mut a);
            assert!(got.is_some());
            let x_new = solve_implicit(&dm, &a, dt, &x_old);
            let h0: f64 = dm.iter().zip(&x_old).map(|(m, x)| m * x).sum();
            let h1: f64 = dm.iter().zip(&x_new).map(|(m, x)| m * x).sum();
            assert!(
                (h1 - h0).abs() <= 1e-14 * h0,
                "m_zero={m_zero}: h0={h0:.16e} h1={h1:.16e}"
            );
            assert!(m_zero <= total);
        }
    }

    #[test]
    fn growing_and_shrinking_core_match_fine_substepped_reference() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.6, 0.5, 0.35, 0.3, 0.3, 0.3, 0.3, 0.3];
        let classes = vec![MixClass::Convective; nz];

        for (m_start, m_end) in [(4.2, 6.2), (6.2, 4.2)] {
            let dt = 16.0;
            // Coarse single step using `m_start` as accepted start edge.
            let mut edge_c = EdgeMem::default();
            let s0 = state_of(&dm, &x0, 0.0, 1.0);
            let (gr0, kap0, gad0, lt0) = linear_inputs(nz, &dm, m_start);
            let mut a0 = vec![1.0e2; nz + 1];
            edge_c.apply(
                &s0,
                &x0,
                &classes,
                EdgeInputs {
                    grad_rad: &gr0,
                    kap: &kap0,
                    grad_ad: &gad0,
                    ln_t: &lt0,
                },
                1.0,
                &mut a0,
            );
            edge_c.accept();
            let sc = state_of(&dm, &x0, 1.0, dt);
            let (grc, kapc, gadc, ltc) = linear_inputs(nz, &dm, m_end);
            let inputs_c = EdgeInputs {
                grad_rad: &grc,
                kap: &kapc,
                grad_ad: &gadc,
                ln_t: &ltc,
            };
            // Match the coupled engine's 2-pass step (pass 1 predicts from
            // `past.dxc`, pass 2 evaluates at `law = m_end` with `xc1 = xc`).
            let mut ac1 = vec![1.0e2; nz + 1];
            edge_c.apply(&sc, &x0, &classes, inputs_c, dt, &mut ac1);
            let mut ac = vec![1.0e2; nz + 1];
            let mc = edge_c
                .apply(&sc, &x0, &classes, inputs_c, dt, &mut ac)
                .expect("edge mass");
            let xc = solve_implicit(&dm, &ac, dt, &x0);

            // 16x fine substepped reference with linear edge motion.
            let n_sub = 16_usize;
            let h = dt / n_sub as f64;
            let mut edge_f = edge_c.clone();
            edge_f.past = Some(Past {
                age: 1.0,
                dt: h,
                m: m_start,
                m_prev: m_start,
                dxc: 0.0,
            });
            edge_f.now = None;
            let mut xf = x0.clone();
            let mut mf = m_start;
            for j in 0..n_sub {
                let frac = (j + 1) as f64 / n_sub as f64;
                let mj = m_start + frac * (m_end - m_start);
                let sj = state_of(&dm, &xf, 1.0 + j as f64 * h, h);
                let (grj, kapj, gadj, ltj) = linear_inputs(nz, &dm, mj);
                let inputs_j = EdgeInputs {
                    grad_rad: &grj,
                    kap: &kapj,
                    grad_ad: &gadj,
                    ln_t: &ltj,
                };
                // Run both passes of the substep (pass 1 predicts, pass 2 uses
                // `law = mj`), matching the coupled engine; a single pass per
                // substep gets pinned inside EDGE_PREDICT_REL_GATE and then
                // extrapolates past `m_end`.
                let mut aj = vec![1.0e2; nz + 1];
                edge_f.apply(&sj, &xf, &classes, inputs_j, h, &mut aj);
                let mut aj2 = vec![1.0e2; nz + 1];
                mf = edge_f
                    .apply(&sj, &xf, &classes, inputs_j, h, &mut aj2)
                    .expect("substep edge mass");
                xf = solve_implicit(&dm, &aj2, h, &xf);
                edge_f.accept();
            }

            assert!((mc - m_end).abs() <= 1e-12);
            assert!((mf - m_end).abs() <= 1e-12);
            let h_c: f64 = dm.iter().zip(&xc).map(|(m, x)| m * x).sum();
            let h_f: f64 = dm.iter().zip(&xf).map(|(m, x)| m * x).sum();
            assert!((h_c - h_f).abs() <= 1e-12 * h_f);

            // Derived cell-by-cell, central-X, and fuel-intake bounds:
            // - Shrinking (6.2 -> 4.2): both coarse and fine leave the same
            //   core composition (`1.85 / 6.0 = 0.30833333`), so diffs come
            //   only from finite `EDGE_FULL_MIX_RATE` (`1e10`) relaxation.
            // - Growing (4.2 -> 6.2): exact end state has `xc = (1.85 + 0.1)/6.2`
            //   and `x[3] = 0.8*0.5 + 0.2*xc`. On the substepped run, `target`
            //   in the partially swept edge cell `k=3` lags by at most the
            //   change in `xc` across `k=3` (`m=6.0 -> 6.2`), bounding every
            //   cell error by `dm_swept * (xc_end - xc_base) = 0.2 * 0.006183
            //   = 1.24e-3` (measured max `2.42e-4` at `k=3`, `4.04e-5` in core).
            let cell_bound = if m_end > m_start {
                let xc_base = 1.85 / 6.0;
                let xc_end = (1.85 + 0.2 * 0.5) / 6.2;
                0.2 * (xc_end - xc_base)
            } else {
                1.0e-7
            };
            for k in 0..nz {
                assert!(
                    (xc[k] - xf[k]).abs() <= cell_bound,
                    "m {m_start}->{m_end} cell {k}: xc={} xf={} bound={cell_bound:.3e}",
                    xc[k],
                    xf[k]
                );
            }
            assert!(
                (xc[nz - 1] - xf[nz - 1]).abs() <= cell_bound,
                "m {m_start}->{m_end} center X: {} vs {}",
                xc[nz - 1],
                xf[nz - 1]
            );
            // Fuel taken into the fully mixed inner core (`k=6..10`, mass 0..4).
            let fuel_c: f64 = (6..nz).map(|k| dm[k] * (xc[k] - x0[k])).sum();
            let fuel_f: f64 = (6..nz).map(|k| dm[k] * (xf[k] - x0[k])).sum();
            let core_inner_mass: f64 = (6..nz).map(|k| dm[k]).sum();
            assert!(
                (fuel_c - fuel_f).abs() <= core_inner_mass * cell_bound,
                "m {m_start}->{m_end} fuel: {fuel_c} vs {fuel_f}"
            );
            if m_end > m_start {
                let xc_exact = (1.85 + 0.2 * 0.5) / 6.2;
                let x3_exact = 0.8 * 0.5 + 0.2 * xc_exact;
                assert!((xc[nz - 1] - xc_exact).abs() <= 1.0e-6);
                assert!((xc[3] - x3_exact).abs() <= 1.0e-6);
            }
        }
    }

    #[test]
    fn snapshot_and_restore_repeat_edge_mem_bit_for_bit() {
        let nz = 8;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.6, 0.4, 0.3, 0.3, 0.3, 0.3];
        let classes = vec![MixClass::Convective; nz];
        let (gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.6);
        let inputs = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
        };
        let s = state_of(&dm, &x0, 2.0, 1.0);

        let mut edge = EdgeMem::default();
        let mut a1 = vec![1.0e2; nz + 1];
        edge.apply(&s, &x0, &classes, inputs, 1.0, &mut a1);
        edge.accept();
        let mut w = Writer::default();
        edge.snapshot(&mut w);

        let s2 = state_of(&dm, &x0, 3.0, 1.0);
        let mut a_ref = vec![1.0e2; nz + 1];
        let m_ref = edge.apply(&s2, &x0, &classes, inputs, 1.0, &mut a_ref);
        let fb_ref = edge.last_fallback_faces();

        // Advance and mutate, then restore and repeat.
        edge.accept();
        let mut restored = EdgeMem::default();
        let mut r = Reader::new(&w.0);
        restored.restore(&mut r).expect("restore");
        r.finish().expect("finish");

        let mut a_got = vec![1.0e2; nz + 1];
        let m_got = restored.apply(&s2, &x0, &classes, inputs, 1.0, &mut a_got);
        assert_eq!(m_got.map(f64::to_bits), m_ref.map(f64::to_bits));
        assert_eq!(restored.last_fallback_faces(), fb_ref);
        assert_eq!(
            a_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            a_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    #[test]
    fn apply_stops_at_non_convective_face_and_counts_fallbacks() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.65, 0.55, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3];
        let (gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.4);
        let inputs = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
        };
        // Adjacent non-rotation faces (e.g. Overshoot/None) are cleared,
        // while the Rotation face and anything beyond it stay untouched.
        let mut classes = vec![MixClass::Convective; nz];
        classes[4] = MixClass::Overshoot;
        classes[3] = MixClass::Rotation;
        classes[2] = MixClass::Convective;
        let mut a = vec![5.0e3; nz + 1];
        let s = state_of(&dm, &x0, 0.0, 1.0);
        let mut edge = EdgeMem::default();
        edge.apply(&s, &x0, &classes, inputs, 1.0, &mut a);
        assert_eq!(a[4], 0.0);
        assert_eq!(a[3], 5.0e3);
        assert_eq!(a[2], 5.0e3);

        // Real opposite-sign flux vs target gradient (|d| > 1e-12 * x_max)
        // triggers fallback and counts it: at k_out=5 (m in [4.0, 5.0],
        // law=4.4), target[5] < target[6] gives d < 0 while x0[5] > target[5]
        // gives flux > 0.
        let x_inv = vec![0.1, 0.2, 0.3, 0.4, 0.6, 0.75, 0.8, 0.8, 0.8, 0.8];
        let s_inv = state_of(&dm, &x_inv, 0.0, 1.0);
        let mut a_inv = vec![1.0; nz + 1];
        let mut edge_inv = EdgeMem::default();
        edge_inv.apply(&s_inv, &x_inv, &classes, inputs, 1.0, &mut a_inv);
        assert!(edge_inv.last_fallback_faces() > 0);
        assert_eq!(
            edge_inv.fallback_faces_total(),
            edge_inv.last_fallback_faces()
        );

        // A flat core profile (|d| <= 1e-12 * x_max) does not count fallback.
        let x_flat = vec![0.7, 0.7, 0.7, 0.7, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5];
        let s_flat = state_of(&dm, &x_flat, 0.0, 1.0);
        let mut a_flat = vec![1.0; nz + 1];
        let mut edge_flat = EdgeMem::default();
        edge_flat.apply(&s_flat, &x_flat, &classes, inputs, 1.0, &mut a_flat);
        assert_eq!(edge_flat.last_fallback_faces(), 0);
    }
}
