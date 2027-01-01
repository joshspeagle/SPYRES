// SPDX-License-Identifier: GPL-3.0-or-later
//! `approx21` right-hand side as a compiled flux program (#2228, probe).
//!
//! The structure (every term of every species' `dY/dt`) is extracted once
//! from the frozen statements by the symbolic tracer. Terms with the same
//! abundance monomial and rate factors are one flux `phi_f`; species rates
//! are `dY_i/dt = sum_f nu_if phi_f`. Energy is `sum_f Q_f phi_f` with
//! `Q_f = -N_A c^2 sum_i nu_if m_i` formed once in extended precision, so
//! the mass-defect cancellation in `-N_A c^2 sum_i m_i dY_i/dt` (the frozen
//! formula, summed in `Quad`) never happens at run time.
//!
//! One fused pass gives value, `d/dT`, `d/drho` and, on request, the
//! Jacobian `d(dY_i/dt)/dY_j` and `d eps/dY_j`, by the product rule over
//! each flux's factors. The `Y` dependence of the special rates (the
//! equilibrium links and beta limits of `approx21_special_reactions`)
//! enters through their `dratdumdy1/2` partials.
//!
//! Semantics (#2228): with `Consistent` (default) a flux carrying the fake
//! Fe56 electron-capture factor (a step in `T`) has the derivative
//! `factor * d rate`; with `Frozen` it has none, as in MESA's derivative
//! pass, where the factor is set to zero (`net/private/net_approx21.f90:
//! 951-954`).
//!
//! Balance (#526): MESA `26.4.1` adds the `he3(a,g)` flux to the He4
//! equation twice (`net/private/net_approx21.f90:1105, 1110-1113`: `a2`
//! of the PP-chain block stays live into the CNO block), so each reaction
//! makes two He4 from one He3 and one H1 and four baryons appear. With
//! [`A21Balance::Conserving`] (the default) the flux is counted once; with
//! [`A21Balance::AsMesa`] twice, for comparisons with the frozen engine.
//! The energy follows the same fluxes (`Q_f` from the same `nu_if`).

use std::collections::HashMap;

use spyres_const::{AVO, CLIGHT};
use spyres_math::Quad;
use spyres_net::approx21::Approx21Indices;
use spyres_net::approx21_dydt::eval_fe56ec_fake_factor;
use spyres_net::NetGeneralInfo;

use crate::a21_trace::trace_dydt;
use crate::a21sym::{m3, Fac, S};
use crate::net::CompileError;
pub use crate::screen_plan::Semantics;

/// How the He4 equation counts the `he3(a,g)` flux (#526).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum A21Balance {
    /// Twice, as MESA `26.4.1` (`net/private/net_approx21.f90:1105,
    /// 1110-1113`): for comparisons with the frozen engine.
    AsMesa,
    /// Once: every flux conserves baryon number.
    #[default]
    Conserving,
}

impl A21Balance {
    /// The setting's name as printed in run records.
    #[must_use]
    pub fn name(self) -> &'static str {
        match self {
            Self::AsMesa => "as-mesa",
            Self::Conserving => "conserving",
        }
    }
}

/// Factor encoding in the flat program: rate `r` as `r`, `1 - rate(r)` as
/// `ONE_MINUS | r`, the fake factor as `FAKE`.
const ONE_MINUS: u32 = 1 << 30;
const FAKE: u32 = u32::MAX;

/// A compiled `approx21` right-hand side.
#[derive(Debug, Clone)]
pub struct A21Program {
    /// Number of species.
    pub ns: usize,
    /// Number of fluxes.
    pub nflux: usize,
    /// Number of traced terms (before merging into fluxes).
    pub nterms: usize,
    y_off: Vec<u32>,
    y_idx: Vec<u32>,
    f_off: Vec<u32>,
    f_code: Vec<u32>,
    fake: Vec<bool>,
    nu_off: Vec<u32>,
    nu_sp: Vec<u32>,
    nu_c: Vec<f64>,
    q: Vec<f64>,
    /// Per rate: the species its value depends on, and which partial
    /// array (`dratdumdy1` = 0, `dratdumdy2` = 1) holds the derivative.
    rate_dy: Vec<Vec<(u32, u8)>>,
    fake_in: f64,
    fake_tmin: f64,
    /// The fluxes packed for [`A21Program::eval_values`]; empty when a
    /// flux has more than [`VFLUX_MAX`] abundances or factors.
    vf: Vec<VFlux>,
}

/// The most abundances or rate factors of a flux packed in a [`VFlux`].
const VFLUX_MAX: usize = 4;

/// One flux of an [`A21Program`] in fixed-size arrays: its abundances
/// `y`, its factor codes `f` (as `f_code`), its stoichiometry range
/// `nu` in `nu_sp`/`nu_c`, and its energy coefficient `q`.
#[derive(Debug, Clone, Copy)]
struct VFlux {
    ny: u8,
    nf: u8,
    y: [u8; VFLUX_MAX],
    f: [u32; VFLUX_MAX],
    nu: (u16, u16),
    q: f64,
}

/// Output of [`A21Program::eval`].
#[derive(Debug, Clone, Default)]
pub struct A21Out {
    /// `dY_i/dt` (mol g^-1 s^-1).
    pub dydt: Vec<f64>,
    /// `d(dY_i/dt)/dT`.
    pub dfdt: Vec<f64>,
    /// `d(dY_i/dt)/drho`.
    pub dfdrho: Vec<f64>,
    /// `-N_A c^2 sum m_i dY_i/dt` (erg g^-1 s^-1).
    pub eps_total: f64,
    /// Its `T` derivative.
    pub deps_dt: f64,
    /// Its `rho` derivative.
    pub deps_drho: f64,
    /// `d(dY_i/dt)/dY_j` (s^-1), row-major (filled by `eval` with `jac`).
    pub jac: Vec<f64>,
    /// `d eps_total / dY_j` (filled with `jac`).
    pub deps_dy: Vec<f64>,
}

/// Rates entering the flux program: screened rates after the special
/// reactions, their `T` and `rho` partials, and the `Y` partials of the
/// special rates (`dratdumdy1`, `dratdumdy2`).
#[derive(Debug, Clone, Copy)]
pub struct A21Rates<'a> {
    /// Rates.
    pub rs: &'a [f64],
    /// `d rs / dT`.
    pub rs_t: &'a [f64],
    /// `d rs / drho`.
    pub rs_r: &'a [f64],
    /// First `Y` partials.
    pub dy1: &'a [f64],
    /// Second `Y` partials.
    pub dy2: &'a [f64],
}

/// Knuth `TwoSum` error-free accumulation into `(sum, rem)`.
///
/// Captures the exact rounding error of `*sum + x` into `*rem` for any
/// ordering of addends, eliminating catastrophic cancellation across
/// opposing nuclear fluxes without changing the `f64` order of operations.
/// Non-finite inputs bypass the error-free transform so `NaN`/`Inf` do not
/// poison `*rem`.
#[inline]
fn two_sum_add(sum: &mut f64, rem: &mut f64, x: f64) {
    let s = *sum + x;
    if s.is_finite() && x.is_finite() {
        let bb = s - *sum;
        *rem += (*sum - (s - bb)) + (x - bb);
    }
    *sum = s;
}

impl A21Program {
    /// Sets the fake Fe56 electron-capture factor and its threshold
    /// temperature (K), which a star sets on its network
    /// (`star/private/net.f90:747-748`).
    pub fn set_fe56ec(&mut self, factor: f64, min_t: f64) {
        self.fake_in = factor;
        self.fake_tmin = min_t;
    }

    /// Traces and compiles the network's `approx21` right-hand side, with
    /// the He4 equation balanced as `balance` says.
    ///
    /// # Errors
    /// When the network is not an `approx21` network.
    pub fn compile(
        g: &NetGeneralInfo,
        balance: A21Balance,
    ) -> Result<Self, CompileError> {
        if !g.doing_approx21 {
            return Err(CompileError("not an approx21 network".into()));
        }
        // Positions from this network's own definition (MESA keeps the last
        // defined approx21 net's positions in module globals, which the
        // frozen engine emulates; the new engine does not share them).
        let idx = Approx21Indices::try_from_net(g)
            .map_err(|e| CompileError(e.to_string()))?;
        let ns = g.num_isos;
        let nr = if idx.plus_co56 {
            spyres_net::APPROX21_CO56_NUM_REACTIONS
        } else {
            spyres_net::APPROX21_NUM_REACTIONS
        };
        let ysym: Vec<S> = (0..ns).map(S::y).collect();
        let rsym: Vec<S> = (0..nr).map(S::rate).collect();
        let mut terms: Vec<Vec<S>> = vec![Vec::new(); ns];
        trace_dydt(
            &idx,
            &ysym,
            &rsym,
            &rsym,
            false,
            0.0,
            0.0,
            g.fe56ec_n_neut,
            0.0,
            0.0,
            &mut terms,
        );
        if balance == A21Balance::Conserving {
            // Cancel the second count: the merged coefficient is 2 - 1.
            terms[idx.ihe4].push(-m3(
                ysym[idx.ihe3],
                ysym[idx.ihe4],
                rsym[idx.irhe3ag],
            ));
        }
        let mut key_of: HashMap<(Vec<usize>, Vec<Fac>), usize> = HashMap::new();
        let mut keys: Vec<(Vec<usize>, Vec<Fac>)> = Vec::new();
        let mut nus: Vec<Vec<(usize, f64)>> = Vec::new();
        let mut nterms = 0;
        for (i, ts) in terms.iter().enumerate() {
            for t in ts {
                nterms += 1;
                let key = (t.ys(), t.facs());
                let f = *key_of.entry(key.clone()).or_insert_with(|| {
                    keys.push(key);
                    nus.push(Vec::new());
                    keys.len() - 1
                });
                if let Some(e) = nus[f].iter_mut().find(|e| e.0 == i) {
                    e.1 += t.coef;
                } else {
                    nus[f].push((i, t.coef));
                }
            }
        }
        let avo_c2 = Quad::from_f64(AVO)
            * Quad::from_f64(CLIGHT)
            * Quad::from_f64(CLIGHT);
        let mut p = Self {
            ns,
            nflux: keys.len(),
            nterms,
            y_off: vec![0],
            y_idx: Vec::new(),
            f_off: vec![0],
            f_code: Vec::new(),
            fake: Vec::new(),
            nu_off: vec![0],
            nu_sp: Vec::new(),
            nu_c: Vec::new(),
            q: Vec::new(),
            rate_dy: vec![Vec::new(); nr],
            fake_in: g.fe56ec_fake_factor,
            fake_tmin: g.min_t_for_fe56ec_fake_factor,
            vf: Vec::new(),
        };
        for ((ys, fs), nu) in keys.iter().zip(&nus) {
            p.y_idx
                .extend(ys.iter().map(|&j| u32::try_from(j).unwrap()));
            p.y_off.push(u32::try_from(p.y_idx.len()).unwrap());
            let mut has_fake = false;
            for f in fs {
                p.f_code.push(match *f {
                    Fac::Rate(r) => u32::from(r),
                    Fac::OneMinus(r) => ONE_MINUS | u32::from(r),
                    Fac::Fake => {
                        has_fake = true;
                        FAKE
                    }
                });
            }
            p.f_off.push(u32::try_from(p.f_code.len()).unwrap());
            p.fake.push(has_fake);
            let mut xx = Quad::ZERO;
            for &(i, c) in nu {
                p.nu_sp.push(u32::try_from(i).unwrap());
                p.nu_c.push(c);
                xx += Quad::from_f64(c) * Quad::from_f64(g.mion[i]);
            }
            p.nu_off.push(u32::try_from(p.nu_sp.len()).unwrap());
            p.q.push((-avo_c2 * xx).to_f64());
        }
        p.vf = p.pack();
        // Y dependence of the special rates (approx21_special_reactions):
        // equilibrium links on neut or prot, the alpha links on both, and
        // the beta limits on he4 or h1.
        let i32_ = |j: usize| u32::try_from(j).unwrap();
        for r in [idx.ir1f54, idx.ir2f54, idx.irfe56_aux1, idx.irfe56_aux2] {
            p.rate_dy[r].push((i32_(idx.ineut), 0));
        }
        for r in [
            idx.irfe56_aux3,
            idx.irfe56_aux4,
            idx.ir3f54,
            idx.ir4f54,
            idx.ir5f54,
            idx.ir6f54,
            idx.ir7f54,
            idx.ir8f54,
        ] {
            p.rate_dy[r].push((i32_(idx.iprot), 0));
        }
        for r in [idx.iralf1, idx.iralf2] {
            p.rate_dy[r].push((i32_(idx.ineut), 0));
            p.rate_dy[r].push((i32_(idx.iprot), 1));
        }
        p.rate_dy[idx.irhe3ag].push((i32_(idx.ihe4), 0));
        p.rate_dy[idx.irnpg].push((i32_(idx.ih1), 0));
        p.rate_dy[idx.iropg].push((i32_(idx.ih1), 0));
        Ok(p)
    }

    /// Fresh output buffers.
    #[must_use]
    pub fn out(&self) -> A21Out {
        A21Out {
            dydt: vec![0.0; self.ns],
            dfdt: vec![0.0; self.ns],
            dfdrho: vec![0.0; self.ns],
            jac: vec![0.0; self.ns * self.ns],
            deps_dy: vec![0.0; self.ns],
            ..A21Out::default()
        }
    }

    /// Term-by-term balance of the quantity `a` (for example the mass
    /// number) over all states: every flux's `sum_i nu_if a_i phi_f`, with
    /// `1 - rate(k)` factors expanded and each rate `g` of `complements`
    /// (pairs `(g, k)` with `rate(g) = 1 - rate(k)`) replaced by
    /// `1 - rate(k)`, collected by abundance monomial and rate product.
    /// Returns per collected product its coefficient, the sum of the
    /// absolute values that formed it, and a label (`y[j]`, `r[k]`,
    /// `fake`). A balanced network has every coefficient at rounding.
    #[must_use]
    pub fn balance_terms(
        &self,
        a: &[f64],
        complements: &[(usize, usize)],
    ) -> Vec<(f64, f64, String)> {
        // A term: coefficient, rate indices (u32::MAX for the fake factor).
        type Term = (f64, Vec<u32>);
        let mut acc: HashMap<(Vec<u32>, Vec<u32>), (f64, f64)> = HashMap::new();
        for f in 0..self.nflux {
            let nus = self.nu_off[f] as usize..self.nu_off[f + 1] as usize;
            let c0: f64 =
                nus.map(|k| self.nu_c[k] * a[self.nu_sp[k] as usize]).sum();
            let ys = self.y_idx
                [self.y_off[f] as usize..self.y_off[f + 1] as usize]
                .to_vec();
            let mut terms: Vec<Term> = vec![(c0, Vec::new())];
            for &c in
                &self.f_code[self.f_off[f] as usize..self.f_off[f + 1] as usize]
            {
                let (k, minus) = if c == FAKE {
                    (FAKE, false)
                } else if c & ONE_MINUS != 0 {
                    (c & !ONE_MINUS, true)
                } else {
                    (c, false)
                };
                let (k, minus) = match complements
                    .iter()
                    .find(|p| u32::try_from(p.0).ok() == Some(k))
                {
                    Some(&(_, kk)) if !minus => {
                        (u32::try_from(kk).unwrap(), true)
                    }
                    _ => (k, minus),
                };
                let mut next = Vec::with_capacity(terms.len() * 2);
                for (cf, rs) in terms {
                    if minus {
                        next.push((cf, rs.clone()));
                        let mut r2 = rs;
                        r2.push(k);
                        next.push((-cf, r2));
                    } else {
                        let mut r2 = rs;
                        r2.push(k);
                        next.push((cf, r2));
                    }
                }
                terms = next;
            }
            for (cf, mut rs) in terms {
                rs.sort_unstable();
                let e = acc.entry((ys.clone(), rs)).or_insert((0.0, 0.0));
                e.0 += cf;
                e.1 += cf.abs();
            }
        }
        let mut out: Vec<(f64, f64, String)> = acc
            .into_iter()
            .map(|((ys, rs), (c, ab))| {
                let mut parts: Vec<String> =
                    ys.iter().map(|j| format!("y[{j}]")).collect();
                parts.extend(rs.iter().map(|&k| {
                    if k == FAKE {
                        "fake".to_string()
                    } else {
                        format!("r[{k}]")
                    }
                }));
                (c, ab, parts.join("*"))
            })
            .collect();
        out.sort_by(|x, y| x.2.cmp(&y.2));
        out
    }

    /// Value, `T` and `rho` derivative and `Y` partials of factor code `c`.
    #[inline]
    fn factor(c: u32, r: &A21Rates<'_>, ff: f64) -> (f64, f64, f64, i8, usize) {
        if c == FAKE {
            (ff, 0.0, 0.0, 0, 0)
        } else if c & ONE_MINUS != 0 {
            let k = (c & !ONE_MINUS) as usize;
            (1.0 - r.rs[k], -r.rs_t[k], -r.rs_r[k], -1, k)
        } else {
            let k = c as usize;
            (r.rs[k], r.rs_t[k], r.rs_r[k], 1, k)
        }
    }

    /// One fused pass over the fluxes; with `jac` also the Jacobian and
    /// `d eps/dY`. `t` (K) selects the fake factor.
    ///
    /// Without `jac`, a flux whose terms are all zero is not accumulated
    /// (#2228), and a flux whose abundance product is zero is not formed
    /// where its rate factors are bounded. This keeps every output bit:
    /// each accumulator starts at `+0.0` and is never `-0.0` (a
    /// round-to-nearest sum is `-0.0` only when both operands are, and an
    /// exact cancellation gives `+0.0`), so adding a `+0.0` or `-0.0` term
    /// leaves it unchanged, `NaN` and infinities included. A zero product
    /// `yp` makes the terms `yp * v`, `yp * vt`, `yp * vr` zero when `v`,
    /// `vt`, `vr` are finite: with every factor value and partial below
    /// `B = 1e75` in magnitude, `|v| <= B^4` and `|vt|, |vr| <= 4 B^4`
    /// for the at most four factors of a flux, all finite, so no
    /// `0 * inf` arises.
    pub fn eval(
        &self,
        y: &[f64],
        r: &A21Rates<'_>,
        t: f64,
        sem: Semantics,
        jac: bool,
        o: &mut A21Out,
    ) {
        let ns = self.ns;
        assert!(
            ns <= 32,
            "A21Program species count {ns} exceeds two-sum buffer"
        );
        let mut dydt_rem = [0.0_f64; 32];
        let ff = eval_fe56ec_fake_factor(self.fake_in, self.fake_tmin, t);
        o.dydt.fill(0.0);
        o.dfdt.fill(0.0);
        o.dfdrho.fill(0.0);
        if jac {
            o.jac.fill(0.0);
            o.deps_dy.fill(0.0);
        }
        let (mut e0, mut et, mut er) = (0.0, 0.0, 0.0);
        let mut av = [0.0_f64; 4];
        let mut dyv = [(0usize, 0.0_f64); 16];
        // Every factor value and partial below 1e75 in magnitude (`1 - rs`
        // is at most `1 + |rs|`); false on a NaN.
        let bounded = !jac && {
            let b = |v: &f64| v.abs() < 1.0e74;
            ff.abs() < 1.0e75
                && r.rs.iter().all(b)
                && r.rs_t.iter().all(b)
                && r.rs_r.iter().all(b)
        };
        for f in 0..self.nflux {
            let ys =
                &self.y_idx[self.y_off[f] as usize..self.y_off[f + 1] as usize];
            let fc = &self.f_code
                [self.f_off[f] as usize..self.f_off[f + 1] as usize];
            let mut yp = 1.0;
            for &j in ys {
                yp *= y[j as usize];
            }
            if bounded && yp == 0.0 {
                continue;
            }
            let (mut v, mut vt, mut vr) = (1.0, 0.0, 0.0);
            for (k, &c) in fc.iter().enumerate() {
                let (a, at, ar, _, _) = Self::factor(c, r, ff);
                av[k] = a;
                vt = vt * a + v * at;
                vr = vr * a + v * ar;
                v *= a;
            }
            let phi = yp * v;
            let frozen_fake = self.fake[f] && sem == Semantics::Frozen;
            let (pt, pr) = if frozen_fake {
                (0.0, 0.0)
            } else {
                (yp * vt, yp * vr)
            };
            if !jac && phi == 0.0 && pt == 0.0 && pr == 0.0 {
                continue;
            }
            let nus = self.nu_off[f] as usize..self.nu_off[f + 1] as usize;
            for k in nus.clone() {
                let i = self.nu_sp[k] as usize;
                let c = self.nu_c[k];
                two_sum_add(&mut o.dydt[i], &mut dydt_rem[i], c * phi);
                o.dfdt[i] += c * pt;
                o.dfdrho[i] += c * pr;
            }
            let q = self.q[f];
            e0 += q * phi;
            et += q * pt;
            er += q * pr;
            if !jac {
                continue;
            }
            // d phi / d Y_j: the monomial (one occurrence removed at a time)
            // and the Y-dependent rate factors.
            let mut nd = 0;
            for p in 0..ys.len() {
                let mut prod = v;
                for (q2, &j) in ys.iter().enumerate() {
                    if q2 != p {
                        prod *= y[j as usize];
                    }
                }
                dyv[nd] = (ys[p] as usize, prod);
                nd += 1;
            }
            for (k, &c) in fc.iter().enumerate() {
                if c == FAKE {
                    continue;
                }
                let (_, _, _, sign, rk) = Self::factor(c, r, ff);
                for &(j, which) in &self.rate_dy[rk] {
                    let d = if which == 0 { r.dy1[rk] } else { r.dy2[rk] };
                    let mut prod = yp * f64::from(sign) * d;
                    for (l, &a) in av[..fc.len()].iter().enumerate() {
                        if l != k {
                            prod *= a;
                        }
                    }
                    dyv[nd] = (j as usize, prod);
                    nd += 1;
                }
            }
            for &(j, d) in &dyv[..nd] {
                for k in nus.clone() {
                    let i = self.nu_sp[k] as usize;
                    o.jac[i * ns + j] += self.nu_c[k] * d;
                }
                o.deps_dy[j] += q * d;
            }
        }
        for (d, &r) in o.dydt[..ns].iter_mut().zip(&dydt_rem[..ns]) {
            *d += r;
        }
        o.eps_total = e0;
        o.deps_dt = et;
        o.deps_drho = er;
    }

    /// The fluxes as [`VFlux`], or none when one does not fit.
    fn pack(&self) -> Vec<VFlux> {
        let mut out = Vec::with_capacity(self.nflux);
        for f in 0..self.nflux {
            let ys =
                &self.y_idx[self.y_off[f] as usize..self.y_off[f + 1] as usize];
            let fc = &self.f_code
                [self.f_off[f] as usize..self.f_off[f + 1] as usize];
            let (Ok(n0), Ok(n1)) = (
                u16::try_from(self.nu_off[f]),
                u16::try_from(self.nu_off[f + 1]),
            ) else {
                return Vec::new();
            };
            if ys.len() > VFLUX_MAX
                || fc.len() > VFLUX_MAX
                || ys.iter().any(|&j| j > 255)
            {
                return Vec::new();
            }
            let mut v = VFlux {
                ny: 0,
                nf: 0,
                y: [0; VFLUX_MAX],
                f: [0; VFLUX_MAX],
                nu: (n0, n1),
                q: self.q[f],
            };
            for &j in ys {
                // `j <= 255`, checked above.
                #[allow(clippy::cast_possible_truncation)]
                {
                    v.y[v.ny as usize] = j as u8;
                }
                v.ny += 1;
            }
            for &c in fc {
                v.f[v.nf as usize] = c;
                v.nf += 1;
            }
            out.push(v);
        }
        out
    }

    /// `dydt` and `eps_total` alone, bit for bit as [`A21Program::eval`]
    /// without `jac` forms them, for a right-hand side that reads no
    /// partial: `dfdt`, `dfdrho`, `deps_dt`, `deps_drho`, `jac` and
    /// `deps_dy` are left as they were, and only the values of `r` are
    /// read. A flux skipped by `eval` (zero product `yp` with bounded
    /// factors, or `phi`, `pt` and `pr` all zero) is skipped here when
    /// `yp` is zero with bounded values or `phi` is zero: a skipped term
    /// `c phi` or `q phi` is a zero, which leaves an accumulator that
    /// starts at `+0.0` and is never `-0.0` unchanged (see `eval`).
    pub fn eval_values(
        &self,
        y: &[f64],
        r: &A21Rates<'_>,
        t: f64,
        o: &mut A21Out,
    ) {
        let ns = self.ns;
        assert!(
            ns <= 32,
            "A21Program species count {ns} exceeds two-sum buffer"
        );
        let mut dydt_rem = [0.0_f64; 32];
        let ff = eval_fe56ec_fake_factor(self.fake_in, self.fake_tmin, t);
        o.dydt.fill(0.0);
        let mut e0 = 0.0;
        let bounded =
            ff.abs() < 1.0e75 && r.rs.iter().all(|v| v.abs() < 1.0e74);
        if self.vf.len() == self.nflux {
            let (nu_sp, nu_c) = (&self.nu_sp[..], &self.nu_c[..]);
            let factor = |c: u32| {
                if c == FAKE {
                    ff
                } else if c & ONE_MINUS != 0 {
                    1.0 - r.rs[(c & !ONE_MINUS) as usize]
                } else {
                    r.rs[c as usize]
                }
            };
            for fl in &self.vf {
                let mut yp = 1.0;
                for &j in &fl.y[..fl.ny as usize] {
                    yp *= y[j as usize];
                }
                if bounded && yp == 0.0 {
                    continue;
                }
                let mut v = 1.0;
                for &c in &fl.f[..fl.nf as usize] {
                    v *= factor(c);
                }
                let phi = yp * v;
                if phi == 0.0 {
                    continue;
                }
                let (k0, k1) = (fl.nu.0 as usize, fl.nu.1 as usize);
                for (&sp, &c) in nu_sp[k0..k1].iter().zip(&nu_c[k0..k1]) {
                    let i = sp as usize;
                    two_sum_add(&mut o.dydt[i], &mut dydt_rem[i], c * phi);
                }
                e0 += fl.q * phi;
            }
            for (d, &rem) in o.dydt[..ns].iter_mut().zip(&dydt_rem[..ns]) {
                *d += rem;
            }
            o.eps_total = e0;
            return;
        }
        for f in 0..self.nflux {
            let ys =
                &self.y_idx[self.y_off[f] as usize..self.y_off[f + 1] as usize];
            let fc = &self.f_code
                [self.f_off[f] as usize..self.f_off[f + 1] as usize];
            let mut yp = 1.0;
            for &j in ys {
                yp *= y[j as usize];
            }
            if bounded && yp == 0.0 {
                continue;
            }
            let mut v = 1.0;
            for &c in fc {
                v *= if c == FAKE {
                    ff
                } else if c & ONE_MINUS != 0 {
                    1.0 - r.rs[(c & !ONE_MINUS) as usize]
                } else {
                    r.rs[c as usize]
                };
            }
            let phi = yp * v;
            if phi == 0.0 {
                continue;
            }
            for k in self.nu_off[f] as usize..self.nu_off[f + 1] as usize {
                let i = self.nu_sp[k] as usize;
                two_sum_add(
                    &mut o.dydt[i],
                    &mut dydt_rem[i],
                    self.nu_c[k] * phi,
                );
            }
            e0 += self.q[f] * phi;
        }
        for (d, &rem) in o.dydt[..ns].iter_mut().zip(&dydt_rem[..ns]) {
            *d += rem;
        }
        o.eps_total = e0;
    }

    /// The outputs the composition solve reads, `dydt`, `jac` and
    /// `eps_total`, bit for bit as [`A21Program::eval`] with `jac` forms
    /// them; the partials (`dfdt`, `dfdrho`, `deps_dt`, `deps_drho`,
    /// `deps_dy`) are left as they were (#2228).
    ///
    /// A flux whose rate product `v` is zero (`+0.0` or `-0.0`) is formed
    /// only through the terms of its `Y`-dependent rates, which leave out
    /// one rate factor and so need not vanish. Its other terms, `c yp v`
    /// in `dydt`, `q yp v` in the energy and `c v prod_{l != p} Y_l` in
    /// the Jacobian, are products of a zero with finite numbers when every
    /// `Y` is finite (each `Y` and each coefficient is finite, and a
    /// product of at most four `Y <= 1` stays finite), so they are zeros
    /// of either sign; each accumulator starts at `+0.0` and is never
    /// `-0.0`, so adding them leaves it unchanged. With a non-finite `Y`
    /// every flux is formed.
    pub fn eval_compose(
        &self,
        y: &[f64],
        r: &A21Rates<'_>,
        t: f64,
        o: &mut A21Out,
    ) {
        let ns = self.ns;
        assert!(
            ns <= 32,
            "A21Program species count {ns} exceeds two-sum buffer"
        );
        let mut dydt_rem = [0.0_f64; 32];
        let ff = eval_fe56ec_fake_factor(self.fake_in, self.fake_tmin, t);
        o.dydt.fill(0.0);
        o.jac.fill(0.0);
        let skip_zero = y[..ns].iter().all(|v| v.is_finite());
        let mut e0 = 0.0;
        let mut av = [0.0_f64; 4];
        let mut dyv = [(0usize, 0.0_f64); 16];
        for f in 0..self.nflux {
            let ys =
                &self.y_idx[self.y_off[f] as usize..self.y_off[f + 1] as usize];
            let fc = &self.f_code
                [self.f_off[f] as usize..self.f_off[f + 1] as usize];
            let mut v = 1.0;
            for (k, &c) in fc.iter().enumerate() {
                let a = Self::value(c, r, ff);
                av[k] = a;
                v *= a;
            }
            let zero = skip_zero && v == 0.0;
            let mut yp = 1.0;
            for &j in ys {
                yp *= y[j as usize];
            }
            let nus = self.nu_off[f] as usize..self.nu_off[f + 1] as usize;
            let mut nd = 0;
            if !zero {
                let phi = yp * v;
                for k in nus.clone() {
                    let i = self.nu_sp[k] as usize;
                    two_sum_add(
                        &mut o.dydt[i],
                        &mut dydt_rem[i],
                        self.nu_c[k] * phi,
                    );
                }
                e0 += self.q[f] * phi;
                for p in 0..ys.len() {
                    let mut prod = v;
                    for (q2, &j) in ys.iter().enumerate() {
                        if q2 != p {
                            prod *= y[j as usize];
                        }
                    }
                    dyv[nd] = (ys[p] as usize, prod);
                    nd += 1;
                }
            }
            for (k, &c) in fc.iter().enumerate() {
                if c == FAKE {
                    continue;
                }
                let (_, _, _, sign, rk) = Self::factor(c, r, ff);
                for &(j, which) in &self.rate_dy[rk] {
                    let d = if which == 0 { r.dy1[rk] } else { r.dy2[rk] };
                    let mut prod = yp * f64::from(sign) * d;
                    for (l, &a) in av[..fc.len()].iter().enumerate() {
                        if l != k {
                            prod *= a;
                        }
                    }
                    dyv[nd] = (j as usize, prod);
                    nd += 1;
                }
            }
            for &(j, d) in &dyv[..nd] {
                for k in nus.clone() {
                    let i = self.nu_sp[k] as usize;
                    o.jac[i * ns + j] += self.nu_c[k] * d;
                }
            }
        }
        for (d, &rem) in o.dydt[..ns].iter_mut().zip(&dydt_rem[..ns]) {
            *d += rem;
        }
        o.eps_total = e0;
    }

    /// Value of factor code `c`.
    #[inline]
    fn value(c: u32, r: &A21Rates<'_>, ff: f64) -> f64 {
        if c == FAKE {
            ff
        } else if c & ONE_MINUS != 0 {
            1.0 - r.rs[(c & !ONE_MINUS) as usize]
        } else {
            r.rs[c as usize]
        }
    }

    /// Species whose abundance rate `r` depends on, with the partial array
    /// (`0`: `dratdumdy1`, `1`: `dratdumdy2`).
    #[must_use]
    pub fn rate_dy(&self, r: usize) -> &[(u32, u8)] {
        &self.rate_dy[r]
    }

    /// Gross flux per species, `sum_f |nu_if phi_f|` (diagnostic).
    #[must_use]
    pub fn gross(&self, y: &[f64], rs: &[f64], t: f64) -> (Vec<f64>, f64) {
        let ff = eval_fe56ec_fake_factor(self.fake_in, self.fake_tmin, t);
        let mut g = vec![0.0; self.ns];
        let mut ge = 0.0;
        for f in 0..self.nflux {
            let mut phi = 1.0;
            for &j in
                &self.y_idx[self.y_off[f] as usize..self.y_off[f + 1] as usize]
            {
                phi *= y[j as usize];
            }
            for &c in
                &self.f_code[self.f_off[f] as usize..self.f_off[f + 1] as usize]
            {
                phi *= if c == FAKE {
                    ff
                } else if c & ONE_MINUS != 0 {
                    1.0 - rs[(c & !ONE_MINUS) as usize]
                } else {
                    rs[c as usize]
                };
            }
            for k in self.nu_off[f] as usize..self.nu_off[f + 1] as usize {
                g[self.nu_sp[k] as usize] += (self.nu_c[k] * phi).abs();
            }
            ge += (self.q[f] * phi).abs();
        }
        (g, ge)
    }

    /// Reference: the same fluxes, every product and sum in `Quad`, and the
    /// energy as `-N_A c^2 sum_i m_i dY_i/dt` without rounding `dY/dt`.
    /// Returns `(dydt, dfdt, dfdrho, eps, deps_dt, deps_drho)`.
    #[allow(clippy::type_complexity)]
    #[must_use]
    pub fn eval_quad(
        &self,
        y: &[f64],
        rs: &[f64],
        rs_t: &[f64],
        rs_r: &[f64],
        t: f64,
        mion: &[f64],
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, f64, f64, f64) {
        let q = Quad::from_f64;
        let ff = eval_fe56ec_fake_factor(self.fake_in, self.fake_tmin, t);
        let mut d = vec![[Quad::ZERO; 3]; self.ns];
        for f in 0..self.nflux {
            let mut yp = Quad::ONE;
            for &j in
                &self.y_idx[self.y_off[f] as usize..self.y_off[f + 1] as usize]
            {
                yp *= q(y[j as usize]);
            }
            let (mut v, mut vt, mut vr) = (Quad::ONE, Quad::ZERO, Quad::ZERO);
            for &c in
                &self.f_code[self.f_off[f] as usize..self.f_off[f + 1] as usize]
            {
                let (a, at, ar) = if c == FAKE {
                    (q(ff), Quad::ZERO, Quad::ZERO)
                } else if c & ONE_MINUS != 0 {
                    let r = (c & !ONE_MINUS) as usize;
                    (Quad::ONE - q(rs[r]), -q(rs_t[r]), -q(rs_r[r]))
                } else {
                    let r = c as usize;
                    (q(rs[r]), q(rs_t[r]), q(rs_r[r]))
                };
                vt = vt * a + v * at;
                vr = vr * a + v * ar;
                v *= a;
            }
            let phi = yp * v;
            let (pt, pr) = if self.fake[f] {
                (Quad::ZERO, Quad::ZERO)
            } else {
                (yp * vt, yp * vr)
            };
            for k in self.nu_off[f] as usize..self.nu_off[f + 1] as usize {
                let i = self.nu_sp[k] as usize;
                let c = q(self.nu_c[k]);
                d[i][0] += c * phi;
                d[i][1] += c * pt;
                d[i][2] += c * pr;
            }
        }
        let avo_c2 = q(AVO) * q(CLIGHT) * q(CLIGHT);
        let mut e = [Quad::ZERO; 3];
        for i in 0..self.ns {
            for k in 0..3 {
                e[k] += d[i][k] * q(mion[i]);
            }
        }
        let col =
            |k: usize| d.iter().map(|v| v[k].to_f64()).collect::<Vec<_>>();
        (
            col(0),
            col(1),
            col(2),
            (-avo_c2 * e[0]).to_f64(),
            (-avo_c2 * e[1]).to_f64(),
            (-avo_c2 * e[2]).to_f64(),
        )
    }
}
