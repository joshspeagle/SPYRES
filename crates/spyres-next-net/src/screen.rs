// SPDX-License-Identifier: GPL-3.0-or-later
//! Chugunov, DeWitt & Yakovlev (2007) screening, reformulated per zone and
//! per charge pair.
//!
//! The frozen kernel (`spyres_rates::screen_chugunov`, transcribing
//! `rates/private/screen_chugunov.f90`) evaluates every quantity from
//! `(T, rho, abar, zbar, z1, z2)` for every reaction. Here the plasma
//! quantities that depend on the zone only are computed once
//! ([`ZonePlasma`]), the charge-only factors once per network
//! ([`PairConst`]), and each pair costs one reciprocal cube root, two
//! square roots and the caller's exponential. The value is the same
//! formula; the derivatives are the exact derivatives of the value,
//! carried as `d h0 / d ln T` and `d h0 / d ln rho`, where `h0 = ln scor`.
//!
//! Scaling used (all exact identities of the frozen formula):
//! `a_e ∝ (zbar n)^(-1/3)`, `tp = sqrt(z1 z2) tp0` with `tp0 ∝ sqrt(n / mav)`,
//! `zeta = (4/(3 pi^2))^(1/3) (tp / tk)^(2/3)`, and
//! `gam = z1 z2 qe^2 / (a_e zc tk k)` with `zc = (z1^(1/3) + z2^(1/3)) / 2`.

use spyres_const::{AMU, HBAR, KERG, PI, PI2, PI4, QE};
use spyres_math::{cospi, sinpi};

use crate::math::NetMath;

const C_A1: f64 = 2.7822;
const C_A2: f64 = 98.34;
const C_B1: f64 = -1.7476;
const C_B2: f64 = 66.07;
const C_B3: f64 = 1.12;
const C_B4: f64 = 65.0;
const GAMMA_1: f64 = 590.0;
const GAMMA_2: f64 = 600.0;
const TP1: f64 = 0.1;
const TP2: f64 = 0.2;
const H0_MAX: f64 = 300.0;

/// Screening of one pair in log form: `scor = exp(h0)`.
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub struct PairScreen {
    /// `ln scor`.
    pub h0: f64,
    /// `d h0 / d ln T` at constant `rho` and composition.
    pub dlnt: f64,
    /// `d h0 / d ln rho` at constant `T` and composition.
    pub dlnrho: f64,
}

/// Precomputed charge/mass parameters for Graboske et al. (1973) /
/// Alastuey & Jancovici (1978) extended screening (`fxt_screen5_with_params`,
/// `rates/private/screen5.f90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ExtendedPairParams {
    /// `(Z1 + Z2)^(1/3)`.
    pub zs13: f64,
    /// `1 / (Z1 + Z2)^(1/3)`.
    pub zs13inv: f64,
    /// `(Z1 + Z2)^(5/3) - Z1^(5/3) - Z2^(5/3)`.
    pub zhat: f64,
    /// `(Z1 + Z2)^(5/12) - Z1^(5/12) - Z2^(5/12)`.
    pub zhat2: f64,
    /// `(5/3) * ln(Z1 * Z2 / (Z1 + Z2))`.
    pub lzav: f64,
    /// `(Z1^2 * Z2^2 * A1 * A2 / (A1 + A2))^(1/3)`.
    pub aznut: f64,
}

impl ExtendedPairParams {
    /// Computes extended-screening pair parameters from `(a1, z1, a2, z2)`.
    #[must_use]
    pub fn new(a1: f64, z1: f64, a2: f64, z2: f64) -> Self {
        let z12 = z1 + z2;
        let zs13 = z12.cbrt();
        Self {
            zs13,
            zs13inv: 1.0 / zs13,
            zhat: z12.powf(5.0 / 3.0) - z1.powf(5.0 / 3.0) - z2.powf(5.0 / 3.0),
            zhat2: z12.powf(5.0 / 12.0)
                - z1.powf(5.0 / 12.0)
                - z2.powf(5.0 / 12.0),
            lzav: (5.0 / 3.0) * (z1 * z2 / z12).ln(),
            aznut: (z1 * z1 * z2 * z2 * (a1 * a2 / (a1 + a2))).cbrt(),
        }
    }
}

/// Charge-only constants of a pair, computed once per network.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PairConst {
    /// `sqrt(z1 z2)`.
    s12: f64,
    /// `z1 z2 / zc`.
    k12: f64,
    /// `(4/(3 pi^2))^(1/3) (z1 z2)^(1/3)`.
    zeta_c: f64,
    /// `(4/(3 pi^2))^(1/3)`.
    cz: f64,
    /// Integer charges (for diagnostics).
    pub z1: f64,
    /// Second charge.
    pub z2: f64,
    /// First mass number (for extended screening).
    pub a1: f64,
    /// Second mass number (for extended screening).
    pub a2: f64,
    /// Precomputed extended-screening parameters when compiled for `Extended`.
    pub ext: Option<ExtendedPairParams>,
}

impl PairConst {
    /// Constants for charges `z1, z2 > 0` (integers, as the frozen kernel
    /// truncates them).
    #[must_use]
    pub fn new<P: NetMath>(z1: f64, z2: f64) -> Self {
        let zi1 = f64::from(z1 as i32);
        let zi2 = f64::from(z2 as i32);
        let z1z2 = z1 * z2;
        let zc = 0.5 * (P::cbrt(zi1) + P::cbrt(zi2));
        Self {
            s12: z1z2.sqrt(),
            k12: z1z2 / zc,
            zeta_c: P::cbrt(4.0 / (3.0 * PI2)) * P::cbrt(z1z2),
            cz: P::cbrt(4.0 / (3.0 * PI2)),
            z1,
            z2,
            a1: 0.0,
            a2: 0.0,
            ext: None,
        }
    }

    /// Constants for charges `(z1, z2)` and masses `(a1, a2)`, precomputing
    /// [`ExtendedPairParams`] for `ScreeningMode::Extended`.
    #[must_use]
    pub fn new_extended<P: NetMath>(
        a1: f64,
        z1: f64,
        a2: f64,
        z2: f64,
    ) -> Self {
        let mut pc = Self::new::<P>(z1, z2);
        pc.a1 = a1;
        pc.a2 = a2;
        if z1 > 0.0 && z2 > 0.0 && a1 > 0.0 && a2 > 0.0 {
            pc.ext = Some(ExtendedPairParams::new(a1, z1, a2, z2));
        }
        pc
    }
}

/// Zone quantities shared by every pair.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZonePlasma {
    t: f64,
    /// Plasma temperature per unit `sqrt(z1 z2)` (K).
    tp0: f64,
    /// `(tp0 / T)^(2/3)`.
    q: f64,
    /// `qe^2 / (a_e k)` (K).
    g0: f64,
    /// `g0 / T`.
    g0_t: f64,
    /// False where the frozen kernel returns unscreened (`zbar <= 1`).
    pub screened: bool,
}

impl ZonePlasma {
    /// Zone quantities at `T` (K), `rho` (g cm^-3), `abar`, `zbar`.
    #[must_use]
    pub fn new<P: NetMath>(t: f64, rho: f64, abar: f64, zbar: f64) -> Self {
        let ntot = rho / (AMU * abar);
        let a_e = P::cbrt(3.0 / (PI4 * zbar * ntot));
        let mav = abar * AMU;
        let tp0 = HBAR * (PI4 * QE * QE * ntot / mav).sqrt() / KERG;
        let r = tp0 / t;
        let g0 = QE * QE / (a_e * KERG);
        Self {
            t,
            tp0,
            q: P::cbrt(r * r),
            g0,
            g0_t: g0 / t,
            screened: zbar > 1.0,
        }
    }
}

impl ZonePlasma {
    /// Whether [`chugunov_pair`] of `pc` is sure to return finite `h0`,
    /// `dlnt` and `dlnrho` here (#2228), so that a rate of `+0.0` with
    /// `+0.0` partials stays `+0.0` after screening and the pair need not
    /// be evaluated.
    ///
    /// Unscreened zones return the zero default. Otherwise, with `T`,
    /// `tp0`, `g0` and `q` finite and positive, the coupling `gam0` is at
    /// least `k12 g0 / max(T, TP2 tp)` (the effective temperature `tk` is
    /// `T` above `TP2 tp` and at most `TP2 tp` below it), and the blended
    /// `gam` is at least `min(gam0, GAMMA_1)`. In
    /// `u = 1 + 0.022 zeta + beta zeta^2 + gama zeta^3` the only negative
    /// part is `zeta^2 (0.6 - 2.2 zeta) / gam`, at most `0.006612 / gam`
    /// for `zeta >= 0` (its maximum is at `zeta = 2/11`). A bound
    /// `gam > 0.01` gives `u > 0.33`, so `u^(-1/3)`, `gt`, `h0` (clamped
    /// to `H0_MAX`) and both log-derivatives are finite.
    #[must_use]
    pub fn pair_is_finite(&self, pc: &PairConst) -> bool {
        if !self.screened {
            return true;
        }
        let pos = |x: f64| x > 0.0 && x < f64::INFINITY;
        if !(pos(self.t) && pos(self.tp0) && pos(self.g0) && pos(self.q)) {
            return false;
        }
        let tp = pc.s12 * self.tp0;
        let tmax = if self.t > TP2 * tp { self.t } else { TP2 * tp };
        pos(tp) && pc.k12 * self.g0 / tmax > 0.01
    }
}

/// `h0` of [`chugunov_pair`] alone, the same bits: the value is formed
/// by the same operations, none of which reads a partial.
#[must_use]
#[inline]
pub fn chugunov_h0<P: NetMath>(zp: &ZonePlasma, pc: &PairConst) -> f64 {
    if !zp.screened {
        return PairScreen::default().h0;
    }
    let tp = pc.s12 * zp.tp0;
    let tn = zp.t / tp;
    let (gam0, zeta);
    if tn > TP2 {
        gam0 = pc.k12 * zp.g0_t;
        zeta = pc.zeta_c * zp.q;
    } else {
        let f = if tn <= TP1 {
            TP1
        } else {
            let x = (tn - TP1) / (TP2 - TP1);
            let alpha = 0.5 * (1.0 - cospi(x));
            (1.0 - alpha) * TP1 + alpha * TP2
        };
        let tk = f * tp;
        gam0 = pc.k12 * zp.g0 / tk;
        let inv_f = 1.0 / f;
        zeta = pc.cz * P::cbrt(inv_f * inv_f);
    }
    let gam = if gam0 >= GAMMA_2 {
        GAMMA_2
    } else if gam0 >= GAMMA_1 {
        let x = (gam0 - GAMMA_1) / (GAMMA_2 - GAMMA_1);
        let alpha = 0.5 * (1.0 - cospi(x));
        (1.0 - alpha) * gam0 + alpha * GAMMA_2
    } else {
        gam0
    };
    let inv_g = 1.0 / gam;
    let beta = 0.41 - 0.6 * inv_g;
    let gama = 0.06 + 2.2 * inv_g;
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    let u = 1.0 + 0.022 * zeta + beta * z2 + gama * z3;
    let d = P::rcbrt(u);
    let gt = gam * d;
    let c_a3 = 3.0_f64.sqrt() - C_A1 / C_A2.sqrt();
    let sq = gt.sqrt();
    let a = gt * sq;
    let sa2 = (C_A2 + gt).sqrt();
    let b = C_A1 / sa2;
    let inv1 = 1.0 / (1.0 + gt);
    let cc = c_a3 * inv1;
    let t1 = a * (b + cc);
    let gt2 = gt * gt;
    let inv2 = 1.0 / (C_B2 + gt);
    let t2 = C_B1 * gt2 * inv2;
    let inv3 = 1.0 / (C_B4 + gt2);
    let t3 = C_B3 * gt2 * inv3;
    let h0 = t1 + t2 + t3;
    if h0 > H0_MAX {
        H0_MAX
    } else {
        h0
    }
}

/// `h0` and its log-derivatives for one pair in one zone.
#[must_use]
#[inline]
pub fn chugunov_pair<P: NetMath>(
    zp: &ZonePlasma,
    pc: &PairConst,
) -> PairScreen {
    if !zp.screened {
        return PairScreen::default();
    }
    let tp = pc.s12 * zp.tp0;
    let tn = zp.t / tp;
    // ln-derivatives of tk and zeta with respect to (ln T, ln rho).
    let (gam0, dtk_t, dtk_r, zeta, dz_t, dz_r);
    if tn > TP2 {
        gam0 = pc.k12 * zp.g0_t;
        dtk_t = 1.0;
        dtk_r = 0.0;
        zeta = pc.zeta_c * zp.q;
        dz_t = -2.0 / 3.0;
        dz_r = 1.0 / 3.0;
    } else {
        let (f, s) = if tn <= TP1 {
            (TP1, 0.0)
        } else {
            let x = (tn - TP1) / (TP2 - TP1);
            let alpha = 0.5 * (1.0 - cospi(x));
            let dalpha_dtn = 0.5 * (PI / (TP2 - TP1)) * sinpi(x);
            let f = (1.0 - alpha) * TP1 + alpha * TP2;
            (f, (TP2 - TP1) * dalpha_dtn * tn / f)
        };
        // tk = f tp; d ln tk = d ln tp + s (d ln T - d ln tp), d ln tp = (0, 1/2).
        let tk = f * tp;
        gam0 = pc.k12 * zp.g0 / tk;
        dtk_t = s;
        dtk_r = 0.5 * (1.0 - s);
        let inv_f = 1.0 / f;
        zeta = pc.cz * P::cbrt(inv_f * inv_f);
        dz_t = -2.0 / 3.0 * dtk_t;
        dz_r = 2.0 / 3.0 * (0.5 - dtk_r);
    }
    // ln gam0 = const - ln a_e - ln tk, d ln a_e = (0, -1/3).
    let dg_t = -dtk_t;
    let dg_r = 1.0 / 3.0 - dtk_r;
    let (gam, gfac) = if gam0 >= GAMMA_2 {
        (GAMMA_2, 0.0)
    } else if gam0 >= GAMMA_1 {
        let x = (gam0 - GAMMA_1) / (GAMMA_2 - GAMMA_1);
        let alpha = 0.5 * (1.0 - cospi(x));
        let dalpha = 0.5 * PI * sinpi(x) / (GAMMA_2 - GAMMA_1);
        (
            (1.0 - alpha) * gam0 + alpha * GAMMA_2,
            (1.0 - alpha) + dalpha * (GAMMA_2 - gam0),
        )
    } else {
        (gam0, 1.0)
    };
    let gam_t = gfac * gam0 * dg_t;
    let gam_r = gfac * gam0 * dg_r;

    let inv_g = 1.0 / gam;
    let beta = 0.41 - 0.6 * inv_g;
    let gama = 0.06 + 2.2 * inv_g;
    let z2 = zeta * zeta;
    let z3 = z2 * zeta;
    let u = 1.0 + 0.022 * zeta + beta * z2 + gama * z3;
    let d = P::rcbrt(u);
    let du_dz = 0.022 + 2.0 * beta * zeta + 3.0 * gama * z2;
    let du_dg = (0.6 * z2 - 2.2 * z3) * inv_g * inv_g;
    let du_t = du_dz * zeta * dz_t + du_dg * gam_t;
    let du_r = du_dz * zeta * dz_r + du_dg * gam_r;
    let gt = gam * d;
    let c = gam * d / (3.0 * u);
    let gt_t = d * gam_t - c * du_t;
    let gt_r = d * gam_r - c * du_r;

    // h0(gt) and dh0/dgt.
    let c_a3 = 3.0_f64.sqrt() - C_A1 / C_A2.sqrt();
    let sq = gt.sqrt();
    let a = gt * sq;
    let sa2 = (C_A2 + gt).sqrt();
    let b = C_A1 / sa2;
    let inv1 = 1.0 / (1.0 + gt);
    let cc = c_a3 * inv1;
    let t1 = a * (b + cc);
    let dt1 = 1.5 * sq * (b + cc) - a * (0.5 * b / (C_A2 + gt) + cc * inv1);
    let gt2 = gt * gt;
    let inv2 = 1.0 / (C_B2 + gt);
    let t2 = C_B1 * gt2 * inv2;
    let dt2 = C_B1 * gt * (2.0 * C_B2 + gt) * inv2 * inv2;
    let inv3 = 1.0 / (C_B4 + gt2);
    let t3 = C_B3 * gt2 * inv3;
    let dt3 = 2.0 * C_B3 * C_B4 * gt * inv3 * inv3;
    let h0 = t1 + t2 + t3;
    if h0 > H0_MAX {
        return PairScreen {
            h0: H0_MAX,
            dlnt: 0.0,
            dlnrho: 0.0,
        };
    }
    let dh = dt1 + dt2 + dt3;
    PairScreen {
        h0,
        dlnt: dh * gt_t,
        dlnrho: dh * gt_r,
    }
}

/// Extended screening (`fxt_screen5_with_params`, `rates/private/screen5.f90`)
/// in log form: `scor = exp(h0)`, returning `(h0, d h0 / d ln T,
/// d h0 / d ln rho)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn extended_pair(
    t: f64,
    rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    pc: &PairConst,
) -> PairScreen {
    const ONE_THIRD: f64 = 1.0 / 3.0;
    const TWO_13: f64 = 1.259_921_049_894_873_2; // 2^(1/3)
    if zbar == 0.0 || pc.z1 <= 0.0 || pc.z2 <= 0.0 {
        return PairScreen::default();
    }
    let Some(p) = pc.ext else {
        return PairScreen::default();
    };
    let ytot = 1.0 / abar;
    let rr_ctx = rho * ytot;
    let tempi = 1.0 / t;
    let dtempidt = -tempi * tempi;
    let deni = 1.0 / rho;
    let zsum = z2bar + zbar;
    let pp = (rr_ctx * tempi * zsum).sqrt();
    let qq_ctx = (0.5 / pp) * zsum;
    let dppdt = qq_ctx * rr_ctx * dtempidt;
    let dppdd = qq_ctx * ytot * tempi;
    let qlam0z = 1.88e8 * tempi * pp;
    let qlam0zdt = 1.88e8 * (dtempidt * pp + tempi * dppdt);
    let qlam0zdd = 1.88e8 * tempi * dppdd;
    let taufac = ONE_THIRD * 4.248_719e3 * tempi.powf(ONE_THIRD);
    let taufacdt = -ONE_THIRD * taufac * tempi;
    let xni = (rr_ctx * zbar).powf(ONE_THIRD);
    let dxnidd = ONE_THIRD * xni * deni;
    let aa = 2.27493e5 * tempi * xni;
    let daadt = 2.27493e5 * dtempidt * xni;
    let daadd = 2.27493e5 * tempi * dxnidd;

    let bb = pc.z1 * pc.z2;
    let mut gamp = aa;
    let mut gampdt = daadt;
    let mut gampdd = daadd;

    let qq = TWO_13 * bb * p.zs13inv;
    let mut gamef = qq * gamp;
    let mut gamefdt = qq * gampdt;
    let mut gamefdd = qq * gampdd;

    let tau12 = taufac * p.aznut;
    let tau12dt = taufacdt * p.aznut;

    let inv_tau = 1.0 / tau12;
    let mut alph12 = gamef * inv_tau;
    let mut alph12dt = (gamefdt - alph12 * tau12dt) * inv_tau;
    let mut alph12dd = gamefdd * inv_tau;

    if alph12 > 1.6 {
        alph12 = 1.6;
        alph12dt = 0.0;
        alph12dd = 0.0;
        gamef = alph12 * tau12;
        gamefdt = alph12 * tau12dt;
        gamefdd = 0.0;
        let q_lim = p.zs13 / (TWO_13 * bb);
        gamp = gamef * q_lim;
        gampdt = gamefdt * q_lim;
        gampdd = 0.0;
    }

    let h12w = bb * qlam0z;
    let dh12wdt = bb * qlam0zdt;
    let dh12wdd = bb * qlam0zdd;

    let mut h12 = h12w;
    let mut dh12dt = dh12wdt;
    let mut dh12dd = dh12wdd;

    if gamef > 0.3 {
        let gamp14 = gamp.powf(0.25);
        let inv_gamp = 1.0 / gamp;
        let q_g14 = 0.25 * gamp14 * inv_gamp;
        let gamp14dt = q_g14 * gampdt;
        let gamp14dd = q_g14 * gampdd;

        let cc = 0.896434 * gamp * p.zhat
            - 3.44740 * gamp14 * p.zhat2
            - 0.5551 * (gamp.ln() + p.lzav)
            - 2.996;
        let dccdt = 0.896434 * gampdt * p.zhat
            - 3.44740 * gamp14dt * p.zhat2
            - 0.5551 * inv_gamp * gampdt;
        let dccdd = 0.896434 * gampdd * p.zhat
            - 3.44740 * gamp14dd * p.zhat2
            - 0.5551 * inv_gamp * gampdd;

        let a3 = alph12 * alph12 * alph12;
        let da3 = 3.0 * alph12 * alph12;

        let qq_a = 0.014 + 0.0128 * alph12;
        let dqqdt = 0.0128 * alph12dt;
        let dqqdd = 0.0128 * alph12dd;

        let rr = 5.0 / 32.0 - alph12 * qq_a;
        let drrdt = -(alph12dt * qq_a + alph12 * dqqdt);
        let drrdd = -(alph12dd * qq_a + alph12 * dqqdd);

        let ss = tau12 * rr;
        let dssdt = tau12dt * rr + tau12 * drrdt;
        let dssdd = tau12 * drrdd;

        let tt = -0.0098 + 0.0048 * alph12;
        let dttdt = 0.0048 * alph12dt;
        let dttdd = 0.0048 * alph12dd;

        let uu = 0.0055 + alph12 * tt;
        let duudt = alph12dt * tt + alph12 * dttdt;
        let duudd = alph12dd * tt + alph12 * dttdd;

        let vv = gamef * alph12 * uu;
        let dvvdt = gamefdt * alph12 * uu
            + gamef * alph12dt * uu
            + gamef * alph12 * duudt;
        let dvvdd = gamefdd * alph12 * uu
            + gamef * alph12dd * uu
            + gamef * alph12 * duudd;

        h12 = cc - a3 * (ss + vv);
        let r_sv = da3 * (ss + vv);
        dh12dt = dccdt - r_sv * alph12dt - a3 * (dssdt + dvvdt);
        dh12dd = dccdd - r_sv * alph12dd - a3 * (dssdd + dvvdd);

        let rr_lg = 1.0 - 0.0562 * a3;
        let ss_lg = -0.0562 * da3;
        let (xlgfac, dxlgfacdt, dxlgfacdd) = if rr_lg >= 0.77 {
            (rr_lg, ss_lg * alph12dt, ss_lg * alph12dd)
        } else {
            (0.77, 0.0, 0.0)
        };
        h12 += xlgfac.ln();
        let inv_xlg = 1.0 / xlgfac;
        dh12dt += inv_xlg * dxlgfacdt;
        dh12dd += inv_xlg * dxlgfacdd;

        if gamef <= 0.8 {
            let dgamma = 1.0 / (0.8 - 0.3);
            let rr_b = dgamma * (0.8 - gamef);
            let drrdt_b = -dgamma * gamefdt;
            let drrdd_b = -dgamma * gamefdd;
            let ss_b = dgamma * (gamef - 0.3);
            let dssdt_b = dgamma * gamefdt;
            let dssdd_b = dgamma * gamefdd;
            let vv_b = h12;
            h12 = h12w * rr_b + vv_b * ss_b;
            dh12dt = dh12wdt * rr_b
                + h12w * drrdt_b
                + dh12dt * ss_b
                + vv_b * dssdt_b;
            dh12dd = dh12wdd * rr_b
                + h12w * drrdd_b
                + dh12dd * ss_b
                + vv_b * dssdd_b;
        }
    }

    h12 = h12.min(H0_MAX).max(0.0);
    let (dlnt, dlnrho) = if h12 >= H0_MAX || h12 <= 0.0 {
        (0.0, 0.0)
    } else {
        (dh12dt * t, dh12dd * rho)
    };
    PairScreen {
        h0: h12,
        dlnt,
        dlnrho,
    }
}

/// Value-only `h0 = ln scor` for [`extended_pair`].
#[must_use]
pub fn extended_h0(
    t: f64,
    rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    pc: &PairConst,
) -> f64 {
    extended_pair(t, rho, abar, zbar, z2bar, pc).h0
}
