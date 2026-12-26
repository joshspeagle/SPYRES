// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's rotation information on the faces (`set_rotation_info`,
//! `star/private/hydro_rotation.f90:537-586` at `26.4.1`; `#2225`, rotation
//! slice S1): from each face's specific angular momentum `j_rot`, the
//! ratio `w = omega / omega_crit` of the Roche model, the specific moment
//! of inertia `i_rot`, the angular velocity `omega = j_rot / i_rot`, and the
//! distortion factors `fp` (on the gravity term of the momentum equation)
//! and `ft` (on the radiative gradient) with the polar and equatorial
//! radii (Fabry, Marchant & Sana 2022, Eqs. A.2-A.12; Paxton et al. 2019,
//! `ApJS` 243, 10).
//!
//! MESA holds these through the structure solve: with `w_div_wc_flag` and
//! `j_rot_flag` off (their defaults) `fp` and `ft` carry no partials, and
//! `set_rotation_info` runs once on the start of the step. This module
//! forms them; the structure rows read them as held values.
//!
//! Scope: a single star with MESA's own fits. `use_other_eval_i_rot`,
//! `use_other_eval_fp_ft` and a binary's tidal deformation are not here,
//! and `simple_i_rot_flag` is.
//!
//! Upstream evaluates `eval_fp_ft` and `eval_i_rot` in its automatic-
//! differentiation types, whose division forms the value as `x * (1/y)`
//! (`auto_diff_real_1var_order1_module.f90:1074-1080`, `2var:1214-1223`)
//! and whose division by a constant `c` as `(1/c) * x`; the values here
//! follow that order, so that they are MESA's bit for bit.

use spyres_next_num::MathPolicy;

/// Exponent of `log(1 - w^5.626)` (`hydro_rotation.f90:51`).
pub const LOG_TERM_POWER: f64 = 5.626;

const TWO_THIRDS: f64 = 2.0 / 3.0;
const ONE_SIXTH: f64 = 1.0 / 6.0;

fn p2(x: f64) -> f64 {
    x * x
}
fn p4(x: f64) -> f64 {
    x * x * x * x
}
fn p6(x: f64) -> f64 {
    x * x * x * x * x * x
}

/// The controls of the rotation information.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RotationControls {
    /// `w_div_wcrit_max` (default `0.89`).
    pub w_max: f64,
    /// `w_div_wcrit_max2` (default `0.90`).
    pub w_max2: f64,
    /// `w_div_wc_flag` (default off): the smooth cap of `w` between
    /// `w_max` and `w_max2`; off, `w` is clipped at `w_max`.
    pub w_div_wc_flag: bool,
    /// `simple_i_rot_flag` (default off): `i_rot = (2/3) r^2`.
    pub simple_i_rot: bool,
}

impl Default for RotationControls {
    fn default() -> Self {
        Self {
            w_max: 0.89,
            w_max2: 0.90,
            w_div_wc_flag: false,
            simple_i_rot: false,
        }
    }
}

/// `C(w)` of the Roche model (`hydro_rotation.f90:907-914`).
fn roche_c(o2: f64, o4: f64, o6: f64, lt: f64) -> f64 {
    1.0 + (17.0 / 60.0) * o2 + 0.4010 * o4 - 0.8606 * o6 - 0.9305 * lt
}

/// `A(w)` of the Roche model (`hydro_rotation.f90:890-896`).
fn roche_a(o4: f64, o6: f64, lt: f64) -> f64 {
    1.0 + 0.3293 * o4 - 0.4926 * o6 - 0.5560 * lt
}

/// `sigmoid` (`hydro_rotation.f90:916-920`).
fn sigmoid<P: MathPolicy>(x: f64, xmax1: f64, xmax2: f64) -> f64 {
    2.0 * (xmax2 - xmax1)
        / (1.0 + P::exp(-2.0 * (x.abs() - xmax1) / (xmax2 - xmax1)))
        - xmax2
        + 2.0 * xmax1
}

/// The dimensionless `j / sqrt(G m r_psi) = (2/3) w C(w) / A(w)`.
fn dimless_j<P: MathPolicy>(w: f64) -> f64 {
    let (w2, w4, w6) = (p2(w), p4(w), p6(w));
    let lt = P::ln(1.0 - P::pow(w, LOG_TERM_POWER));
    TWO_THIRDS * w * roche_c(w2, w4, w6, lt) / roche_a(w4, w6, lt)
}

/// `w_div_w_roche_jrot` (`hydro_rotation.f90:111-179`): `w` of a face of
/// specific angular momentum `jrot` (cm^2 s^-1), volume-equivalent radius
/// `rpsi` (cm) and enclosed mass `m` (g), by bisection to `1e-6`, under the
/// gravitational constant `cgrav` (cgs).
#[must_use]
pub fn w_of_j<P: MathPolicy>(
    rpsi: f64,
    m: f64,
    jrot: f64,
    cgrav: f64,
    c: &RotationControls,
) -> f64 {
    if jrot == 0.0 {
        return 0.0;
    }
    let mut dimless = jrot.abs() / (cgrav * m * rpsi).sqrt();
    let mut wr;
    if c.w_div_wc_flag {
        let lim1 = dimless_j::<P>(c.w_max);
        let lim2 = dimless_j::<P>(c.w_max2);
        wr = c.w_max2;
        if dimless.abs() > lim1 {
            dimless = sigmoid::<P>(dimless.abs(), lim1, lim2);
        }
    } else {
        wr = c.w_max;
        if dimless > dimless_j::<P>(wr) {
            return wr;
        }
    }
    let (mut hi, mut lo) = (wr, 0.0_f64);
    while hi - lo > 1.0e-6 {
        wr = 0.5 * (hi + lo);
        if dimless > dimless_j::<P>(wr) {
            lo = wr;
        } else {
            hi = wr;
        }
    }
    let w = 0.5 * (hi + lo);
    if jrot < 0.0 {
        -w
    } else {
        w
    }
}

/// `eval_i_rot` (`hydro_rotation.f90:181-226`): the specific moment of
/// inertia (cm^2) of a face of radius `r` (cm) at `w`.
#[must_use]
pub fn i_rot<P: MathPolicy>(r: f64, w: f64, simple: bool) -> f64 {
    if simple {
        return TWO_THIRDS * r * r;
    }
    let (w2, w4, w6) = (p2(w), p4(w), p6(w));
    let lg = P::ln(1.0 - w4);
    // `w2/6d0` and `w2/5d0` of the AD type: `(1/c) * w2`.
    let re = r * (1.0 + (1.0 / 6.0) * w2 - 0.000_250_7 * w4 + 0.06075 * w6);
    let b = 1.0 + (1.0 / 5.0) * w2
        - 0.2735 * w4
        - 0.4327 * w6
        - ((3.0 / 2.0) * 0.5583) * lg;
    let a = 1.0 - 0.1076 * w4 - 0.2336 * w6 - 0.5583 * lg;
    TWO_THIRDS * (re * re) * b * (1.0 / a)
}

/// `eval_fp_ft` of a single star (`hydro_rotation.f90:748-806`): `(fp, ft,
/// r_polar, r_equatorial)` of a face of radius `r` (cm) at `w`.
#[must_use]
pub fn fp_ft<P: MathPolicy>(r: f64, w: f64) -> (f64, f64, f64, f64) {
    let w = w.abs();
    let (w2, w4, w6) = (p2(w), p4(w), p6(w));
    let lt = P::ln(1.0 - P::pow(w, LOG_TERM_POWER));
    let a = 1.0 + 0.3293 * w4 - 0.4926 * w6 - 0.5560 * lt;
    let inv_a = 1.0 / a;
    let fp = (1.0 - TWO_THIRDS * w2 - 0.2133 * w4 - 0.1068 * w6) * inv_a;
    let ft = (1.0 - 0.07955 * w4 - 0.2322 * w6) * inv_a;
    let r_eq = r * (1.0 + ONE_SIXTH * w2 - 0.005_124 * w4 + 0.06562 * w6);
    // `min(r_eq/(1 + 0.5 w2), r)`, `max(r, r_eq)`: gfortran's operand order.
    let pol = r_eq / (1.0 + 0.5 * w2);
    let r_polar = if pol < r { pol } else { r };
    let r_equatorial = if r > r_eq { r } else { r_eq };
    (fp, ft, r_polar, r_equatorial)
}

/// The rotation information of every face.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RotationInfo {
    /// `w_div_w_crit_roche`.
    pub w: Vec<f64>,
    /// `i_rot` (cm^2).
    pub i_rot: Vec<f64>,
    /// `omega` (rad s^-1).
    pub omega: Vec<f64>,
    /// `fp_rot`.
    pub fp: Vec<f64>,
    /// `ft_rot`.
    pub ft: Vec<f64>,
    /// `r_polar` (cm).
    pub r_polar: Vec<f64>,
    /// `r_equatorial` (cm).
    pub r_equatorial: Vec<f64>,
}

impl RotationInfo {
    /// `set_rotation_info` (`hydro_rotation.f90:537-586`) on faces of
    /// radius `r` (cm), enclosed mass `m` (g, the inner boundary's mass
    /// included) and specific angular momentum `j_rot` (cm^2 s^-1), under
    /// `cgrav`: `set_i_rot` (`w` from `j_rot`, then `i_rot`), `set_omega`,
    /// then `eval_fp_ft` per face.
    #[must_use]
    pub fn form<P: MathPolicy>(
        r: &[f64],
        m: &[f64],
        j_rot: &[f64],
        cgrav: f64,
        c: &RotationControls,
    ) -> Self {
        let nz = r.len();
        let mut out = Self {
            w: Vec::with_capacity(nz),
            i_rot: Vec::with_capacity(nz),
            omega: Vec::with_capacity(nz),
            fp: Vec::with_capacity(nz),
            ft: Vec::with_capacity(nz),
            r_polar: Vec::with_capacity(nz),
            r_equatorial: Vec::with_capacity(nz),
        };
        for k in 0..nz {
            let w = w_of_j::<P>(r[k], m[k], j_rot[k], cgrav, c);
            let ir = i_rot::<P>(r[k], w, c.simple_i_rot);
            let (fp, ft, rp, re) = fp_ft::<P>(r[k], w);
            out.w.push(w);
            out.i_rot.push(ir);
            out.omega.push(j_rot[k] / ir);
            out.fp.push(fp);
            out.ft.push(ft);
            out.r_polar.push(rp);
            out.r_equatorial.push(re);
        }
        out
    }
}
