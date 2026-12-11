// SPDX-License-Identifier: GPL-3.0-or-later
//! Photoneutrino (`phot_neu`) energy loss rates and analytical derivatives.
//!
//! Ports `phot_neu` (Itoh et al. 1996, ApJS, 102, 411, eqs. 3.2–3.8 and Table
//! 2) from `neu/private/mod_neu.f90`.
//!
//! # Fourier Expansion Across Temperature Regimes
//!
//! Evaluates the 5-harmonic Fourier series for $a_0(\tau), a_1(\tau),
//! a_2(\tau)$ in each of three temperature intervals:
//! - $10^7 \le T < 10^8\,\mathrm{K}$ ($\tau = \log_{10} T - 7$, $c = 0.5654 +
//!   \tau$)
//! - $10^8 \le T < 10^9\,\mathrm{K}$ ($\tau = \log_{10} T - 8$, $c = 1.5654$)
//! - $T \ge 10^9\,\mathrm{K}$ ($\tau = \log_{10} T - 9$, $c = 1.5654$)
//!
//! Uses Chebyshev multiple-angle recurrences for $\sin(k \omega \tau)$ and
//! $\cos(k \omega \tau)$ ($k = 1, \dots, 5$, $\omega = 5\pi/3$).

use crate::inputs::{f_neg_bits, TFAC3, TFAC4};
use crate::{NeuInputs, NeuRate};
use spyres_const::{ILN10, LN10, PI};
use spyres_math::{
    cos, exp, f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa, pow, sin,
};

/// Angular frequency $\omega_1 = 5\pi / 3$ (`fac1` in `mod_neu.f90`).
const FAC1: f64 = 5.0 * PI / 3.0;

/// Angular frequency $\omega_2 = 10\pi$ (`fac2` in `mod_neu.f90`).
const FAC2: f64 = 10.0 * PI;

/// Table 2 Fourier coefficients `(c_j[0..7], d_j[0..5])` for $j \in \{0, 1,
/// 2\}$.
///
/// Each temperature decade interval ($10^7\text{--}10^8\,\mathrm{K}$,
/// $10^8\text{--}10^9\,\mathrm{K}$, and $\ge 10^9\,\mathrm{K}$) stores 7 cosine
/// coefficients `c_j` and 5 sine coefficients `d_j` for the polynomial
/// numerator weights $a_0(\tau), a_1(\tau), a_2(\tau)$ in Itoh et al. (1996,
/// Table 2, eq. 3.6):
/// $$a_j(\tau) = \tfrac{1}{2} c_{j,0} + \sum_{k=1}^5 \left[c_{j,k}
///   \cos(k \omega_1 \tau) + d_{j,k} \sin(k \omega_1 \tau)\right] +
///   \tfrac{1}{2} c_{j,6} \cos(\omega_2 \tau)$$
struct PhotBandCoeffs {
    /// Cosine harmonic coefficients $c_{0,0 \dots 6}$ for $a_0(\tau)$.
    c0: [f64; 7],
    /// Sine harmonic coefficients $d_{0,1 \dots 5}$ for $a_0(\tau)$.
    d0: [f64; 5],
    /// Cosine harmonic coefficients $c_{1,0 \dots 6}$ for $a_1(\tau)$.
    c1: [f64; 7],
    /// Sine harmonic coefficients $d_{1,1 \dots 5}$ for $a_1(\tau)$.
    d1: [f64; 5],
    /// Cosine harmonic coefficients $c_{2,0 \dots 6}$ for $a_2(\tau)$.
    c2: [f64; 7],
    /// Sine harmonic coefficients $d_{2,1 \dots 5}$ for $a_2(\tau)$.
    d2: [f64; 5],
}

/// Fourier coefficients for $10^7 \le T < 10^8\,\mathrm{K}$ ($\tau = \log_{10}
/// T - 7$).
const BAND_7_8: PhotBandCoeffs = PhotBandCoeffs {
    c0: [1.008e11, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0],
    d0: [0.0; 5],
    c1: [
        8.156e10, 9.728e8, -3.806e9, -4.384e9, -5.774e9, -5.249e9, -5.153e9,
    ],
    d1: [-1.879e10, -9.667e9, -5.602e9, -3.370e9, -1.825e9],
    c2: [
        1.067e11, -9.782e9, -7.193e9, -6.936e9, -6.893e9, -7.041e9, -7.193e9,
    ],
    d2: [-2.919e10, -1.185e10, -7.270e9, -4.222e9, -1.560e9],
};

const BAND_8_9: PhotBandCoeffs = PhotBandCoeffs {
    c0: [
        9.889e10, -4.524e8, -6.088e6, 4.269e7, 5.172e7, 4.910e7, 4.388e7,
    ],
    d0: [-1.135e8, 1.256e8, 5.149e7, 3.436e7, 1.005e7],
    c1: [
        1.813e11, -7.556e9, -3.304e9, -1.031e9, -1.764e9, -1.851e9, -1.928e9,
    ],
    d1: [1.652e9, -3.119e9, -1.839e9, -1.458e9, -8.956e8],
    c2: [
        9.750e10, 3.484e10, 5.199e9, -1.695e9, -2.865e9, -3.395e9, -3.418e9,
    ],
    d2: [-1.548e10, -9.338e9, -5.899e9, -3.035e9, -1.598e9],
};

const BAND_9_UP: PhotBandCoeffs = PhotBandCoeffs {
    c0: [
        9.581e10, 4.107e8, 2.305e8, 2.236e8, 1.580e8, 2.165e8, 1.721e8,
    ],
    d0: [4.724e8, 2.976e8, 2.242e8, 7.937e7, 4.859e7],
    c1: [
        1.459e12, 1.314e11, -1.169e11, -1.765e11, -1.867e11, -1.983e11,
        -1.896e11,
    ],
    d1: [-7.094e11, -3.697e11, -2.189e11, -1.273e11, -5.705e10],
    c2: [
        2.424e11, -3.669e9, -8.691e9, -7.967e9, -7.932e9, -7.987e9, -8.333e9,
    ],
    d2: [-2.254e10, -1.551e10, -7.793e9, -4.489e9, -2.185e9],
};

/// `-finit-real=snan` value of an unset local real (`mod_neu.o`
/// `phot_neu`, `.LC0`, `#1491`).
const SNAN_INIT: u64 = 0x7FF4_0000_0000_0000;

/// Quiet NaN gfortran folds `0.5d0*c` and `fac*tau` to when `c` or `tau`
/// is the `-finit-real=snan` value (`mod_neu.o` `phot_neu`, `.LC257`).
const FOLDED_QNAN: u64 = 0x7FF8_0000_0000_0000;

/// One Fourier row as `phot_neu` holds it: the coefficients and the folded
/// halves `0.5*c_{j,0}` and `0.5*c_{j,6}` (`mod_neu.o` `phot_neu` keeps the
/// halves in their own stack slots, `+0x1058..+0x1821`).
struct FourierRow {
    /// Cosine coefficients $c_{j,0 \dots 6}$ (`c[0]` and `c[6]` enter only
    /// through the halves).
    c: [f64; 7],
    /// Sine coefficients $d_{j,1 \dots 5}$.
    d: [f64; 5],
    /// $\tfrac{1}{2} c_{j,0}$.
    half_c0: f64,
    /// $\tfrac{1}{2} c_{j,6}$.
    half_c6: f64,
}

impl FourierRow {
    /// Row of a Table 2 band; `0.5*c` is exact, as the object's folded
    /// constants are.
    fn from_table(c: &[f64; 7], d: &[f64; 5]) -> Self {
        Self {
            c: *c,
            d: *d,
            half_c0: 0.5 * c[0],
            half_c6: 0.5 * c[6],
        }
    }

    /// Row when no temperature branch is taken (`T = NaN`): every
    /// coefficient is the unset `-finit-real=snan` value and the halves are
    /// the folded quiet NaN (`mod_neu.o` `phot_neu+0x66..+0x1c2`).
    fn unset() -> Self {
        let snan = f64::from_bits(SNAN_INIT);
        let folded = f64::from_bits(FOLDED_QNAN);
        Self {
            c: [snan; 7],
            d: [snan; 5],
            half_c0: folded,
            half_c6: folded,
        }
    }
}

/// Multiple-angle values $\cos(k\omega_1\tau)$, $\sin(k\omega_1\tau)$
/// ($k = 1, \dots, 5$) and $\cos(\omega_2\tau)$, $\sin(\omega_2\tau)$.
struct PhotTrig {
    cos_k: [f64; 5],
    sin_k: [f64; 5],
    last: f64,
    xast: f64,
}

/// Evaluates one Fourier series $(a_j, da_j/dT)$.
///
/// `third` selects the operand order of the $a_2$ row, which differs from
/// the $a_0$ and $a_1$ rows in the reference object.
fn eval_fourier_row(
    row: &FourierRow,
    trig: &PhotTrig,
    taudt: f64,
    third: bool,
) -> (f64, f64) {
    let (c, d) = (&row.c, &row.d);
    let (cos_k, sin_k) = (&trig.cos_k, &trig.sin_k);
    let a = row.half_c0
        + c[1] * cos_k[0]
        + d[0] * sin_k[0]
        + c[2] * cos_k[1]
        + d[1] * sin_k[1]
        + c[3] * cos_k[2]
        + d[2] * sin_k[2]
        + c[4] * cos_k[3]
        + d[3] * sin_k[3]
        + c[5] * cos_k[4]
        + d[4] * sin_k[4]
        + row.half_c6 * trig.last;
    let da_dt = taudt
        * FAC1
        * (-c[1] * sin_k[0] + d[0] * cos_k[0] - c[2] * sin_k[1] * 2.0
            + d[1] * cos_k[1] * 2.0
            - c[3] * sin_k[2] * 3.0
            + d[2] * cos_k[2] * 3.0
            - c[4] * sin_k[3] * 4.0
            + d[3] * cos_k[3] * 4.0
            - c[5] * sin_k[4] * 5.0
            + d[4] * cos_k[4] * 5.0)
        - row.half_c6 * trig.xast * FAC2 * taudt;
    if a.is_nan() || da_dt.is_nan() {
        return eval_fourier_row_x86(row, trig, taudt, third);
    }
    (a, da_dt)
}

/// [`eval_fourier_row`] with every operation in the operand order of
/// `mod_neu.o` `phot_neu` (`+0x419..+0xab5`, `#1606`): the sums run
/// term-first (`term + acc`), `-c*sin + d*cos` is `d*cos - c*sin` (no sign
/// flip of a NaN), doubled terms are `x + x`, and the $a_2$ row takes
/// `last*h`, `xast*h` and `5*d*cos + acc`. Only a NaN result can differ from
/// the native path, so this runs only then; at `T = NaN` it meets the unset
/// signalling coefficients and the folded quiet NaNs.
#[cold]
#[inline(never)]
fn eval_fourier_row_x86(
    row: &FourierRow,
    trig: &PhotTrig,
    taudt: f64,
    third: bool,
) -> (f64, f64) {
    let (c, d) = (&row.c, &row.d);
    let (cos_k, sin_k) = (&trig.cos_k, &trig.sin_k);
    let mut a = f_add_mesa(f_mul_mesa(c[1], cos_k[0]), row.half_c0);
    a = f_add_mesa(f_mul_mesa(d[0], sin_k[0]), a);
    for k in 1..5 {
        a = f_add_mesa(f_mul_mesa(c[k + 1], cos_k[k]), a);
        a = f_add_mesa(f_mul_mesa(d[k], sin_k[k]), a);
    }
    let a_last = if third {
        f_mul_mesa(trig.last, row.half_c6)
    } else {
        f_mul_mesa(row.half_c6, trig.last)
    };
    let a = f_add_mesa(a, a_last);

    let mut s =
        f_sub_mesa(f_mul_mesa(d[0], cos_k[0]), f_mul_mesa(c[1], sin_k[0]));
    let x = f_mul_mesa(c[2], sin_k[1]);
    s = f_sub_mesa(s, f_add_mesa(x, x));
    let y = f_mul_mesa(d[1], cos_k[1]);
    s = f_add_mesa(s, f_add_mesa(y, y));
    for (k, m) in [(2, 3.0), (3, 4.0), (4, 5.0)] {
        s = f_sub_mesa(s, f_mul_mesa(f_mul_mesa(c[k + 1], sin_k[k]), m));
        let t = f_mul_mesa(f_mul_mesa(d[k], cos_k[k]), m);
        s = if third && k == 4 {
            f_add_mesa(t, s)
        } else {
            f_add_mesa(s, t)
        };
    }
    let s = f_mul_mesa(s, f_mul_mesa(FAC1, taudt));
    let tail = if third {
        f_mul_mesa(trig.xast, row.half_c6)
    } else {
        f_mul_mesa(row.half_c6, trig.xast)
    };
    let da_dt = f_sub_mesa(s, f_mul_mesa(f_mul_mesa(FAC2, tail), taudt));
    (a, da_dt)
}

/// Evaluates volumetric photoneutrino energy loss rate and partial derivatives
/// (`phot_neu` in `mod_neu.f90`, in $\mathrm{erg\,cm^{-3}\,s^{-1}}$ before
/// dividing by $\rho$).
///
/// Combines the temperature-dependent Fourier expansion $f_{\mathrm{phot}}$
/// (eq. 3.4) with the relativistic degeneracy screening factor
/// $q_{\mathrm{phot}}$ (eq. 3.3):
/// $$Q_{\mathrm{phot}} = \tfrac{1}{2}\left[(C_V^2 + C_A^2) + n_\nu (C_V'^2 +
///   C_A'^2)\right]\left[1 - \frac{(C_V^2 - C_A^2) + n_\nu (C_V'^2 -
///   C_A'^2)}{(C_V^2 + C_A^2) + n_\nu (C_V'^2 + C_A'^2)}\,q_{\mathrm{phot}}
///   \right] (\rho Y_e)\,\lambda^5 f_{\mathrm{phot}}(\lambda, \xi)$$
///
/// # Arguments
///
/// * `input` - Precomputed thermodynamic and composition invariants
///   ([`NeuInputs`]).
///
/// # Returns
///
/// Volumetric rate [`NeuRate`] ($Q_{\mathrm{phot}}$ and partial derivatives
/// with respect to $T, \rho, \bar{A}, \bar{Z}$), or [`NeuRate::ZERO`] when
/// $T \le 10^7\,\mathrm{K}$.
#[must_use]
pub fn phot_neu(input: &NeuInputs) -> NeuRate {
    if input.temp <= 1.0e7 {
        return NeuRate::ZERO;
    }
    // Upstream's branch structure (`mod_neu.f90:553-677`) has no final
    // `else`: at `T = NaN` no branch is taken and `tau`, `cc` and the
    // coefficients keep their `-finit-real=snan` value, while gfortran has
    // folded `fac1*tau`, `fac2*tau` and the `0.5*c` halves to a quiet NaN and
    // `dccdt` keeps its `0d0` (`mod_neu.o` `phot_neu+0x66..+0x1c2`, `#1491`).
    let temp = input.temp;
    let (arg1, arg2, cc, dccdt, band) = if (1.0e7..1.0e8).contains(&temp) {
        let tau = input.logtemp - 7.0;
        let dccdt = 1.0 / (LN10 * temp);
        (FAC1 * tau, FAC2 * tau, 0.5654 + tau, dccdt, Some(&BAND_7_8))
    } else if (1.0e8..1.0e9).contains(&temp) {
        let tau = input.logtemp - 8.0;
        (FAC1 * tau, FAC2 * tau, 1.5654, 0.0, Some(&BAND_8_9))
    } else if temp >= 1.0e9 {
        let tau = input.logtemp - 9.0;
        (FAC1 * tau, FAC2 * tau, 1.5654, 0.0, Some(&BAND_9_UP))
    } else {
        let folded = f64::from_bits(FOLDED_QNAN);
        (folded, folded, f64::from_bits(SNAN_INIT), 0.0, None)
    };
    let rows = band.map_or_else(
        || {
            [
                FourierRow::unset(),
                FourierRow::unset(),
                FourierRow::unset(),
            ]
        },
        |b| {
            [
                FourierRow::from_table(&b.c0, &b.d0),
                FourierRow::from_table(&b.c1, &b.d1),
                FourierRow::from_table(&b.c2, &b.d2),
            ]
        },
    );

    let taudt = ILN10 * input.tempi;
    let cos1 = cos(arg1);
    let sin1 = sin(arg1);
    let sin2 = 2.0 * sin1 * cos1;
    let cos2 = 2.0 * cos1 * cos1 - 1.0;
    let sin3 = sin1 * (3.0 - 4.0 * sin1 * sin1);
    let cos3 = cos1 * (4.0 * cos1 * cos1 - 3.0);
    let sin4 = 2.0 * sin2 * cos2;
    let cos4 = 2.0 * cos2 * cos2 - 1.0;
    let sin5 = sin1 * (5.0 - sin1 * sin1 * (20.0 - 16.0 * sin1 * sin1));
    let cos5 = cos1 * (cos1 * cos1 * (16.0 * cos1 * cos1 - 20.0) + 5.0);
    // Every NaN in the multiple-angle values comes from `cos1`/`sin1`, which
    // share one argument, so it has one bit pattern and needs no routing.
    let trig = PhotTrig {
        cos_k: [cos1, cos2, cos3, cos4, cos5],
        sin_k: [sin1, sin2, sin3, sin4, sin5],
        last: cos(arg2),
        xast: sin(arg2),
    };
    let (a0, f0) = eval_fourier_row(&rows[0], &trig, taudt, false);
    let (a1, f1) = eval_fourier_row(&rows[1], &trig, taudt, false);
    let (a2, f2) = eval_fourier_row(&rows[2], &trig, taudt, true);

    // Itoh et al. (1996) equation 3.4: f_phot
    // Every product or sum of two variable terms below goes through the x86
    // helpers in the operand order of `mod_neu.o` `phot_neu` (#1606):
    // `+0x6f7..+0x731` (`dum`), `+0x855..+0xb23` (`dumd.`, with `tz =
    // (a2 + a2)*zeta`), `+0xb14..+0xb27` (`z`), `+0xbaf..+0xd3e` (`xnumd.`,
    // `xden`, `xdend.`). `zeta*dccdt` is `Inf * 0` (a NaN) at `T >= 1e8`, and
    // `dum*z` is `Inf * 0` at large `rm`. Products with a constant factor
    // cannot create a NaN and stay native.
    let zeta = input.zeta;
    let dum = f_add_mesa(
        f_add_mesa(f_mul_mesa(zeta, a1), a0),
        f_mul_mesa(input.zeta2, a2),
    );
    let tz = f_mul_mesa(f_add_mesa(a2, a2), zeta);
    let dumdt = f_add_mesa(
        f_add_mesa(
            f_add_mesa(
                f_add_mesa(f_mul_mesa(f1, zeta), f0),
                f_mul_mesa(input.zetadt, a1),
            ),
            f_mul_mesa(f2, input.zeta2),
        ),
        f_mul_mesa(input.zetadt, tz),
    );
    let dumdd =
        f_add_mesa(f_mul_mesa(input.zetadd, a1), f_mul_mesa(tz, input.zetadd));
    let dumda =
        f_add_mesa(f_mul_mesa(input.zetada, a1), f_mul_mesa(tz, input.zetada));
    let dumdz =
        f_add_mesa(f_mul_mesa(a1, input.zetadz), f_mul_mesa(tz, input.zetadz));

    // gfortran negates the product: `exp(-(cc*zeta))`.
    let z = exp(f_neg_bits(f_mul_mesa(cc, zeta)));
    let xnum = f_mul_mesa(dum, z);
    let cc_xnum = f_mul_mesa(cc, xnum);
    let xnumdt = f_sub_mesa(
        f_mul_mesa(dumdt, z),
        f_mul_mesa(
            f_add_mesa(f_mul_mesa(zeta, dccdt), f_mul_mesa(cc, input.zetadt)),
            xnum,
        ),
    );
    let xnumdd =
        f_sub_mesa(f_mul_mesa(dumdd, z), f_mul_mesa(input.zetadd, cc_xnum));
    let xnumda =
        f_sub_mesa(f_mul_mesa(dumda, z), f_mul_mesa(input.zetada, cc_xnum));
    let xnumdz =
        f_sub_mesa(f_mul_mesa(dumdz, z), f_mul_mesa(cc_xnum, input.zetadz));

    let xden = f_add_mesa(
        3.061e-4 * input.xlm3,
        f_add_mesa(
            7.483e-3 * input.xlm2,
            f_add_mesa(input.xlm1 * 6.290e-3, input.zeta3),
        ),
    );
    let dz3 = 3.0 * input.zeta2;
    let xdendt = f_sub_mesa(
        f_mul_mesa(input.zetadt, dz3),
        f_mul_mesa(
            f_add_mesa(
                f_add_mesa(
                    input.xlm3 * (2.0 * 7.483e-3),
                    6.290e-3 * input.xlm2,
                ),
                (3.0 * 3.061e-4) * input.xlm4,
            ),
            input.xldt,
        ),
    );
    let xdendd = f_mul_mesa(input.zetadd, dz3);
    let xdenda = f_mul_mesa(input.zetada, dz3);
    let xdendz = f_mul_mesa(input.zetadz, dz3);

    let inv_xden = f_div_mesa(1.0, xden);
    let fphot = f_mul_mesa(xnum, inv_xden);
    let fphotdt =
        f_mul_mesa(f_sub_mesa(xnumdt, f_mul_mesa(xdendt, fphot)), inv_xden);
    let fphotdd =
        f_mul_mesa(f_sub_mesa(xnumdd, f_mul_mesa(xdendd, fphot)), inv_xden);
    let fphotda =
        f_mul_mesa(f_sub_mesa(xnumda, f_mul_mesa(xdenda, fphot)), inv_xden);
    let fphotdz =
        f_mul_mesa(f_sub_mesa(xnumdz, f_mul_mesa(xdendz, fphot)), inv_xden);

    // Itoh et al. (1996) equation 3.3: q_phot
    let q_a0 = 1.0 + 2.045 * input.xl;
    let q_xnum = 0.666 * pow(q_a0, -2.066);
    let q_xnumdt_pos = f_mul_mesa(
        f_mul_mesa(f_div_mesa(f_mul_mesa(q_xnum, 2.066), q_a0), 2.045),
        input.xldt,
    );

    let q_dum = f_sub_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(1.875e8, input.xl),
                f_mul_mesa(1.653e8, input.xl2),
            ),
            f_mul_mesa(8.499e8, input.xl3),
        ),
        f_mul_mesa(1.604e8, input.xl4),
    );
    let q_dumdt = f_mul_mesa(
        input.xldt,
        f_sub_mesa(
            f_add_mesa(
                f_add_mesa(1.875e8, f_mul_mesa(2.0 * 1.653e8, input.xl)),
                f_mul_mesa(3.0 * 8.499e8, input.xl2),
            ),
            f_mul_mesa(4.0 * 1.604e8, input.xl3),
        ),
    );

    let inv_qdum = f_div_mesa(1.0, q_dum);
    let q_xden = f_add_mesa(1.0, f_mul_mesa(input.rm, inv_qdum));
    let q_xdendt_pos = f_mul_mesa(
        q_dumdt,
        f_mul_mesa(f_mul_mesa(input.rm, inv_qdum), inv_qdum),
    );
    // `+0xf5e`, `+0xfad`, `+0xff2`: `rmd. * z`; `Inf * 0` at `T = Inf`.
    let q_xdendd = f_mul_mesa(input.rmdd, inv_qdum);
    let q_xdenda = f_mul_mesa(input.rmda, inv_qdum);
    let q_xdendz = f_mul_mesa(input.rmdz, inv_qdum);

    // Preserve `mod_neu.f90:785-815` (`libneu.a(mod_neu.o):3ee4-405e`) unary-minus
    // `xorpd` sign flips and SSE2 `addsd`/`mulsd` DST operand order for NaNs.
    let inv_qxden = f_div_mesa(1.0, q_xden);
    let qphot = f_mul_mesa(q_xnum, inv_qxden);
    let qphotdt = f_mul_mesa(
        f_sub_mesa(f_mul_mesa(q_xdendt_pos, qphot), q_xnumdt_pos),
        inv_qxden,
    );
    let neg_qp = f_neg_bits(f_mul_mesa(inv_qxden, qphot));
    let qphotdd = f_mul_mesa(q_xdendd, neg_qp);
    let qphotda = f_mul_mesa(q_xdenda, neg_qp);
    let qphotdz = f_mul_mesa(q_xdendz, neg_qp);

    // Itoh et al. (1996) equation 3.2: combine xl^5, rm, fphot, and qphot
    let s0 = f_mul_mesa(input.xl5, fphot);
    let s0dt = f_add_mesa(
        f_mul_mesa(f_mul_mesa(f_mul_mesa(5.0, input.xl4), input.xldt), fphot),
        f_mul_mesa(fphotdt, input.xl5),
    );
    let s0dd = f_mul_mesa(fphotdd, input.xl5);
    let s0da = f_mul_mesa(fphotda, input.xl5);
    let s0dz = f_mul_mesa(input.xl5, fphotdz);

    let s1 = f_mul_mesa(input.rm, s0);
    let s1dt = f_mul_mesa(s0dt, input.rm);
    let s1dd =
        f_add_mesa(f_mul_mesa(s0dd, input.rm), f_mul_mesa(input.rmdd, s0));
    let s1da =
        f_add_mesa(f_mul_mesa(s0da, input.rm), f_mul_mesa(input.rmda, s0));
    let s1dz =
        f_add_mesa(f_mul_mesa(s0dz, input.rm), f_mul_mesa(s0, input.rmdz));

    let w1 = f_mul_mesa(f_sub_mesa(1.0, f_mul_mesa(TFAC3, qphot)), TFAC4);
    let w2 = -TFAC4 * TFAC3;
    let sphot = f_mul_mesa(s1, w1);
    if sphot <= 0.0 {
        return NeuRate::ZERO;
    }
    NeuRate {
        val: sphot,
        d_t: f_add_mesa(
            f_mul_mesa(f_mul_mesa(qphotdt, w2), s1),
            f_mul_mesa(s1dt, w1),
        ),
        d_rho: f_add_mesa(
            f_mul_mesa(s1dd, w1),
            f_mul_mesa(f_mul_mesa(qphotdd, w2), s1),
        ),
        d_abar: f_add_mesa(
            f_mul_mesa(s1da, w1),
            f_mul_mesa(f_mul_mesa(qphotda, w2), s1),
        ),
        d_zbar: f_add_mesa(
            f_mul_mesa(s1dz, w1),
            f_mul_mesa(f_mul_mesa(qphotdz, w2), s1),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::{eval_fourier_row, FourierRow, PhotTrig, FOLDED_QNAN};

    /// Quieted `-finit-real=snan` value, the NaN x86 returns when the unset
    /// coefficient is the destination operand.
    const SNAN_QUIETED: u64 = 0x7FFC_0000_0000_0000;

    #[test]
    fn unset_rows_at_nan_temperature_return_the_quieted_signalling_nan() {
        // At `T = NaN` every coefficient is signalling and every trig value
        // and half is the folded quiet NaN; the object takes the coefficient
        // product as destination in every sum, so x86 keeps `0x7FFC...`. An
        // aarch64 native sum would return the first quiet NaN (`0x7FF8...`).
        let q = f64::from_bits(FOLDED_QNAN);
        let trig = PhotTrig {
            cos_k: [q; 5],
            sin_k: [q; 5],
            last: q,
            xast: q,
        };
        let taudt = f64::from_bits(0xFFF8_0000_0000_0000);
        for third in [false, true] {
            let (a, da) =
                eval_fourier_row(&FourierRow::unset(), &trig, taudt, third);
            assert_eq!(a.to_bits(), SNAN_QUIETED);
            assert_eq!(da.to_bits(), SNAN_QUIETED);
        }
    }
}
