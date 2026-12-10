// SPDX-License-Identifier: GPL-3.0-or-later
//! Pair-production (`pair_neu`) and plasmon-decay (`plas_neu`) neutrino losses.
//!
//! Ports `pair_neu` (Itoh et al. 1996, ApJS, 102, 411, eqs. 2.1–2.8) and
//! `plas_neu` (eqs. 4.1, 4.5–4.11) from `neu/private/mod_neu.f90`.
//!
//! # Physical Regimes
//!
//! - **Pair Production (`pair_neu`)**: Dominant at high temperature ($T \gtrsim
//!   10^9\,\mathrm{K}$) and low-to-moderate density where thermal photons
//!   create $e^+ e^-$ pairs that annihilate into $\nu \bar{\nu}$ pairs:
//!   $$Q_{\mathrm{pair}} = \tfrac{1}{2}\left[(C_V^2 + C_A^2) + n_\nu (C_V'^2 +
//!   C_A'^2)\right]\left[1 + \frac{(C_V^2 - C_A^2) + n_\nu (C_V'^2 -
//!   C_A'^2)}{(C_V^2 + C_A^2) + n_\nu (C_V'^2 + C_A'^2)}\,q_{\mathrm{pair}}
//!   \right] g(\lambda)\,e^{-2/\lambda}\,f_{\mathrm{pair}}(\lambda, \xi)$$
//!   where $\lambda = T / (5.9302 \times 10^9\,\mathrm{K})$ and $\xi = (10^{-9}
//!   \rho Y_e)^{1/3} / \lambda$. Separates the $f_{\mathrm{pair}}$ fit
//!   coefficients at $T_9 = 10$ ($T = 10^{10}\,\mathrm{K}$).
//! - **Plasmon Decay (`plas_neu`)**: Dominant at high electron degeneracy where
//!   transverse (`ft`), longitudinal (`fl`), and mixed (`fxy`) collective
//!   plasma excitations decay into $\nu_e \bar{\nu}_e$ pairs:
//!   $$Q_{\mathrm{plas}} = C_V^2 \left(3.0 \times 10^{21}\,\lambda^9\right)
//!   \gamma^6 e^{-\gamma}\left(f_T + f_L\right) f_{xy}(x, y)$$
//!   where $\gamma^2 = 1.1095 \times 10^{11} (\rho Y_e) / \left[T^2 (1 +
//!   (1.019 \times 10^{-6} \rho Y_e)^{2/3})^{1/2}\right]$ is the squared
//!   dimensionless plasma frequency and $f_T(\gamma)$, $f_L(\gamma)$ are the
//!   transverse and longitudinal plasmon decay form factors.

use crate::inputs::{f_neg_bits, PLAS_WEINBERG_PREF, TFAC3, TFAC4};
use crate::{NeuInputs, NeuRate};
use spyres_const::{ILN10, ONE_SIXTH, TWO_THIRDS};
use spyres_math::{
    cos, exp, f_add_mesa, f_div_mesa, f_min_mesa, f_mul_mesa, f_sqrt_mesa,
    f_sub_mesa, log10, pow, powi, sin,
};

/// Evaluates volumetric pair-neutrino energy loss rate and partial derivatives
/// (`pair_neu` in `mod_neu.f90`, in $\mathrm{erg\,cm^{-3}\,s^{-1}}$ before
/// dividing by $\rho$).
///
/// # Arguments
///
/// * `input` - Precomputed thermodynamic and composition invariants
///   ([`NeuInputs`]).
///
/// # Returns
///
/// Volumetric rate [`NeuRate`] ($Q_{\mathrm{pair}}$ and partial derivatives
/// with respect to $T, \rho, \bar{A}, \bar{Z}$).
#[must_use]
pub fn pair_neu(input: &NeuInputs) -> NeuRate {
    // Itoh et al. (1996) equation 2.8: polynomial factor g(lambda)
    let gl = 1.0 - 13.04 * input.xl2
        + 133.5 * input.xl4
        + 1534.0 * input.xl6
        + 918.6 * input.xl8;
    let gldt = input.xldt
        * (-26.08 * input.xl
            + 534.0 * input.xl3
            + 9204.0 * input.xl5
            + 7348.8 * input.xl7);

    // Itoh et al. (1996) equation 2.7: rational-exponential factor f_pair
    let a1 = 6.002e19 + 2.084e20 * input.zeta + 1.872e21 * input.zeta2;
    let a2 = 2.084e20 + 2.0 * 1.872e21 * input.zeta;

    // Match gfortran unary-minus `xorpd` sign flips and SSE2 operand order in
    // `neu/private/mod_neu.f90:1621-1710` (`libneu.a(mod_neu.o):25b-81b`).
    let (b1, b2_pos) = if input.t9 < 10.0 {
        let b = exp(f_neg_bits(f_mul_mesa(input.zeta, 5.5924)));
        (b, f_mul_mesa(5.5924, b))
    } else {
        let b = exp(f_neg_bits(f_mul_mesa(input.zeta, 4.9924)));
        (b, f_mul_mesa(4.9924, b))
    };

    let xnum = f_mul_mesa(b1, a1);
    let c = f_sub_mesa(f_mul_mesa(b1, a2), f_mul_mesa(a1, b2_pos));
    let xnumdt = f_mul_mesa(c, input.zetadt);
    let xnumdd = f_mul_mesa(c, input.zetadd);
    let xnumda = f_mul_mesa(c, input.zetada);
    let xnumdz = f_mul_mesa(c, input.zetadz);

    let (den_a1, den_a2) = if input.t9 < 10.0 {
        (
            9.383e-1 * input.xlm1 - 4.141e-1 * input.xlm2
                + 5.829e-2 * input.xlm3,
            -9.383e-1 * input.xlm2 + 2.0 * 4.141e-1 * input.xlm3
                - 3.0 * 5.829e-2 * input.xlm4,
        )
    } else {
        (
            1.2383 * input.xlm1 - 8.141e-1 * input.xlm2,
            -1.2383 * input.xlm2 + 2.0 * 8.141e-1 * input.xlm3,
        )
    };

    let b1_z = 3.0 * input.zeta2;
    let xden = input.zeta3 + den_a1;
    let xdendt = b1_z * input.zetadt + den_a2 * input.xldt;
    let xdendd = b1_z * input.zetadd;
    let xdenda = b1_z * input.zetada;
    let xdendz = b1_z * input.zetadz;

    let inv_xden = f_div_mesa(1.0, xden);
    let fpair = f_mul_mesa(xnum, inv_xden);
    let fpairdt =
        f_mul_mesa(f_sub_mesa(xnumdt, f_mul_mesa(fpair, xdendt)), inv_xden);
    let fpairdd =
        f_mul_mesa(f_sub_mesa(xnumdd, f_mul_mesa(fpair, xdendd)), inv_xden);
    let fpairda =
        f_mul_mesa(f_sub_mesa(xnumda, f_mul_mesa(fpair, xdenda)), inv_xden);
    let fpairdz =
        f_mul_mesa(f_sub_mesa(xnumdz, f_mul_mesa(fpair, xdendz)), inv_xden);

    // Itoh et al. (1996) equation 2.6: q_pair factor
    let q_a1 = 10.7480 * input.xl2 + 0.3967 * input.xlp5 + 1.005;
    let q_a2 =
        input.xldt * (2.0 * 10.7480 * input.xl + 0.5 * 0.3967 * input.xlmp5);
    let q_xnum = f_div_mesa(1.0, q_a1);

    let d_a1 = 7.692e7 * input.xl3 + 9.715e6 * input.xlp5;
    let d_a2 =
        input.xldt * (3.0 * 7.692e7 * input.xl2 + 0.5 * 9.715e6 * input.xlmp5);
    let d_c = f_div_mesa(1.0, d_a1);
    let d_b1 = f_add_mesa(f_mul_mesa(input.rm, d_c), 1.0);
    let q_xden = pow(d_b1, -0.3);
    let d_fac = f_neg_bits(f_div_mesa(f_mul_mesa(0.3, q_xden), d_b1));
    let q_xdendt = f_neg_bits(f_mul_mesa(
        f_mul_mesa(f_mul_mesa(f_mul_mesa(input.rm, d_fac), d_c), d_c),
        d_a2,
    ));
    let q_xdendd = f_mul_mesa(f_mul_mesa(input.rmdd, d_fac), d_c);
    let q_xdenda = f_mul_mesa(f_mul_mesa(input.rmda, d_fac), d_c);
    let q_xdendz = f_mul_mesa(f_mul_mesa(d_fac, input.rmdz), d_c);

    let qpair = f_mul_mesa(q_xnum, q_xden);
    let qpairdt = f_sub_mesa(
        f_mul_mesa(q_xnum, q_xdendt),
        f_mul_mesa(f_mul_mesa(f_mul_mesa(q_xnum, q_xnum), q_a2), q_xden),
    );
    let qpairdd = f_mul_mesa(q_xdendd, q_xnum);
    let qpairda = f_mul_mesa(q_xdenda, q_xnum);
    let qpairdz = f_mul_mesa(q_xdendz, q_xnum);

    // Itoh et al. (1996) equation 2.5: combine exponential, gl, fpair, qpair
    let e_a1 = exp(f_neg_bits(f_add_mesa(input.xlm1, input.xlm1)));
    let e_a2 = e_a1 * 2.0 * input.xlm2 * input.xldt;

    let spair0 = f_mul_mesa(fpair, e_a1);
    let spairdt0 =
        f_add_mesa(f_mul_mesa(fpairdt, e_a1), f_mul_mesa(fpair, e_a2));
    let spairdd0 = f_mul_mesa(fpairdd, e_a1);
    let spairda0 = f_mul_mesa(fpairda, e_a1);
    let spairdz0 = f_mul_mesa(fpairdz, e_a1);

    let s_gl = f_mul_mesa(spair0, gl);
    let spairdt =
        f_add_mesa(f_mul_mesa(spairdt0, gl), f_mul_mesa(spair0, gldt));
    let spairdd = f_mul_mesa(spairdd0, gl);
    let spairda = f_mul_mesa(spairda0, gl);
    let spairdz = f_mul_mesa(spairdz0, gl);

    let w1 = f_mul_mesa(f_add_mesa(f_mul_mesa(qpair, TFAC3), 1.0), TFAC4);
    let w2 = TFAC4 * TFAC3;
    NeuRate {
        val: f_mul_mesa(s_gl, w1),
        d_t: f_add_mesa(
            f_mul_mesa(spairdt, w1),
            f_mul_mesa(f_mul_mesa(qpairdt, w2), s_gl),
        ),
        d_rho: f_add_mesa(
            f_mul_mesa(spairdd, w1),
            f_mul_mesa(f_mul_mesa(qpairdd, w2), s_gl),
        ),
        d_abar: f_add_mesa(
            f_mul_mesa(spairda, w1),
            f_mul_mesa(f_mul_mesa(qpairda, w2), s_gl),
        ),
        d_zbar: f_add_mesa(
            f_mul_mesa(spairdz, w1),
            f_mul_mesa(f_mul_mesa(qpairdz, w2), s_gl),
        ),
    }
}

/// Evaluates volumetric plasmon-decay neutrino energy loss rate and partial
/// derivatives (`plas_neu` in `mod_neu.f90`, in $\mathrm{erg\,cm^{-3}\,s^{-1}}$
/// before dividing by $\rho$).
///
/// # Arguments
///
/// * `input` - Precomputed thermodynamic and composition invariants
///   ([`NeuInputs`]).
///
/// # Returns
///
/// Volumetric rate [`NeuRate`] ($Q_{\mathrm{plas}}$ and partial derivatives
/// with respect to $T, \rho, \bar{A}, \bar{Z}$).
#[must_use]
pub fn plas_neu(input: &NeuInputs) -> NeuRate {
    // Itoh et al. (1996) equation 4.6: dimensionless plasmon frequency gamma^2
    let a1 = f_mul_mesa(1.019e-6, input.rm);
    let a2 = pow(a1, TWO_THIRDS);
    let a3 = f_div_mesa(f_mul_mesa(TWO_THIRDS, a2), a1);
    let b1 = f_sqrt_mesa(f_add_mesa(1.0, a2));
    let b2 = f_div_mesa(1.0, b1);
    // Match gfortran unary-minus `xorpd` sign flips and SSE2 operand order in
    // `neu/private/mod_neu.f90:1443-1590` (`libneu.a(mod_neu.o):986-147f`).
    let c00 =
        f_div_mesa(1.0, f_mul_mesa(f_mul_mesa(input.temp, input.temp), b1));

    let gl2 = f_mul_mesa(f_mul_mesa(input.rm, 1.1095e11), c00);
    let gl2dt_pos = f_mul_mesa(f_add_mesa(gl2, gl2), input.tempi);
    let gl2dt = f_neg_bits(gl2dt_pos);
    let d_rm = f_mul_mesa(
        f_mul_mesa(
            f_mul_mesa(
                f_mul_mesa(f_mul_mesa(f_mul_mesa(input.rm, c00), b2), 0.5),
                b2,
            ),
            a3,
        ),
        1.019e-6,
    );
    let gl2dd = f_mul_mesa(
        f_sub_mesa(f_mul_mesa(input.rmdd, c00), f_mul_mesa(input.rmdd, d_rm)),
        1.1095e11,
    );
    let gl2da = f_mul_mesa(
        f_sub_mesa(f_mul_mesa(input.rmda, c00), f_mul_mesa(input.rmda, d_rm)),
        1.1095e11,
    );
    let gl2dz = f_mul_mesa(
        f_sub_mesa(f_mul_mesa(input.rmdz, c00), f_mul_mesa(input.rmdz, d_rm)),
        1.1095e11,
    );

    let gl = f_sqrt_mesa(gl2);
    let gl12 = f_sqrt_mesa(gl);
    let gl32 = f_mul_mesa(gl, gl12);
    let gl72 = f_mul_mesa(gl2, gl32);
    let gl6 = f_mul_mesa(f_mul_mesa(gl2, gl2), gl2);
    let gum = f_div_mesa(1.0, gl2);

    // Equation 4.7: transverse plasmon contribution f_T
    let ft = f_add_mesa(
        f_add_mesa(
            f_add_mesa(f_mul_mesa(0.6, gl12), 2.4),
            f_mul_mesa(0.51, gl),
        ),
        f_mul_mesa(1.25, gl32),
    );
    let dft_dgl2 = f_mul_mesa(
        f_add_mesa(
            f_add_mesa(
                f_mul_mesa(gl12, 0.25 * 0.6),
                f_mul_mesa(gl, 0.5 * 0.51),
            ),
            f_mul_mesa(gl32, 0.75 * 1.25),
        ),
        gum,
    );
    let ftdt = f_mul_mesa(gl2dt, dft_dgl2);
    let ftdd = f_mul_mesa(gl2dd, dft_dgl2);
    let ftda = f_mul_mesa(gl2da, dft_dgl2);
    let ftdz = f_mul_mesa(gl2dz, dft_dgl2);

    // Equation 4.8: longitudinal plasmon contribution f_L
    let fl_num = f_add_mesa(f_mul_mesa(gl2, 8.6), f_mul_mesa(gl72, 1.35));
    let dfl_num =
        f_add_mesa(f_mul_mesa(f_mul_mesa(gl72, 1.75 * 1.35), gum), 8.6);
    let fl_den = f_add_mesa(f_sub_mesa(225.0, f_mul_mesa(gl, 17.0)), gl2);
    let dfl_den = f_sub_mesa(1.0, f_mul_mesa(f_mul_mesa(gl, 0.5 * 17.0), gum));
    let inv_fl_den = f_div_mesa(1.0, fl_den);
    let fl = f_mul_mesa(fl_num, inv_fl_den);
    let dfl_dgl2 =
        f_mul_mesa(f_sub_mesa(dfl_num, f_mul_mesa(dfl_den, fl)), inv_fl_den);
    let fldt = f_mul_mesa(gl2dt, dfl_dgl2);
    let fldd = f_mul_mesa(gl2dd, dfl_dgl2);
    let flda = f_mul_mesa(gl2da, dfl_dgl2);
    let fldz = f_mul_mesa(gl2dz, dfl_dgl2);

    // Equations 4.9–4.11: 2D correction factor f_xy(x, y)
    let cc = log10(f_mul_mesa(2.0, input.rm));
    let xlnt = input.logtemp;
    let xnum = f_mul_mesa(
        f_sub_mesa(f_add_mesa(17.5, cc), f_mul_mesa(3.0, xlnt)),
        ONE_SIXTH,
    );
    let xnumdt = f_neg_bits(f_mul_mesa(input.tempi, ILN10 * 0.5));
    let d_cc = f_mul_mesa(ILN10 * ONE_SIXTH, input.rmi);
    let xnumdd = f_mul_mesa(d_cc, input.rmdd);
    let xnumda = f_mul_mesa(d_cc, input.rmda);
    let xnumdz = f_mul_mesa(d_cc, input.rmdz);

    let xden = f_mul_mesa(
        ONE_SIXTH,
        f_add_mesa(f_add_mesa(-24.5, cc), f_mul_mesa(3.0, xlnt)),
    );
    let xdendt = f_mul_mesa(ILN10 * 0.5, input.tempi);
    let xdendd = xnumdd;
    let xdenda = xnumda;
    let xdendz = xnumdz;

    let (fxy, fxydt, fxydd, fxyda, fxydz) = if xnum.abs() > 0.7 || xden < 0.0 {
        (1.0, 0.0, 0.0, 0.0, 0.0)
    } else {
        let p_a1 = 0.39 - 1.25 * xnum - 0.35 * sin(4.5 * xnum);
        let p_a2 = -1.25 - 4.5 * 0.35 * cos(4.5 * xnum);
        // Match integer-exponent `pow(..., 2)` and unfactored partial products
        // in neu/private/mod_neu.f90:1519-1549.
        let arg = 4.5 * xnum + 0.9;
        let p_b1 = f_mul_mesa(0.3, exp(f_neg_bits(powi(arg, 2))));
        let p_b2 = f_neg_bits(f_mul_mesa(
            f_mul_mesa(f_add_mesa(p_b1, p_b1), arg),
            4.5,
        ));
        // MESA 26.4.1 object __mod_neu_MOD_plas_neu+0x642: `minsd` operand order (#1301).
        let c_val = f_min_mesa(xden - 1.6 + 1.25 * xnum, 0.0);
        let (dumdt, dumdd, dumda, dumdz) = if c_val == 0.0 {
            (0.0, 0.0, 0.0, 0.0)
        } else {
            (
                xdendt + 1.25 * xnumdt,
                xdendd + 1.25 * xnumdd,
                xdenda + 1.25 * xnumda,
                xdendz + 1.25 * xnumdz,
            )
        };
        let d_val = 0.57 - 0.25 * xnum;
        let a3_val = f_div_mesa(c_val, d_val);
        let g_exp = exp(f_neg_bits(f_mul_mesa(a3_val, a3_val)));
        let f1 = f_neg_bits(f_div_mesa(
            f_mul_mesa(f_add_mesa(g_exp, g_exp), a3_val),
            d_val,
        ));
        let c01 = f1 * (dumdt + a3_val * 0.25 * xnumdt);
        let c02 = f1 * (dumdd + a3_val * 0.25 * xnumdd);
        let c03 = f1 * (dumda + a3_val * 0.25 * xnumda);
        let c04 = f1 * (dumdz + a3_val * 0.25 * xnumdz);
        let diff_ab = p_a1 - p_b1;
        (
            1.05 + diff_ab * g_exp,
            (p_a2 * xnumdt - p_b2 * xnumdt) * g_exp + diff_ab * c01,
            (p_a2 * xnumdd - p_b2 * xnumdd) * g_exp + diff_ab * c02,
            (p_a2 * xnumda - p_b2 * xnumda) * g_exp + diff_ab * c03,
            (p_a2 * xnumdz - p_b2 * xnumdz) * g_exp + diff_ab * c04,
        )
    };

    // Equations 4.1 and 4.5: combine (ft + fl) * fxy * exp(-gl) * gl^6 * pref
    // (`mod_neu.o:120a-12c3`: `sum_ftl` / `(ftd* + fld*)` is `mulsd` DST).
    let sum_ftl = f_add_mesa(ft, fl);
    let mut splas = f_mul_mesa(sum_ftl, fxy);
    let mut splasdt = f_add_mesa(
        f_mul_mesa(f_add_mesa(ftdt, fldt), fxy),
        f_mul_mesa(fxydt, sum_ftl),
    );
    let mut splasdd = f_add_mesa(
        f_mul_mesa(f_add_mesa(ftdd, fldd), fxy),
        f_mul_mesa(sum_ftl, fxydd),
    );
    let mut splasda = f_add_mesa(
        f_mul_mesa(f_add_mesa(ftda, flda), fxy),
        f_mul_mesa(sum_ftl, fxyda),
    );
    let mut splasdz = f_add_mesa(
        f_mul_mesa(f_add_mesa(ftdz, fldz), fxy),
        f_mul_mesa(sum_ftl, fxydz),
    );

    let exp_mgl = exp(f_neg_bits(gl));
    let dexp_dgl2_pos =
        f_mul_mesa(f_mul_mesa(f_mul_mesa(0.5, exp_mgl), gl), gum);
    let dexp_dgl2 = f_neg_bits(dexp_dgl2_pos);
    let s1 = splas;
    splas = f_mul_mesa(s1, exp_mgl);
    // Double-negative `(-a3) * (-gl2dt)` in `mod_neu.o:138c` keeps positive
    // factors and places the `dexp_dgl2` term as `addsd` DST (`13aa`).
    splasdt = f_add_mesa(
        f_mul_mesa(f_mul_mesa(dexp_dgl2_pos, gl2dt_pos), s1),
        f_mul_mesa(splasdt, exp_mgl),
    );
    splasdd = f_add_mesa(
        f_mul_mesa(splasdd, exp_mgl),
        f_mul_mesa(f_mul_mesa(gl2dd, dexp_dgl2), s1),
    );
    splasda = f_add_mesa(
        f_mul_mesa(splasda, exp_mgl),
        f_mul_mesa(f_mul_mesa(gl2da, dexp_dgl2), s1),
    );
    splasdz = f_add_mesa(
        f_mul_mesa(f_mul_mesa(dexp_dgl2, gl2dz), s1),
        f_mul_mesa(splasdz, exp_mgl),
    );

    let dgl6_dgl2 = f_mul_mesa(f_mul_mesa(3.0, gl6), gum);
    let s2 = splas;
    splas = f_mul_mesa(s2, gl6);
    splasdt = f_add_mesa(
        f_mul_mesa(splasdt, gl6),
        f_mul_mesa(f_mul_mesa(dgl6_dgl2, gl2dt), s2),
    );
    splasdd = f_add_mesa(
        f_mul_mesa(splasdd, gl6),
        f_mul_mesa(f_mul_mesa(gl2dd, dgl6_dgl2), s2),
    );
    splasda = f_add_mesa(
        f_mul_mesa(splasda, gl6),
        f_mul_mesa(f_mul_mesa(gl2da, dgl6_dgl2), s2),
    );
    splasdz = f_add_mesa(
        f_mul_mesa(splasdz, gl6),
        f_mul_mesa(f_mul_mesa(gl2dz, dgl6_dgl2), s2),
    );

    // Reproduces neu/private/mod_neu.f90:1582-1583 at tag 26.4.1 (see #193).
    let pref = PLAS_WEINBERG_PREF * 3.0e21 * input.xl9;
    let dpref_dt = PLAS_WEINBERG_PREF * 3.0e21 * 9.0 * input.xl8 * input.xldt;
    let s3 = splas;
    NeuRate {
        val: f_mul_mesa(s3, pref),
        d_t: f_add_mesa(f_mul_mesa(splasdt, pref), f_mul_mesa(s3, dpref_dt)),
        d_rho: f_mul_mesa(splasdd, pref),
        d_abar: f_mul_mesa(splasda, pref),
        d_zbar: f_mul_mesa(splasdz, pref),
    }
}
