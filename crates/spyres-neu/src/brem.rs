// SPDX-License-Identifier: GPL-3.0-or-later
//! Bremsstrahlung (`brem_neu`) neutrino energy loss rates and derivatives.
//!
//! Ports `brem_neu_weak_degen`, `brem_neu_liquid_metal`, and `brem_neu` (Itoh
//! et al. 1996, ApJS, 102, 411, §5) from `neu/private/mod_neu.f90`.
//!
//! # Degeneracy Blending Strategy
//!
//! - For $T \ge 0.3\,T_F$, evaluates the weakly degenerate electron gas fit
//!   (`brem_neu_weak_degen`, eqs. 5.1–5.9):
//!   $$Q_{\mathrm{brem,weak}} = 0.5738\,\bar{Z}\,Y_e\,T_8^6\,\rho
//!   \left(C_+^2 F_{\mathrm{brem}} - C_-^2 G_{\mathrm{brem}}\right)$$
//!   where $F_{\mathrm{brem}}(T_8, \eta)$ and
//!   $G_{\mathrm{brem}}(T_8, \rho/\mu_e)$ rational-polynomial approximations
//!   account for electron-ion screening and relativistic kinematics.
//! - For $T \le 0.05\,T_F$, evaluates the strongly degenerate liquid-metal
//!   fit (`brem_neu_liquid_metal`, eqs. 5.16–5.26), combining 5-harmonic
//!   Fourier expansions in $u = (\pi/5)(\log_{10}\rho - 3)$ for $F_b, F_t, G_b,
//!   G_t$ with Coulomb coupling polynomials $v(\Gamma^{-1/3})$ and
//!   $w(\Gamma^{-1/3})$ where $\Gamma = 0.2275\,\bar{Z}^2 T_8^{-1}
//!   (\rho_6 / \bar{A})^{1/3}$.
//! - For $0.05\,T_F < T < 0.3\,T_F$, blends both regimes via the smooth cosine
//!   ramp $\alpha = \tfrac{1}{2}(1 - \cos(\pi\,\mathrm{tfrac}))$ where
//!   $\mathrm{tfrac} = (T / T_F - 0.05) / 0.25$ and $T_F = 5.9302 \times
//!   10^9\,(\sqrt{u} - 1)$ with $u = (\rho_6 Y_e)^{2/3}$, propagating exact
//!   chain-rule partial derivatives with respect to
//!   $(T, \rho, \bar{A}, \bar{Z})$.

use crate::inputs::{f_neg_bits, TFAC4, TFAC5};
use crate::{NeuInputs, NeuRate};
use spyres_const::{ILN10, ONE_THIRD, PI, TWO_THIRDS};
use spyres_math::{
    cos, cospi, f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
    pow, sin, sinpi,
};

/// Angular scale $\pi / 5$ (`fac3` in `mod_neu.f90`).
const FAC3: f64 = PI / 5.0;

/// Weakly degenerate bremsstrahlung fit (`brem_neu_weak_degen` in
/// `mod_neu.f90`, Itoh et al. 1996, eqs. 5.1–5.9).
///
/// Evaluates the rational fits $F_{\mathrm{brem}}(T_8, \eta)$ (eq. 5.2) and
/// $G_{\mathrm{brem}}(T_8, \rho, \mu_e)$ (eq. 5.9) and combines them with the
/// weak-coupling weights `TFAC4` and `TFAC5`.
///
/// # Arguments
///
/// * `t8` - Temperature in units of $10^8\,\mathrm{K}$.
/// * `input` - Precomputed thermodynamic and composition invariants
///   ([`NeuInputs`]).
///
/// # Returns
///
/// Volumetric rate [`NeuRate`] ($Q_{\mathrm{brem,weak}}$ and partial
/// derivatives with respect to $T, \rho, \bar{A}, \bar{Z}$).
#[must_use]
pub fn brem_neu_weak_degen(t8: f64, input: &NeuInputs) -> NeuRate {
    let t812 = f_sqrt_mesa(t8);
    let t832 = f_mul_mesa(t8, t812);
    let t82 = f_mul_mesa(t8, t8);
    let t83 = f_mul_mesa(t82, t8);
    let t85 = f_mul_mesa(t82, t83);
    let t86 = f_mul_mesa(t85, t8);
    let t8m1 = f_div_mesa(1.0, t8);
    let t8m2 = f_mul_mesa(t8m1, t8m1);
    let t8m3 = f_mul_mesa(t8m2, t8m1);
    let t8m5 = f_mul_mesa(t8m3, t8m2);
    let t8m6 = f_mul_mesa(t8m5, t8m1);

    // Equation 5.3: eta
    // Match gfortran unary-minus `xorpd` sign flips and SSE2 operand order in
    // `neu/private/mod_neu.f90:867-979` (`libneu.a(mod_neu.o):230b-29e0`).
    // `mod_neu.o` `brem_neu_weak_degen` `+0x3d..+0x180`: both sums take the
    // second term as destination, `etadt` is `dumdt*(z*eta)`, `etadz` is
    // `z*rmdz` and `etam3` is `etam1*etam2` (#1606).
    let dum = f_add_mesa(f_mul_mesa(5.12e4, t83), f_mul_mesa(7.05e6, t832));
    let dumdt = f_mul_mesa(
        f_add_mesa(
            f_mul_mesa(3.0 * 5.12e4, t82),
            f_mul_mesa(1.5 * 7.05e6, t812),
        ),
        1.0e-8,
    );
    let z = f_div_mesa(1.0, dum);
    let eta = f_mul_mesa(input.rm, z);
    let etadt_raw = f_mul_mesa(dumdt, f_mul_mesa(z, eta));
    let etadt = f_neg_bits(etadt_raw);
    let etadd = f_mul_mesa(input.rmdd, z);
    let etada = f_mul_mesa(input.rmda, z);
    let etadz = f_mul_mesa(z, input.rmdz);
    let etam1 = f_div_mesa(1.0, eta);
    let etam2 = f_mul_mesa(etam1, etam1);
    let etam3 = f_mul_mesa(etam1, etam2);

    // Equation 5.2: fbrem (`neu/private/mod_neu.f90:880-909`); `a0` is
    // `7.81e8*t8m5 + (6.83e4*t8m2 + 23.5)` in the object (`+0x18f`).
    let a0 = f_add_mesa(
        f_mul_mesa(7.81e8, t8m5),
        f_add_mesa(f_mul_mesa(6.83e4, t8m2), 23.5),
    );
    let f0 = f_mul_mesa(
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(t8m3, 1.366e5)),
            f_mul_mesa(t8m6, 3.905e9),
        ),
        1.0e-8,
    );
    let xnum = f_div_mesa(1.0, a0);
    // `mod_neu.o` `brem_neu_weak_degen` `+0x199..+0x1f2`: gfortran adds
    // `etam2*0.0329 + (1.47*etam1 + 1)`; at `rho = -0` this is `Inf - Inf`
    // (#1606).
    let edum = f_add_mesa(etam2 * 3.29e-2, 1.47 * etam1 + 1.0);
    let dz = f_sub_mesa(
        f_neg_bits(f_mul_mesa(etam2, 1.47)),
        f_mul_mesa(etam3, 2.0 * 3.29e-2),
    );
    let edumdt = f_mul_mesa(etadt, dz);
    let edumdd = f_mul_mesa(etadd, dz);
    let edumda = f_mul_mesa(etada, dz);
    let edumdz = f_mul_mesa(etadz, dz);
    let c00 = 1.26 * (1.0 + etam1);
    let cz = f_neg_bits(f_mul_mesa(etam2, 1.26));
    // `libneu.a(mod_neu.o):2457` computes `c01` before `xorpd` flips `etadt`;
    // `247b,2497,249c` choose `etadd/etada` as DST for `c02/c03` and `cz` for `c04`.
    let c01 = f_mul_mesa(f_mul_mesa(etam2, 1.26), etadt_raw);
    let c02 = f_mul_mesa(etadd, cz);
    let c03 = f_mul_mesa(etada, cz);
    let c04 = f_mul_mesa(cz, etadz);
    let inv_edum = f_div_mesa(1.0, edum);
    let xden = f_mul_mesa(c00, inv_edum);
    let xdendt =
        f_mul_mesa(f_sub_mesa(c01, f_mul_mesa(edumdt, xden)), inv_edum);
    let xdendd =
        f_mul_mesa(f_sub_mesa(c02, f_mul_mesa(edumdd, xden)), inv_edum);
    let xdenda =
        f_mul_mesa(f_sub_mesa(c03, f_mul_mesa(edumda, xden)), inv_edum);
    let xdendz =
        f_mul_mesa(f_sub_mesa(c04, f_mul_mesa(edumdz, xden)), inv_edum);
    let fbrem = f_add_mesa(xnum, xden);
    let fbremdt = f_sub_mesa(xdendt, f_mul_mesa(f_mul_mesa(xnum, xnum), f0));
    let fbremdd = xdendd;
    let fbremda = xdenda;
    let fbremdz = xdendz;

    // Equation 5.9: gbrem (`neu/private/mod_neu.f90:913-963`)
    let ga0 = f_add_mesa(
        f_add_mesa(230.0, f_mul_mesa(6.7e5, t8m2)),
        f_mul_mesa(7.66e9, t8m5),
    );
    let gf0 = f_mul_mesa(
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(t8m3, 1.34e6)),
            f_mul_mesa(t8m6, 3.83e10),
        ),
        1.0e-8,
    );
    let gz = f_add_mesa(f_mul_mesa(input.rm, 1.0e-9), 1.0);
    let gdum = f_mul_mesa(ga0, gz);
    let gdumdt = f_mul_mesa(gf0, gz);
    let g_scale = f_mul_mesa(ga0, 1.0e-9);
    let gdumdd = f_mul_mesa(input.rmdd, g_scale);
    let gdumda = f_mul_mesa(input.rmda, g_scale);
    let gdumdz = f_mul_mesa(g_scale, input.rmdz);
    let gxnum = f_div_mesa(1.0, gdum);
    let neg_gx2 = f_neg_bits(f_mul_mesa(gxnum, gxnum));
    let gxnumdt = f_mul_mesa(gdumdt, neg_gx2);
    let gxnumdd = f_mul_mesa(gdumdd, neg_gx2);
    let gxnumda = f_mul_mesa(gdumda, neg_gx2);
    let gxnumdz = f_mul_mesa(gdumdz, neg_gx2);

    let p1 = pow(t8, 3.85);
    let gc00 = f_add_mesa(f_mul_mesa(7.75e5, t832), f_mul_mesa(247.0, p1));
    // `mod_neu.f90:928`: `3.85d0*247.0d0*p/t8% T8` is `(950.95*p)/t8`
    // (`mod_neu.o` `brem_neu_weak_degen+0x40f..+0x424`).
    let gdd00 = f_mul_mesa(
        f_add_mesa(
            f_mul_mesa(1.5 * 7.75e5, t812),
            f_div_mesa(f_mul_mesa(p1, 3.85 * 247.0), t8),
        ),
        1.0e-8,
    );
    let p2 = pow(t8, 1.4);
    let gc01 = f_add_mesa(4.07, f_mul_mesa(0.0240, p2));
    let gdd01 =
        f_mul_mesa(f_mul_mesa(1.4 * 0.0240, f_div_mesa(p2, t8)), 1.0e-8);
    let p3 = pow(t8, -0.110);
    let gc02 = f_mul_mesa(4.59e-5, p3);
    // `-dd02`: gfortran folds the sign into the constant and subtracts
    // `dd02*z` below.
    let gdd02_neg =
        f_mul_mesa(f_mul_mesa(f_div_mesa(p3, t8), 0.11 * 4.59e-5), 1.0e-8);

    let den_p = pow(input.den, 0.656);
    let gd2 = f_add_mesa(
        f_add_mesa(gc01, f_mul_mesa(gc00, input.rmi)),
        f_mul_mesa(gc02, den_p),
    );
    // `mod_neu.o` `brem_neu_weak_degen` `+0x513..+0x559`:
    // `(dd00*rmi + dd01) - (-dd02)*z` and `rmi*(c00*rmi)`.
    let gd2dt = f_sub_mesa(
        f_add_mesa(f_mul_mesa(gdd00, input.rmi), gdd01),
        f_mul_mesa(gdd02_neg, den_p),
    );
    let neg_c00_rmi2 =
        f_neg_bits(f_mul_mesa(input.rmi, f_mul_mesa(gc00, input.rmi)));
    let gd2dd = f_add_mesa(
        f_mul_mesa(input.rmdd, neg_c00_rmi2),
        // `+0x6a8`: `(0.656*c02) * pow(den, -0.344)`.
        f_mul_mesa(0.656 * gc02, pow(input.den, -0.344)),
    );
    let gd2da = f_mul_mesa(input.rmda, neg_c00_rmi2);
    let gd2dz = f_mul_mesa(input.rmdz, neg_c00_rmi2);
    let gxden = f_div_mesa(1.0, gd2);
    let neg_gxd2 = f_neg_bits(f_mul_mesa(gxden, gxden));

    let gbrem = f_add_mesa(gxnum, gxden);
    let gbremdt = f_add_mesa(f_mul_mesa(gd2dt, neg_gxd2), gxnumdt);
    let gbremdd = f_add_mesa(f_mul_mesa(gd2dd, neg_gxd2), gxnumdd);
    let gbremda = f_add_mesa(f_mul_mesa(gd2da, neg_gxd2), gxnumda);
    let gbremdz = f_add_mesa(f_mul_mesa(gd2dz, neg_gxd2), gxnumdz);

    // Itoh et al. (1996) eq. 5.1: combine weak-coupling weights TFAC4 and
    // TFAC5 with the density/composition prefactor 0.5738 * Z * Y_e * T_8^6 *
    // rho and apply the product rule for all four partial derivatives.
    let (pref, prefdt, prefdd, prefdz) = brem_prefactors(input, t85, t86);
    let comb = f_sub_mesa(f_mul_mesa(fbrem, TFAC4), f_mul_mesa(gbrem, TFAC5));
    NeuRate {
        val: f_mul_mesa(pref, comb),
        d_t: f_add_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fbremdt, TFAC4),
                    f_mul_mesa(gbremdt, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(prefdt, comb),
        ),
        d_rho: f_add_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fbremdd, TFAC4),
                    f_mul_mesa(gbremdd, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(prefdd, comb),
        ),
        d_abar: f_sub_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fbremda, TFAC4),
                    f_mul_mesa(gbremda, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(f_mul_mesa(input.abari, pref), comb),
        ),
        d_zbar: f_add_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fbremdz, TFAC4),
                    f_mul_mesa(gbremdz, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(prefdz, comb),
        ),
    }
}

/// Bremsstrahlung prefactor `0.5738*zbar*ye*t86*den` and its partial
/// derivatives (`mod_neu.f90:1001-1005`, `1132-1136`), shared by both
/// bremsstrahlung fits.
///
/// Products of two variables use the x86 helpers in left-to-right order,
/// which is the order of both reference routines (`mod_neu.o`
/// `brem_neu_weak_degen` `+0x596..+0x609`, `+0x6bc..+0x6d1`;
/// `brem_neu_liquid_metal` `+0xb0c..+0xbb6`, `+0xcd0..+0xcef`). `zbar*ye`
/// is `0 * Inf` when `zbar = 0` meets `abar = 0`, and `t86*den` is `Inf * 0`
/// at `T = Inf`, `rho = 0` (#1606).
///
/// Returns `(pref, d pref/dT, d pref/drho, d pref/dzbar)`.
fn brem_prefactors(
    input: &NeuInputs,
    t85: f64,
    t86: f64,
) -> (f64, f64, f64, f64) {
    let zy = f_mul_mesa(0.5738 * input.zbar, input.ye);
    let zyt = f_mul_mesa(zy, t86);
    let pref = f_mul_mesa(zyt, input.den);
    let prefdt = f_mul_mesa(f_mul_mesa(zy * 6.0, t85), input.den) * 1.0e-8;
    let prefdz =
        f_mul_mesa(f_mul_mesa(input.ye * (0.5738 * 2.0), t86), input.den);
    (pref, prefdt, zyt, prefdz)
}

/// Evaluates one 5-harmonic liquid-metal Fourier structure function and its
/// density derivative (`brem_neu_liquid_metal` in `mod_neu.f90`, Itoh et al.
/// 1996, eqs. 5.17–5.18).
#[inline]
fn eval_liq_fourier(
    u: f64,
    a0_u: f64,
    cos_h: [f64; 5],
    sin_h: [f64; 5],
    c0: f64,
    cu: f64,
    cc: f64,
    a_cos: [f64; 5],
    b_sin: [f64; 4],
    bracket_first: bool,
) -> (f64, f64) {
    let val = 0.5 * c0
        + cu * u
        + cc
        + a_cos[0] * cos_h[0]
        + b_sin[0] * sin_h[0]
        + a_cos[1] * cos_h[1]
        + b_sin[1] * sin_h[1]
        + a_cos[2] * cos_h[2]
        + b_sin[2] * sin_h[2]
        + a_cos[3] * cos_h[3]
        + b_sin[3] * sin_h[3]
        + a_cos[4] * cos_h[4];
    let bracket = cu - a_cos[0] * sin_h[0] + b_sin[0] * cos_h[0]
        - a_cos[1] * sin_h[1] * 2.0
        + b_sin[1] * cos_h[1] * 2.0
        - a_cos[2] * sin_h[2] * 3.0
        + b_sin[2] * cos_h[2] * 3.0
        - a_cos[3] * sin_h[3] * 4.0
        + b_sin[3] * cos_h[3] * 4.0
        - a_cos[4] * sin_h[4] * 5.0;
    // Every NaN in `val` and in the bracket comes from `u` alone, so one bit
    // pattern; only `a0*(...)` can meet a second NaN (from `deni`). The object
    // takes `a0` as destination for `c00`, `c01`, `c03` and the bracket for
    // `c02` (`mod_neu.o` `brem_neu_liquid_metal` `+0x3ca`, `+0x592`, `+0x71c`,
    // `+0x8cd`, #1606).
    let dval = if bracket_first {
        f_mul_mesa(bracket, a0_u)
    } else {
        f_mul_mesa(a0_u, bracket)
    };
    (val, dval)
}

/// Strongly degenerate liquid-metal bremsstrahlung fit (`brem_neu_liquid_metal`
/// in `mod_neu.f90`, Itoh et al. 1996, eqs. 5.16–5.26).
///
/// Evaluates the 5-harmonic Chebyshev trigonometric series in
/// $u = (\pi/5)(\log_{10}\rho - 3)$ for the four structure functions
/// $(F_b, F_t, G_b, G_t)$ and their analytical density derivatives
/// $(c_{00}, c_{01}, c_{02}, c_{03})$, then weights them by the ion-coupling
/// polynomials $v(\Gamma)$ and $w(\Gamma)$.
///
/// # Arguments
///
/// * `t8` - Temperature in units of $10^8\,\mathrm{K}$.
/// * `input` - Precomputed thermodynamic and composition invariants
///   ([`NeuInputs`]).
///
/// # Returns
///
/// Volumetric rate [`NeuRate`] ($Q_{\mathrm{brem,liq}}$ and partial derivatives
/// with respect to $T, \rho, \bar{A}, \bar{Z}$).
#[must_use]
pub fn brem_neu_liquid_metal(t8: f64, input: &NeuInputs) -> NeuRate {
    // Powers of T_8 = T / 10^8 K
    let t82 = t8 * t8;
    let t83 = t82 * t8;
    let t85 = t82 * t83;
    let t86 = t85 * t8;
    let t8m1 = 1.0 / t8;

    // Itoh et al. (1996) eqs. 5.17–5.18: 5-harmonic Chebyshev recurrence for
    // u = (pi / 5) * (log10(rho) - 3) and its density derivative du/drho.
    let u = FAC3 * (input.logden - 3.0);
    let a0_u = ILN10 * FAC3 * input.deni;
    let cos1 = cos(u);
    let sin1 = sin(u);
    let sin2 = 2.0 * sin1 * cos1;
    let cos2 = 2.0 * cos1 * cos1 - 1.0;
    let sin3 = sin1 * (3.0 - 4.0 * sin1 * sin1);
    let cos3 = cos1 * (4.0 * cos1 * cos1 - 3.0);
    let sin4 = 2.0 * sin2 * cos2;
    let cos4 = 2.0 * cos2 * cos2 - 1.0;
    let sin5 = sin1 * (5.0 - sin1 * sin1 * (20.0 - 16.0 * sin1 * sin1));
    let cos5 = cos1 * (cos1 * cos1 * (16.0 * cos1 * cos1 - 20.0) + 5.0);
    let cos_h = [cos1, cos2, cos3, cos4, cos5];
    let sin_h = [sin1, sin2, sin3, sin4, sin5];

    let (fb, c00) = eval_liq_fourier(
        u,
        a0_u,
        cos_h,
        sin_h,
        0.17946,
        0.00945,
        0.34529,
        [-0.05821, -0.01089, -0.01147, -0.00656, -0.00519],
        [-0.04969, -0.01584, -0.00504, -0.00281],
        false,
    );
    let (ft, c01) = eval_liq_fourier(
        u,
        a0_u,
        cos_h,
        sin_h,
        0.06781,
        -0.02342,
        0.24819,
        [-0.00944, -0.01289, -0.00589, -0.00404, -0.00330],
        [-0.02213, -0.01136, -0.00467, -0.00131],
        false,
    );
    let (gb, c02) = eval_liq_fourier(
        u,
        a0_u,
        cos_h,
        sin_h,
        0.00766,
        -0.01259,
        0.07917,
        [-0.00710, -0.00028, 0.00232, 0.00044, 0.00158],
        [0.02300, -0.01078, 0.00118, -0.00089],
        true,
    );
    let (gt, c03) = eval_liq_fourier(
        u,
        a0_u,
        cos_h,
        sin_h,
        -0.00769,
        -0.00829,
        0.05211,
        [0.00356, -0.00184, 0.00146, 0.00031, 0.00069],
        [0.01052, -0.00354, -0.00014, -0.00018],
        false,
    );

    // `mod_neu.o` `brem_neu_liquid_metal` `+0x8c4..+0x913`: `den6*abari`,
    // then `t8m1 * (0.2275*zbar*zbar)` and `pow(...) * that`, each with the
    // first operand as destination (#1606).
    let dum = f_mul_mesa(
        pow(f_mul_mesa(input.den6, input.abari), ONE_THIRD),
        f_mul_mesa(t8m1, 2.275e-1 * input.zbar * input.zbar),
    );
    // Match gfortran unary-minus `xorpd` sign flips and SSE2 operand order in
    // `neu/private/mod_neu.f90:1103-1150` (`libneu.a(mod_neu.o):1e5a-2239`).
    // `+0x93f`: `tempi*dum`; `+0x961`: `(dum/3)*abari` (#1606).
    let dumdt = f_neg_bits(f_mul_mesa(input.tempi, dum));
    let dumdd = f_mul_mesa(input.deni, f_mul_mesa(dum, ONE_THIRD));
    let dumda = f_neg_bits(f_mul_mesa(f_mul_mesa(dum, ONE_THIRD), input.abari));
    let dumdz = f_mul_mesa(f_add_mesa(dum, dum), input.zbari);

    let gm1 = f_div_mesa(1.0, dum);
    let gm2 = f_mul_mesa(gm1, gm1);
    let gm13 = pow(gm1, ONE_THIRD);
    let gm23 = f_mul_mesa(gm13, gm13);
    // `+0x9f4`, `+0xa09`: `gm1` is the destination (#1606).
    let gm43 = f_mul_mesa(gm1, gm13);
    let gm53 = f_mul_mesa(gm1, gm23);

    // Itoh et al. (1996) eqs. 5.21–5.24: Coulomb coupling polynomials v(Gamma)
    // and w(Gamma) in powers of Gamma^{-1/3}, Gamma^{-2/3}, and Gamma^{-1}.
    let v = f_sub_mesa(
        f_add_mesa(
            f_sub_mesa(-0.05483, f_mul_mesa(0.01946, gm13)),
            f_mul_mesa(1.86310, gm23),
        ),
        f_mul_mesa(gm1, 0.78873),
    );
    let a0 = f_add_mesa(
        f_sub_mesa(
            f_mul_mesa(gm43, ONE_THIRD * 0.01946),
            f_mul_mesa(gm53, TWO_THIRDS * 1.86310),
        ),
        f_mul_mesa(0.78873, gm2),
    );
    let w = f_sub_mesa(
        f_add_mesa(
            f_sub_mesa(f_mul_mesa(gm13, 0.06859), 0.06711),
            f_mul_mesa(1.74360, gm23),
        ),
        f_mul_mesa(gm1, 0.74498),
    );
    let a1 = f_add_mesa(
        f_sub_mesa(
            f_neg_bits(f_mul_mesa(gm43, ONE_THIRD * 0.06859)),
            f_mul_mesa(gm53, TWO_THIRDS * 1.74360),
        ),
        f_mul_mesa(0.74498, gm2),
    );

    // Itoh et al. (1996) eqs. 5.19–5.20: interpolate between Born (fb, gb) and
    // strongly coupled liquid-metal (ft, gt) structure factors.
    // `+0xab5..+0xb71`, `+0xb27..+0xba3`: `fb*v + ft*(1 - v)` and
    // `gb*w + gt*(1 - w)`; `+0xce7`: `fliqdz` takes `a0*dumdz` (#1606).
    let fliq =
        f_add_mesa(f_mul_mesa(fb, v), f_mul_mesa(ft, f_sub_mesa(1.0, v)));
    let diff_fb_ft = f_sub_mesa(fb, ft);
    let fliqdt = f_mul_mesa(f_mul_mesa(dumdt, a0), diff_fb_ft);
    let fliqdd = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(c00, v),
            f_mul_mesa(f_mul_mesa(dumdd, a0), diff_fb_ft),
        ),
        f_mul_mesa(f_sub_mesa(1.0, v), c01),
    );
    let fliqda = f_mul_mesa(f_mul_mesa(dumda, a0), diff_fb_ft);
    let fliqdz = f_mul_mesa(f_mul_mesa(a0, dumdz), diff_fb_ft);

    let gliq =
        f_add_mesa(f_mul_mesa(gb, w), f_mul_mesa(gt, f_sub_mesa(1.0, w)));
    let diff_gb_gt = f_sub_mesa(gb, gt);
    let gliqdt = f_mul_mesa(f_mul_mesa(dumdt, a1), diff_gb_gt);
    let gliqdd = f_add_mesa(
        f_add_mesa(
            f_mul_mesa(w, c02),
            f_mul_mesa(f_mul_mesa(dumdd, a1), diff_gb_gt),
        ),
        f_mul_mesa(f_sub_mesa(1.0, w), c03),
    );
    let gliqda = f_mul_mesa(f_mul_mesa(dumda, a1), diff_gb_gt);
    let gliqdz = f_mul_mesa(f_mul_mesa(dumdz, a1), diff_gb_gt);

    // Itoh et al. (1996) eq. 5.16: combine strongly degenerate structure
    // factors fliq and gliq with the density/composition prefactor and
    // weak-coupling weights TFAC4 and TFAC5.
    let (pref, prefdt, prefdd, prefdz) = brem_prefactors(input, t85, t86);
    let comb = f_sub_mesa(f_mul_mesa(fliq, TFAC4), f_mul_mesa(gliq, TFAC5));
    NeuRate {
        val: f_mul_mesa(pref, comb),
        d_t: f_add_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fliqdt, TFAC4),
                    f_mul_mesa(gliqdt, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(prefdt, comb),
        ),
        d_rho: f_add_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fliqdd, TFAC4),
                    f_mul_mesa(gliqdd, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(prefdd, comb),
        ),
        d_abar: f_sub_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fliqda, TFAC4),
                    f_mul_mesa(gliqda, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(f_mul_mesa(input.abari, pref), comb),
        ),
        d_zbar: f_add_mesa(
            f_mul_mesa(
                f_sub_mesa(
                    f_mul_mesa(fliqdz, TFAC4),
                    f_mul_mesa(gliqdz, TFAC5),
                ),
                pref,
            ),
            f_mul_mesa(prefdz, comb),
        ),
    }
}

/// Evaluates volumetric bremsstrahlung neutrino energy loss rate and partial
/// derivatives (`brem_neu` in `mod_neu.f90`, in $\mathrm{erg\,cm^{-3}\,s^{-1}}$
/// before dividing by $\rho$).
///
/// # Arguments
///
/// * `input` - Precomputed thermodynamic and composition invariants
///   ([`NeuInputs`]).
///
/// # Returns
///
/// Volumetric rate [`NeuRate`] ($Q_{\mathrm{brem}}$ and partial derivatives
/// with respect to $T, \rho, \bar{A}, \bar{Z}$).
#[must_use]
pub fn brem_neu(input: &NeuInputs) -> NeuRate {
    const TFLO: f64 = 0.05;
    const TFHI: f64 = 0.3;
    const A_TF: f64 = 5.9302e9;

    let t8 = f_mul_mesa(input.temp, 1.0e-8);
    let u = pow(f_mul_mesa(input.den6, input.ye), TWO_THIRDS);
    let tfermi = f_mul_mesa(A_TF, f_sub_mesa(f_sqrt_mesa(u), 1.0));
    if input.temp >= TFHI * tfermi {
        return brem_neu_weak_degen(t8, input);
    }
    if input.temp <= TFLO * tfermi {
        return brem_neu_liquid_metal(t8, input);
    }
    // Smooth cosine blending in the intermediate degeneracy window
    // 0.05 * T_F < T < 0.3 * T_F, propagating partial derivatives of tfrac =
    // (T / T_F - 0.05) / 0.25 with respect to (T, rho, abar, zbar) while
    // preserving `mod_neu.f90:1242-1276` (`mod_neu.o:2c86-2fc4`) NaN semantics.
    let weak = brem_neu_weak_degen(t8, input);
    let liq = brem_neu_liquid_metal(t8, input);
    let dtf = TFHI - TFLO;
    let tfrac =
        f_mul_mesa(f_sub_mesa(f_div_mesa(input.temp, tfermi), TFLO), 4.0);
    let alfa = f_mul_mesa(f_sub_mesa(1.0, cospi(tfrac)), 0.5);
    let beta = f_sub_mesa(1.0, alfa);

    let dtfermidu = f_mul_mesa(0.5 * A_TF, pow(u, -0.5));
    let dtfrac_dtf = f_neg_bits(f_div_mesa(
        input.temp,
        f_mul_mesa(dtf, f_mul_mesa(tfermi, tfermi)),
    ));
    let dudv = f_mul_mesa(
        pow(f_mul_mesa(input.den6, input.ye), -1.0 / 3.0),
        TWO_THIRDS,
    );
    let dudd = f_mul_mesa(f_mul_mesa(dudv, 1.0e-6), input.ye);
    let duda = f_neg_bits(f_mul_mesa(
        f_mul_mesa(f_mul_mesa(dudv, input.den6), input.ye),
        input.abari,
    ));
    let dudz = f_mul_mesa(f_mul_mesa(dudv, input.den6), input.abari);

    let dtfracdt = f_div_mesa(1.0, f_mul_mesa(tfermi, dtf));
    let dtfracdd = f_mul_mesa(f_mul_mesa(dtfermidu, dudd), dtfrac_dtf);
    let dtfracda = f_mul_mesa(f_mul_mesa(dtfermidu, duda), dtfrac_dtf);
    let dtfracdz = f_mul_mesa(f_mul_mesa(dtfermidu, dudz), dtfrac_dtf);

    // Match left-to-right `dtfracd* * 0.5d0 * pi * sinpi(tfrac)` and gfortran's
    // operand/register order in `mod_neu.o:2e2c-2fc4`.
    let s_pi = sinpi(tfrac);
    let dalfadt = f_mul_mesa(f_mul_mesa(f_mul_mesa(0.5, dtfracdt), PI), s_pi);
    let dalfadd = f_mul_mesa(f_mul_mesa(f_mul_mesa(dtfracdd, 0.5), PI), s_pi);
    let dalfada = f_mul_mesa(f_mul_mesa(f_mul_mesa(dtfracda, 0.5), PI), s_pi);
    let dalfadz = f_mul_mesa(f_mul_mesa(f_mul_mesa(0.5, dtfracdz), PI), s_pi);
    NeuRate {
        val: f_add_mesa(f_mul_mesa(weak.val, alfa), f_mul_mesa(liq.val, beta)),
        d_t: f_sub_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(weak.d_t, alfa),
                    f_mul_mesa(liq.d_t, beta),
                ),
                f_mul_mesa(weak.val, dalfadt),
            ),
            f_mul_mesa(dalfadt, liq.val),
        ),
        d_rho: f_sub_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(weak.d_rho, alfa),
                    f_mul_mesa(liq.d_rho, beta),
                ),
                f_mul_mesa(weak.val, dalfadd),
            ),
            f_mul_mesa(dalfadd, liq.val),
        ),
        d_abar: f_sub_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(weak.d_abar, alfa),
                    f_mul_mesa(liq.d_abar, beta),
                ),
                f_mul_mesa(weak.val, dalfada),
            ),
            f_mul_mesa(dalfada, liq.val),
        ),
        d_zbar: f_sub_mesa(
            f_add_mesa(
                f_add_mesa(
                    f_mul_mesa(weak.d_zbar, alfa),
                    f_mul_mesa(liq.d_zbar, beta),
                ),
                f_mul_mesa(weak.val, dalfadz),
            ),
            f_mul_mesa(dalfadz, liq.val),
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::eval_liq_fourier;

    const POS_NAN: u64 = 0x7FF8_0000_0000_0000;
    const NEG_NAN: u64 = 0xFFF8_0000_0000_0000;

    #[test]
    fn liquid_fourier_derivative_keeps_the_object_destination_nan() {
        // `u = NaN` (positive) meets `a0 = NaN` (negative) in `a0*(...)`:
        // x86 returns the destination, `a0` for three rows and the bracket
        // for the `gb` row (`c02`).
        let u = f64::from_bits(POS_NAN);
        let a0_u = f64::from_bits(NEG_NAN);
        let trig = [u; 5];
        let row = |bracket_first| {
            eval_liq_fourier(
                u,
                a0_u,
                trig,
                trig,
                0.00766,
                -0.01259,
                0.07917,
                [-0.00710, -0.00028, 0.00232, 0.00044, 0.00158],
                [0.02300, -0.01078, 0.00118, -0.00089],
                bracket_first,
            )
            .1
            .to_bits()
        };
        assert_eq!(row(false), NEG_NAN);
        assert_eq!(row(true), POS_NAN);
    }
}
