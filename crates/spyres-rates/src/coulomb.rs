// SPDX-License-Identifier: GPL-3.0-or-later
//! Coulomb chemical-potential corrections (`DCW1973`, `SLR1982`, `PCR2009`),
//! electron screening shift (`Throwe1983`, `Itoh2002`), and plasma context
//! setup (`rates/private/{coulomb,eval_coulomb}.f90`).

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_const::{FINE, ONE_THIRD, PI};

use crate::types::{CoulombMuiOption, CoulombVsOption};

/// Matches MESA `auto_diff_real_2var_order1` division (`x * powm1(y)` in
/// `auto_diff/private/auto_diff_real_2var_order1_module.f90:1214-1245`) in
/// `NumericsMode::Strict`.
#[inline]
fn ad_div(lhs: f64, rhs: f64) -> f64 {
    if spyres_math::numerics_mode() == spyres_math::NumericsMode::Strict {
        spyres_math::f_mul_mesa(lhs, spyres_math::powm1(rhs))
    } else {
        spyres_math::f_div_mesa(lhs, rhs)
    }
}

/// Evaluates the dimensionless ion excess Coulomb chemical potential
/// $\mu_{\mathrm{I}} / (k_{\mathrm{B}} T)$ (`do_mui_coulomb` in `rates/private/coulomb.f90`).
#[must_use]
pub fn eval_mui_coulomb(
    which_mui: CoulombMuiOption,
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> f64 {
    if which_mui == CoulombMuiOption::None {
        return 0.0;
    }
    let ye = zbar / abar;
    let game = ad_div(2.275e5 * spyres_math::pow(ye * den, ONE_THIRD), temp);
    let rs = 1.388 * spyres_math::pow(ye * den, -ONE_THIRD);

    match which_mui {
        CoulombMuiOption::None => 0.0,
        CoulombMuiOption::Dcw1973 => {
            // `rates/private/eval_coulomb.f90:95`:
            // `gamma = pow(Z,2d0/3d0) * cc% zbar * cc% gamma_e`, in that
            // order.
            let gam = spyres_math::pow(z, 2.0 / 3.0) * zbar * game;
            let zr = z / zbar;
            let zr_m13 = spyres_math::pow(zr, -ONE_THIRD);
            -zr * (gam * (0.9 + (0.2843 - 0.054 * zr_m13) * zr_m13)
                + (-9.0 / 16.0 + 0.460 * zr_m13))
        }
        CoulombMuiOption::Slr1982 => {
            // `eval_coulomb.f90:140-145`
            let gam =
                spyres_math::f_mul_mesa(game, spyres_math::pow(z, 5.0 / 3.0));
            let gam14 = spyres_math::pow(gam, 0.25);
            spyres_math::f_sub_mesa(
                spyres_math::f_sub_mesa(
                    spyres_math::f_add_mesa(
                        spyres_math::f_mul_mesa(-0.898004, gam),
                        spyres_math::f_mul_mesa(4.0 * 0.96786, gam14),
                    ),
                    ad_div(4.0 * 0.220703, gam14),
                ),
                spyres_math::f_mul_mesa(0.86097, spyres_math::log(gam)),
            ) - 2.52692
        }
        CoulombMuiOption::Pcr2009 => {
            // `eval_coulomb.f90:173-250`
            let gam =
                spyres_math::f_mul_mesa(game, spyres_math::pow(z, 5.0 / 3.0));
            let a1 = -0.907347_f64;
            let a2 = 0.62849_f64;
            let a3 = -spyres_math::f_sqrt_mesa(3.0) / 2.0
                - a1 / spyres_math::f_sqrt_mesa(a2);
            let fii = spyres_math::f_add_mesa(
                spyres_math::f_mul_mesa(
                    a1,
                    spyres_math::f_sub_mesa(
                        spyres_math::f_sqrt_mesa(spyres_math::f_mul_mesa(
                            gam,
                            spyres_math::f_add_mesa(a2, gam),
                        )),
                        spyres_math::f_mul_mesa(
                            a2,
                            spyres_math::log(spyres_math::f_add_mesa(
                                spyres_math::f_sqrt_mesa(ad_div(gam, a2)),
                                spyres_math::f_sqrt_mesa(
                                    spyres_math::f_add_mesa(
                                        1.0,
                                        ad_div(gam, a2),
                                    ),
                                ),
                            )),
                        ),
                    ),
                ),
                spyres_math::f_mul_mesa(
                    2.0 * a3,
                    spyres_math::f_sub_mesa(
                        spyres_math::f_sqrt_mesa(gam),
                        spyres_math::atan(spyres_math::f_sqrt_mesa(gam)),
                    ),
                ),
            );
            let log_z = spyres_math::log(z);
            let a = 1.11 * spyres_math::pow(z, 0.475);
            let b = 0.2 + 0.078 * log_z * log_z;
            let nu = 1.16 + 0.08 * log_z;
            let cdh = (z / spyres_math::f_sqrt_mesa(3.0))
                * (spyres_math::pow(1.0 + z, 1.5)
                    - 1.0
                    - spyres_math::pow(z, 1.5));
            let ctf = 0.2513
                * spyres_math::pow(z, 7.0 / 3.0)
                * (1.0 - spyres_math::pow(z, -ONE_THIRD)
                    + 0.2 * spyres_math::pow(z, -0.5));
            let z_over_rs = ad_div(z, rs);
            let g1 = spyres_math::f_add_mesa(
                1.0,
                spyres_math::f_mul_mesa(
                    ad_div(
                        0.78,
                        spyres_math::f_add_mesa(
                            21.0,
                            spyres_math::f_mul_mesa(
                                game,
                                spyres_math::pow(z_over_rs, 3.0),
                            ),
                        ),
                    ),
                    spyres_math::f_sqrt_mesa(ad_div(game, z)),
                ),
            );
            let g2 = spyres_math::f_add_mesa(
                1.0,
                ad_div(
                    spyres_math::f_mul_mesa(
                        spyres_math::f_mul_mesa(
                            (z - 1.0) / 9.0,
                            spyres_math::f_add_mesa(
                                1.0,
                                ad_div(
                                    1.0,
                                    spyres_math::f_add_mesa(
                                        0.001 * z * z,
                                        spyres_math::f_mul_mesa(2.0, game),
                                    ),
                                ),
                            ),
                        ),
                        spyres_math::pow(rs, 3.0),
                    ),
                    spyres_math::f_add_mesa(
                        1.0,
                        spyres_math::f_mul_mesa(
                            spyres_math::f_mul_mesa(6.0, rs),
                            rs,
                        ),
                    ),
                ),
            );
            let x = ad_div(0.014005, rs);
            let sqrt_1px2 = spyres_math::f_sqrt_mesa(spyres_math::f_add_mesa(
                1.0,
                spyres_math::f_mul_mesa(x, x),
            ));
            let h1 = ad_div(
                1.0,
                spyres_math::f_add_mesa(
                    1.0,
                    spyres_math::f_mul_mesa(
                        spyres_math::pow(ad_div(x, sqrt_1px2), 6.0),
                        spyres_math::pow(z, -ONE_THIRD),
                    ),
                ),
            );
            let h2 = ad_div(1.0, sqrt_1px2);
            let fie = ad_div(
                spyres_math::f_mul_mesa(
                    -game,
                    spyres_math::f_add_mesa(
                        spyres_math::f_mul_mesa(
                            cdh,
                            spyres_math::f_sqrt_mesa(game),
                        ),
                        spyres_math::f_mul_mesa(
                            spyres_math::f_mul_mesa(
                                spyres_math::f_mul_mesa(
                                    spyres_math::f_mul_mesa(ctf, a),
                                    spyres_math::pow(game, nu),
                                ),
                                g1,
                            ),
                            h1,
                        ),
                    ),
                ),
                spyres_math::f_add_mesa(
                    1.0,
                    spyres_math::f_mul_mesa(
                        spyres_math::f_add_mesa(
                            spyres_math::f_mul_mesa(
                                b,
                                spyres_math::f_sqrt_mesa(game),
                            ),
                            ad_div(
                                spyres_math::f_mul_mesa(
                                    spyres_math::f_mul_mesa(a, g2),
                                    spyres_math::pow(game, nu),
                                ),
                                rs,
                            ),
                        ),
                        h2,
                    ),
                ),
            );
            spyres_math::f_add_mesa(fii, fie)
        }
    }
}

/// Evaluates the dimensionless electron screening potential shift $V_s$
/// (`do_vs_coulomb` in `rates/private/coulomb.f90`).
#[must_use]
pub fn eval_vs_coulomb(
    which_vs: CoulombVsOption,
    _temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> f64 {
    if which_vs == CoulombVsOption::None {
        return 0.0;
    }
    let ye = zbar / abar;
    let rs = 1.388 * spyres_math::pow(ye * den, -ONE_THIRD);
    match which_vs {
        CoulombVsOption::None => 0.0,
        CoulombVsOption::Throwe1983 => 2.0 * z * FINE * (FINE / PI).sqrt(),
        CoulombVsOption::Itoh2002 => {
            let rs = if rs < 1.0e-5 { 1.0e-5 } else { rs };
            let s = ad_div(spyres_math::log10(rs) + 3.0, 2.0);
            let coeffs = [
                0.0450861,
                0.00113078,
                0.00312104,
                0.000864302,
                0.0157214,
                0.0816962,
                0.0784921,
                -0.0680863,
                -0.0979967,
                0.0204907,
                0.0366713,
            ];
            let fj = if s == 0.0 {
                coeffs[0]
            } else {
                let mut acc = 0.0_f64;
                for (i, &c) in coeffs.iter().enumerate() {
                    acc += c * spyres_math::pow(s, i as f64);
                }
                acc
            };
            1.46e-2 * z * fj
        }
    }
}

#[inline]
fn coulomb_rs_ad(den: f64, zbar: f64, abar: f64) -> AutoDiffReal2VarOrder1 {
    let den_ad = AutoDiffReal2VarOrder1::new(den, [0.0, den]);
    let ye = zbar / abar;
    1.388 * (ye * den_ad).powf(-ONE_THIRD)
}

#[inline]
pub(crate) fn coulomb_plasma_params_ad(
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
) -> (AutoDiffReal2VarOrder1, AutoDiffReal2VarOrder1) {
    let temp_ad = AutoDiffReal2VarOrder1::new(temp, [temp, 0.0]);
    let den_ad = AutoDiffReal2VarOrder1::new(den, [0.0, den]);
    let ye = zbar / abar;
    let ye_den = ye * den_ad;
    let game = (2.275e5 * ye_den.powf(ONE_THIRD)) / temp_ad;
    let rs = 1.388 * ye_den.powf(-ONE_THIRD);
    (game, rs)
}

/// DeWitt, Graboske & Cooper (1973) ion chemical potential
/// (`mui_coulomb_DGC1973` in `rates/private/eval_coulomb.f90:69-111`).
#[must_use]
pub fn mui_coulomb_dcw1973(cc: &CoulombInfo, z: f64) -> AutoDiffReal2VarOrder1 {
    let gam = spyres_math::pow(z, 2.0 / 3.0) * cc.zbar * cc.gamma_e;
    let zr = z / cc.zbar;
    let zr_m13 = spyres_math::pow(zr, -ONE_THIRD);
    -zr * (gam * (0.9 + (0.2843 - 0.054 * zr_m13) * zr_m13)
        + (-9.0 / 16.0 + 0.460 * zr_m13))
}

/// Slattery, Doolen & DeWitt (1982) / Ichimaru (1993) ion chemical potential
/// (`mui_coulomb_I1993` in `rates/private/eval_coulomb.f90:114-149`).
#[must_use]
pub fn mui_coulomb_i1993(cc: &CoulombInfo, z: f64) -> AutoDiffReal2VarOrder1 {
    let gam = cc.gamma_e * spyres_math::pow(z, 5.0 / 3.0);
    let gam14 = gam.powf(0.25);
    -0.898004 * gam + 4.0 * 0.96786 * gam14
        - (4.0 * 0.220703) / gam14
        - 0.86097 * gam.log()
        - 2.52692
}

/// Potekhin, Chabrier & Rogers (2009) ion-ion chemical-potential term
/// (`mui_coulomb_PCR2009.fii` in `rates/private/eval_coulomb.f90:186-209`).
#[must_use]
pub fn pcr2009_fii(gamma: AutoDiffReal2VarOrder1) -> AutoDiffReal2VarOrder1 {
    let a1 = -0.907347_f64;
    let a2 = 0.62849_f64;
    let a3 = -3.0_f64.sqrt() / 2.0 - a1 / a2.sqrt();
    a1 * ((gamma * (a2 + gamma)).sqrt()
        - a2 * ((gamma / a2).sqrt() + (1.0 + gamma / a2).sqrt()).log())
        + 2.0 * a3 * (gamma.sqrt() - gamma.sqrt().atan())
}

/// Potekhin, Chabrier & Rogers (2009) ion-electron chemical-potential term
/// (`mui_coulomb_PCR2009.fie` in `rates/private/eval_coulomb.f90:211-252`).
#[must_use]
pub fn pcr2009_fie(
    rs: AutoDiffReal2VarOrder1,
    gamma_e: AutoDiffReal2VarOrder1,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    let log_z = spyres_math::log(z);
    let a = 1.11 * spyres_math::pow(z, 0.475);
    let b = 0.2 + 0.078 * log_z * log_z;
    let nu = 1.16 + 0.08 * log_z;
    let cdh = (z / 3.0_f64.sqrt())
        * (spyres_math::pow(1.0 + z, 1.5) - 1.0 - spyres_math::pow(z, 1.5));
    let ctf = 0.2513
        * spyres_math::pow(z, 7.0 / 3.0)
        * (1.0 - spyres_math::pow(z, -ONE_THIRD)
            + 0.2 * spyres_math::pow(z, -0.5));
    let z_over_rs = z / rs;
    let g1 = 1.0
        + (0.78 / (21.0 + gamma_e * z_over_rs.powf(3.0)))
            * (gamma_e / z).sqrt();
    let g2 = 1.0
        + (((z - 1.0) / 9.0)
            * (1.0 + 1.0 / (0.001 * z * z + 2.0 * gamma_e))
            * rs.powf(3.0))
            / (1.0 + 6.0 * rs * rs);
    let x = 0.014005 / rs;
    let h1 = 1.0
        / (1.0
            + (x / (1.0 + x * x).sqrt()).powf(6.0)
                * spyres_math::pow(z, -ONE_THIRD));
    let h2 = 1.0 / (1.0 + x * x).sqrt();
    (-gamma_e * (cdh * gamma_e.sqrt() + ctf * a * gamma_e.powf(nu) * g1 * h1))
        / (1.0 + (b * gamma_e.sqrt() + (a * g2 * gamma_e.powf(nu)) / rs) * h2)
}

/// Potekhin, Chabrier & Rogers (2009) ion chemical potential
/// (`mui_coulomb_PCR2009` in `rates/private/eval_coulomb.f90:152-254`).
#[must_use]
pub fn mui_coulomb_pcr2009(cc: &CoulombInfo, z: f64) -> AutoDiffReal2VarOrder1 {
    let gam = cc.gamma_e * spyres_math::pow(z, 5.0 / 3.0);
    pcr2009_fii(gam) + pcr2009_fie(cc.rs, cc.gamma_e, z)
}

/// Evaluates `do_mui_coulomb` (`rates/private/eval_coulomb.f90:41-66`) as an
/// [`AutoDiffReal2VarOrder1`] using [`CoulombInfo`].
#[must_use]
pub fn do_mui_coulomb(
    which_mui: CoulombMuiOption,
    cc: &CoulombInfo,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    match which_mui {
        CoulombMuiOption::None => AutoDiffReal2VarOrder1::zero(),
        CoulombMuiOption::Dcw1973 => mui_coulomb_dcw1973(cc, z),
        CoulombMuiOption::Slr1982 => mui_coulomb_i1993(cc, z),
        CoulombMuiOption::Pcr2009 => mui_coulomb_pcr2009(cc, z),
    }
}

/// Thomas-Fermi electron screening shift (`Vs_coulomb_TF` in
/// `rates/private/eval_coulomb.f90:284-300`).
#[must_use]
pub fn vs_coulomb_tf(_cc: &CoulombInfo, z: f64) -> AutoDiffReal2VarOrder1 {
    AutoDiffReal2VarOrder1::constant(
        2.0 * z * FINE * spyres_math::f_sqrt_mesa(FINE / PI),
    )
}

/// Itoh et al. (2002) electron screening shift (`Vs_coulomb_Itoh` in
/// `rates/private/eval_coulomb.f90:303-346`).
#[must_use]
pub fn vs_coulomb_itoh(cc: &CoulombInfo, z: f64) -> AutoDiffReal2VarOrder1 {
    let rs = if cc.rs.val < 1.0e-5 {
        AutoDiffReal2VarOrder1::constant(1.0e-5)
    } else {
        cc.rs
    };
    let s = (rs.log10() + 3.0) / 2.0;
    let coeffs = [
        0.0450861,
        0.00113078,
        0.00312104,
        0.000864302,
        0.0157214,
        0.0816962,
        0.0784921,
        -0.0680863,
        -0.0979967,
        0.0204907,
        0.0366713,
    ];
    let fj = if s.val == 0.0 {
        AutoDiffReal2VarOrder1::constant(coeffs[0])
    } else {
        let mut acc = AutoDiffReal2VarOrder1::zero();
        for (i, &c) in coeffs.iter().enumerate() {
            acc = c * s.powf(i as f64) + acc;
        }
        acc
    };
    1.46e-2 * z * fj
}

/// Evaluates `do_Vs_coulomb` (`rates/private/eval_coulomb.f90:258-281`) as an
/// [`AutoDiffReal2VarOrder1`] using [`CoulombInfo`].
#[must_use]
pub fn do_vs_coulomb(
    which_vs: CoulombVsOption,
    cc: &CoulombInfo,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    match which_vs {
        CoulombVsOption::None => AutoDiffReal2VarOrder1::zero(),
        CoulombVsOption::Throwe1983 => vs_coulomb_tf(cc, z),
        CoulombVsOption::Itoh2002 => vs_coulomb_itoh(cc, z),
    }
}

#[inline]
pub(crate) fn eval_mui_coulomb_ad(
    which_mui: CoulombMuiOption,
    game: AutoDiffReal2VarOrder1,
    rs: AutoDiffReal2VarOrder1,
    zbar: f64,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    let mut cc = CoulombInfo::zero();
    cc.zbar = zbar;
    cc.gamma_e = game;
    cc.rs = rs;
    do_mui_coulomb(which_mui, &cc, z)
}

#[inline]
pub(crate) fn eval_vs_coulomb_ad(
    which_vs: CoulombVsOption,
    rs: AutoDiffReal2VarOrder1,
    z: f64,
) -> AutoDiffReal2VarOrder1 {
    let mut cc = CoulombInfo::zero();
    cc.rs = rs;
    do_vs_coulomb(which_vs, &cc, z)
}

/// Evaluates the dimensionless ion excess Coulomb chemical potential
/// $\mu_{\mathrm{I}} / (k_{\mathrm{B}} T)$ and its logarithmic temperature and
/// density derivatives $(\mu_{\mathrm{I}}, \partial\mu_{\mathrm{I}}/\partial\ln T,
/// \partial\mu_{\mathrm{I}}/\partial\ln\rho)$ (`do_muI_coulomb` in
/// `rates/private/eval_coulomb.f90`).
#[must_use]
pub fn eval_mui_coulomb_with_derivs(
    which_mui: CoulombMuiOption,
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> (f64, f64, f64) {
    if which_mui == CoulombMuiOption::None {
        return (0.0, 0.0, 0.0);
    }
    let (game, rs) = coulomb_plasma_params_ad(temp, den, zbar, abar);
    let mu = eval_mui_coulomb_ad(which_mui, game, rs, zbar, z);
    (mu.val, mu.d1[0], mu.d1[1])
}

/// Evaluates the dimensionless electron screening potential shift $V_s$ and its
/// logarithmic temperature and density derivatives $(V_s, \partial V_s/\partial\ln T,
/// \partial V_s/\partial\ln\rho)$ (`do_Vs_coulomb` in `rates/private/eval_coulomb.f90`).
#[must_use]
pub fn eval_vs_coulomb_with_derivs(
    which_vs: CoulombVsOption,
    _temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z: f64,
) -> (f64, f64, f64) {
    if which_vs == CoulombVsOption::None {
        return (0.0, 0.0, 0.0);
    }
    let rs = coulomb_rs_ad(den, zbar, abar);
    let vs = eval_vs_coulomb_ad(which_vs, rs, z);
    (vs.val, vs.d1[0], vs.d1[1])
}

/// The Coulomb context `Coulomb_Info` (`rates/public/rates_def.f90:848-859`)
/// as filled by `do_coulomb_set_context` (`rates/private/coulomb.f90:32-68`).
///
/// Upstream `do_coulomb_set_context` computes `ye = zbar / abar` in a local
/// variable and leaves `Coulomb_Info% ye` uninitialized (`#1232`), so `ye` is
/// omitted here and `zbar / abar` is derived directly when computing
/// `gamma_e` and `rs`.
#[derive(Debug, Clone, Copy)]
pub struct CoulombInfo {
    /// Temperature $T$ ($\mathrm{K}$, `cc% temp`).
    pub temp: f64,
    /// Mass density $\rho$ ($\mathrm{g\,cm^{-3}}$, `cc% den`).
    pub den: f64,
    /// Base-10 log temperature $\log_{10}(T / \mathrm{K})$ (`cc% logT`).
    pub log_t: f64,
    /// Base-10 log density $\log_{10}(\rho / \mathrm{g\,cm^{-3}})$ (`cc% logRho`).
    pub log_rho: f64,
    /// Mean nuclear charge $\bar{Z}$ (`cc% zbar`).
    pub zbar: f64,
    /// Mean atomic mass $\bar{A}$ (`cc% abar`).
    pub abar: f64,
    /// Mean squared nuclear charge $\langle Z^2 \rangle$ (`cc% z2bar`).
    pub z2bar: f64,
    /// Electron coupling parameter $\Gamma_e$ with `(lnT, lnRho)` derivatives
    /// (`cc% gamma_e`).
    pub gamma_e: AutoDiffReal2VarOrder1,
    /// Electron-sphere radius $r_s$ with `(lnT, lnRho)` derivatives (`cc% rs`).
    pub rs: AutoDiffReal2VarOrder1,
}

impl CoulombInfo {
    /// Returns a zero-initialized [`CoulombInfo`].
    #[must_use]
    pub fn zero() -> Self {
        Self {
            temp: 0.0,
            den: 0.0,
            log_t: 0.0,
            log_rho: 0.0,
            zbar: 0.0,
            abar: 0.0,
            z2bar: 0.0,
            gamma_e: AutoDiffReal2VarOrder1::zero(),
            rs: AutoDiffReal2VarOrder1::zero(),
        }
    }
}

/// Fills a [`CoulombInfo`] matching `coulomb_set_context`
/// (`rates/public/rates_lib.f90` / `rates/private/coulomb.f90:32-68`),
/// accepting `(temp, den, log_t, log_rho, zbar, abar, z2bar)` directly from the
/// caller without recomputing logarithms or defaulting `z2bar`.
#[must_use]
pub fn coulomb_set_context(
    temp: f64,
    den: f64,
    log_t: f64,
    log_rho: f64,
    zbar: f64,
    abar: f64,
    z2bar: f64,
) -> CoulombInfo {
    let (gamma_e, rs) = coulomb_plasma_params_ad(temp, den, zbar, abar);
    CoulombInfo {
        temp,
        den,
        log_t,
        log_rho,
        zbar,
        abar,
        z2bar,
        gamma_e,
        rs,
    }
}
