// SPDX-License-Identifier: GPL-3.0-or-later
//! Fushiki & Lamb (1987) pycnonuclear triple-alpha reaction rate
//! (`rates/private/pycno.f90`).

use spyres_const::ONE_THIRD;

/// Evaluates the Fushiki & Lamb (1987, ApJ 317, 368) pycnonuclear + thermally
/// enhanced triple-alpha energy generation rate $\epsilon_{3\alpha}$
/// (`erg g^-1 s^-1`) matching `rates/private/pycno.f90:31-248`.
///
/// # Arguments
/// - `t`: Temperature $T$ ($\mathrm{K}$).
/// - `rho`: Mass density $\rho$ ($\mathrm{g\,cm^{-3}}$).
/// - `y`: Helium-4 mass fraction $Y$ (`X(He4)`).
/// - `ue`: Mean nucleon-to-electron ratio $\mu_e \approx 1 / Y_e$ (typically `2.0`).
#[must_use]
pub fn eval_fl_epsnuc_3alf(t: f64, rho: f64, y: f64, ue: f64) -> f64 {
    eval_fl_epsnuc_3alf_with_derivs(t, rho, y, ue).0
}

/// Evaluates the Fushiki & Lamb (1987, ApJ 317, 368) pycnonuclear + thermally
/// enhanced triple-alpha energy generation rate and its analytical $(T, \rho)$
/// partial derivatives `(r, dr_dt, dr_drho)` in `erg g^-1 s^-1`, matching
/// `FL_epsnuc_3alf` in `rates/private/pycno.f90:31-248` (`0 ULP` parity).
///
/// # Arguments
/// - `t`: Temperature $T$ ($\mathrm{K}$).
/// - `rho`: Mass density $\rho$ ($\mathrm{g\,cm^{-3}}$).
/// - `y`: Helium-4 mass fraction $Y$ (`X(He4)`).
/// - `ue`: Mean nucleon-to-electron ratio $\mu_e \approx 1 / Y_e$ (typically `2.0`).
#[must_use]
pub fn eval_fl_epsnuc_3alf_with_derivs(
    t: f64,
    rho: f64,
    y: f64,
    ue: f64,
) -> (f64, f64, f64) {
    // `rates/private/pycno.f90:74-248`
    let r6 = rho * 1.0e-6;
    let d_r6_drho = 1.0e-6;
    let r6t = 2.0 * r6 / ue;
    let d_r6t_drho = 2.0 * d_r6_drho / ue;

    let r6t16 = spyres_math::pow(r6t, 1.0 / 6.0);
    let d_r6t16_drho = (1.0 / 6.0) * d_r6t_drho * r6t16 / r6t;
    let r6t13 = r6t16 * r6t16;
    let d_r6t13_drho = 2.0 * r6t16 * d_r6t16_drho;

    let t6 = t * 1.0e-6;
    let d_t6_dt = 1.0e-6;
    let d_t62_dt = 2.0 * t6 * d_t6_dt;
    let t613 = spyres_math::pow(t6, ONE_THIRD);
    let d_t613_dt = ONE_THIRD * d_t6_dt * t613 / t6;
    let t623 = t613 * t613;
    let d_t623_dt = 2.0 * t613 * d_t613_dt;
    let t653 = t623 * t6;
    let d_t653_dt = d_t623_dt * t6 + t623 * d_t6_dt;

    let t62 = t6 * t6;
    let t612 = spyres_math::f_sqrt_mesa(t6);
    let d_t612_dt = spyres_math::f_div_mesa(0.5 * d_t6_dt, t612);
    let t632 = spyres_math::f_mul_mesa(t6, t612);
    let d_t632_dt = 1.5 * t612 * d_t6_dt;

    let u = 1.35 * r6t13 / t623;
    let d_u_dt = -u * d_t623_dt / t623;
    let d_u_drho = u * d_r6t13_drho / r6t13;

    let u32 = spyres_math::f_mul_mesa(u, spyres_math::f_sqrt_mesa(u));
    let u52 = u * u32;

    let ((g1, dg1_dt, dg1_drho), (g2, dg2_dt, dg2_drho)) = if u < 1.0 {
        let a1 = spyres_math::pow2(1.0 - 4.222e-2 * t623) + 2.643e-5 * t653;
        let d_a1_dt = -2.0 * 4.222e-2 * d_t623_dt * (1.0 - 4.222e-2 * t623)
            + 2.643e-5 * d_t653_dt;
        let b1_denom = a1 * t623;
        let d_b1_denom_dt = d_a1_dt * t623 + a1 * d_t623_dt;
        let b1_num = 16.16 * spyres_math::exp(-134.92 / t613);
        let d_b1_num_dt = b1_num * 134.92 * d_t613_dt / (t613 * t613);
        let mut b1 = b1_num / b1_denom;
        let mut db1_dt = d_b1_num_dt / b1_denom - b1 * d_b1_denom_dt / b1_denom;

        let a2 = spyres_math::pow2(1.0 - 2.807e-2 * t623) + 2.704e-6 * t653;
        let d_a2_dt = -2.0 * 2.807e-2 * d_t623_dt * (1.0 - 2.807e-2 * t623)
            + 2.704e-6 * d_t653_dt;
        let b2_denom = a2 * t623;
        let d_b2_denom_dt = d_a2_dt * t623 + a2 * d_t623_dt;
        let b2_num = 244.6
            * spyres_math::pow5(1.0 + 3.528e-3 * t623)
            * spyres_math::exp(-235.72 / t613);
        let d_b2_num_dt = b2_num
            * (5.0 * 3.528e-3 * d_t623_dt / (1.0 + 3.528e-3 * t623)
                + 235.72 * d_t613_dt / t623);
        let mut b2 = b2_num / b2_denom;
        let mut db2_dt = d_b2_num_dt / b2_denom - b2 * d_b2_denom_dt / b2_denom;

        if 5.458e3 > r6t {
            let e1 = -1065.1 / t6;
            let d_e1_dt = -e1 * d_t6_dt / t6;
            let f1 = spyres_math::exp(e1) / t632;
            let d_f1_dt = f1 * (d_e1_dt - d_t632_dt / t632);
            b1 += f1;
            db1_dt += d_f1_dt;
        }
        if 1.836e4 > r6t {
            let e2 = -3336.4 / t6;
            let d_e2_dt = -e2 * d_t6_dt / t6;
            let f2 = spyres_math::exp(e2) / t632;
            let d_f2_dt = f2 * (d_e2_dt - d_t632_dt / t632);
            b2 += f2;
            db2_dt += d_f2_dt;
        }
        let g1 = b1 * spyres_math::exp(60.492 * r6t13 / t6);
        let dg1_dt = g1 * (db1_dt / b1 - 60.492 * r6t13 * d_t6_dt / (t6 * t6));
        let g2 = b2 * spyres_math::exp(106.35 * r6t13 / t6);
        let dg2_dt = g2 * (db2_dt / b2 - 106.35 * r6t13 * d_t6_dt / (t6 * t6));
        // Upstream `pycno.f90:161, 165` sets `dG1dRho = 0`, `dG2dRho = 0` for `U < 1`.
        ((g1, dg1_dt, 0.0), (g2, dg2_dt, 0.0))
    } else {
        let af = 1.0 / u32 + 1.0;
        let d_af_dt = -1.5 * d_u_dt / u52;
        let d_af_drho = -1.5 * d_u_drho / u52;

        let b1_denom =
            t612 * (spyres_math::pow2(1.0 - 5.680e-2 * r6t13) + 8.815e-7 * t62);
        let d_b1_denom_dt =
            b1_denom * d_t612_dt / t612 + t612 * 8.815e-7 * d_t62_dt;
        let d_b1_denom_drho =
            -2.0 * 5.680e-2 * (1.0 - 5.680e-2 * r6t13) * t612 * d_r6t13_drho;

        let b1 = 1.178 * af * spyres_math::exp(-77.554 / r6t16) / b1_denom;
        let db1_dt = b1 * (d_af_dt / af - d_b1_denom_dt / b1_denom);
        let db1_drho = b1
            * (d_af_drho / af + 77.554 * d_r6t16_drho / (r6t16 * r6t16)
                - d_b1_denom_drho / b1_denom);

        let b2_denom =
            t612 * (spyres_math::pow2(1.0 - 3.791e-2 * r6t13) + 5.162e-8 * t62);
        let d_b2_denom_dt =
            b2_denom * d_t612_dt / t612 + t612 * 5.162e-8 * d_t62_dt;
        let tmp = spyres_math::pow(rho / ue, ONE_THIRD);
        let d_b2_denom_drho =
            t612 * (-0.000252733 + 9.58112e-8 * tmp) * tmp / rho;

        let b2 = 13.48
            * af
            * spyres_math::pow5(1.0 + 5.070e-3 * r6t13)
            * spyres_math::exp(-135.08 / r6t16)
            / b2_denom;
        let db2_dt = b2 * (d_af_dt / af - d_b2_denom_dt / b2_denom);
        let db2_drho = b2
            * (d_af_drho / af + 135.08 * d_r6t16_drho / (r6t16 * r6t16)
                - d_b2_denom_drho / b2_denom);

        let g1_tuple = if 5.458e3 > r6t {
            let e1 = (60.492 * r6t13 - 1065.1) / t6;
            let d_e1_dt = -e1 * d_t6_dt / t6;
            let d_e1_drho = 60.492 * d_r6t13_drho / t6;
            let f1 = spyres_math::exp(e1) / t632;
            let d_f1_dt = f1 * (d_e1_dt - d_t632_dt / t632);
            let d_f1_drho = f1 * d_e1_drho;
            (b1 + f1, db1_dt + d_f1_dt, db1_drho + d_f1_drho)
        } else {
            (b1, db1_dt, db1_drho)
        };

        let g2_tuple = if 1.836e4 > r6t {
            let e2 = (106.35 * r6t13 - 3336.4) / t6;
            let d_e2_dt = -e2 * d_t6_dt / t6;
            let d_e2_drho = 106.35 * d_r6t13_drho / t6;
            let f2 = spyres_math::exp(e2) / t632;
            let d_f2_dt = f2 * (d_e2_dt - d_t632_dt / t632);
            let d_f2_drho = f2 * d_e2_drho;
            (b2 + f2, db2_dt + d_f2_dt, db2_drho + d_f2_drho)
        } else {
            (b2, db2_dt, db2_drho)
        };
        (g1_tuple, g2_tuple)
    };

    let r = 5.120e29 * g1 * g2 * y * y * y * r6 * r6;
    if r < 1.0e-99 || g1 < 1.0e-99 || g2 < 1.0e-99 {
        (r, 0.0, 0.0)
    } else {
        let dr_dt = r * (dg1_dt / g1 + dg2_dt / g2);
        let dr_drho =
            r * (dg1_drho / g1 + dg2_drho / g2 + 2.0 * d_r6_drho / r6);
        (r, dr_dt, dr_drho)
    }
}
