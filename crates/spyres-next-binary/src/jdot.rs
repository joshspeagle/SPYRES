// SPDX-License-Identifier: GPL-3.0-or-later
//! Orbital angular-momentum loss kernels: gravitational radiation
//! (`jdot_gr`), mass loss (`jdot_ml`), magnetic braking (`jdot_mb`),
//! spin-orbit coupling (`jdot_ls`), and missing accretor wind torque
//! (`jdot_missing_wind`).
//!
//! Matches `spyres-binary::physics::jdot_tides` (from MESA
//! `binary/private/binary_jdot.f90`) bit for bit. Masses are in `g`, radii
//! and separations in `cm`, periods and timesteps in `s`, mass-loss rates in
//! `g s^-1` (`<= 0` for system losses), angular momenta in `g cm^2 s^-1`, and
//! torques in `g cm^2 s^-2`.

use spyres_const::{CLIGHT, PI, RSUN, STANDARD_CGRAV};
use spyres_math::{
    exp, f_add_mesa, f_div_mesa, f_max_mesa, f_min_mesa, f_mul_mesa, f_sqrt_mesa,
    f_sub_mesa, pow, pow2, pow4, pow5,
};

/// Evaluates gravitational-wave orbital angular-momentum loss `jdot_gr`
/// (`g cm^2 s^-2`) matching `default_jdot_gr`
/// (`binary/private/binary_jdot.f90:95-111`).
#[must_use]
pub fn eval_jdot_gr(
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    j_orb: f64,
) -> f64 {
    let bs4 = pow4(separation);
    let clight5 = pow5(CLIGHT);
    let cgrav3 =
        f_mul_mesa(f_mul_mesa(STANDARD_CGRAV, STANDARD_CGRAV), STANDARD_CGRAV);
    let num = f_mul_mesa(
        f_mul_mesa(f_mul_mesa(f_mul_mesa(32.0, cgrav3), m_accretor), m_donor),
        f_add_mesa(m_accretor, m_donor),
    );
    let den = f_mul_mesa(f_mul_mesa(5.0, clight5), bs4);
    let mag = f_mul_mesa(f_div_mesa(num, den), j_orb);
    // Flip sign bit to match Fortran unary negation even for NaN payloads.
    f64::from_bits(mag.to_bits() ^ 0x8000_0000_0000_0000)
}

/// Evaluates orbital angular-momentum loss due to mass loss from the system
/// `jdot_ml` (`g cm^2 s^-2`) following Tauris & van den Heuvel (2006)
/// (`default_jdot_ml`, `binary_jdot.f90:113-134`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_jdot_ml(
    m_donor: f64,
    m_accretor: f64,
    separation: f64,
    period: f64,
    eccentricity: f64,
    mdot_sys_tr_donor: f64,
    mdot_sys_wind_donor: f64,
    mdot_sys_tr_accretor: f64,
    mdot_sys_wind_accretor: f64,
    mdot_sys_cct: f64,
    gamma_mt: f64,
) -> f64 {
    eval_jdot_ml_with_star_masses(
        m_donor,
        m_accretor,
        [m_donor, m_accretor],
        separation,
        period,
        eccentricity,
        mdot_sys_tr_donor,
        mdot_sys_wind_donor,
        mdot_sys_tr_accretor,
        mdot_sys_wind_accretor,
        mdot_sys_cct,
        gamma_mt,
    )
}

/// Evaluates `default_jdot_ml` (`binary_jdot.f90:124-133`) preserving separate
/// `b% m(a_i) + b% m(d_i)` and `b% m(1) + b% m(2)` operand orders.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_jdot_ml_with_star_masses(
    m_donor: f64,
    m_accretor: f64,
    star_masses_g: [f64; 2],
    separation: f64,
    period: f64,
    eccentricity: f64,
    mdot_sys_tr_donor: f64,
    mdot_sys_wind_donor: f64,
    mdot_sys_tr_accretor: f64,
    mdot_sys_wind_accretor: f64,
    mdot_sys_cct: f64,
    gamma_mt: f64,
) -> f64 {
    let ecc_fac = f_sqrt_mesa(f_sub_mesa(1.0, pow2(eccentricity)));
    let mut jdot_ml = f_mul_mesa(
        f_div_mesa(
            f_mul_mesa(
                f_mul_mesa(
                    f_mul_mesa(
                        f_add_mesa(mdot_sys_tr_donor, mdot_sys_wind_donor),
                        pow2(f_mul_mesa(
                            f_div_mesa(
                                m_accretor,
                                f_add_mesa(m_accretor, m_donor),
                            ),
                            separation,
                        )),
                    ),
                    2.0,
                ),
                PI,
            ),
            period,
        ),
        ecc_fac,
    );
    jdot_ml = f_add_mesa(
        jdot_ml,
        f_mul_mesa(
            f_div_mesa(
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(
                            f_add_mesa(
                                mdot_sys_tr_accretor,
                                mdot_sys_wind_accretor,
                            ),
                            pow2(f_mul_mesa(
                                f_div_mesa(
                                    m_donor,
                                    f_add_mesa(m_accretor, m_donor),
                                ),
                                separation,
                            )),
                        ),
                        2.0,
                    ),
                    PI,
                ),
                period,
            ),
            ecc_fac,
        ),
    );
    jdot_ml = f_add_mesa(
        jdot_ml,
        f_mul_mesa(
            f_mul_mesa(mdot_sys_cct, gamma_mt),
            f_sqrt_mesa(f_mul_mesa(
                f_mul_mesa(
                    STANDARD_CGRAV,
                    f_add_mesa(star_masses_g[0], star_masses_g[1]),
                ),
                separation,
            )),
        ),
    );
    jdot_ml
}

/// Evaluates Rappaport, Verbunt & Joss (1983, `ApJ` 275, 713) magnetic-braking
/// orbital angular-momentum loss `jdot_mb` (`g cm^2 s^-2`) with the default
/// Podsiadlowski et al. (2002) low-convective-envelope damping mass fraction
/// `0.02` (`binary_jdot.f90:247-328`).
#[allow(clippy::similar_names)]
#[must_use]
pub fn eval_jdot_mb(
    m_star: f64,
    r_star: f64,
    rl_star: f64,
    period: f64,
    gamma_mb: f64,
    q_conv_env: f64,
    scale_for_low_qconv_env: bool,
) -> f64 {
    eval_jdot_mb_with_scale_mass(
        m_star,
        r_star,
        rl_star,
        period,
        gamma_mb,
        q_conv_env,
        scale_for_low_qconv_env,
        0.02,
    )
}

/// Evaluates the unsigned Rappaport, Verbunt & Joss (1983) magnetic-braking
/// magnitude (`g cm^2 s^-2`; `binary_jdot.f90:277-279, 307-310`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[must_use]
pub fn eval_jdot_mb_magnitude(
    m_star: f64,
    r_star: f64,
    rl_star: f64,
    period: f64,
    gamma_mb: f64,
    q_conv_env: f64,
    scale_for_low_qconv_env: bool,
    mass_frac_for_scale: f64,
) -> f64 {
    let rsun4 = pow4(RSUN);
    let two_pi_div_p3 =
        (2.0 * PI / period) * (2.0 * PI / period) * (2.0 * PI / period);
    let jdot_scale = if scale_for_low_qconv_env {
        if q_conv_env > mass_frac_for_scale {
            1.0
        } else {
            exp(-(mass_frac_for_scale / f_max_mesa(1.0e-99, q_conv_env)) + 1.0)
        }
    } else {
        1.0
    };
    3.8e-30
        * m_star
        * rsun4
        * pow(f_min_mesa(r_star, rl_star) / RSUN, gamma_mb)
        * two_pi_div_p3
        * jdot_scale
}

/// Evaluates `default_jdot_mb` (`binary_jdot.f90:247-328`) with a configurable
/// low convective-envelope damping scale `mass_frac_for_scale`
/// (dimensionless).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
#[must_use]
pub fn eval_jdot_mb_with_scale_mass(
    m_star: f64,
    r_star: f64,
    rl_star: f64,
    period: f64,
    gamma_mb: f64,
    q_conv_env: f64,
    scale_for_low_qconv_env: bool,
    mass_frac_for_scale: f64,
) -> f64 {
    -eval_jdot_mb_magnitude(
        m_star,
        r_star,
        rl_star,
        period,
        gamma_mb,
        q_conv_env,
        scale_for_low_qconv_env,
        mass_frac_for_scale,
    )
}

/// Evaluates spin-orbit coupling torque `jdot_ls` (`g cm^2 s^-2`) conserving
/// total system angular momentum against non-wind stellar spin changes
/// (`binary_jdot.f90:136-174`).
#[must_use]
pub fn eval_jdot_ls(
    s_donor_old: f64,
    s_donor: f64,
    s_accretor_old: f64,
    s_accretor: f64,
    dt: f64,
) -> f64 {
    eval_jdot_ls_with_winds(
        s_donor_old,
        s_donor,
        0.0,
        0.0,
        s_accretor_old,
        s_accretor,
        0.0,
        0.0,
        dt,
    )
}

/// Evaluates spin-orbit coupling torque `jdot_ls` (`g cm^2 s^-2`) subtracting
/// stellar wind spin-down `mdot_wind * j_surf * dt` from each component's spin
/// angular-momentum change (`binary_jdot.f90:152-173`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_jdot_ls_with_winds(
    s_donor_old: f64,
    s_donor: f64,
    mdot_wind_donor: f64,
    j_surf_donor: f64,
    s_accretor_old: f64,
    s_accretor: f64,
    mdot_wind_accretor: f64,
    j_surf_accretor: f64,
    dt: f64,
) -> f64 {
    let dj_donor = s_donor_old - s_donor + mdot_wind_donor * j_surf_donor * dt;
    let dj_accretor =
        s_accretor_old - s_accretor + mdot_wind_accretor * j_surf_accretor * dt;
    (dj_donor + dj_accretor) / dt
}

/// Evaluates `default_jdot_ls` (`binary_jdot.f90:136-174`) using explicit
/// `angular_momentum_removed` (`>= 0`, `g cm^2 s^-1`) and returning `0.0` on
/// `doing_first_model_of_run`.
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_jdot_ls_with_am_removed(
    doing_first_model_of_run: bool,
    point_mass_i: usize,
    model_twins_flag: bool,
    s_donor_old: f64,
    s_donor: f64,
    mstar_dot_donor: f64,
    am_removed_donor: f64,
    mdot_system_wind_donor: f64,
    s_accretor_old: f64,
    s_accretor: f64,
    mstar_dot_accretor: f64,
    am_removed_accretor: f64,
    dt: f64,
) -> f64 {
    if doing_first_model_of_run {
        return 0.0;
    }
    let mut jdot_ls = 0.0_f64;
    let mut delta_j = s_donor_old - s_donor;
    if mstar_dot_donor < 0.0 {
        delta_j -=
            am_removed_donor * (mdot_system_wind_donor / mstar_dot_donor).abs();
    }
    jdot_ls += delta_j;
    if point_mass_i == 0 {
        delta_j = s_accretor_old - s_accretor;
        if mstar_dot_accretor < 0.0 {
            delta_j -= am_removed_accretor;
        }
        jdot_ls += delta_j;
    } else if model_twins_flag {
        jdot_ls += jdot_ls;
    }
    jdot_ls / dt
}

/// Evaluates the missing wind spin angular-momentum torque on the accretor
/// `jdot_missing_wind` (`g cm^2 s^-2`; `binary_jdot.f90:176-199`).
#[must_use]
pub fn eval_jdot_missing_wind(
    is_point_mass: bool,
    mstar_dot_accretor: f64,
    mtransfer_rate: f64,
    fixed_xfer_fraction: f64,
    mdot_system_wind_accretor: f64,
    j_surf_accretor: f64,
) -> f64 {
    if is_point_mass {
        return 0.0;
    }
    let mdot_missing = if mstar_dot_accretor < 0.0 {
        mtransfer_rate * fixed_xfer_fraction
    } else {
        mdot_system_wind_accretor
    };
    mdot_missing * j_surf_accretor
}
