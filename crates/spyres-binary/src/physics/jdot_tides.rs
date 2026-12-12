// SPDX-License-Identifier: GPL-3.0-or-later
//! Orbital angular momentum loss ($\dot{J}_{\mathrm{gr}}, \dot{J}_{\mathrm{ml}},
//! \dot{J}_{\mathrm{mb}}, \dot{J}_{\mathrm{ls}}, \dot{J}_{\mathrm{missing\_wind}}$)
//! and tidal synchronization/circularization (Hut 1981; Zahn 1977; Hurley, Tout
//! & Pols 2002).
//!
//! Corresponds to `binary/private/binary_jdot.f90`, `binary_tides.f90`, and
//! `binary_edot.f90`.

use spyres_autodiff::f_min_mesa;
use spyres_const::{
    MixingType, CLIGHT, MSUN, ONE_THIRD, PI, RSUN, SECYER, STANDARD_CGRAV,
};
use spyres_math::{
    exp, f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa, pow,
    pow2, pow3, pow4, pow5, pow6, pow8,
};
use spyres_star::StarModel;

use crate::inlist::controls::BinaryInlistControls;

/// Evaluates gravitational wave orbital angular momentum loss $\dot{J}_{\mathrm{gr}}$
/// ($\mathrm{g\,cm^2\,s^{-2}}$) in `default_jdot_gr` (`binary/private/binary_jdot.f90:95-111`):
///
/// $$\dot{J}_{\mathrm{gr}} = -\frac{32 G^3 M_a M_d (M_a + M_d)}{5 c^5 a^4} J_{\mathrm{orb}}$$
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
    f64::from_bits(mag.to_bits() ^ 0x8000_0000_0000_0000)
}

/// Evaluates orbital angular momentum loss due to mass loss from the system
/// $\dot{J}_{\mathrm{ml}}$ ($\mathrm{g\,cm^2\,s^{-2}}$) following Tauris &
/// van den Heuvel (2006) (`default_jdot_ml`, `binary_jdot.f90:113-134`).
///
/// All system mass-loss rate arguments are negative ($\le 0$, $\mathrm{g\,s^{-1}}$).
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

/// Evaluates `check_jdot_mb_conditions` (`binary/private/binary_jdot.f90:201-246, 266, 296`),
/// returning `(use_mb, qconv_env)` for `star` given convective core/envelope
/// mass-fraction bounds in `ctrl` and `keep_mb_on`.
#[must_use]
pub fn check_jdot_mb_conditions(
    star: &StarModel,
    ctrl: &BinaryInlistControls,
    _was_using_mb: bool,
) -> (bool, f64) {
    let nz = star.nz;
    let mut qconv_core = 0.0_f64;
    for k in (0..nz).rev() {
        let is_conv = star
            .mixing_type
            .get(k)
            .copied()
            .map_or(star.gradr[k] > star.grada[k], |mt| {
                mt == MixingType::ConvectiveMixing
            });
        if star.q[k] > ctrl.jdot_mb_qlim_for_check_rad_core
            && (qconv_core == 0.0 || !is_conv)
        {
            break;
        }
        if is_conv {
            qconv_core += star.dq[k];
        }
    }

    let mut qconv_env = 0.0_f64;
    for k in 0..nz {
        let is_conv = star
            .mixing_type
            .get(k)
            .copied()
            .map_or(star.gradr[k] > star.grada[k], |mt| {
                mt == MixingType::ConvectiveMixing
            });
        if star.q[k] < ctrl.jdot_mb_qlim_for_check_conv_env
            && (qconv_env == 0.0 || !is_conv)
        {
            break;
        }
        if is_conv {
            qconv_env += star.dq[k];
        }
    }

    // `binary_jdot.f90:230-244`: evaluate strict `<` and `>` guards so `NaN`
    // comparisons evaluate to `.false.` and leave `apply_jdot_mb = .true.`.
    let apply_jdot_mb = !(qconv_env < ctrl.jdot_mb_min_qconv_env
        || qconv_env > ctrl.jdot_mb_max_qconv_env
        || qconv_core > ctrl.jdot_mb_max_qconv_core);
    (apply_jdot_mb || ctrl.keep_mb_on, qconv_env)
}

/// Evaluates magnetic braking orbital angular momentum loss $\dot{J}_{\mathrm{mb}}$
/// ($\mathrm{g\,cm^2\,s^{-2}}$) following Rappaport, Verbunt & Joss (1983, ApJ
/// 275, 713) with optional Podsiadlowski et al. (2002, ApJ 565, 1107) low
/// convective-envelope damping (`default_jdot_mb`, `binary_jdot.f90:247-328`).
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

/// Evaluates `default_jdot_mb` (`binary_jdot.f90:247-328`) honoring a configurable
/// low convective-envelope damping scale `jdot_mb_mass_frac_for_scale`.
/// Evaluates unsigned Rappaport, Verbunt & Joss (1983) magnetic-braking
/// magnitude `3.8d-30 * m * ...` (`binary_jdot.f90:277-279, 307-310`).
#[allow(clippy::too_many_arguments)]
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
            exp(-(mass_frac_for_scale
                / spyres_autodiff::f_max_mesa(1.0e-99, q_conv_env))
                + 1.0)
        }
    } else {
        1.0
    };
    3.8e-30
        * m_star
        * rsun4
        * pow(
            spyres_autodiff::f_min_mesa(r_star, rl_star) / RSUN,
            gamma_mb,
        )
        * two_pi_div_p3
        * jdot_scale
}

/// Evaluates [`eval_jdot_mb_with_scale_mass`] (`binary_jdot.f90:277-279`) with
/// exact Fortran unary negation after the multiplicative chain.
#[allow(clippy::too_many_arguments)]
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

/// Evaluates spin-orbit coupling torque $\dot{J}_{\mathrm{ls}}$ ($\mathrm{g\,cm^2\,s^{-2}}$)
/// conserving total system angular momentum against non-wind stellar spin changes
/// (`default_jdot_ls` in `binary/private/binary_jdot.f90:136-174`).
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

/// Evaluates spin-orbit coupling torque $\dot{J}_{\mathrm{ls}}$ ($\mathrm{g\,cm^2\,s^{-2}}$)
/// subtracting stellar wind spin-down $\dot{M}_{\mathrm{wind}}\,j_{\mathrm{surf}}\,\Delta t$
/// from each component's spin angular momentum change (`binary_jdot.f90:152-173`).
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

/// Evaluates `default_jdot_ls` (`binary/private/binary_jdot.f90:136-174`) using
/// exact `angular_momentum_removed` ($\ge 0$, $\mathrm{g\,cm^2\,s^{-1}}$) and
/// returning `0.0` on `doing_first_model_of_run`.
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

/// Evaluates the missing wind spin angular momentum torque on the accretor
/// $\dot{J}_{\mathrm{missing\_wind}}$ ($\mathrm{g\,cm^2\,s^{-2}}$)
/// (`default_jdot_missing_wind` in `binary/private/binary_jdot.f90:176-199`).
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

// Note (`#175`): Upstream `get_edot` (`binary/private/binary_edot.f90:33-99`)
// sums `edot_tidal + edot_enhance + extra_edot` and omits a Peters (1964)
// gravitational-wave `edot_gr` term; `eval_edot_gr` was removed under `#160`
// (`#160`) to reproduce MESA `26.4.1` unconditionally.

/// Hut (1981, Eq. 11) polynomial $f_2(e) = 1 + \frac{15}{2}e^2 + \frac{45}{8}e^4 + \frac{5}{16}e^6$.
#[inline]
#[must_use]
pub fn hut_f2(e: f64) -> f64 {
    1.0 + 15.0 / 2.0 * pow2(e) + 45.0 / 8.0 * pow4(e) + 5.0 / 16.0 * pow6(e)
}

/// Hut (1981, Eq. 11) polynomial $f_3(e) = 1 + \frac{15}{4}e^2 + \frac{15}{8}e^4 + \frac{5}{64}e^6$.
#[inline]
#[must_use]
pub fn hut_f3(e: f64) -> f64 {
    1.0 + 15.0 / 4.0 * pow2(e) + 15.0 / 8.0 * pow4(e) + 5.0 / 64.0 * pow6(e)
}

/// Hut (1981, Eq. 11) polynomial $f_4(e) = 1 + \frac{3}{2}e^2 + \frac{1}{8}e^4$.
#[inline]
#[must_use]
pub fn hut_f4(e: f64) -> f64 {
    1.0 + 3.0 / 2.0 * pow2(e) + 1.0 / 8.0 * pow4(e)
}

/// Hut (1981, Eq. 11) polynomial $f_5(e) = 1 + 3e^2 + \frac{3}{8}e^4$.
#[inline]
#[must_use]
pub fn hut_f5(e: f64) -> f64 {
    1.0 + 3.0 * pow2(e) + 3.0 / 8.0 * pow4(e)
}

/// Evaluates the convective-envelope tidal dissipation ratio $(k/T)_{\mathrm{conv}}$
/// ($\mathrm{s}^{-1}$) following Hurley, Tout & Pols (2002, Eqs. 30-31;
/// `k_div_T` in `binary/private/binary_tides.f90:417-437`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_k_div_t_convective(
    m_star_msun: f64,
    m_env_msun: f64,
    r_phot_rsun: f64,
    r_env_rsun: f64,
    l_phot_lsun: f64,
    period_sec: f64,
    omega_surf: f64,
    tidal_reduction: f64,
) -> f64 {
    let inner = m_env_msun * r_env_rsun * (r_phot_rsun - r_env_rsun / 2.0)
        / 3.0
        / l_phot_lsun;
    let tau_conv = 0.431 * pow(inner, ONE_THIRD) * SECYER;
    let f_conv = if 1.0 / period_sec == omega_surf / (2.0 * PI) {
        1.0
    } else {
        let p_tid = 1.0 / (1.0 / period_sec - omega_surf / (2.0 * PI)).abs();
        // `binary_tides.o:0x2d5` (`minsd %xmm0, %xmm2`): `1.0` in `%xmm2` (DST),
        // `pow(...)` in `%xmm0` (SRC).
        f_min_mesa(1.0, pow(p_tid / (2.0 * tau_conv), tidal_reduction))
    };
    2.0 / 21.0 * f_conv / tau_conv * m_env_msun / m_star_msun
}

/// Evaluates the radiative-envelope dynamical tide coupling ratio $(k/T)_{\mathrm{rad}}$
/// ($\mathrm{s}^{-1}$) following Zahn (1975, 1977) and Hurley, Tout & Pols (2002 Eq. 42;
/// `k_div_T` in `binary/private/binary_tides.f90:438-456`).
#[must_use]
pub fn eval_k_div_t_radiative(
    m_star: f64,
    m_companion: f64,
    r_phot: f64,
    separation: f64,
) -> f64 {
    eval_k_div_t_radiative_q(m_star, m_companion / m_star, r_phot, separation)
}

/// The mass ratio that upstream's tidal routines use for one component:
/// `qratio = b% m(b% a_i) / b% m(b% d_i)`, and `qratio = 1d0/qratio` for the
/// accretor (`binary/private/binary_tides.f90:66-72, 406-414`,
/// `binary/private/binary_edot.f90:160-168`). For the accretor this is
/// `1/(m_a/m_d)`, which can differ from `m_d/m_a` in the last bit.
#[must_use]
pub fn upstream_tidal_qratio(
    m_donor: f64,
    m_accretor: f64,
    is_donor: bool,
) -> f64 {
    let q = m_accretor / m_donor;
    if is_donor {
        q
    } else {
        1.0 / q
    }
}

/// [`eval_k_div_t_radiative`] with the mass ratio `q` (companion over this
/// star) as upstream computes it in `k_div_T`
/// (`binary/private/binary_tides.f90:406-414`).
#[must_use]
pub fn eval_k_div_t_radiative_q(
    m_star: f64,
    q: f64,
    r_phot: f64,
    separation: f64,
) -> f64 {
    let mut k_div_t = 1.9782e4
        * (m_star * r_phot * r_phot / pow5(separation) / (MSUN / pow3(RSUN)))
            .sqrt();
    k_div_t *= pow(1.0 + q, 5.0 / 6.0);
    // `if (b% use_other_e2)` (`binary/private/binary_tides.f90:445-454`)
    // reads a component that no inlist or library routine sets; it lies in
    // the zero-filled `.bss` array `binary_handles`
    // (`binary/public/binary_def.f90:255`), so it reads `.false.` and this
    // default `e2` is always used (#1711).
    let e2 = 1.592e-9 * pow(m_star / MSUN, 2.84);
    k_div_t * e2 / SECYER
}

/// Evaluates the Hut (1981, Eq. 11) spin synchronization timescale $t_{\mathrm{sync}}$ (s)
/// (`get_tsync` in `binary/private/binary_tides.f90:360-385`).
#[must_use]
pub fn eval_tsync(
    k_div_t: f64,
    q_companion_over_star: f64,
    r_gyr_sq: f64,
    r_phot: f64,
    separation: f64,
    f_tid: f64,
) -> f64 {
    let inv_tsync = 3.0
        * k_div_t
        * (q_companion_over_star * q_companion_over_star / r_gyr_sq)
        * pow6(r_phot / separation);
    (1.0 / inv_tsync) / f_tid
}

/// Evaluates the Hut (1981, Eq. 10) / Hurley et al. (2002, Eq. 29) tidal
/// circularization rate $\dot{e}_{\mathrm{tidal},s}$ ($\mathrm{s}^{-1}$)
/// (`edot_tidal_Hut` in `binary/private/binary_edot.f90:146-182`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_edot_tidal_hut(
    k_div_t: f64,
    m_star: f64,
    m_companion: f64,
    r_phot: f64,
    separation: f64,
    eccentricity: f64,
    omega_star: f64,
    period: f64,
    f_tid: f64,
) -> f64 {
    eval_edot_tidal_hut_q(
        k_div_t,
        m_companion / m_star,
        r_phot,
        separation,
        eccentricity,
        omega_star,
        period,
        f_tid,
    )
}

/// [`eval_edot_tidal_hut`] with the mass ratio `qratio` as upstream forms
/// it in `edot_tidal_Hut` (`binary/private/binary_edot.f90:160-168`):
/// `b% m(b% a_i)/b% m(b% d_i)` for the donor and its reciprocal for the
/// accretor ([`upstream_tidal_qratio`]).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eval_edot_tidal_hut_q(
    k_div_t: f64,
    qratio: f64,
    r_phot: f64,
    separation: f64,
    eccentricity: f64,
    omega_star: f64,
    period: f64,
    f_tid: f64,
) -> f64 {
    let omega_sync = 2.0 * PI / period;
    let one_m_e2 = 1.0 - pow2(eccentricity);
    let mut edot_tidal = -27.0
        * qratio
        * (1.0 + qratio)
        * pow8(r_phot / separation)
        * eccentricity
        * pow(one_m_e2, -6.5)
        * f_tid;
    edot_tidal *= k_div_t;
    edot_tidal
        * (hut_f3(eccentricity)
            - 11.0 / 18.0 * omega_star / omega_sync
                * hut_f4(eccentricity)
                * pow(one_m_e2, 1.5))
}
