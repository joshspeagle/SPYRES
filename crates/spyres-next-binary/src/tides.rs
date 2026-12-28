// SPDX-License-Identifier: GPL-3.0-or-later
//! Hut (1981) / Hurley, Tout & Pols (2002) tidal synchronization kernels and
//! initial orbit synchronization matching MESA `26.4.1`
//! (`binary/private/binary_tides.f90:93-459`).
//!
//! All masses are in `g`, radii and separations in `cm`, periods and
//! timescales in `s`, angular velocities in `rad s^-1`, specific moments of
//! inertia in `cm^2`, specific angular momenta in `cm^2 s^-1`, and torques in
//! `g cm^2 s^-2`.

use spyres_const::{MSUN, ONE_THIRD, PI, RSUN, SECYER};
use spyres_math::{exp, pow, pow2, pow3, pow4, pow5, pow6};

use crate::{
    require_eccentricity, require_finite, require_positive, BinaryKernelError,
};

/// Tidal synchronization timescale option (`&binary_controls::sync_type_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncType {
    /// Hurley et al. (2002) convective-envelope sync timescale (`"Hut_conv"`).
    #[default]
    HutConv,
    /// Hurley et al. (2002) radiative-envelope sync timescale (`"Hut_rad"`).
    HutRad,
    /// Synchronize on the orbital period (`"Orb_period"`).
    OrbPeriod,
    /// Instantaneous synchronization to `omega_orb` (`"Instantaneous"`).
    Instantaneous,
    /// Disable synchronization (`"None"`).
    None,
}

/// Angular-momentum deposition mode (`&binary_controls::sync_mode_*`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum SyncMode {
    /// Sync every layer independently on `t_sync` (`"Uniform"`).
    #[default]
    Uniform,
}

/// Parameters for one tidal synchronization step
/// (`binary/private/binary_tides.f90:93-270`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TidalSyncParams {
    /// Synchronization timescale law (`sync_type_1`).
    pub sync_type: SyncType,
    /// Angular-momentum deposition mode (`sync_mode_1`).
    pub sync_mode: SyncMode,
    /// Tidal strength multiplier (`Ftid_1`, default `1.0`).
    pub f_tid: f64,
    /// Convective damping exponent (`tidal_reduction`, default `2.0`).
    pub tidal_reduction: f64,
    /// Orbital eccentricity (`[0, 1)`).
    pub eccentricity: f64,
    /// Orbital period (`s`).
    pub period_s: f64,
    /// Orbital separation (`cm`).
    pub separation_cm: f64,
    /// Synchronized star mass (`g`).
    pub m_star_g: f64,
    /// Companion mass (`g`).
    pub m_companion_g: f64,
    /// Photospheric radius (`cm`).
    pub r_phot_cm: f64,
    /// Step duration (`s`).
    pub dt_s: f64,
    /// Whether this is the first evolutionary model of the run.
    pub doing_first_model_of_run: bool,
}

/// Convective-envelope quantities used by [`eval_k_div_t_conv`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvectiveEnvelopeInfo {
    /// Convective envelope mass (`Msun`).
    pub m_env_msun: f64,
    /// Convective envelope radial thickness (`Rsun`).
    pub r_env_rsun: f64,
    /// Photospheric luminosity (`Lsun`).
    pub l_phot_lsun: f64,
    /// Surface-averaged angular velocity (`rad s^-1`).
    pub omega_avg_surf: f64,
}

/// Result of [`compute_tidal_sync_step`].
#[derive(Debug, Clone, PartialEq)]
pub struct TidalSyncResult {
    /// Synchronization timescale (`s`; `0.0` for instantaneous or disabled).
    pub t_sync_s: f64,
    /// Per-zone specific torque `extra_jdot(k) = -delta_j(k) / dt`
    /// (`cm^2 s^-2`).
    pub extra_jdot: Vec<f64>,
    /// Start-of-step total spin angular momentum (`g cm^2 s^-1`).
    pub s_old: f64,
    /// End-of-step total spin angular momentum after tidal torque
    /// (`g cm^2 s^-1`).
    pub s_new: f64,
    /// Equal and opposite spin-orbit orbital torque `(s_old - s_new) / dt`
    /// (`g cm^2 s^-2`), conserving `J_orb + S_star`.
    pub jdot_ls: f64,
}

/// Hut (1981, A&A 99, 126) eccentricity function `f_2(e)`.
#[must_use]
pub fn hut_f2(e: f64) -> f64 {
    if e <= 0.0 {
        1.0
    } else {
        let e2 = pow2(e);
        let e4 = pow4(e);
        let e6 = e4 * e2;
        1.0 + 7.5 * e2 + 5.625 * e4 + 0.3125 * e6
    }
}

/// Hut (1981, A&A 99, 126) eccentricity function `f_3(e)`.
#[must_use]
pub fn hut_f3(e: f64) -> f64 {
    if e <= 0.0 {
        1.0
    } else {
        let e2 = pow2(e);
        let e4 = pow4(e);
        let e6 = e4 * e2;
        1.0 + 3.75 * e2 + 1.875 * e4 + (5.0 / 64.0) * e6
    }
}

/// Hut (1981, A&A 99, 126) eccentricity function `f_4(e)`.
#[must_use]
pub fn hut_f4(e: f64) -> f64 {
    if e <= 0.0 {
        1.0
    } else {
        1.0 + 1.5 * pow2(e) + 0.125 * pow4(e)
    }
}

/// Hut (1981, A&A 99, 126) eccentricity function `f_5(e)`.
#[must_use]
pub fn hut_f5(e: f64) -> f64 {
    if e <= 0.0 {
        1.0
    } else {
        1.0 + 3.0 * pow2(e) + 0.375 * pow4(e)
    }
}

/// Computes the orbital angular velocity `omega_orb = 2 * pi / period_s`
/// (`rad s^-1`) for `do_initial_orbit_sync_1`.
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `period_s <= 0` or
/// non-finite.
pub fn initial_orbit_sync_omega(
    period_s: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(period_s, "period_s")?;
    Ok(2.0 * PI / period_s)
}

/// Synchronizes a star's per-zone angular-velocity slice `omega` in place to
/// the orbital angular velocity `2 * pi / period_s` (`do_initial_orbit_sync_1`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if `period_s <= 0` or
/// non-finite.
pub fn apply_initial_orbit_sync(
    omega: &mut [f64],
    period_s: f64,
) -> Result<f64, BinaryKernelError> {
    let omega_orb = initial_orbit_sync_omega(period_s)?;
    omega.fill(omega_orb);
    Ok(omega_orb)
}

/// Evaluates `k/T` (`s^-1`) for a convective envelope matching MESA `26.4.1`
/// `binary_tides.f90:423-433` (Hurley, Tout & Pols 2002, MNRAS 329, 897).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if inputs are non-positive or
/// non-finite.
pub fn eval_k_div_t_conv(
    m_star_g: f64,
    r_phot_cm: f64,
    period_s: f64,
    tidal_reduction: f64,
    env: &ConvectiveEnvelopeInfo,
) -> Result<f64, BinaryKernelError> {
    require_positive(m_star_g, "m_star_g")?;
    require_positive(r_phot_cm, "r_phot_cm")?;
    require_positive(period_s, "period_s")?;
    require_finite(tidal_reduction, "tidal_reduction")?;
    require_positive(env.m_env_msun, "env.m_env_msun")?;
    require_positive(env.r_env_rsun, "env.r_env_rsun")?;
    require_positive(env.l_phot_lsun, "env.l_phot_lsun")?;
    require_finite(env.omega_avg_surf, "env.omega_avg_surf")?;

    let r_rsun = r_phot_cm / RSUN;
    let tau_arg =
        env.m_env_msun * env.r_env_rsun * (r_rsun - 0.5 * env.r_env_rsun)
            / 3.0
            / env.l_phot_lsun;
    require_positive(tau_arg, "tau_conv_arg")?;
    let tau_conv = 0.431 * pow(tau_arg, ONE_THIRD) * SECYER;
    let nu_orb = 1.0 / period_s;
    let nu_spin = env.omega_avg_surf / (2.0 * PI);
    let f_conv = if nu_orb == nu_spin {
        1.0
    } else {
        let p_tid = 1.0 / (nu_orb - nu_spin).abs();
        pow(p_tid / (2.0 * tau_conv), tidal_reduction).min(1.0)
    };
    Ok((2.0 / 21.0) * f_conv / tau_conv * env.m_env_msun / (m_star_g / MSUN))
}

/// Evaluates `k/T` (`s^-1`) for a radiative envelope matching MESA `26.4.1`
/// `binary_tides.f90:435-456` (Hurley et al. 2002 Eq. 42-43; Sepinsky et al.
/// 2007 footnote 3).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if inputs are non-positive or
/// non-finite.
pub fn eval_k_div_t_rad(
    m_star_g: f64,
    q_companion_over_star: f64,
    r_phot_cm: f64,
    separation_cm: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(m_star_g, "m_star_g")?;
    require_positive(q_companion_over_star, "q_companion_over_star")?;
    require_positive(r_phot_cm, "r_phot_cm")?;
    require_positive(separation_cm, "separation_cm")?;

    let k_div_t = 1.9782e4
        * (m_star_g * r_phot_cm * r_phot_cm
            / pow5(separation_cm)
            / (MSUN / pow3(RSUN)))
        .sqrt()
        * pow(1.0 + q_companion_over_star, 5.0 / 6.0);
    let e2 = 1.592e-9 * pow(m_star_g / MSUN, 2.84);
    Ok(k_div_t * e2 / SECYER)
}

/// Evaluates the Hut (1981 Eq. 11) tidal synchronization timescale `t_sync`
/// (`s`) matching MESA `26.4.1` `get_tsync` (`binary_tides.f90:360-390`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if any input is non-positive or
/// non-finite.
pub fn eval_tsync_sec(
    k_div_t: f64,
    q_companion_over_star: f64,
    r_gyr_sq: f64,
    r_phot_cm: f64,
    separation_cm: f64,
    f_tid: f64,
) -> Result<f64, BinaryKernelError> {
    require_positive(k_div_t, "k_div_t")?;
    require_positive(q_companion_over_star, "q_companion_over_star")?;
    require_positive(r_gyr_sq, "r_gyr_sq")?;
    require_positive(r_phot_cm, "r_phot_cm")?;
    require_positive(separation_cm, "separation_cm")?;
    require_positive(f_tid, "f_tid")?;

    let ratio6 = pow6(r_phot_cm / separation_cm);
    let inv_tsync = 3.0
        * k_div_t
        * (q_companion_over_star * q_companion_over_star / r_gyr_sq)
        * ratio6;
    require_positive(inv_tsync, "inv_tsync")?;
    Ok((1.0 / inv_tsync) / f_tid)
}

/// Computes per-zone tidal synchronization torques and the equal-and-opposite
/// orbital spin-orbit torque `jdot_ls` matching MESA `26.4.1`
/// (`binary/private/binary_tides.f90:154-270`).
///
/// # Errors
/// Returns [`BinaryKernelError::InvalidInput`] if array lengths disagree or
/// any required input is non-positive / non-finite.
pub fn compute_tidal_sync_step(
    i_rot: &[f64],
    j_rot: &[f64],
    dm_bar: &[f64],
    params: &TidalSyncParams,
    conv_env: Option<&ConvectiveEnvelopeInfo>,
) -> Result<TidalSyncResult, BinaryKernelError> {
    let nz = i_rot.len();
    if j_rot.len() != nz || dm_bar.len() != nz {
        return Err(BinaryKernelError::InvalidInput("tidal_array_lengths"));
    }
    require_positive(params.separation_cm, "params.separation_cm")?;
    require_positive(params.m_star_g, "params.m_star_g")?;
    require_positive(params.m_companion_g, "params.m_companion_g")?;
    require_positive(params.r_phot_cm, "params.r_phot_cm")?;
    require_positive(params.period_s, "params.period_s")?;
    require_positive(params.dt_s, "params.dt_s")?;
    require_positive(params.f_tid, "params.f_tid")?;
    require_eccentricity(params.eccentricity, "params.eccentricity")?;

    let mut s_old = 0.0_f64;
    let mut moi = 0.0_f64;
    for k in 0..nz {
        s_old += j_rot[k] * dm_bar[k];
        moi += i_rot[k] * dm_bar[k];
    }

    if params.sync_type == SyncType::None || nz == 0 {
        return Ok(TidalSyncResult {
            t_sync_s: 0.0,
            extra_jdot: vec![0.0; nz],
            s_old,
            s_new: s_old,
            jdot_ls: 0.0,
        });
    }

    let omega_orb = initial_orbit_sync_omega(params.period_s)?;
    let qratio = params.m_companion_g / params.m_star_g;
    let r_gyr_sq = moi / (params.m_star_g * pow2(params.r_phot_cm));
    require_positive(r_gyr_sq, "r_gyr_sq")?;

    let t_sync_s = match params.sync_type {
        SyncType::Instantaneous => 0.0,
        SyncType::OrbPeriod => params.period_s / params.f_tid,
        SyncType::HutConv => {
            let env = conv_env.ok_or(BinaryKernelError::InvalidInput(
                "conv_env required for HutConv",
            ))?;
            let k_div_t = eval_k_div_t_conv(
                params.m_star_g,
                params.r_phot_cm,
                params.period_s,
                params.tidal_reduction,
                env,
            )?;
            eval_tsync_sec(
                k_div_t,
                qratio,
                r_gyr_sq,
                params.r_phot_cm,
                params.separation_cm,
                params.f_tid,
            )?
        }
        SyncType::HutRad => {
            let k_div_t = eval_k_div_t_rad(
                params.m_star_g,
                qratio,
                params.r_phot_cm,
                params.separation_cm,
            )?;
            eval_tsync_sec(
                k_div_t,
                qratio,
                r_gyr_sq,
                params.r_phot_cm,
                params.separation_cm,
                params.f_tid,
            )?
        }
        SyncType::None => unreachable!(),
    };

    if params.doing_first_model_of_run {
        return Ok(TidalSyncResult {
            t_sync_s,
            extra_jdot: vec![0.0; nz],
            s_old,
            s_new: s_old,
            jdot_ls: 0.0,
        });
    }

    let mut extra_jdot = Vec::with_capacity(nz);
    let mut s_new = 0.0_f64;
    let e = params.eccentricity;
    let (fac, ratio_sync) = if params.sync_type == SyncType::Instantaneous {
        (1.0, 1.0)
    } else {
        let a1 = hut_f2(e);
        let a2 = pow(1.0 - pow2(e), 1.5) * hut_f5(e);
        (1.0 - exp(-a2 * params.dt_s / t_sync_s), a1 / a2)
    };

    for k in 0..nz {
        let j_sync = omega_orb * i_rot[k];
        let dj = fac * (j_rot[k] - ratio_sync * j_sync);
        extra_jdot.push(-dj / params.dt_s);
        s_new += (j_rot[k] - dj) * dm_bar[k];
    }
    let jdot_ls = (s_old - s_new) / params.dt_s;

    Ok(TidalSyncResult {
        t_sync_s,
        extra_jdot,
        s_old,
        s_new,
        jdot_ls,
    })
}
