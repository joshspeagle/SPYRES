// SPDX-License-Identifier: GPL-3.0-or-later
//! Transport of angular momentum by diffusion of `omega` (`#2225`,
//! rotation step 4): MESA `26.4.1`'s `do_solve_omega_mix`
//! (`star/private/solve_omega_mix.f90:32-317`) and the diffusion
//! coefficients it reads, `get_rotation_sigmas`
//! (`star/private/hydro_rotation.f90:399-482`).
//!
//! Per face `k` (surface first) the specific angular momentum is
//! `j = i_rot omega`, held in the mass `dm_bar` of the face. Across the
//! cell between faces `k` and `k + 1` flows
//! `F_k = am_sig_omega i_mid (omega_k - omega_{k+1})
//!      + am_sig_j (i_k omega_k - i_{k+1} omega_{k+1})`,
//! which MESA writes as `(am_sig_omega + am_sig_j) i_mid delta omega +
//! am_sig_j omega_mid delta i_rot` (`create_matrix_and_rhs`, `:545-628`;
//! Heger, Langer & Woosley 2000, Eq. 46), and each substep `dt` takes
//! `dm_bar i_rot (omega_new - omega) = dt (F_{k-1} - F_k)` backward in
//! time, with `i_rot` held over the whole call (MESA sets it once at the
//! start, `:71-72`). As MESA, each substep solves for corrections to
//! `omega - omega_start` with the residual formed from differences of
//! neighbouring faces (`:183-283`); only faces `2..nz` take the
//! correction and the surface face then follows the next
//! (`omega(1) = omega(2)`, `:233-238`), so row 1 of the system is never
//! satisfied and the total angular momentum moves by what that tie puts
//! in or takes out (up to about `6e-12` of it per call near critical
//! rotation, `high_rot_darkening`). The substeps are MESA's: at least four,
//! at most twenty, each half the shortest mixing time of the current
//! profile (`min_mixing_timescale`, `:166-178, 441-520`, in `f64` as
//! there). The caller checks the total against
//! `angular_momentum_error_retry` (`:296-313`).
//!
//! Departure from MESA (#2225): the matrix, right-hand side, solve and
//! accumulated corrections are double-double (about 106 bits) where MESA
//! uses `real(qp)` (113 bits, `:45-48`); `omega` is rounded to `f64` after
//! every correction in both, as MESA stores it in `s% omega`. Plain `f64`
//! is not enough: the substeps reach `dt sig / dm_bar` of about `1e9`,
//! and `f64` then moves `omega` by up to `1.5e-8` and the total by up to
//! `2e-9` of itself per call.
//!
//! Not here, refused where the settings are read: implicit torques from
//! hooks (`other_torque_implicit`, a binary's), and recomputing the
//! coefficients each substep (`recalc_mixing_info_each_substep`). Explicit
//! per-face specific torques (`extra_jdot`, `cm^2 s^-2`) from
//! `other_torque` are accepted by [`mix_omega_with_torque`].

// Local names follow MESA's (`c_omega_00`, `delm1_irot`, ...).
#![allow(clippy::similar_names)]

use spyres_next_num::dd::Dd;

/// MESA's limits on the substeps (`:58-61`).
const MAX_SUBSTEPS: usize = 20;
const MIN_SUBSTEPS: f64 = 4.0;

/// The diffusion coefficients `(sig_omega, sig_j)` per cell (g s^-1,
/// MESA's `am_sig_omega` and `am_sig_j`) of `get_rotation_sigmas`
/// (`hydro_rotation.f90:399-482`): each from the harmonic mean of the two
/// face viscosities of the cell (Meynet, Maeder & Mowlavi 2004, Eq. 51
/// with `f = 1/2`), `sig = (4 pi r_mid^2 rho)^2 D / dm`, limited to
/// `am_sig_term_limit dm_bar / dt` with `dm_bar` the smaller adjacent
/// cell; the innermost cell carries none. `sig_omega` is the limited
/// coefficient of `am_nu_j + am_nu_omega` less `sig_j`, not below zero.
///
/// `r` (cm) per face, `rho` (g cm^-3) and `dm` (g) per cell, `am_nu_j` and
/// `am_nu_omega` (cm^2 s^-1) per face, all of one length `nz`.
///
/// # Errors
/// Inputs of different lengths or fewer than two cells.
pub fn sigmas(
    r: &[f64],
    rho: &[f64],
    dm: &[f64],
    am_nu_j: &[f64],
    am_nu_omega: &[f64],
    dt: f64,
    sig_term_limit: f64,
) -> Result<(Vec<f64>, Vec<f64>), String> {
    let nz = dm.len();
    for (what, n) in [
        ("r", r.len()),
        ("rho", rho.len()),
        ("am_nu_j", am_nu_j.len()),
        ("am_nu_omega", am_nu_omega.len()),
    ] {
        if n != nz {
            return Err(format!("omega mix: {n} {what} for {nz} cells"));
        }
    }
    if nz < 2 {
        return Err(format!("omega mix: {nz} cells"));
    }
    let nu: Vec<f64> = am_nu_j
        .iter()
        .zip(am_nu_omega)
        .map(|(a, b)| a + b)
        .collect();
    let sig_j = sig_of(r, rho, dm, am_nu_j, dt, sig_term_limit);
    let sig = sig_of(r, rho, dm, &nu, dt, sig_term_limit);
    let sig_omega = sig
        .iter()
        .zip(&sig_j)
        .map(|(a, b)| (a - b).max(0.0))
        .collect();
    Ok((sig_omega, sig_j))
}

/// `get1_am_sig` (`hydro_rotation.f90:437-482`) over every cell; MESA's
/// `xmstar*min(dq(k), dq(k+1))` is the smaller cell mass.
fn sig_of(
    r: &[f64],
    rho: &[f64],
    dm: &[f64],
    am_nu: &[f64],
    dt: f64,
    limit: f64,
) -> Vec<f64> {
    let nz = dm.len();
    let pi4 = 4.0 * std::f64::consts::PI;
    let mut sig = vec![0.0; nz];
    for k in 0..nz - 1 {
        let e00 = am_nu[k].max(0.0);
        let ep1 = am_nu[k + 1].max(0.0);
        let d = 2.0 * (e00 * ep1) / (e00 + ep1).max(1e-99);
        let rm = 0.5 * (r[k] + r[k + 1]);
        let s1 = pi4 * rm * rm * rho[k];
        sig[k] = s1 * s1 * d / dm[k];
    }
    // The innermost cell: `D = 0` (`:456-463`).
    for (k, s) in sig.iter_mut().enumerate() {
        let dmbar = if k + 1 < nz {
            dm[k].min(dm[k + 1])
        } else {
            dm[k]
        };
        let lim = limit * dmbar / dt;
        if *s > lim {
            *s = lim;
        }
    }
    sig
}

/// MESA's `dm_bar` per face (`set_dm_bar`, `star_utils.f90:651-665`).
pub(crate) fn dm_bar(dm: &[f64]) -> Vec<f64> {
    let nz = dm.len();
    (0..nz)
        .map(|k| {
            if k == 0 {
                0.5 * dm[0]
            } else if k + 1 == nz {
                0.5 * dm[k - 1] + dm[k]
            } else {
                0.5 * (dm[k - 1] + dm[k])
            }
        })
        .collect()
}

/// One call's result.
#[derive(Debug, Clone)]
pub struct OmegaMix {
    /// `omega` per face after the call (rad s^-1).
    pub omega: Vec<f64>,
    /// `j_rot = i_rot omega` per face (cm^2 s^-1).
    pub j_rot: Vec<f64>,
    /// Substeps taken.
    pub substeps: usize,
    /// Total angular momentum after the call, `dot(dm_bar, j_rot)`
    /// (g cm^2 s^-1, MESA's `J_tot1`), for the caller's check against the
    /// state's total at entry with `angular_momentum_error_retry` and
    /// `angular_momentum_error_warn` (`:296-313`).
    pub angular_momentum: f64,
}

/// `do_solve_omega_mix(s, dt_total)` from `omega` (rad s^-1) per face, with
/// `i_rot` (cm^2) per face, `dm` (g) per cell and the coefficients of
/// [`sigmas`], all of one length.
///
/// # Errors
/// Inputs of different lengths or fewer than two cells, a non-finite
/// `omega` at the start or after a substep (MESA stops, `:118-132,
/// 268-281`), a tridiagonal solve that meets a zero pivot.
pub fn mix_omega(
    omega: &[f64],
    i_rot: &[f64],
    dm: &[f64],
    sig_omega: &[f64],
    sig_j: &[f64],
    dt_total: f64,
) -> Result<OmegaMix, String> {
    mix_omega_following(omega, i_rot, dm, sig_omega, sig_j, dt_total, None)
}

/// The coefficients `(sig_omega, sig_j)` formed again from the current
/// `omega` (rad s^-1, per face) after a substep of `dt` (s).
pub type Recalc<'a> =
    &'a mut dyn FnMut(&[f64], f64) -> Result<(Vec<f64>, Vec<f64>), String>;

/// [`mix_omega`], with the coefficients formed again from the current
/// `omega` before every substep after the first when `recalc` is given.
///
/// Departure from MESA (#2394): with `recalc`, the diffusion coefficients
/// follow `omega` within the call instead of holding the values of the
/// start of the step (MESA's default; its
/// `recalc_mixing_info_each_substep` forms the whole mixing information
/// again).
///
/// # Errors
/// As [`mix_omega`], and `recalc`'s errors or coefficients of another
/// length.
pub fn mix_omega_following(
    omega: &[f64],
    i_rot: &[f64],
    dm: &[f64],
    sig_omega: &[f64],
    sig_j: &[f64],
    dt_total: f64,
    recalc: Option<Recalc<'_>>,
) -> Result<OmegaMix, String> {
    mix_omega_with_torque(
        omega, i_rot, dm, sig_omega, sig_j, dt_total, None, recalc,
    )
}

/// [`mix_omega_following`], with optional per-face explicit specific torque
/// `extra_jdot` (`cm^2 s^-2`, surface first; MESA `solve_omega_mix.f90:
/// 512-514, 627-629`). When `extra_jdot` is `None`, arithmetic is
/// bit-for-bit identical to [`mix_omega_following`].
///
/// # Errors
/// As [`mix_omega_following`], or when `extra_jdot` has the wrong length or
/// contains a non-finite value.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn mix_omega_with_torque(
    omega: &[f64],
    i_rot: &[f64],
    dm: &[f64],
    sig_omega: &[f64],
    sig_j: &[f64],
    dt_total: f64,
    extra_jdot: Option<&[f64]>,
    recalc: Option<Recalc<'_>>,
) -> Result<OmegaMix, String> {
    mix_omega_with_torque_with_observer(
        omega, i_rot, dm, sig_omega, sig_j, dt_total, extra_jdot, recalc, None,
    )
}

/// [`mix_omega_with_torque`], optionally invoking `on_substep(dt_sub)` after
/// each converged substep so callers can accumulate substep-duration-weighted
/// diagnostics or mean diffusivities without modifying the solver.
///
/// # Errors
/// As [`mix_omega_with_torque`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn mix_omega_with_torque_with_observer(
    omega: &[f64],
    i_rot: &[f64],
    dm: &[f64],
    sig_omega: &[f64],
    sig_j: &[f64],
    dt_total: f64,
    extra_jdot: Option<&[f64]>,
    mut recalc: Option<Recalc<'_>>,
    mut on_substep: Option<&mut dyn FnMut(f64)>,
) -> Result<OmegaMix, String> {
    let nz = omega.len();
    for (what, n) in [
        ("i_rot", i_rot.len()),
        ("dm", dm.len()),
        ("sig_omega", sig_omega.len()),
        ("sig_j", sig_j.len()),
    ] {
        if n != nz {
            return Err(format!("omega mix: {n} {what} for {nz} omega"));
        }
    }
    if let Some(ej) = extra_jdot {
        if ej.len() != nz {
            return Err(format!(
                "omega mix: {} extra_jdot for {nz} omega",
                ej.len()
            ));
        }
        if let Some((k, v)) =
            ej.iter().enumerate().find(|(_, v)| !v.is_finite())
        {
            return Err(format!(
                "omega mix: non-finite extra_jdot({}) = {v}",
                k + 1
            ));
        }
    }
    if nz < 2 {
        return Err(format!("omega mix: {nz} faces"));
    }
    if let Some(k) = omega.iter().position(|w| !w.is_finite() || w.abs() > 1e50)
    {
        return Err(format!("omega mix: omega({}) = {}", k + 1, omega[k]));
    }
    let mut w = omega.to_vec();
    if dt_total <= 0.0 {
        let j_rot = w.iter().zip(i_rot).map(|(a, b)| a * b).collect();
        return Ok(OmegaMix {
            omega: w,
            j_rot,
            substeps: 0,
            angular_momentum: f64::NAN,
        });
    }
    let dmb = dm_bar(dm);
    let mut s_tot: Vec<f64> =
        sig_omega.iter().zip(sig_j).map(|(a, b)| a + b).collect();
    let mut sig_j_now = sig_j.to_vec();
    let mut dt_prev = 0.0_f64;
    let q = Dd::from_f64;
    let (total, mut time, mut used, mut iters) =
        (q(dt_total), Dd::ZERO, 0_usize, 0_usize);
    while total - time > q(1e-10) * total && used < MAX_SUBSTEPS {
        if used > 0 {
            if let Some(f) = recalc.as_mut() {
                let (so, sj) = f(&w, dt_prev)?;
                if so.len() != nz || sj.len() != nz {
                    return Err("omega mix: recalculated coefficients of \
                                another length"
                        .into());
                }
                s_tot = so.iter().zip(&sj).map(|(a, b)| a + b).collect();
                sig_j_now = sj;
            }
        }
        let sig_j = &sig_j_now[..];
        used += 1;
        let mut dt = q(0.5
            * min_mixing_timescale(&w, i_rot, &dmb, &s_tot, sig_j, extra_jdot));
        let remaining = total - time;
        dt = dt.max(q(1e-6) * remaining).min(q(dt_total / MIN_SUBSTEPS));
        if dt >= remaining {
            dt = remaining;
        } else {
            dt = dt.min(q(0.5) * remaining);
        }
        if used >= MAX_SUBSTEPS {
            dt = remaining;
        }
        let x0: Vec<Dd> = w.iter().map(|&v| q(v)).collect();
        let mut dx = vec![Dd::ZERO; nz];
        let mut converged = false;
        for _ in 0..MAX_ITERS_PER_SUBSTEP {
            if iters >= MAX_ITERS_TOTAL {
                return Err("omega mix: no convergence in the allowed \
                            number of iterations (retry)"
                    .into());
            }
            iters += 1;
            let del = correction(
                &w, &dx, i_rot, &dmb, &s_tot, sig_j, extra_jdot, dt,
            )?;
            // Matches MESA `solve_omega_mix.f90:233-238`: update k=2..nz and
            // set `omega(1) = omega(2)` unconditionally, even with
            // `extra_jdot`.
            for k in 1..nz {
                dx[k] += del[k];
                w[k] = (x0[k] + dx[k]).to_f64();
            }
            w[0] = w[1];
            let max_del = del.iter().fold(Dd::ZERO, |m, d| m.max(d.abs()));
            let mut sum_del = Dd::ZERO;
            for d in &del {
                sum_del += d.abs();
            }
            // nz is far below 2^52, so the conversion is exact.
            #[allow(clippy::cast_precision_loss)]
            let avg_del = sum_del / q(nz as f64);
            if max_del <= q(TOL_CORRECTION_MAX)
                && avg_del <= q(TOL_CORRECTION_NORM)
            {
                converged = true;
                break;
            }
        }
        if !converged {
            return Err("omega mix: num_iters == max_iters_per_substep \
                        (retry)"
                .into());
        }
        if let Some(k) = w.iter().position(|v| !v.is_finite() || v.abs() > 1e50)
        {
            return Err(format!("omega mix: omega({}) = {}", k + 1, w[k]));
        }
        time += dt;
        dt_prev = dt.to_f64();
        if let Some(obs) = on_substep.as_mut() {
            obs(dt_prev);
        }
    }
    let j_rot: Vec<f64> = w.iter().zip(i_rot).map(|(a, b)| a * b).collect();
    let angular_momentum = dmb.iter().zip(&j_rot).map(|(a, b)| a * b).sum();
    Ok(OmegaMix {
        omega: w,
        j_rot,
        substeps: used,
        angular_momentum,
    })
}

/// MESA's limits on the Newton iterations and its tolerances on the
/// corrections (`:58-63`).
const MAX_ITERS_PER_SUBSTEP: usize = 4;
const MAX_ITERS_TOTAL: usize = 40;
const TOL_CORRECTION_MAX: f64 = 1e-4;
const TOL_CORRECTION_NORM: f64 = 1e-7;

/// The second differences of face `k`, `(d2omega, d2irot,
/// d d2/d omega_{k-1}, d d2/d omega_k, d d2/d omega_{k+1})`
/// (`create_matrix_and_rhs`, `:545-628`).
fn second_differences(
    w: &[f64],
    i_rot: &[f64],
    s_tot: &[f64],
    sig_j: &[f64],
    k: usize,
) -> (f64, f64, f64, f64, f64) {
    let nz = w.len();
    let (mut c00, mut del00, mut ci00, mut dci00, mut deli00) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    if k + 1 < nz {
        c00 = s_tot[k] * (0.5 * (i_rot[k] + i_rot[k + 1]));
        del00 = w[k] - w[k + 1];
        ci00 = sig_j[k] * (0.5 * (w[k] + w[k + 1]));
        dci00 = 0.5 * sig_j[k];
        deli00 = i_rot[k] - i_rot[k + 1];
    }
    let (mut cm1, mut delm1, mut cim1, mut dcim1, mut delim1) =
        (0.0, 0.0, 0.0, 0.0, 0.0);
    if k > 0 {
        cm1 = s_tot[k - 1] * (0.5 * (i_rot[k - 1] + i_rot[k]));
        delm1 = w[k - 1] - w[k];
        cim1 = sig_j[k - 1] * (0.5 * (w[k - 1] + w[k]));
        dcim1 = 0.5 * sig_j[k - 1];
        delim1 = i_rot[k - 1] - i_rot[k];
    }
    let (d2w, d2i) = if k == 0 {
        (-c00 * del00, -ci00 * deli00)
    } else if k + 1 == nz {
        (cm1 * delm1, cim1 * delim1)
    } else {
        (cm1 * delm1 - c00 * del00, cim1 * delim1 - ci00 * deli00)
    };
    let d_00 = -(cm1 + c00) + (dcim1 * delim1 - dci00 * deli00);
    let d_m1 = cm1 + dcim1 * delim1;
    let d_p1 = c00 - dci00 * deli00;
    (d2w, d2i, d_m1, d_00, d_p1)
}

/// [`second_differences`] in double-double, where MESA's
/// `create_matrix_and_rhs` works in `real(qp)` (`:523-535`); `omega`,
/// `i_rot` and the summed coefficient `s_tot` are `real(dp)` there too.
fn second_differences_dd(
    w: &[f64],
    i_rot: &[f64],
    s_tot: &[f64],
    sig_j: &[f64],
    k: usize,
) -> (Dd, Dd, Dd, Dd, Dd) {
    let nz = w.len();
    let half = Dd::from_f64(0.5);
    let q = Dd::from_f64;
    let z = Dd::ZERO;
    let (om, ir) = (q(w[k]), q(i_rot[k]));
    let (mut c00, mut del00, mut ci00, mut dci00, mut deli00) = (z, z, z, z, z);
    if k + 1 < nz {
        c00 = q(s_tot[k]) * (half * (ir + q(i_rot[k + 1])));
        del00 = om - q(w[k + 1]);
        ci00 = q(sig_j[k]) * (half * (om + q(w[k + 1])));
        dci00 = half * q(sig_j[k]);
        deli00 = ir - q(i_rot[k + 1]);
    }
    let (mut cm1, mut delm1, mut cim1, mut dcim1, mut delim1) = (z, z, z, z, z);
    if k > 0 {
        cm1 = q(s_tot[k - 1]) * (half * (q(i_rot[k - 1]) + ir));
        delm1 = q(w[k - 1]) - om;
        cim1 = q(sig_j[k - 1]) * (half * (q(w[k - 1]) + om));
        dcim1 = half * q(sig_j[k - 1]);
        delim1 = q(i_rot[k - 1]) - ir;
    }
    let (d2w, d2i) = if k == 0 {
        (-(c00 * del00), -(ci00 * deli00))
    } else if k + 1 == nz {
        (cm1 * delm1, cim1 * delim1)
    } else {
        (cm1 * delm1 - c00 * del00, cim1 * delim1 - ci00 * deli00)
    };
    let d_00 = -(cm1 + c00) + (dcim1 * delim1 - dci00 * deli00);
    let d_m1 = cm1 + dcim1 * delim1;
    let d_p1 = c00 - dci00 * deli00;
    (d2w, d2i, d_m1, d_00, d_p1)
}

/// One Newton correction of a substep `dt`: `J del = -residual` with
/// `residual = dX - dt (d2omega + d2irot) / (dm_bar i_rot)` (`:614-628`),
/// formed and solved in double-double as MESA does in `real(qp)`.
#[allow(clippy::too_many_arguments)]
fn correction(
    w: &[f64],
    dx: &[Dd],
    i_rot: &[f64],
    dmb: &[f64],
    s_tot: &[f64],
    sig_j: &[f64],
    extra_jdot: Option<&[f64]>,
    dt: Dd,
) -> Result<Vec<Dd>, String> {
    let nz = w.len();
    let z = Dd::ZERO;
    let (mut lo, mut di, mut up, mut rhs) =
        (vec![z; nz], vec![z; nz], vec![z; nz], vec![z; nz]);
    for k in 0..nz {
        let (d2w, d2i, d_m1, d_00, d_p1) =
            second_differences_dd(w, i_rot, s_tot, sig_j, k);
        let (db, ir) = (Dd::from_f64(dmb[k]), Dd::from_f64(i_rot[k]));
        let flux_term = (d2w + d2i) / db;
        let torque_term = match extra_jdot {
            Some(ej) => flux_term + Dd::from_f64(ej[k]),
            None => flux_term,
        };
        rhs[k] = -dx[k] + dt * (torque_term / ir);
        let f = dt / (db * ir);
        di[k] = Dd::ONE - d_00 * f;
        if k + 1 < nz {
            up[k] = -(d_p1 * f);
        }
        if k > 0 {
            lo[k] = -(d_m1 * f);
        }
    }
    thomas(&lo, &di, &up, &rhs)
}

/// `min_mixing_timescale` (`:441-520`), including `extra_jdot` when given.
fn min_mixing_timescale(
    w: &[f64],
    i_rot: &[f64],
    dmb: &[f64],
    s_tot: &[f64],
    sig_j: &[f64],
    extra_jdot: Option<&[f64]>,
) -> f64 {
    let mut dt = 1e99_f64;
    for k in 0..w.len() {
        let (d2w, d2i, ..) = second_differences(w, i_rot, s_tot, sig_j, k);
        let ej = extra_jdot.map_or(0.0, |e| e[k]);
        let dt00 = w[k].abs().max(1e-12) * i_rot[k]
            / ((d2w + d2i) / dmb[k] + ej).abs().max(1e-50);
        if dt00 < dt {
            dt = dt00;
        }
    }
    dt
}

/// The tridiagonal solve (Thomas, MESA's `solve_tridiag`, `:398-433`):
/// row `k` reads `lo[k] x[k-1] + di[k] x[k] + up[k] x[k+1] = rhs[k]`.
/// A zero pivot is marked `(retry)` (`solve_omega_mix.f90:219-224`).
fn thomas(
    lo: &[Dd],
    di: &[Dd],
    up: &[Dd],
    rhs: &[Dd],
) -> Result<Vec<Dd>, String> {
    let n = di.len();
    let mut bp = vec![Dd::ZERO; n];
    let mut vp = vec![Dd::ZERO; n];
    bp[0] = di[0];
    vp[0] = rhs[0];
    for i in 1..n {
        if bp[i - 1].hi == 0.0 {
            return Err(format!("omega mix: zero pivot at face {i} (retry)"));
        }
        let m = lo[i] / bp[i - 1];
        bp[i] = di[i] - m * up[i - 1];
        vp[i] = rhs[i] - m * vp[i - 1];
    }
    if bp[n - 1].hi == 0.0 {
        return Err(format!("omega mix: zero pivot at face {n} (retry)"));
    }
    let mut x = vec![Dd::ZERO; n];
    x[n - 1] = vp[n - 1] / bp[n - 1];
    for i in (0..n - 1).rev() {
        x[i] = (vp[i] - up[i] * x[i + 1]) / bp[i];
    }
    Ok(x)
}

#[cfg(test)]
mod tests {
    use super::{mix_omega, mix_omega_following};

    #[test]
    #[allow(clippy::cast_precision_loss)] // small face counts
    fn uniform_rotation_stays_uniform_bit_for_bit_and_a_step_profile_smooths() {
        let nz = 50;
        let dm: Vec<f64> =
            (0..nz).map(|k| 1e30 * (1.0 + 0.1 * k as f64)).collect();
        let i_rot: Vec<f64> =
            (0..nz).map(|k| 1e20 / (1.0 + k as f64)).collect();
        // dt sig i_rot / (i_rot dm_bar) about 1e2: a mildly stiff solve.
        let sig = vec![1e19; nz];
        let sj = vec![0.0; nz];
        // With am_sig_j = 0 every difference is zero, so is every
        // correction (MESA's `:183-283`).
        let flat = vec![1e-5; nz];
        let out = mix_omega(&flat, &i_rot, &dm, &sig, &sj, 1e13).unwrap();
        assert!(out.omega.iter().all(|w| w.to_bits() == 1e-5_f64.to_bits()));
        let step: Vec<f64> = (0..nz)
            .map(|k| if k < nz / 2 { 1e-5 } else { 3e-5 })
            .collect();
        let out = mix_omega(&step, &i_rot, &dm, &sig, &sj, 1e13).unwrap();
        assert!(out.substeps >= 4);
        assert!(out.omega[nz / 2] < 3e-5 && out.omega[nz / 2 - 1] > 1e-5);
        assert!(out.omega.windows(2).all(|p| p[0] <= p[1]));
        assert_eq!(out.omega[0].to_bits(), out.omega[1].to_bits());
    }
    #[test]
    fn following_coefficients_that_do_not_change_give_the_held_result_bit_for_bit(
    ) {
        let nz = 50;
        let dm: Vec<f64> =
            (0..nz).map(|k| 1e30 * (1.0 + 0.1 * k as f64)).collect();
        let i_rot: Vec<f64> =
            (0..nz).map(|k| 1e20 / (1.0 + k as f64)).collect();
        let sig = vec![1e19; nz];
        let sj = vec![1e17; nz];
        let step: Vec<f64> = (0..nz)
            .map(|k| if k < nz / 2 { 1e-5 } else { 3e-5 })
            .collect();
        let held = mix_omega(&step, &i_rot, &dm, &sig, &sj, 1e13).unwrap();
        let mut calls = 0;
        let mut same = |_: &[f64], _: f64| {
            calls += 1;
            Ok((sig.clone(), sj.clone()))
        };
        let followed = mix_omega_following(
            &step,
            &i_rot,
            &dm,
            &sig,
            &sj,
            1e13,
            Some(&mut same),
        )
        .unwrap();
        assert_eq!(calls, held.substeps - 1);
        let bits =
            |v: &[f64]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&held.omega), bits(&followed.omega));
    }

    #[test]
    fn coefficients_that_follow_omega_change_the_result_and_keep_the_total() {
        let nz = 50;
        let dm: Vec<f64> = vec![1e30; nz];
        let i_rot: Vec<f64> = vec![1e20; nz];
        let step: Vec<f64> = (0..nz)
            .map(|k| if k < nz / 2 { 1e-5 } else { 3e-5 })
            .collect();
        // The surface cell carries none, so the surface tie (`omega(1) =
        // omega(2)`) moves no angular momentum.
        let mut sig = vec![1e19; nz];
        sig[0] = 0.0;
        sig[nz - 1] = 0.0;
        let sj = vec![0.0; nz];
        // A coefficient that switches off once the jump has spread.
        let mut off = |w: &[f64], _: f64| {
            let s = (0..w.len())
                .map(|k| {
                    if k > 0
                        && k + 2 < w.len()
                        && (w[k + 1] - w[k]).abs() > 1e-6
                    {
                        1e19
                    } else {
                        0.0
                    }
                })
                .collect();
            Ok((s, vec![0.0; w.len()]))
        };
        let held = mix_omega(&step, &i_rot, &dm, &sig, &sj, 1e13).unwrap();
        let followed = mix_omega_following(
            &step,
            &i_rot,
            &dm,
            &sig,
            &sj,
            1e13,
            Some(&mut off),
        )
        .unwrap();
        assert_ne!(held.omega, followed.omega);
        let j0: f64 = super::dm_bar(&dm)
            .iter()
            .zip(&step)
            .zip(&i_rot)
            .map(|((a, b), c)| a * b * c)
            .sum();
        let rel = (followed.angular_momentum - j0).abs() / j0;
        assert!(rel < 1e-14, "{rel}");
    }

    #[test]
    fn explicit_torque_without_viscosity_matches_exact_j_dot_dt() {
        let nz = 8;
        let dm = vec![1e30; nz];
        let i_rot = vec![1e20; nz];
        let omega = vec![1e-5; nz];
        let sig = vec![0.0; nz];
        let sj = vec![0.0; nz];
        let dt_total = 1e6;
        let mut extra = vec![2e10; nz];
        // Face 0 obeys MESA's `omega(1) = omega(2)` boundary condition
        // (`solve_omega_mix.f90:233-243`); `dx(1)` is never updated, so a
        // nonzero `extra[0]` on a tiny 8-face mesh keeps `avg_del` above
        // `TOL_CORRECTION_NORM`.
        extra[0] = 0.0;
        let none_out = super::mix_omega_with_torque(
            &omega, &i_rot, &dm, &sig, &sj, dt_total, None, None,
        )
        .unwrap();
        let plain = super::mix_omega_following(
            &omega, &i_rot, &dm, &sig, &sj, dt_total, None,
        )
        .unwrap();
        assert_eq!(none_out.omega, plain.omega);
        assert_eq!(none_out.j_rot, plain.j_rot);

        let out = super::mix_omega_with_torque(
            &omega,
            &i_rot,
            &dm,
            &sig,
            &sj,
            dt_total,
            Some(&extra),
            None,
        )
        .unwrap();
        assert_eq!(out.omega[0].to_bits(), out.omega[1].to_bits());
        for k in 1..nz {
            let expected = omega[k] * i_rot[k] + extra[k] * dt_total;
            let rel = (out.j_rot[k] - expected).abs() / expected;
            assert!(rel < 1e-14, "face {k}: rel={rel:e}");
        }
        assert!(super::mix_omega_with_torque(
            &omega,
            &i_rot,
            &dm,
            &sig,
            &sj,
            dt_total,
            Some(&[0.0; 3]),
            None,
        )
        .is_err());
    }

    #[test]
    fn thomas_zero_pivots_mark_retry_and_bad_inputs_do_not() {
        // Exact power-of-two arithmetic (`dt = 1`): `bp[0] == 0` hits the loop
        // zero-pivot check at face 1 (`solve_omega_mix.f90:219-224`).
        let e1 = mix_omega(
            &[2.0, 3.0],
            &[1.0, 1.0],
            &[2.0, 2.0],
            &[-1.0, 0.0],
            &[0.0, 0.0],
            4.0,
        )
        .expect_err("interior zero pivot must fail");
        assert!(
            e1.contains("zero pivot at face 1") && e1.contains("(retry)"),
            "{e1}"
        );

        // Exact power-of-two arithmetic (`dmb = [1, 2, 2]`, `dt = 1`,
        // `bp = [1, 0.5, 0]`): hits the final-face zero-pivot check at face 3.
        let e3 = mix_omega(
            &[1.0, 2.0, 3.0],
            &[1.0, 1.0, 1.0],
            &[2.0, 2.0, 1.0],
            &[0.0, -1.0, 0.0],
            &[0.0, 0.0, 0.0],
            4.0,
        )
        .expect_err("final-face zero pivot must fail");
        assert!(
            e3.contains("zero pivot at face 3") && e3.contains("(retry)"),
            "{e3}"
        );

        let e_len = mix_omega(
            &[1.0, 2.0],
            &[1.0],
            &[2.0, 2.0],
            &[0.0; 2],
            &[0.0; 2],
            4.0,
        )
        .expect_err("length mismatch must fail");
        assert!(!e_len.contains("(retry)"), "{e_len}");
    }
}
