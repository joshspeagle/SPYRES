// SPDX-License-Identifier: GPL-3.0-or-later
//! The angular-momentum transport of a step (`#2225`, rotation wiring):
//! MESA's two calls of `do_solve_omega_mix`, the first over half the step
//! before the structure solve when `premix_omega` is on
//! (`star/private/evolve.f90:648-654`), the second after it over the
//! rest (`do_mix_omega`, `star/private/struct_burn_mix.f90:228-249`),
//! each with the conservation check that retries the step
//! (`star/private/solve_omega_mix.f90:296-313`).
//!
//! Each call forms `i_rot` and `omega = j_rot / i_rot` on the state's
//! radii (`set_i_rot`, `set_omega`, `:71-72`), the coefficients
//! ([`crate::omega_mix::sigmas`]) from the viscosities of the try's
//! mixing information ([`crate::rotation_hook::RotationProducts`]), and
//! diffuses `omega` ([`crate::omega_mix::mix_omega`]).

use spyres_next_engine::error::{EngineError, SolveError};
use spyres_next_engine::state::State;
use spyres_next_num::MathPolicy;

use crate::hooks::{check_other_torque, OtherTorqueRule, OtherTorqueView};
use crate::omega_mix::{dm_bar, mix_omega_with_torque_with_observer, sigmas};
use crate::rotation::{
    enclosed_masses, total_angular_momentum, RotationInfo, StructureRotation,
};
use crate::rotation_follow::FollowKit;
use crate::rotation_hook::RotationProducts;

/// MESA's `am_sig_term_limit` default (`controls.defaults:11840`); the
/// setting is not read, so a case that sets it is refused with the other
/// unknown controls.
pub const AM_SIG_TERM_LIMIT: f64 = 1e13;

/// The conservation limits of a call (`angular_momentum_error_warn`,
/// `angular_momentum_error_retry`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct JLimits {
    /// Relative change above which MESA prints a warning.
    pub warn: f64,
    /// Relative change above which the step is retried.
    pub retry: f64,
}

/// One call's totals `(J_tot0, J_tot1)` (g cm^2 s^-1).
pub type JTotals = (f64, f64);

/// `do_solve_omega_mix(s, dt_total)` on `state`: `j_rot` replaced by its
/// diffused value, the totals before and after returned. `dt_total <= 0`
/// leaves `j_rot` as it is (MESA returns after `set_omega`, `:74`).
///
/// # Errors
/// No `j_rot`, products of other lengths, or the kernels' errors.
pub fn solve_omega_mix<P: MathPolicy>(
    state: &mut State,
    rot: &StructureRotation,
    p: &RotationProducts,
    dt_total: f64,
) -> Result<JTotals, String> {
    solve_omega_mix_following::<P>(state, rot, p, dt_total, None).map(|o| o.0)
}

/// `D_ST` and `nu_ST` (cm^2 s^-1, per face) of the last substep.
pub type StEnd = (Vec<f64>, Vec<f64>);

/// Substep-duration-weighted mean `(d_mix, d_mix_rotation)` (`cm^2 s^-1`, per
/// face) accumulated during `omega_first_half` when `STAR_SPECIES_D=follow`.
pub type MeanSpeciesD = (Vec<f64>, Vec<f64>);

/// Photospheric surface-average rotation inputs supplied to `other_torque`
/// (`set_surf_avg_rotation_info`, `hydro_rotation.f90:588-739`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct TorqueSurface {
    /// `omega_avg_surf` (`rad s^-1`).
    pub omega_avg_surf: f64,
    /// `v_rot_avg_surf` (`cm s^-1`).
    pub v_rot_avg_surf: f64,
    /// Photospheric radius `r_phot` (`cm`).
    pub r_phot_cm: f64,
}

/// [`solve_omega_mix`], with the coefficients following `omega` within the
/// call when `follow` is given ([`crate::rotation_follow`], `#2394`); then
/// also the last substep's `D_ST` and `nu_ST`.
///
/// # Errors
/// As [`solve_omega_mix`], and the coefficients' errors.
pub fn solve_omega_mix_following<P: MathPolicy>(
    state: &mut State,
    rot: &StructureRotation,
    p: &RotationProducts,
    dt_total: f64,
    follow: Option<&FollowKit>,
) -> Result<(JTotals, Option<StEnd>), String> {
    solve_omega_mix_with_torque::<P>(
        state, rot, p, dt_total, follow, None, 0.0, None,
    )
}

/// [`solve_omega_mix_following`], with optional explicit `other_torque` hook
/// (`solve_omega_mix.f90:82-89`). When `torque` is `None`, behavior is
/// bit-for-bit identical to [`solve_omega_mix_following`].
///
/// # Errors
/// As [`solve_omega_mix_following`], and any error from `torque`.
#[allow(clippy::too_many_arguments)]
pub fn solve_omega_mix_with_torque<P: MathPolicy>(
    state: &mut State,
    rot: &StructureRotation,
    p: &RotationProducts,
    dt_total: f64,
    follow: Option<&FollowKit>,
    torque: Option<&OtherTorqueRule>,
    mstar_dot: f64,
    surf: Option<TorqueSurface>,
) -> Result<(JTotals, Option<StEnd>), String> {
    let (totals, end, _) = solve_omega_mix_with_torque_and_species::<P>(
        state, rot, p, dt_total, follow, torque, mstar_dot, surf, false,
    )?;
    Ok((totals, end))
}

/// [`solve_omega_mix_with_torque`], optionally accumulating the
/// substep-duration-weighted mean `(d_mix, d_mix_rotation)` when
/// `record_species_d` is `true` and `follow` is `Some`. Returns `None` if no
/// face changed across substeps so callers stay bit-identical.
///
/// # Errors
/// As [`solve_omega_mix_with_torque`].
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn solve_omega_mix_with_torque_and_species<P: MathPolicy>(
    state: &mut State,
    rot: &StructureRotation,
    p: &RotationProducts,
    dt_total: f64,
    follow: Option<&FollowKit>,
    torque: Option<&OtherTorqueRule>,
    mstar_dot: f64,
    surf: Option<TorqueSurface>,
    record_species_d: bool,
) -> Result<(JTotals, Option<StEnd>, Option<MeanSpeciesD>), String> {
    let nz = state.n_zones();
    let j_rot = state
        .j_rot
        .as_deref()
        .ok_or_else(|| "omega mix: the state carries no j_rot".to_owned())?;
    if p.am_nu_j.len() != nz || p.am_nu_omega.len() != nz {
        return Err(format!(
            "omega mix: viscosities of {} faces for {nz}",
            p.am_nu_j.len()
        ));
    }
    let j0 = total_angular_momentum(state);
    if dt_total <= 0.0 {
        return Ok(((j0, j0), None, None));
    }
    let r: Vec<f64> = state.ln_r.iter().map(|v| P::exp(*v)).collect();
    let rho: Vec<f64> = state.ln_rho.iter().map(|v| P::exp(*v)).collect();
    let info = RotationInfo::form::<P>(
        &r,
        &enclosed_masses(state),
        j_rot,
        crate::consts::G,
        &rot.controls,
    );
    let extra_jdot = if let Some(rule) = torque {
        let dmb = dm_bar(&state.dm);
        let s = surf.unwrap_or(TorqueSurface {
            omega_avg_surf: info.omega[0],
            v_rot_avg_surf: info.omega[0] * r[0],
            r_phot_cm: r[0],
        });
        let view = OtherTorqueView {
            state,
            omega: &info.omega,
            i_rot: &info.i_rot,
            j_rot,
            dm_bar: &dmb,
            dt_total,
            mstar_dot,
            omega_avg_surf: s.omega_avg_surf,
            v_rot_avg_surf: s.v_rot_avg_surf,
            r_phot_cm: s.r_phot_cm,
        };
        Some(check_other_torque(rule, &view)?)
    } else {
        None
    };
    let (sig_omega, sig_j) = sigmas(
        &r,
        &rho,
        &state.dm,
        &p.am_nu_j,
        &p.am_nu_omega,
        dt_total,
        AM_SIG_TERM_LIMIT,
    )?;
    let mut st_now: StEnd = (p.d_st.clone(), p.nu_st.clone());
    let track_d = record_species_d
        && follow.is_some()
        && p.d_mix.len() == nz
        && p.d_mix_rotation.len() == nz;
    let cur_d_mix = std::cell::RefCell::new(if track_d {
        p.d_mix.clone()
    } else {
        Vec::new()
    });
    let cur_d_rot = std::cell::RefCell::new(if track_d {
        p.d_mix_rotation.clone()
    } else {
        Vec::new()
    });
    let mut acc_mix = if track_d {
        vec![0.0_f64; nz]
    } else {
        Vec::new()
    };
    let mut acc_rot = if track_d {
        vec![0.0_f64; nz]
    } else {
        Vec::new()
    };
    let mut chg_mix = if track_d { vec![false; nz] } else { Vec::new() };
    let mut chg_rot = if track_d { vec![false; nz] } else { Vec::new() };
    let track_d_diag = track_d && crate::diag::enabled();
    let mut d_min = if track_d_diag {
        p.d_mix.clone()
    } else {
        Vec::new()
    };
    let mut d_max = if track_d_diag {
        p.d_mix.clone()
    } else {
        Vec::new()
    };
    let mut time_sum = 0.0_f64;
    let out = if let Some(kit) = follow {
        let mut recalc = |w: &[f64], dt: f64| {
            let c = kit.coeffs(w, dt, (&st_now.0, &st_now.1))?;
            let sg = sigmas(
                &r,
                &rho,
                &state.dm,
                &c.am_nu_j,
                &c.am_nu_omega,
                dt_total,
                AM_SIG_TERM_LIMIT,
            )?;
            if track_d {
                cur_d_mix.borrow_mut().clone_from(&c.d_mix);
                cur_d_rot.borrow_mut().clone_from(&c.d_mix_rotation);
            }
            st_now = (c.d_st, c.nu_st);
            Ok(sg)
        };
        let mut obs = |dt_sub: f64| {
            if !track_d {
                return;
            }
            time_sum += dt_sub;
            let cm = cur_d_mix.borrow();
            let cr = cur_d_rot.borrow();
            for k in 0..nz {
                if cm[k].to_bits() != p.d_mix[k].to_bits() {
                    chg_mix[k] = true;
                    acc_mix[k] += dt_sub * (cm[k] - p.d_mix[k]);
                }
                if cr[k].to_bits() != p.d_mix_rotation[k].to_bits() {
                    chg_rot[k] = true;
                    acc_rot[k] += dt_sub * (cr[k] - p.d_mix_rotation[k]);
                }
                if track_d_diag {
                    d_min[k] = d_min[k].min(cm[k]);
                    d_max[k] = d_max[k].max(cm[k]);
                }
            }
        };
        mix_omega_with_torque_with_observer(
            &info.omega,
            &info.i_rot,
            &state.dm,
            &sig_omega,
            &sig_j,
            dt_total,
            extra_jdot.as_deref(),
            Some(&mut recalc),
            if track_d { Some(&mut obs) } else { None },
        )?
    } else {
        mix_omega_with_torque_with_observer(
            &info.omega,
            &info.i_rot,
            &state.dm,
            &sig_omega,
            &sig_j,
            dt_total,
            extra_jdot.as_deref(),
            None,
            None,
        )?
    };
    state.j_rot = Some(out.j_rot);
    let end = follow.map(|_| st_now);
    let mean_d = if track_d
        && time_sum > 0.0
        && (chg_mix.iter().any(|&b| b) || chg_rot.iter().any(|&b| b))
    {
        let mm: Vec<f64> = (0..nz)
            .map(|k| {
                if chg_mix[k] {
                    (p.d_mix[k] + acc_mix[k] / time_sum).max(0.0)
                } else {
                    p.d_mix[k]
                }
            })
            .collect();
        let mr: Vec<f64> = (0..nz)
            .map(|k| {
                if chg_rot[k] {
                    (p.d_mix_rotation[k] + acc_rot[k] / time_sum).max(0.0)
                } else {
                    p.d_mix_rotation[k]
                }
            })
            .collect();
        Some((mm, mr))
    } else {
        None
    };
    if track_d_diag && time_sum > 0.0 {
        if let Some(he4) = crate::diag::he4_index() {
            const D_FLOOR: f64 = 1e-10;
            let x_he = state.x.species(he4);
            let mut j_he = vec![0.0_f64; nz];
            let mut j_max = 0.0_f64;
            for k in 1..nz {
                let d_m = if chg_mix[k] {
                    (p.d_mix[k] + acc_mix[k] / time_sum).max(0.0)
                } else {
                    p.d_mix[k]
                };
                let area_rho = crate::consts::FOUR_PI * r[k] * r[k] * rho[k];
                let dm_face = 0.5 * (state.dm[k - 1] + state.dm[k]);
                if dm_face > 0.0 {
                    let j = area_rho
                        * area_rho
                        * d_m
                        * (x_he[k] - x_he[k - 1]).abs()
                        / dm_face;
                    j_he[k] = j;
                    if j > j_max {
                        j_max = j;
                    }
                }
            }
            let (mut best_w, mut best_unw, mut best_k) = (0.0_f64, 0.0_f64, 0);
            if j_max > 0.0 {
                for (k, &j) in j_he.iter().enumerate().skip(1) {
                    let hi = d_max[k].max(D_FLOOR);
                    let lo = d_min[k].max(D_FLOOR);
                    let unw = spyres_math::log(hi / lo).abs();
                    let weighted = (j / j_max) * unw;
                    if weighted > best_w {
                        best_w = weighted;
                        best_unw = unw;
                        best_k = k;
                    }
                }
            }
            crate::diag::set(
                "follow_dlnD_he_w",
                format!("{best_w:.3e} (unw={best_unw:.3e} face={best_k})"),
            );
        }
    }
    Ok(((j0, total_angular_momentum(state)), end, mean_d))
}

/// MESA's conservation check on a call's totals (`:296-313`): a relative
/// change above `retry` retries the step, as a recoverable failure; above
/// `warn`, the change is noted in the diagnostics.
///
/// Departure from MESA (#2225): a change that is not a number (a NaN
/// total) retries; MESA's `abs(J_tot0 - J_tot1) > retry*abs(J_tot0)` is
/// false for it and lets the step go on.
///
/// # Errors
/// The retry, as [`SolveError::Diverged`] with the change in the
/// diagnostics (`omega_mix`).
pub fn check_j((j0, j1): JTotals, lim: JLimits) -> Result<(), EngineError> {
    let change = (j0 - j1).abs();
    // Anything not at or below the limit retries, a NaN included (MESA's
    // `>` test lets a NaN through).
    let within_retry = change <= lim.retry * j0.abs();
    if !within_retry {
        crate::diag::set(
            "omega_mix",
            format!(
                "retry: failed to conserve angular momentum in mixing, \
                 relative change {:e}",
                change / j0.abs()
            ),
        );
        return Err(EngineError::Solve(SolveError::Diverged {
            iteration: 0,
            detail: None,
        }));
    }
    if change > lim.warn * j0.abs() {
        crate::diag::set(
            "omega_mix",
            format!(
                "angular momentum error larger than \
                 angular_momentum_error_warn: {:e}",
                change / j0.abs()
            ),
        );
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::{check_j, JLimits};

    const LIM: JLimits = JLimits {
        warn: 5e-6,
        retry: 1e-6,
    };

    #[test]
    fn a_change_at_or_below_the_limit_passes_and_above_it_retries() {
        assert!(check_j((1.0, 1.0), LIM).is_ok());
        assert!(check_j((1.0, 1.0 + 1e-6), LIM).is_ok());
        assert!(check_j((1.0, 1.0 + 2e-6), LIM).is_err());
    }

    #[test]
    fn a_total_that_is_not_a_number_retries() {
        for totals in [
            (f64::NAN, 1.0),
            (1.0, f64::NAN),
            (f64::NAN, f64::NAN),
            (f64::INFINITY, f64::INFINITY),
        ] {
            assert!(check_j(totals, LIM).is_err(), "{totals:?} passed");
        }
    }
}
