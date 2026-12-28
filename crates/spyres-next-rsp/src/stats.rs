// SPDX-License-Identifier: GPL-3.0-or-later
//! Energy integrals, conservation error tracking, photospheric `Teff`, and
//! pulsation cycle period/growth/amplitude detection (`rsp.f90:765-1028`,
//! `rsp_step.f90:537-630`, `evolve/support.rs:679-890`, `#2407`).

use spyres_const::{BOLTZ_SIGMA, PI};
use spyres_math::{f_max_mesa, Quad};

use crate::envelope::{DerivedConsts, EnvelopeError};
use crate::params::RspParams;
use crate::state::RspState;

const MIN_MAX_R_FOR_PERIODS: f64 = 0.0;
const MIN_PERIOD_DIV_PERIODLIN: f64 = 0.5;
const MIN_DELTAR_FOR_PERIODS: f64 = 0.0;

/// Evaluates thermal, turbulent, kinetic, gravitational, and radiated energy
/// integrals on `state` (`calculate_energies` in
/// `star/private/rsp_step.f90:537-577`), returning `total_radiation` (`erg`).
pub fn calculate_energies(
    state: &mut RspState,
    params: &RspParams,
    dc: &DerivedConsts,
    w: &[f64],
) -> f64 {
    let nz = state.nz;
    let mut egrv = 0.0_f64;
    let mut ethe = 0.0_f64;
    let mut ekin = 0.0_f64;
    let mut econ = 0.0_f64;
    let q_half = Quad::from_f64(0.5);

    for k0 in 0..nz {
        let dm = state.dm[k0];
        ethe += (state.egas[k0] + state.erad[k0]) * dm;
        econ += spyres_math::pow2(w[k0]) * dm;

        let (v0, v1) = if k0 + 1 < nz {
            (state.v[k0], state.v[k0 + 1])
        } else {
            (state.v[k0], state.v_center)
        };
        let (q0, q1) = (Quad::from_f64(v0), Quad::from_f64(v1));
        ekin += (q_half * q_half * (q0 * q0 + q1 * q1)).to_f64() * dm;

        let (m1, r1) = if k0 + 1 < nz {
            (state.m[k0 + 1], state.r[k0 + 1])
        } else {
            (state.m_center, state.r_center)
        };
        let gp1 = if r1 <= 0.0 {
            Quad::ZERO
        } else {
            -(Quad::from_f64(dc.g) * Quad::from_f64(m1) / Quad::from_f64(r1))
        };
        let g00 = -(Quad::from_f64(dc.g) * Quad::from_f64(state.m[k0])
            / Quad::from_f64(state.r[k0]));
        egrv += (q_half * (gp1 + g00)).to_f64() * dm;
    }

    let wtr = params.turb.wtr;
    let wtr1 = 1.0 - wtr;
    let total_radiation = state.dt
        * (state.l_center - (wtr * state.lum[0] + wtr1 * state.lum_start[0]));

    state.ethe = ethe;
    state.econ = econ;
    state.ekin = ekin;
    state.egrv = egrv;
    state.etot = ethe + ekin + econ + egrv;
    if ekin > state.ekmax {
        state.ekmax = ekin;
    }
    if ekin < state.ekmin {
        state.ekmin = ekin;
    }
    total_radiation
}

/// Updates single-step (`rel_e_err`) and cumulative (`rel_run_e_err`) energy
/// conservation errors (`evolve/support.rs:679-890`).
pub fn update_energy_conservation(state: &mut RspState, total_radiation: f64) {
    let e_end = state.etot;
    if state.just_set_velocities {
        state.total_energy_old = e_end;
        state.cumulative_energy_error = 0.0;
        state.rel_e_err = 0.0;
        state.rel_run_e_err = 0.0;
        return;
    }
    let err = e_end - (state.total_energy_old - total_radiation);
    state.cumulative_energy_error += err;
    let denom = e_end.abs().max(state.total_energy_old.abs()).max(1.0);
    state.rel_e_err = err / denom;
    state.rel_run_e_err = state.cumulative_energy_error / denom;
    state.total_energy_old = e_end;
}

/// Updates photospheric `state.teff` from `get_phot_info` + Stefan-Boltzmann
/// (`rsp_set_Teff` in `star/private/rsp_step.f90:621-630`).
pub fn rsp_set_teff(state: &mut RspState) {
    let nz = state.nz;
    let l_surf = f_max_mesa(1.0, state.lum[0]);
    let (l_phot, r_phot) = if state.tau_factor >= 1.0 {
        (l_surf, state.r[0])
    } else {
        let tau_phot = state.tau_base;
        let mut tau_cur = state.tau_factor * state.tau_base;
        let pi4 = 4.0 * PI;
        let mut found = None;
        for k0 in 0..(nz.saturating_sub(1)) {
            let dtau = state.dm[k0] * state.opacity[k0]
                / (pi4 * state.rmid[k0] * state.rmid[k0]);
            let tau_next = tau_cur + dtau;
            if tau_next >= tau_phot && dtau > 0.0 {
                let r_out3 = spyres_math::pow3(state.r[k0]);
                let r_in3 = spyres_math::pow3(state.r[k0 + 1]);
                let r3 =
                    r_out3 + (r_in3 - r_out3) * (tau_phot - tau_cur) / dtau;
                found = Some((l_surf, spyres_math::pow(r3, 1.0 / 3.0)));
                break;
            }
            tau_cur = tau_next;
        }
        found.unwrap_or((f_max_mesa(1.0, state.l_center), state.r_center))
    };
    state.teff = spyres_math::pow(
        l_phot / (4.0 * PI * BOLTZ_SIGMA * r_phot * r_phot),
        0.25,
    );
}

/// Updates surface luminosity extrema and cycle statistics at the end of a
/// nonlinear `RSP` step (`gather_pulse_statistics` in
/// `star/private/rsp.f90:765-795`).
///
/// Returns `true` when a full pulsation cycle just completed.
///
/// # Errors
/// Propagates non-finite period errors from [`check_cycle_completed`].
pub fn gather_pulse_statistics(
    state: &mut RspState,
    params: &RspParams,
    dc: &DerivedConsts,
) -> Result<bool, EnvelopeError> {
    let l_sun_ratio = state.lum[0] / dc.sunl;
    if l_sun_ratio > state.lmax {
        state.lmax = l_sun_ratio;
    }
    if l_sun_ratio < state.lmin {
        state.lmin = l_sun_ratio;
    }
    state.inside = 0;
    let cycle_complete = check_cycle_completed(state, dc)?;
    state.ull = state.un;
    state.te_start = state.time_sec;
    if cycle_complete {
        if state.num_periods > 1 {
            state.grekm = (state.ekmax - state.ekmaxl)
                / (state.ekmax + state.ekmaxl)
                * 2.0;
            let frac_new = params.grekm_avg_abs_frac_new;
            state.grekm_avg_abs = frac_new * state.grekm.abs()
                + (1.0 - frac_new) * state.grekm_avg_abs;
        }
        state.ekdel = state.ekmax - state.ekmin;
        state.ekmaxl = state.ekmax;
        state.ekmax = -10.0e50;
        state.ekmin = 10.0e50;
        state.delta_r = state.rmax - state.rmin;
        state.rmax = -dc.sunr;
        state.rmin = dc.sunr;
        state.delta_mag = 2.5 * spyres_math::log10(state.lmax / state.lmin);
        state.lmin = 10.0e10;
        state.lmax = -10.0e10;
        state.vmax = 0.0;
    }
    Ok(cycle_complete)
}

/// Detects downward `v_1 = 0` photospheric cycle crossings
/// (`check_cycle_completed` in `star/private/rsp.f90:963-1028`).
///
/// # Errors
/// Returns [`EnvelopeError::InvalidInput`] if a computed cycle period is
/// non-finite.
pub fn check_cycle_completed(
    state: &mut RspState,
    dc: &DerivedConsts,
) -> Result<bool, EnvelopeError> {
    let tet = state.time_sec;
    let un = state.v[0];
    state.un = un;
    if state.model_number == 1 {
        return Ok(false);
    }
    let ull = state.ull;
    if un > 0.0 && ull <= 0.0 {
        state.rmin = state.r[0] / dc.sunr;
    }
    if !state.have_set_velocities {
        return Ok(false);
    }
    let r_surf_sun = state.r[0] / dc.sunr;
    if r_surf_sun < MIN_MAX_R_FOR_PERIODS {
        return Ok(false);
    }
    let mach_surf = un / state.csound[0];
    if mach_surf > state.vmax {
        state.vmax = mach_surf;
    }
    if un * ull > 0.0 || un > 0.0 {
        return Ok(false);
    }
    let mut t0 = tet;
    let min_period = state.period_lin * MIN_PERIOD_DIV_PERIODLIN;
    if (un - ull).abs() > 1.0e-10 {
        let te_st = state.te_start;
        t0 = te_st - (te_st - tet) * ull / (ull - un);
    }
    state.t0 = t0;
    if min_period > 0.0 && t0 - state.tt1 < min_period {
        return Ok(false);
    }
    if r_surf_sun - state.rmin < MIN_DELTAR_FOR_PERIODS {
        return Ok(false);
    }
    if state.first == 1 {
        state.num_periods += 1;
        state.period = t0 - state.tt1;
        if !state.period.is_finite() {
            return Err(EnvelopeError::InvalidInput(format!(
                "check_cycle_completed: non-finite period {} at model {}",
                state.period, state.model_number
            )));
        }
        state.rmax = r_surf_sun;
        state.tt1 = t0;
        state.inside = 1;
        state.vmax = 0.0;
        Ok(true)
    } else {
        state.tt1 = t0;
        state.first = 1;
        state.id_step = 0;
        Ok(false)
    }
}
