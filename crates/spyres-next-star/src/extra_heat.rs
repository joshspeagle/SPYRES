// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted energy injection (`check_for_extra_heat`,
//! `star/private/evolve.f90:1692-1740`): deposits energy into a mass shell
//! `[base, base + total_mass]` over `[start_time, end_time]` until the star's
//! total energy reaches `inject_until_reach_model_with_total_energy`.

use crate::consts::M_SUN;

/// Controls for MESA's `check_for_extra_heat` injection
/// (`star/private/evolve.f90:1692-1740`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct ExtraHeatInjection {
    /// `inject_until_reach_model_with_total_energy` (`erg`).
    pub target_total_energy: f64,
    /// `base_of_inject_extra_ergs_sec` (`Msun`).
    pub base_msun: f64,
    /// `total_mass_for_inject_extra_ergs_sec` (`Msun`); `<= 0` disables
    /// injection completely.
    pub total_mass_msun: f64,
    /// `start_time_for_inject_extra_ergs_sec` (`s`).
    pub start_time_s: f64,
    /// `duration_for_inject_extra_ergs_sec` (`s`); `<= 0` falls back to the
    /// active age stop (`max_age_in_seconds`, `max_age_in_days`, or `max_age`).
    pub duration_s: f64,
    /// `inject_extra_ergs_sec` (`erg s^-1`, parsed and retained for parity;
    /// `check_for_extra_heat` overwrites it from the target energy and window
    /// when active).
    pub ergs_per_sec: f64,
}

impl ExtraHeatInjection {
    /// Whether targeted energy injection is configured (`total_mass > 0`).
    #[must_use]
    pub fn is_active(&self) -> bool {
        self.total_mass_msun > 0.0
    }
}

/// Computes total stellar energy `sum dm * e + E_grav + E_kin` (`erg`),
/// matching `run.rs` (`rec.total_energy`). Handles both face velocities
/// (`vel`, `v_flag`) and cell-center Riemann velocities (`u`, `u_flag`,
/// `cell_specific_KE`, `star_utils.f90:2184-2200`).
#[must_use]
pub fn compute_total_energy(
    dm: &[f64],
    e: &[f64],
    ln_r: &[f64],
    m_center: f64,
    cgrav: &[f64],
    vel: Option<&[f64]>,
    u: Option<&[f64]>,
) -> f64 {
    let mut tot = dm.iter().zip(e).map(|(m, ek)| m * ek).sum::<f64>()
        + crate::physics::grav_energy_cgrav(dm, ln_r, m_center, cgrav);
    if let Some(v) = vel {
        tot += crate::velocity::kinetic_energy(dm, v);
    }
    if let Some(uk) = u {
        tot += dm.iter().zip(uk).map(|(m, v)| 0.5 * m * v * v).sum::<f64>();
    }
    tot
}

/// Evaluates `check_for_extra_heat` (`star/private/evolve.f90:1692-1740`) and
/// adds the specific heating rate (`erg g^-1 s^-1`) into `out` (same length
/// as `dm`, surface-first `k = 0..nz`).
///
/// Returns the total injected luminosity (`erg s^-1`) added to `out`.
///
/// # Errors
/// Returns an error if `out.len() != dm.len()`, if `end_time_fallback` is
/// missing when `duration_s <= 0`, if `end_time <= start_time`, if the
/// target mass interval has zero width, or if the computed heating rate is
/// non-finite.
#[allow(clippy::too_many_arguments)]
pub fn eval_inject_extra_heat(
    cfg: &ExtraHeatInjection,
    dm: &[f64],
    m_center_g: f64,
    time_old: f64,
    dt: f64,
    end_time_fallback: Option<f64>,
    total_energy_initial: f64,
    total_energy_old: f64,
    out: &mut [f64],
) -> Result<f64, String> {
    if out.len() != dm.len() {
        return Err(format!(
            "extra_heat: out length {} != dm length {}",
            out.len(),
            dm.len()
        ));
    }
    if cfg.target_total_energy <= total_energy_initial
        || dt <= 0.0
        || cfg.total_mass_msun <= 0.0
    {
        return Ok(0.0);
    }
    let time = time_old + dt;
    let start_time = cfg.start_time_s;
    if time < start_time {
        return Ok(0.0);
    }
    let end_time = if cfg.duration_s > 0.0 {
        start_time + cfg.duration_s
    } else if let Some(t) = end_time_fallback.filter(|&t| t > 0.0) {
        t
    } else {
        return Err(
            "check_for_extra_heat: duration_for_inject_extra_ergs_sec <= 0 \
             requires a positive max_age_in_seconds, max_age_in_days, or \
             max_age"
                .to_owned(),
        );
    };
    if time_old > end_time {
        return Ok(0.0);
    }
    let target_injection_time = end_time - start_time;
    if !(target_injection_time.is_finite() && target_injection_time > 0.0) {
        return Err(format!(
            "check_for_extra_heat: invalid window ({start_time:e}, {end_time:e})"
        ));
    }
    let xmstar: f64 = dm.iter().sum();
    if !(xmstar.is_finite() && xmstar > 0.0) {
        return Err(format!("check_for_extra_heat: invalid xmstar {xmstar:e}"));
    }
    let target_injection_ergs = cfg.target_total_energy - total_energy_initial;
    let power = target_injection_ergs / target_injection_time;
    let left_to_inject = cfg.target_total_energy - total_energy_old;
    let qmin = ((M_SUN * cfg.base_msun - m_center_g) / xmstar).max(0.0);
    let qmax = (qmin + M_SUN * cfg.total_mass_msun / xmstar).min(1.0);
    let qspan = qmax - qmin;
    if !(qspan.is_finite() && qspan > 0.0) {
        return Err(format!(
            "check_for_extra_heat: empty mass range q=[{qmin:e}, {qmax:e}]"
        ));
    }
    let m_region = xmstar * qspan;
    let mut extra = power / m_region;
    if time > end_time || time_old < start_time {
        extra *= (time.min(end_time) - time_old.max(start_time)) / dt;
    }
    if left_to_inject < extra * dt * m_region {
        extra = left_to_inject / (dt * m_region);
    }
    if !extra.is_finite() {
        return Err(format!(
            "check_for_extra_heat: non-finite extra heat {extra} \
             (left_to_inject={left_to_inject:e}, E_old={total_energy_old:e})"
        ));
    }
    let mut qp1 = 0.0_f64;
    for k in (0..dm.len()).rev() {
        let dq = dm[k] / xmstar;
        let q00 = qp1 + dq;
        if qp1 >= qmin && q00 <= qmax {
            out[k] += extra;
        } else {
            let qtop = q00.min(qmax);
            let qbot = qp1.max(qmin);
            if qtop > qbot {
                out[k] += extra * (qtop - qbot) / dq;
            }
        }
        qp1 = q00;
    }
    Ok(extra * m_region)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn inject_extra_heat_respects_mass_window_time_clip_and_energy_cap() {
        let dm = [0.25 * M_SUN; 4]; // q spans [0, 0.25, 0.5, 0.75, 1.0]
        let cfg = ExtraHeatInjection {
            target_total_energy: 8.0e50,
            base_msun: -1.0, // clamped to 0
            total_mass_msun: 0.30,
            start_time_s: 0.0,
            duration_s: 0.0,
            ergs_per_sec: 0.0,
        };
        let mut out = [0.0; 4];
        // Disabled config leaves `out` untouched.
        let off = ExtraHeatInjection::default();
        assert!(!off.is_active());
        assert_eq!(
            eval_inject_extra_heat(
                &off,
                &dm,
                0.0,
                0.0,
                0.05,
                Some(0.2),
                -2.0e50,
                -2.0e50,
                &mut out,
            )
            .unwrap(),
            0.0
        );
        assert_eq!(out, [0.0; 4]);

        // Active full step inside window: target - E_init = 1e51 over 0.2 s -> 5e51 erg/s.
        let p = eval_inject_extra_heat(
            &cfg,
            &dm,
            0.0,
            0.0,
            0.05,
            Some(0.2),
            -2.0e50,
            -2.0e50,
            &mut out,
        )
        .unwrap();
        let sum_p: f64 = dm.iter().zip(&out).map(|(m, e)| m * e).sum();
        assert!((p - 5.0e51).abs() <= 1.0e-12 * 5.0e51);
        assert!((sum_p - p).abs() <= 1.0e-12 * p);
        // Cell 3 (innermost, q in [0, 0.25]) gets full extra; cell 2 gets 0.05/0.25 = 0.2 of it.
        assert_eq!(out[0], 0.0);
        assert_eq!(out[1], 0.0);
        assert!((out[2] / out[3] - 0.2).abs() <= 1.0e-13);

        // Partial end overlap: window [0, 0.2], step [0.18, 0.22] -> fraction 0.5.
        let mut out_clip = [0.0; 4];
        let p_clip = eval_inject_extra_heat(
            &cfg,
            &dm,
            0.0,
            0.18,
            0.04,
            Some(0.2),
            -2.0e50,
            -2.0e50,
            &mut out_clip,
        )
        .unwrap();
        assert!((p_clip - 2.5e51).abs() <= 1.0e-12 * 2.5e51);

        // Remaining-energy cap: only 1e50 left over 0.05 s -> 2e51 erg/s.
        let mut out_cap = [0.0; 4];
        let p_cap = eval_inject_extra_heat(
            &cfg,
            &dm,
            0.0,
            0.05,
            0.05,
            Some(0.2),
            -2.0e50,
            7.0e50,
            &mut out_cap,
        )
        .unwrap();
        assert!((p_cap - 2.0e51).abs() <= 1.0e-12 * 2.0e51);

        // Past end_time -> 0.
        let mut out_late = [0.0; 4];
        assert_eq!(
            eval_inject_extra_heat(
                &cfg,
                &dm,
                0.0,
                0.25,
                0.01,
                Some(0.2),
                -2.0e50,
                7.0e50,
                &mut out_late,
            )
            .unwrap(),
            0.0
        );
        // target <= E_initial -> 0.
        assert_eq!(
            eval_inject_extra_heat(
                &cfg,
                &dm,
                0.0,
                0.0,
                0.05,
                Some(0.2),
                9.0e50,
                9.0e50,
                &mut out_late,
            )
            .unwrap(),
            0.0
        );
    }

    #[test]
    fn compute_total_energy_includes_cell_center_u_kinetic_energy() {
        let dm = [1.0e33, 2.0e33];
        let e = [1.0e17, 0.5e17];
        let ln_r = [24.0, 23.0];
        let cgrav = [crate::consts::G; 2];
        let u = [3.0e8, 4.0e8];
        let e_no_u =
            compute_total_energy(&dm, &e, &ln_r, 0.0, &cgrav, None, None);
        let e_with_u =
            compute_total_energy(&dm, &e, &ln_r, 0.0, &cgrav, None, Some(&u));
        let want_ke = 0.5 * dm[0] * u[0] * u[0] + 0.5 * dm[1] * u[1] * u[1];
        assert!(((e_with_u - e_no_u) - want_ke).abs() <= 1.0e-14 * want_ke);
    }
}
