// SPDX-License-Identifier: GPL-3.0-or-later
//! Mass-fraction fixup, conservative linear mass redistribution, limit-ramp
//! coefficients, structure face setup, and isotope mapping ported from MESA
//! `26.4.1` `star/private/diffusion_procs.f90`.

use std::path::Path;
use std::sync::{Mutex, OnceLock};

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_const::{LN10, PI4};
use spyres_ionization::get_typical_charge;

use crate::controls::error_layout::StarError;
use crate::diffusion::support::TINY_MASS;
use crate::diffusion::unwired::{
    calc_g_rad_mombarg, MombargGradCache, MombargMasterView, RadAccelMombarg,
};

/// Diagnostic details returned when [`fixup`] rejects a diffusion substep
/// (`diffusion_procs.f90:58-59`).
#[derive(Debug, Clone, PartialEq)]
pub struct FixupDiagnostics {
    /// Zero-based offending class index (if applicable).
    pub bad_j: Option<usize>,
    /// Zero-based offending zone index (if applicable).
    pub bad_k: Option<usize>,
    /// Offending mass fraction when `min_X_hard_limit` is breached.
    pub bad_x: f64,
    /// Offending normalized species-conservation error.
    pub bad_xsum: f64,
    /// Whether upstream invokes `mesa_error` (`true`) rather than setting
    /// retriable `ierr = -1` (`false`).
    pub is_fatal: bool,
    /// Human-readable retry reason.
    pub reason: String,
}

impl FixupDiagnostics {
    fn fatal(
        bad_j: Option<usize>,
        bad_k: Option<usize>,
        bad_x: f64,
        bad_xsum: f64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            bad_j,
            bad_k,
            bad_x,
            bad_xsum,
            is_fatal: true,
            reason: reason.into(),
        }
    }

    fn retry(
        bad_j: Option<usize>,
        bad_k: Option<usize>,
        bad_x: f64,
        bad_xsum: f64,
        reason: impl Into<String>,
    ) -> Self {
        Self {
            bad_j,
            bad_k,
            bad_x,
            bad_xsum,
            is_fatal: false,
            reason: reason.into(),
        }
    }
}

/// Applies post-step mass-fraction floor validation, negative-mass neighbor
/// borrowing, global species conservation rescaling, single-point extremum
/// removal, slope-limited `dX/dm` reconstruction, and conservative mass
/// redistribution (`diffusion_procs.f90:42-145`).
///
/// Array layouts:
/// - `x`: flat `(nz, m)` (`x[k * m + j]`), modified in-place on `0..nc`.
/// - `mass`, `dx_dm`: flat `(nz, nc)` (`arr[k * nc + j]`).
/// - `sum_mass`, `cell_dm`, `ln_t`: length `nz`.
/// - `xtotal_init`: length `nc`.
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if any class breaches `min_x_hard_limit`,
/// fails global species conservation tolerance, or produces invalid cell masses
/// during redistribution (signalling the caller to shrink the diffusion
/// substep).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn fixup(
    nz: usize,
    nc: usize,
    m: usize,
    nzlo: usize,
    nzhi: usize,
    min_x_hard_limit: f64,
    x_total_atol: f64,
    x_total_rtol: f64,
    cell_dm: &[f64],
    mtotal: f64,
    xtotal_init: &[f64],
    x: &mut [f64],
    ln_t: &[f64],
    sum_mass: &mut [f64],
    mass: &mut [f64],
    dx_dm: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    let nsmooth_x_in_fixup = 0_usize;
    let max_lnt_for_smooth = LN10 * 99.0;

    for k in nzlo..=nzhi {
        for j in 0..nc {
            let xjk = x[k * m + j];
            if xjk < min_x_hard_limit {
                return Err(FixupDiagnostics::retry(
                    Some(j),
                    Some(k),
                    xjk,
                    0.0,
                    format!(
                        "X({j},{k})={xjk:e} below min_X_hard_limit={min_x_hard_limit:e}"
                    ),
                ));
            }
            mass[k * nc + j] = cell_dm[k] * xjk;
        }
    }

    fix_negative_masses(nc, nzlo, nzhi, cell_dm, mass)?;

    fix_species_conservation(
        nc,
        nzlo,
        nzhi,
        mtotal,
        xtotal_init,
        x_total_atol,
        x_total_rtol,
        mass,
        sum_mass,
    )?;

    fix_single_point_extremes(
        nc,
        nzlo,
        nzhi,
        max_lnt_for_smooth,
        ln_t,
        sum_mass,
        mass,
    )?;

    if nsmooth_x_in_fixup > 0 {
        smooth_x(
            nc,
            nzlo,
            nzhi,
            nsmooth_x_in_fixup,
            max_lnt_for_smooth,
            ln_t,
            sum_mass,
            mass,
        )?;
    }

    for k in nzlo..=nzhi {
        get1_dx_dm(k, nc, nzlo, nzhi, mass, sum_mass, dx_dm)?;
    }

    redistribute_mass(
        nc,
        m,
        nzlo,
        nzhi,
        nz,
        sum_mass,
        mass,
        dx_dm,
        xtotal_init,
        cell_dm,
        x,
    )?;

    Ok(())
}

/// Removes single-point spatial extrema in class mass fractions by exchanging
/// mass conservatively with the closer neighbor (`diffusion_procs.f90:148-227`).
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if any cell sum becomes negative or smaller
/// than a component mass.
pub fn fix_single_point_extremes(
    nc: usize,
    nzlo: usize,
    nzhi: usize,
    max_lnt_for_smooth: f64,
    ln_t: &[f64],
    sum_mass: &mut [f64],
    mass: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    if nzhi >= nzlo + 2 {
        for k in (nzlo + 1)..nzhi {
            if ln_t[k] > max_lnt_for_smooth {
                break;
            }
            for j in 0..nc {
                let xm1 = mass[(k - 1) * nc + j] / sum_mass[k - 1];
                let x00 = mass[k * nc + j] / sum_mass[k];
                let xp1 = mass[(k + 1) * nc + j] / sum_mass[k + 1];
                if (xm1 - x00) * (x00 - xp1) < -1.0e-24 {
                    let k1 = if (xm1 - x00).abs() < (x00 - xp1).abs() {
                        k - 1
                    } else {
                        k + 1
                    };
                    let m0 = mass[k * nc + j];
                    let sum0 = sum_mass[k];
                    let m1 = mass[k1 * nc + j];
                    let sum1 = sum_mass[k1];
                    let mut dm =
                        (m0 * sum1 - m1 * sum0) / (m0 + m1 - sum0 - sum1);
                    if dm > 0.0 {
                        dm = f_min_mesa(dm, 0.99999 * sum1);
                    } else {
                        dm = -f_min_mesa(-dm, 0.99999 * sum0);
                    }
                    mass[k * nc + j] = m0 + dm;
                    let mut sk = 0.0;
                    for jj in 0..nc {
                        sk += mass[k * nc + jj];
                    }
                    sum_mass[k] = sk;
                    if sum_mass[k] < 0.0 {
                        return Err(FixupDiagnostics::fatal(
                            Some(j),
                            Some(k),
                            0.0,
                            0.0,
                            format!(
                                "negative sum_mass({k})={} in fix_single_point_extremes",
                                sum_mass[k]
                            ),
                        ));
                    }
                    mass[k1 * nc + j] = m1 - dm;
                    let mut sk1 = 0.0;
                    for jj in 0..nc {
                        sk1 += mass[k1 * nc + jj];
                    }
                    sum_mass[k1] = sk1;
                    if sum_mass[k1] < 0.0 {
                        return Err(FixupDiagnostics::fatal(
                            Some(j),
                            Some(k1),
                            0.0,
                            0.0,
                            format!(
                                "negative sum_mass({k1})={} in fix_single_point_extremes",
                                sum_mass[k1]
                            ),
                        ));
                    }
                }
            }
        }
    }

    for k in nzlo..=nzhi {
        if sum_mass[k] < 0.0 {
            return Err(FixupDiagnostics::fatal(
                None,
                Some(k),
                0.0,
                0.0,
                format!("negative sum_mass({k}) in fixup 3a"),
            ));
        }
        for j in 0..nc {
            if mass[k * nc + j] > sum_mass[k] {
                return Err(FixupDiagnostics::fatal(
                    Some(j),
                    Some(k),
                    0.0,
                    0.0,
                    format!(
                        "mass({j},{k})={} > sum_mass({k})={} in fixup 3b",
                        mass[k * nc + j],
                        sum_mass[k]
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Repairs negative component masses by clamping tiny excursions to zero or
/// conservatively borrowing from immediate neighboring cells
/// (`diffusion_procs.f90:230-313`).
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if conservation or positivity fails after
/// neighbor borrowing.
pub fn fix_negative_masses(
    nc: usize,
    nzlo: usize,
    nzhi: usize,
    cell_dm: &[f64],
    mass: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    for k in nzlo..=nzhi {
        'fix1: for j in 0..nc {
            let mjk = mass[k * nc + j];
            if mjk >= 0.0 {
                continue 'fix1;
            }
            if mjk >= -1.0e-13 * cell_dm[k] {
                mass[k * nc + j] = 0.0;
                continue 'fix1;
            }

            let mut k_hi = (k + 1).min(nzhi);
            let mut k_lo = k.saturating_sub(1).max(nzlo);
            let maxcnt = 2_usize;
            let mut sum_m = 0.0;
            for cnt in 1..=maxcnt {
                sum_m = 0.0;
                for kk in k_lo..=k_hi {
                    sum_m += mass[kk * nc + j];
                }
                if sum_m >= TINY_MASS {
                    break;
                }
                if cnt == maxcnt
                    || mass[k_lo * nc + j] < 0.0
                    || mass[k_hi * nc + j] < 0.0
                {
                    mass[k * nc + j] = 0.0;
                    continue 'fix1;
                }
                k_hi = (k_hi + 1).min(nzhi);
                k_lo = k_lo.saturating_sub(1).max(nzlo);
            }

            let dm = -mass[k * nc + j];
            mass[k * nc + j] = 0.0;
            let source_mass = sum_m + dm;
            let frac = sum_m / source_mass;
            for kk in k_lo..=k_hi {
                mass[kk * nc + j] *= frac;
            }
            let mut new_sum_m = 0.0;
            for kk in k_lo..=k_hi {
                new_sum_m += mass[kk * nc + j];
            }
            if (sum_m - new_sum_m).abs() > 1.0e-12 * sum_m {
                return Err(FixupDiagnostics::fatal(
                    Some(j),
                    Some(k),
                    0.0,
                    (sum_m - new_sum_m) / sum_m,
                    format!(
                        "mass conservation mismatch in fix_negative_masses at ({j},{k})"
                    ),
                ));
            }
        }
    }

    for k in nzlo..=nzhi {
        for j in 0..nc {
            if mass[k * nc + j] < 0.0 {
                return Err(FixupDiagnostics::fatal(
                    Some(j),
                    Some(k),
                    0.0,
                    0.0,
                    format!(
                        "remaining negative mass({j},{k})={} after fix_negative_masses",
                        mass[k * nc + j]
                    ),
                ));
            }
        }
    }
    Ok(())
}

/// Checks global species conservation against `(x_total_atol, x_total_rtol)`
/// and rescales each class column to preserve `xtotal_init`, then populates
/// `sum_mass` (`diffusion_procs.f90:316-375`).
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if any class drifts beyond tolerance or if
/// any cell total mass is negative.
#[allow(clippy::too_many_arguments)]
pub fn fix_species_conservation(
    nc: usize,
    nzlo: usize,
    nzhi: usize,
    mtotal: f64,
    xtotal_init: &[f64],
    x_total_atol: f64,
    x_total_rtol: f64,
    mass: &mut [f64],
    sum_mass: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    for j in 0..nc {
        if xtotal_init[j] < 1.0e-50 {
            continue;
        }
        let mut mass_sum = 0.0;
        for k in nzlo..=nzhi {
            mass_sum += mass[k * nc + j];
        }
        let xtotal_new = mass_sum / mtotal;
        let frac = xtotal_new / xtotal_init[j];
        let err = (xtotal_new - xtotal_init[j]).abs()
            / (x_total_atol
                + x_total_rtol * f_max_mesa(xtotal_new, xtotal_init[j]));
        if err > 1.0 {
            return Err(FixupDiagnostics::retry(
                Some(j),
                None,
                0.0,
                err,
                format!("species conservation error err={err:e} for class {j}"),
            ));
        }
        if frac <= 0.0 {
            continue;
        }
        for k in nzlo..=nzhi {
            mass[k * nc + j] /= frac;
        }
    }

    for k in nzlo..=nzhi {
        let mut s = 0.0;
        for j in 0..nc {
            s += mass[k * nc + j];
        }
        sum_mass[k] = s;
        if sum_mass[k] < 0.0 {
            return Err(FixupDiagnostics::fatal(
                None,
                Some(k),
                0.0,
                0.0,
                format!("negative sum_mass({k}) in fixup 2"),
            ));
        }
    }
    Ok(())
}

/// Optional conservative 3-point mass-fraction smoother ported verbatim from
/// `diffusion_procs.f90:378-524`.
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if any cell mass becomes negative or
/// non-finite.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn smooth_x(
    nc: usize,
    nzlo: usize,
    nzhi: usize,
    nsmooth_x_in_fixup: usize,
    max_lnt_for_smooth: f64,
    ln_t: &[f64],
    sum_mass: &mut [f64],
    mass: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    let mut max_lnt = max_lnt_for_smooth;

    for _rep in 0..nsmooth_x_in_fixup {
        if nzhi >= nzlo + 2 {
            for offset in 0..=2 {
                let mut k = nzlo + 1 + offset;
                while k < nzhi {
                    if ln_t[k] > max_lnt {
                        break;
                    }
                    let mut sum_m1 = sum_mass[k - 1];
                    let mut sum_00 = sum_mass[k];
                    let mut sum_p1 = sum_mass[k + 1];

                    for j in 0..nc {
                        let m_m1 = mass[(k - 1) * nc + j];
                        let m_00 = mass[k * nc + j];
                        let m_p1 = mass[(k + 1) * nc + j];
                        if m_m1 + m_p1 < TINY_MASS {
                            continue;
                        }
                        let xavg =
                            (m_m1 + m_00 + m_p1) / (sum_m1 + sum_00 + sum_p1);
                        if (xavg - 1.0).abs() < 1.0e-10 {
                            continue;
                        }
                        let mut dm = (sum_00 * xavg - m_00) / (1.0 - xavg);
                        if dm >= 0.0 {
                            dm = f_min_mesa(dm, 0.999 * (m_m1 + m_p1));
                        } else {
                            dm = -f_min_mesa(-dm, 0.999 * m_00);
                        }
                        mass[k * nc + j] = m_00 + dm;
                        if mass[k * nc + j] < 0.0 {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k),
                                0.0,
                                0.0,
                                "negative mass00 in smooth_x",
                            ));
                        }
                        sum_00 = (0..nc).map(|jj| mass[k * nc + jj]).sum();
                        if sum_00 < 0.0 || !sum_00.is_finite() {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k),
                                0.0,
                                0.0,
                                "bad sum_00 in smooth_x",
                            ));
                        }
                        sum_mass[k] = sum_00;

                        let dm_m1 = dm * m_m1 / (m_m1 + m_p1);
                        mass[(k - 1) * nc + j] = m_m1 - dm_m1;
                        if mass[(k - 1) * nc + j] < 0.0 {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k - 1),
                                0.0,
                                0.0,
                                "negative massm1 in smooth_x",
                            ));
                        }
                        sum_m1 =
                            (0..nc).map(|jj| mass[(k - 1) * nc + jj]).sum();
                        sum_mass[k - 1] = sum_m1;
                        if sum_m1 < 0.0 || !sum_m1.is_finite() {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k - 1),
                                0.0,
                                0.0,
                                "bad sum_m1 in smooth_x",
                            ));
                        }

                        let dm_p1 = dm * m_p1 / (m_m1 + m_p1);
                        mass[(k + 1) * nc + j] = m_p1 - dm_p1;
                        if mass[(k + 1) * nc + j] < 0.0 {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k + 1),
                                0.0,
                                0.0,
                                "negative massp1 in smooth_x",
                            ));
                        }
                        sum_p1 =
                            (0..nc).map(|jj| mass[(k + 1) * nc + jj]).sum();
                        sum_mass[k + 1] = sum_p1;
                        if sum_p1 < 0.0 || !sum_p1.is_finite() {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k + 1),
                                0.0,
                                0.0,
                                "bad sum_p1 in smooth_x",
                            ));
                        }
                        let xavg_check = (mass[(k - 1) * nc + j]
                            + mass[k * nc + j]
                            + mass[(k + 1) * nc + j])
                            / (sum_mass[k - 1] + sum_mass[k] + sum_mass[k + 1]);
                        if (xavg - xavg_check).abs() > 1.0e-12 * xavg {
                            return Err(FixupDiagnostics::fatal(
                                Some(j),
                                Some(k),
                                xavg,
                                xavg_check,
                                "bad new xavg in smooth_x",
                            ));
                        }
                    }
                    k += 3;
                }
            }
        }
        max_lnt -= 0.1;
    }

    for (k, &sm) in sum_mass.iter().enumerate().take(nzhi + 1).skip(nzlo) {
        if sm < 0.0 {
            return Err(FixupDiagnostics::fatal(
                None,
                Some(k),
                0.0,
                0.0,
                "negative sum_mass in smooth_x",
            ));
        }
    }
    Ok(())
}

/// Computes monotonic, zero-sum mass-fraction slopes `dX/dm` inside zone `k`
/// (`diffusion_procs.f90:527-691`).
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if `k` lies outside `nzlo..=nzhi`.
#[allow(clippy::similar_names)]
pub fn get1_dx_dm(
    k: usize,
    nc: usize,
    nzlo: usize,
    nzhi: usize,
    mass: &[f64],
    sum_mass: &[f64],
    dx_dm: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    const TINY_SLOPE: f64 = 1.0e-10;

    let row = k * nc;
    let dm_00 = sum_mass[k];
    if dm_00 < TINY_MASS {
        dx_dm[row..(row + nc)].fill(0.0);
        return Ok(());
    }
    let dm_half = 0.5 * dm_00;

    if nzlo < k && k < nzhi {
        let dm_m1 = sum_mass[k - 1];
        let dm_p1 = sum_mass[k + 1];
        if dm_m1 < TINY_MASS || dm_p1 < TINY_MASS {
            dx_dm[row..(row + nc)].fill(0.0);
            return Ok(());
        }
        let dmbar_00 = 0.5 * (dm_00 + dm_m1);
        let dmbar_p1 = 0.5 * (dm_00 + dm_p1);

        for j in 0..nc {
            let xm1 = mass[(k - 1) * nc + j] / dm_m1;
            let x00 = mass[row + j] / dm_00;
            let xp1 = mass[(k + 1) * nc + j] / dm_p1;
            let sm1 = (xm1 - x00) / dmbar_00;
            let s00 = (x00 - xp1) / dmbar_p1;
            let slope = 0.5 * (sm1 + s00);
            if sm1 * s00 <= 0.0 || slope.abs() < TINY_SLOPE {
                dx_dm[row + j] = 0.0;
            } else {
                dx_dm[row + j] = slope;
                let xface_00 = x00 + slope * dm_half;
                let xface_p1 = x00 - slope * dm_half;
                if xface_00 > 1.0
                    || xface_00 < 0.0
                    || (xm1 - xface_00) * (xface_00 - x00) < 0.0
                    || xface_p1 > 1.0
                    || xface_p1 < 0.0
                    || (x00 - xface_p1) * (xface_p1 - xp1) < 0.0
                {
                    if sm1.abs() <= s00.abs() {
                        dx_dm[row + j] = sm1;
                    } else {
                        dx_dm[row + j] = s00;
                    }
                }
            }
        }
    } else if k == nzlo {
        let dm_p1 = sum_mass[k + 1];
        if dm_p1 < TINY_MASS {
            dx_dm[row..(row + nc)].fill(0.0);
            return Ok(());
        }
        let dmbar_p1 = 0.5 * (dm_00 + dm_p1);

        for j in 0..nc {
            let x00 = mass[row + j] / dm_00;
            let xp1 = mass[(k + 1) * nc + j] / dm_p1;
            let slope = (x00 - xp1) / dmbar_p1;
            if slope.abs() < TINY_SLOPE {
                dx_dm[row + j] = 0.0;
            } else {
                dx_dm[row + j] = slope;
                let xface_00 = x00 + slope * dm_half;
                let xface_p1 = x00 - slope * dm_half;
                if xface_00 > 1.0
                    || xface_00 < 0.0
                    || (x00 - xface_p1) * (xface_p1 - xp1) < 0.0
                {
                    dx_dm[row + j] = 0.0;
                }
            }
        }
    } else if k == nzhi {
        let dm_m1 = sum_mass[k - 1];
        if dm_m1 < TINY_MASS {
            dx_dm[row..(row + nc)].fill(0.0);
            return Ok(());
        }
        let dmbar_00 = 0.5 * (dm_00 + dm_m1);

        for j in 0..nc {
            let xm1 = mass[(k - 1) * nc + j] / dm_m1;
            let x00 = mass[row + j] / dm_00;
            let slope = (xm1 - x00) / dmbar_00;
            if slope.abs() < TINY_SLOPE {
                dx_dm[row + j] = 0.0;
            } else {
                dx_dm[row + j] = slope;
                let xface_00 = x00 + slope * dm_half;
                let xface_p1 = x00 - slope * dm_half;
                if xface_p1 > 1.0
                    || xface_p1 < 0.0
                    || (xm1 - xface_00) * (xface_00 - x00) < 0.0
                {
                    dx_dm[row + j] = 0.0;
                }
            }
        }
    } else {
        return Err(FixupDiagnostics::fatal(
            None,
            Some(k),
            0.0,
            0.0,
            format!("k={k} outside nzlo..=nzhi ({nzlo}..={nzhi})"),
        ));
    }

    // Adjust largest-magnitude opposing slope so sum(dX_dm) == 0.
    let mut s_sum = 0.0;
    for j in 0..nc {
        s_sum += dx_dm[row + j];
    }
    let j_adj = if s_sum > 0.0 {
        let mut best_j = 0_usize;
        let mut best_v = dx_dm[row];
        for j in 1..nc {
            if dx_dm[row + j] > best_v {
                best_v = dx_dm[row + j];
                best_j = j;
            }
        }
        best_j
    } else {
        let mut best_j = 0_usize;
        let mut best_v = dx_dm[row];
        for j in 1..nc {
            if dx_dm[row + j] < best_v {
                best_v = dx_dm[row + j];
                best_j = j;
            }
        }
        best_j
    };
    dx_dm[row + j_adj] = 0.0;
    let mut rem_sum = 0.0;
    for j in 0..nc {
        rem_sum += dx_dm[row + j];
    }
    dx_dm[row + j_adj] = -rem_sum;

    // Recheck face validity; zero out all slopes in zone k if violated.
    for j in 0..nc {
        let x00 = mass[row + j] / dm_00;
        let slope = dx_dm[row + j];
        let xface_00 = x00 + slope * dm_half;
        let xface_p1 = x00 - slope * dm_half;
        if xface_00 > 1.0 || xface_00 < 0.0 || xface_p1 > 1.0 || xface_p1 < 0.0
        {
            dx_dm[row..(row + nc)].fill(0.0);
            break;
        }
    }

    Ok(())
}

/// Linear-slope mass integral over `[dm0, dm1]` inside source cell `k_source`
/// (`integrate_mass` in `star/private/diffusion_procs.f90:944-980`).
#[allow(clippy::too_many_arguments)]
fn integrate_mass(
    k_source: usize,
    j: usize,
    nzhi: usize,
    nc: usize,
    dm0: f64,
    dm1: f64,
    diff: f64,
    sum_mass: &[f64],
    mass: &[f64],
    dx_dm: &[f64],
) -> Result<f64, FixupDiagnostics> {
    let (k_use, slope) = if k_source > nzhi {
        (nzhi, 0.0)
    } else {
        (k_source, dx_dm[k_source * nc + j])
    };
    let dm = sum_mass[k_use];
    if dm < TINY_MASS {
        return Ok(0.0);
    }
    let x = mass[k_use * nc + j] / dm;
    let half_dm = 0.5 * dm;
    let x0 = x + slope * (dm0 - half_dm);
    let x1 = x + slope * (dm1 - half_dm);
    if dm0 > dm1 {
        return Err(FixupDiagnostics::fatal(
            Some(j),
            Some(k_use),
            0.0,
            0.0,
            format!("dm0={dm0:e} > dm1={dm1:e} in integrate_mass"),
        ));
    }
    let xavg = f_min_mesa(1.0, f_max_mesa(0.0, 0.5 * (x0 + x1)));
    Ok(xavg * diff)
}

/// Serially remaps per-class masses from cells of mass `sum_mass(k)` back onto
/// fixed Lagrangian cells `cell_dm(k)` so `sum(X_new(:, k)) == 1` everywhere
/// (`diffusion_procs.f90:694-982`).
///
/// # Errors
///
/// Returns `Err(FixupDiagnostics)` if mass redistribution fails to fill a cell
/// or loses conservation.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn redistribute_mass(
    nc: usize,
    m: usize,
    nzlo: usize,
    nzhi: usize,
    _nz: usize,
    sum_mass: &mut [f64],
    mass: &[f64],
    dx_dm: &[f64],
    xtotal_init: &[f64],
    cell_dm: &[f64],
    x_new: &mut [f64],
) -> Result<(), FixupDiagnostics> {
    let mut total_moved = 0.0;
    let mut k_source = nzlo;
    let mut source_cell_mass = sum_mass[k_source];
    let mut remaining_source_mass = source_cell_mass;
    let max_iters = 100_usize;

    for k in nzlo..=nzhi {
        let cell_dm_k = cell_dm[k];
        let mut remaining_needed_mass = cell_dm_k;
        x_new[k * m..(k * m + nc)].fill(0.0);

        for _iter in 0..max_iters {
            if !remaining_needed_mass.is_finite()
                || !remaining_source_mass.is_finite()
            {
                return Err(FixupDiagnostics::fatal(
                    None,
                    Some(k),
                    0.0,
                    0.0,
                    "non-finite mass in redistribute_mass",
                ));
            }

            if remaining_needed_mass <= remaining_source_mass {
                let diff_dm = remaining_needed_mass;
                let dm0 = remaining_source_mass - diff_dm;
                let dm1 = remaining_source_mass;
                if dm0 < 0.0 || dm1 < 0.0 {
                    return Err(FixupDiagnostics::fatal(
                        None,
                        Some(k),
                        0.0,
                        0.0,
                        "negative dm0/dm1 in redistribute_mass",
                    ));
                }
                total_moved += remaining_needed_mass;
                for j in 0..nc {
                    let dm = integrate_mass(
                        k_source, j, nzhi, nc, dm0, dm1, diff_dm, sum_mass,
                        mass, dx_dm,
                    )?;
                    if dm < 0.0 {
                        return Err(FixupDiagnostics::fatal(
                            Some(j),
                            Some(k),
                            0.0,
                            0.0,
                            "negative integrated dm in redistribute_mass",
                        ));
                    }
                    x_new[k * m + j] += dm / cell_dm_k;
                }
                remaining_source_mass = dm0;
                remaining_needed_mass = 0.0;
                break;
            }

            let diff_dm = remaining_source_mass;
            let dm0 = 0.0;
            let dm1 = diff_dm;
            for j in 0..nc {
                let dm = integrate_mass(
                    k_source, j, nzhi, nc, dm0, dm1, diff_dm, sum_mass, mass,
                    dx_dm,
                )?;
                x_new[k * m + j] += dm / cell_dm_k;
            }
            if !remaining_needed_mass.is_finite() {
                return Err(FixupDiagnostics::fatal(
                    None,
                    Some(k),
                    0.0,
                    0.0,
                    "non-finite remaining_needed_mass",
                ));
            }
            total_moved += remaining_source_mass;
            remaining_needed_mass -= remaining_source_mass;
            if remaining_needed_mass > cell_dm_k {
                return Err(FixupDiagnostics::fatal(
                    None,
                    Some(k),
                    0.0,
                    0.0,
                    "remaining_needed_mass > cell_dm_k",
                ));
            }

            k_source += 1;
            source_cell_mass = sum_mass[nzhi.min(k_source)];
            remaining_source_mass = source_cell_mass;
            if source_cell_mass < 0.0 || !source_cell_mass.is_finite() {
                return Err(FixupDiagnostics::retry(
                    None,
                    Some(k),
                    0.0,
                    0.0,
                    "bad source cell mass in element diffusion",
                ));
            }
        }

        if remaining_needed_mass > 0.0 {
            return Err(FixupDiagnostics::retry(
                None,
                Some(k),
                0.0,
                0.0,
                "bad remaining mass in element diffusion",
            ));
        }

        let mut sum_x = 0.0;
        for j in 0..nc {
            sum_x += x_new[k * m + j];
        }
        if (sum_x - 1.0).abs() > 1.0e-10 {
            return Err(FixupDiagnostics::fatal(
                None,
                Some(k),
                sum_x,
                sum_x - 1.0,
                format!(
                    "sum(X_new({k})) - 1 = {:e} exceeded 1e-10 in redistribute_mass",
                    sum_x - 1.0
                ),
            ));
        }
        for j in 0..nc {
            x_new[k * m + j] /= sum_x;
        }
        sum_mass[k] /= sum_x;
    }

    let mut total_source = 0.0;
    for &sm in &sum_mass[nzlo..=nzhi] {
        total_source += sm;
    }
    if (total_moved / total_source - 1.0).abs() > 1.0e-12 {
        return Err(FixupDiagnostics::fatal(
            None,
            None,
            0.0,
            total_moved / total_source - 1.0,
            "total_moved/total_source mismatch in redistribute_mass",
        ));
    }

    for k in nzlo..=nzhi {
        let mut new_sum = 0.0;
        for j in 0..nc {
            new_sum += x_new[k * m + j];
        }
        if (new_sum - 1.0).abs() > 1.0e-14 || !new_sum.is_finite() {
            return Err(FixupDiagnostics::fatal(
                None,
                Some(k),
                new_sum,
                new_sum - 1.0,
                format!(
                    "redistribute_mass new_sum - 1 = {:e} at zone {k}",
                    new_sum - 1.0
                ),
            ));
        }
    }

    // Checked and logged without aborting (diffusion_procs.f90:926-938).
    let _ = xtotal_init;
    Ok(())
}

/// Computes smooth cosine-tapered `(Gamma, T, phase)` diffusion limit
/// coefficients across faces `nzlo + 1 ..= nzhi` and returns `k_max`
/// (`diffusion_procs.f90:985-1039`).
#[allow(clippy::too_many_arguments)]
pub fn get_limit_coeffs(
    nzlo: usize,
    nzhi: usize,
    gamma_full_on: f64,
    gamma_full_off: f64,
    t_full_on: f64,
    t_full_off: f64,
    gamma: &[f64],
    t: &[f64],
    phase: &[f64],
    limit_coeffs_face: &mut [f64],
) -> usize {
    let mut k_max = nzhi;

    for k in ((nzlo + 1)..=nzhi).rev() {
        let gamma_max = f_max_mesa(gamma[k], gamma[k - 1]);
        let gamma_term = if gamma_max >= gamma_full_off {
            0.0
        } else if gamma_max <= gamma_full_on {
            1.0
        } else {
            (gamma_full_off - gamma_max) / (gamma_full_off - gamma_full_on)
        };

        let t_min = f_min_mesa(t[k], t[k - 1]);
        let t_term = if t_min >= t_full_on {
            1.0
        } else if t_min <= t_full_off {
            0.0
        } else {
            (t_full_off - t_min) / (t_full_off - t_full_on)
        };

        let lim = gamma_term * t_term * (1.0 - phase[k]);
        if lim <= 0.0 {
            limit_coeffs_face[k] = 0.0;
            k_max = k - 1;
        } else if lim >= 1.0 {
            limit_coeffs_face[k] = 1.0;
        } else {
            limit_coeffs_face[k] = 0.5 * (1.0 - spyres_math::cospi(lim));
        }
    }

    k_max
}

/// Populates face structure quantities (`T_face`, `rho_face`,
/// `four_pi_r2_rho_face`, `dlnP_dr_face`, `dlnT_dr_face`, `dlnRho_dr_face`,
/// `xm_face`), ionization charges `typical_charge` and `Z`, and the radiative
/// accelerations `log10_g_rad`, `g_rad` and `rad_accel_face` of the faces at
/// or below `max_T_for_radaccel` (`diffusion_procs.f90:1042-1211`).
///
/// Returns `Ok(Some(kmax_rad_accel))`, the 0-based last such face, or
/// `Ok(None)` where upstream sets `kmax_rad_accel = 0` (`:1127-1130`).
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] if `nsmooth_typical_charge > 0` hits
/// the two-zone out-of-bounds/uninitialized read tracked in `#288`; or for
/// unknown/missing radiative acceleration inputs (`diffusion_procs.f90:1141-1163`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn setup_struct_info(
    nzlo: usize,
    nzhi: usize,
    nc: usize,
    m: usize,
    dln_p_dm_face: &[f64],
    dln_t_dm_face: &[f64],
    dln_rho_dm_face: &[f64],
    cell_dm: &[f64],
    abar: &[f64],
    free_e: &[f64],
    t: &[f64],
    ln_t: &[f64],
    rho: &[f64],
    lnd: &[f64],
    r_face: &[f64],
    alfa_face: &[f64],
    class_z: &[usize],
    calculate_ionization: bool,
    nsmooth_typical_charge: usize,
    max_t_for_radaccel: f64,
    op_mono: &crate::controls::op_mono::OpMonoControls,
    rad_hu: Option<&RadAccelHu<'_>>,
    rho_face: &mut [f64],
    t_face: &mut [f64],
    four_pi_r2_rho_face: &mut [f64],
    dln_p_dr_face: &mut [f64],
    dln_t_dr_face: &mut [f64],
    dln_rho_dr_face: &mut [f64],
    z: &mut [f64],
    typical_charge: &mut [f64],
    xm_face: &mut [f64],
    rad_accel_face: &mut [f64],
    g_rad: &mut [f64],
    log10_g_rad: &mut [f64],
) -> Result<Option<usize>, StarError> {
    setup_struct_info_with_radaccel(
        t.len(),
        nzlo,
        nzhi,
        nc,
        m,
        dln_p_dm_face,
        dln_t_dm_face,
        dln_rho_dm_face,
        cell_dm,
        abar,
        free_e,
        t,
        ln_t,
        rho,
        lnd,
        r_face,
        alfa_face,
        class_z,
        calculate_ionization,
        nsmooth_typical_charge,
        max_t_for_radaccel,
        op_mono,
        rad_hu,
        None,
        rho_face,
        t_face,
        four_pi_r2_rho_face,
        dln_p_dr_face,
        dln_t_dr_face,
        dln_rho_dr_face,
        z,
        typical_charge,
        xm_face,
        rad_accel_face,
        g_rad,
        log10_g_rad,
    )
}

/// Process-wide Mombarg gamma-grid cache mirroring module-level state in
/// `star/private/diffusion_procs.f90:36-38`.
static MOMBARG_GRAD_CACHE: OnceLock<Mutex<MombargGradCache>> = OnceLock::new();

/// Single-zone worker for [`setup_struct_info_with_radaccel`]
/// (`do1` in `star/private/diffusion_procs.f90:1181-1209`).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn do1(
    k: usize,
    nzlo: usize,
    nc: usize,
    m: usize,
    dln_p_dm_face: &[f64],
    dln_t_dm_face: &[f64],
    dln_rho_dm_face: &[f64],
    abar: &[f64],
    free_e: &[f64],
    t: &[f64],
    ln_t: &[f64],
    rho: &[f64],
    lnd: &[f64],
    r_face: &[f64],
    alfa_face: &[f64],
    class_z: &[usize],
    calculate_ionization: bool,
    rho_face: &mut [f64],
    t_face: &mut [f64],
    four_pi_r2_rho_face: &mut [f64],
    dln_p_dr_face: &mut [f64],
    dln_t_dr_face: &mut [f64],
    dln_rho_dr_face: &mut [f64],
    typical_charge: &mut [f64],
    rad_accel_face: &mut [f64],
    g_rad: &mut [f64],
) {
    if k > nzlo {
        let alfa = alfa_face[k];
        let beta = 1.0 - alfa;
        t_face[k] = alfa * t[k] + beta * t[k - 1];
        rho_face[k] = alfa * rho[k] + beta * rho[k - 1];
        four_pi_r2_rho_face[k] = PI4 * r_face[k] * r_face[k] * rho_face[k];
        dln_p_dr_face[k] = four_pi_r2_rho_face[k] * dln_p_dm_face[k];
        dln_t_dr_face[k] = four_pi_r2_rho_face[k] * dln_t_dm_face[k];
        dln_rho_dr_face[k] = four_pi_r2_rho_face[k] * dln_rho_dm_face[k];
    }

    if calculate_ionization {
        let log10_t = ln_t[k] / LN10;
        let log10_rho = lnd[k] / LN10;
        let z1 = abar[k] * free_e[k];
        for i in 0..nc {
            typical_charge[k * nc + i] = get_typical_charge(
                class_z[i], abar[k], z1, t[k], log10_t, rho[k], log10_rho,
            );
        }
    }

    for i in 0..nc {
        rad_accel_face[k * m + i] = 0.0;
        g_rad[k * nc + i] = 0.0;
    }
    rad_accel_face[k * m + nc] = 0.0;
}

/// Variant of [`setup_struct_info`] accepting both `'hu'` and `'mombarg'`
/// radiative acceleration inputs (`diffusion_procs.f90:1042-1211`).
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] on `#288` two-zone smoothing OOB or
/// unknown `op_mono_method` / missing inputs, and [`StarError::MicrophysicsError`]
/// if loading the Mombarg OP master grid fails.
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn setup_struct_info_with_radaccel(
    nz: usize,
    nzlo: usize,
    nzhi: usize,
    nc: usize,
    m: usize,
    dln_p_dm_face: &[f64],
    dln_t_dm_face: &[f64],
    dln_rho_dm_face: &[f64],
    cell_dm: &[f64],
    abar: &[f64],
    free_e: &[f64],
    t: &[f64],
    ln_t: &[f64],
    rho: &[f64],
    lnd: &[f64],
    r_face: &[f64],
    alfa_face: &[f64],
    class_z: &[usize],
    calculate_ionization: bool,
    nsmooth_typical_charge: usize,
    max_t_for_radaccel: f64,
    op_mono: &crate::controls::op_mono::OpMonoControls,
    rad_hu: Option<&RadAccelHu<'_>>,
    rad_mombarg: Option<&RadAccelMombarg<'_>>,
    rho_face: &mut [f64],
    t_face: &mut [f64],
    four_pi_r2_rho_face: &mut [f64],
    dln_p_dr_face: &mut [f64],
    dln_t_dr_face: &mut [f64],
    dln_rho_dr_face: &mut [f64],
    z: &mut [f64],
    typical_charge: &mut [f64],
    xm_face: &mut [f64],
    rad_accel_face: &mut [f64],
    g_rad: &mut [f64],
    log10_g_rad: &mut [f64],
) -> Result<Option<usize>, StarError> {
    for k in nzlo..=nzhi {
        do1(
            k,
            nzlo,
            nc,
            m,
            dln_p_dm_face,
            dln_t_dm_face,
            dln_rho_dm_face,
            abar,
            free_e,
            t,
            ln_t,
            rho,
            lnd,
            r_face,
            alfa_face,
            class_z,
            calculate_ionization,
            rho_face,
            t_face,
            four_pi_r2_rho_face,
            dln_p_dr_face,
            dln_t_dr_face,
            dln_rho_dr_face,
            typical_charge,
            rad_accel_face,
            g_rad,
        );
    }

    if nsmooth_typical_charge > 0 {
        // Upstream `diffusion_procs.f90:1098-1116` indexes `nzhi - 2`
        // unconditionally. When `nzhi == nzlo + 1`, `nzhi - 2 == nzlo - 1` is
        // out of bounds at `nzlo == 0` and uninitialized when
        // `calculate_ionization` is true (#288). When `nzlo > 0` and
        // `!calculate_ionization`, `typical_charge(:, nzlo - 1)` is defined
        // from `element_diffusion.f90:248-252` and upstream's stencil runs
        // verbatim.
        if nzhi < nzlo + 2
            && (nzhi <= nzlo || nzlo == 0 || calculate_ionization)
        {
            return Err(StarError::InvalidInput(format!(
                "setup_struct_info typical_charge smoothing reached upstream \
                 out-of-bounds/uninitialized read at nzhi-2 (nzlo={nzlo}, \
                 nzhi={nzhi}, calculate_ionization={calculate_ionization}; \
                 tracked under #288)"
            )));
        }
        for _pass in 0..nsmooth_typical_charge {
            for i in 0..nc {
                typical_charge[nzlo * nc + i] = (2.0
                    * typical_charge[nzlo * nc + i]
                    + typical_charge[(nzlo + 1) * nc + i])
                    / 3.0;
                for k in (nzlo + 1)..=(nzhi - 2) {
                    typical_charge[k * nc + i] = (typical_charge
                        [(k - 1) * nc + i]
                        + typical_charge[k * nc + i]
                        + typical_charge[(k + 1) * nc + i])
                        / 3.0;
                }
                typical_charge[(nzhi - 1) * nc + i] = (2.0
                    * typical_charge[(nzhi - 1) * nc + i]
                    + typical_charge[(nzhi - 2) * nc + i])
                    / 3.0;
                for k in ((nzlo + 1)..=(nzhi - 2)).rev() {
                    typical_charge[k * nc + i] = (typical_charge
                        [(k - 1) * nc + i]
                        + typical_charge[k * nc + i]
                        + typical_charge[(k + 1) * nc + i])
                        / 3.0;
                }
                typical_charge[nzhi * nc + i] =
                    typical_charge[(nzhi - 1) * nc + i];
            }
        }
    }

    xm_face[nzlo] = 0.0;
    for k in nzlo..=nzhi {
        for i in 0..nc {
            z[k * m + i] = typical_charge[k * nc + i];
        }
        z[k * m + nc] = -1.0;
        if k < nzhi {
            xm_face[k + 1] = xm_face[k] + cell_dm[k];
        }
    }

    if t_face[nzlo + 1] > max_t_for_radaccel {
        return Ok(None);
    }

    // `diffusion_procs.f90:1132-1139`: last face at or below
    // `max_T_for_radaccel` (0-based here).
    let mut kmax = nzhi;
    for k in (nzlo + 1)..=nzhi {
        if t_face[k] > max_t_for_radaccel {
            kmax = k - 1;
            break;
        }
    }

    // `diffusion_procs.f90:1141-1163`: `calc_g_rad_mombarg` or `calc_g_rad_hu`.
    // An unknown `op_mono_method` fails at dispatch
    // (`diffusion_procs.f90:1160-1163`, `#1199`).
    match op_mono.method()? {
        crate::controls::op_mono::OpMonoMethod::Mombarg => {
            let rad = rad_mombarg.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "setup_struct_info: radiative accelerations for \
                     op_mono_method = 'mombarg' reached without their inputs \
                     (diffusion_procs.f90:1142-1150)",
                ))
            })?;
            let emesh = {
                let raw =
                    op_mono.emesh_data_for_op_mono_path.trim_end_matches(' ');
                if raw.is_empty() {
                    std::env::var(
                        crate::controls::op_mono::ENV_OP_MONO_MASTER_GRID,
                    )
                    .unwrap_or_default()
                } else {
                    raw.to_owned()
                }
            };
            if emesh.is_empty() {
                return Err(StarError::InvalidInput(String::from(
                    "setup_struct_info: emesh_data_for_op_mono_path / \
                     MESA_OP_MONO_MASTER_GRID not set for op_mono_method = 'mombarg'",
                )));
            }
            let grid =
                spyres_kap::op_mono::call_load_op_master(Path::new(&emesh))
                    .map_err(|err| {
                        StarError::MicrophysicsError(format!(
                            "call_load_op_master('{emesh}') failed: {err}"
                        ))
                    })?;
            let master = MombargMasterView::from_master_grid(&grid)?;
            let cache_mutex = MOMBARG_GRAD_CACHE
                .get_or_init(|| Mutex::new(MombargGradCache::new(master.np)));
            let mut cache = cache_mutex
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if cache.np != master.np {
                *cache = MombargGradCache::new(master.np);
            }
            calc_g_rad_mombarg(
                nz,
                nzlo,
                nzhi,
                nc,
                m,
                kmax,
                rad,
                rho_face,
                r_face,
                t_face,
                alfa_face,
                &master,
                &mut cache,
                log10_g_rad,
                g_rad,
                rad_accel_face,
            )?;
            Ok(Some(kmax))
        }
        crate::controls::op_mono::OpMonoMethod::Hu => {
            let rad = rad_hu.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "setup_struct_info: radiative accelerations for \
                     op_mono_method = 'hu' reached without their inputs \
                     (diffusion_procs.f90:1151-1159)",
                ))
            })?;
            calc_g_rad_hu(
                nzlo,
                nzhi,
                nc,
                m,
                kmax,
                rad,
                rho_face,
                r_face,
                t_face,
                alfa_face,
                log10_g_rad,
                g_rad,
                rad_accel_face,
            )?;
            Ok(Some(kmax))
        }
    }
}

/// What `calc_g_rad_hu` needs beyond the face structure
/// (`diffusion_procs.f90:1464-1471`).
#[derive(Debug, Clone, Copy)]
pub struct RadAccelHu<'a> {
    /// The loaded OP4STARS data (`load_op_mono_data`, `diffusion.f90:192-201`).
    pub data: &'a spyres_kap::op_mono::Op4Stars,
    /// Class mass fractions `X(1:m, k)`, flat `(nz, m)`.
    pub x: &'a [f64],
    /// Class atomic masses `A(1:m)`.
    pub a: &'a [f64],
    /// Class atomic numbers, `chem_isos% Z(class_chem_id(1:nc))`.
    pub class_z: &'a [usize],
    /// `op_mono_factors(net_iso(class_chem_id(i)))` per class; `None` where
    /// the class representative is not in the net (`:1632-1639`).
    pub class_fac: &'a [Option<f64>],
    /// Face luminosity `s% L` (erg/s), length `nz`.
    pub l_face: &'a [f64],
    /// `diffusion_min_T_for_radaccel` (K).
    pub min_t_for_radaccel: f64,
    /// `diffusion_min_Z_for_radaccel`.
    pub min_z_for_radaccel: isize,
    /// `diffusion_max_Z_for_radaccel`.
    pub max_z_for_radaccel: isize,
    /// `diffusion_screening_for_radaccel`.
    pub screening: bool,
}

/// Bit pattern stored in `log10_g_rad` where `calc_g_rad_hu` leaves it unset:
/// the faces below `min_T_for_radaccel` (`diffusion_procs.f90:1540-1546`;
/// deferred `#929`). A quiet NaN with a payload no computation produces;
/// [`update_rad_accel_face`] errors on it.
pub const LOG10_G_RAD_UNSET_BITS: u64 = 0x7FF8_0000_0000_0286;

/// `calc_g_rad_hu` (`diffusion_procs.f90:1464-1591`): `log10_g_rad`, `g_rad`
/// and `rad_accel_face` for faces `nzlo+1..=kmax` (0-based), from
/// [`set1_g_rad_hu`] at each face.
///
/// Upstream runs the faces in an OpenMP loop with per-thread work arrays;
/// each face's result depends only on its own inputs (every work-array entry
/// read is written by the same call), so SPYRES evaluates them in parallel
/// and writes them, and prints the `ierr = 101` lines, in face order.
///
/// # Errors
/// As [`set1_g_rad_hu`].
#[allow(clippy::too_many_arguments)]
pub fn calc_g_rad_hu(
    nzlo: usize,
    nzhi: usize,
    nc: usize,
    m: usize,
    kmax: usize,
    rad: &RadAccelHu<'_>,
    rho_face: &[f64],
    r_face: &[f64],
    t_face: &[f64],
    alfa_face: &[f64],
    log10_g_rad: &mut [f64],
    g_rad: &mut [f64],
    rad_accel_face: &mut [f64],
) -> Result<(), StarError> {
    use rayon::prelude::*;

    // `:1503-1507`.
    for k in (kmax + 1)..=nzhi {
        for i in 0..nc {
            g_rad[k * nc + i] = 0.0;
            log10_g_rad[k * nc + i] = 1.0;
        }
    }
    for i in 0..nc {
        g_rad[nzlo * nc + i] = 0.0;
        log10_g_rad[nzlo * nc + i] = 1.0;
    }
    // `:1509-1518`.
    let iz: Vec<i32> = rad
        .class_z
        .iter()
        .map(|&z| i32::try_from(z).unwrap_or(i32::MAX))
        .collect();
    let iz_rad: Vec<i32> = iz
        .iter()
        .copied()
        .filter(|&z| {
            let z = z as isize;
            z >= rad.min_z_for_radaccel && z <= rad.max_z_for_radaccel
        })
        .collect();

    // `:1538-1582`.
    let faces: Vec<usize> = ((nzlo + 1)..=kmax).collect();
    let results: Vec<Result<Option<Set1>, StarError>> = faces
        .par_iter()
        .map(|&k| {
            if t_face[k] < rad.min_t_for_radaccel {
                return Ok(None);
            }
            let alfa = alfa_face[k];
            let beta = 1.0 - alfa;
            let x_face: Vec<f64> = (0..nc)
                .map(|j| {
                    alfa * rad.x[k * m + j] + beta * rad.x[(k - 1) * m + j]
                })
                .collect();
            set1_g_rad_hu(
                k,
                &iz,
                &iz_rad,
                t_face[k],
                rho_face[k],
                rad.l_face[k],
                r_face[k],
                rad.a,
                &x_face,
                rad.screening,
                rad.class_fac,
                rad.data,
            )
            .map(Some)
        })
        .collect();
    for (&k, res) in faces.iter().zip(results) {
        match res? {
            None => {
                // `:1540-1546`: `log10_g_rad(:,k)` is left unset (deferred
                // #929) and `g_rad(:,k)` keeps setup's zero.
                for j in 0..nc {
                    rad_accel_face[k * m + j] = 0.0;
                    log10_g_rad[k * nc + j] =
                        f64::from_bits(LOG10_G_RAD_UNSET_BITS);
                }
                rad_accel_face[k * m + nc] = 0.0;
            }
            Some(r) => {
                if let Some(line) = &r.message {
                    println!("{line}");
                }
                for j in 0..nc {
                    log10_g_rad[k * nc + j] = r.log10_g_rad[j];
                    g_rad[k * nc + j] = r.g_rad[j];
                    rad_accel_face[k * m + j] = g_rad[k * nc + j];
                }
                rad_accel_face[k * m + nc] = 0.0;
            }
        }
    }
    // `:1586-1589`.
    for j in 0..m {
        rad_accel_face[nzlo * m + j] = rad_accel_face[(nzlo + 1) * m + j];
    }
    Ok(())
}

/// What [`set1_g_rad_hu`] returns for one face.
#[derive(Debug, Clone)]
pub struct Set1 {
    /// `log10_g_rad(1:nc)`.
    pub log10_g_rad: Vec<f64>,
    /// `g_rad(1:nc)`.
    pub g_rad: Vec<f64>,
    /// The line upstream writes for `ierr = 101` (`:1669`).
    pub message: Option<String>,
}

/// `set1_g_rad_hu` (`diffusion_procs.f90:1594-1685`): the radiative
/// accelerations of the classes with `min_Z_for_radaccel <= Z <=
/// max_Z_for_radaccel` at one face, from `op_mono_get_radacc`; `log10_g_rad
/// = 1` and `g_rad = 0` for the other classes and where the density is out
/// of the OP range (`ierr = 101`, tolerated with a printed line).
///
/// # Errors
/// [`StarError::InvalidInput`] where upstream calls `mesa_error`: a class
/// representative missing from the net (`:1633-1639`), and any other
/// `op_mono_get_radacc` failure (`:1673`).
#[allow(clippy::too_many_arguments)]
pub fn set1_g_rad_hu(
    k: usize,
    iz: &[i32],
    iz_rad: &[i32],
    t: f64,
    rho: f64,
    l: f64,
    r: f64,
    a: &[f64],
    x: &[f64],
    screening: bool,
    class_fac: &[Option<f64>],
    data: &spyres_kap::op_mono::Op4Stars,
) -> Result<Set1, StarError> {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    use spyres_kap::op_mono::{op_mono_get_radacc, OpMonoArgs, OpMonoError};

    let nc = iz.len();
    // `:1627-1643`.
    let mut tot = 0.0_f64;
    let mut fa = vec![0.0_f64; nc];
    let mut fac = vec![0.0_f64; nc];
    for i in 0..nc {
        fa[i] = x[i] / a[i];
        tot += fa[i];
        fac[i] = class_fac[i].ok_or_else(|| {
            StarError::InvalidInput(format!(
                "set1_g_rad: bad class_chem_id? class {} is not in the net \
                 (diffusion_procs.f90:1633-1639, mesa_error)",
                i + 1
            ))
        })?;
    }
    for f in &mut fa {
        *f /= tot;
    }
    // `:1645-1647`.
    let log_t = spyres_math::log10(t);
    let log_rho = spyres_math::log10(rho);
    let flux = l / (PI4 * r * r);
    let args = OpMonoArgs {
        nel: nc,
        izzp: iz.to_vec(),
        fap: fa,
        fac,
    };
    let res = op_mono_get_radacc(
        data, iz_rad, &args, flux, log_t, log_rho, screening,
    );
    // `:1662-1665`.
    let mut g_rad = vec![0.0_f64; nc];
    let mut log10_g_rad = vec![1.0_f64; nc];
    let grl1 = match res {
        Ok(r) => r.grl1,
        // `:1667-1671`.
        Err(OpMonoError::Ierr(101, _)) => {
            let message = format!(
                "{}{:>12}{}{}",
                a55("op_mono_get_radacc bad logT logRho"),
                k + 1,
                d26_16(log_t),
                d26_16(log_rho)
            );
            return Ok(Set1 {
                log10_g_rad,
                g_rad,
                message: Some(message),
            });
        }
        // `:1673`.
        Err(e) => {
            return Err(StarError::InvalidInput(format!(
                "set1_g_rad at face {}: op_mono_get_radacc failed ({e}); \
                 upstream calls mesa_error (diffusion_procs.f90:1673)",
                k + 1
            )));
        }
    };
    // `:1675-1683`.
    for (ii, &z) in iz_rad.iter().enumerate() {
        if let Some(i) = iz.iter().position(|&zi| zi == z) {
            log10_g_rad[i] = grl1[ii];
            g_rad[i] = spyres_math::exp10(grl1[ii]);
        }
    }
    Ok(Set1 {
        log10_g_rad,
        g_rad,
        message: None,
    })
}

/// `update_rad_accel_face` (`diffusion_procs.f90:1687-1713`):
/// `rad_accel_face(i, k) = pow(10d0, log10_g_rad(i, k))` for faces
/// `nzlo+1..=kmax` (0-based), then the `nzlo` row copied from `nzlo+1`.
///
/// `pow` is `math_lib`'s, [`spyres_math::pow`]; `calc_g_rad_hu` sets the
/// same accelerations with `exp10` (`:1679`). The classes outside
/// `min_Z..max_Z_for_radaccel`, and every class at a face where the density
/// was out of the OP range, have `log10_g_rad = 1` and `g_rad = 0`, so here
/// they get `rad_accel_face = 10` (deferred bug `#928`).
///
/// # Errors
/// [`StarError::InvalidInput`] where `log10_g_rad` was left unset, at faces
/// below `min_T_for_radaccel` (`:1540-1546`; `#169`, deferred
/// `#929`).
pub fn update_rad_accel_face(
    nzlo: usize,
    nc: usize,
    m: usize,
    kmax: usize,
    log10_g_rad: &[f64],
    rad_accel_face: &mut [f64],
) -> Result<(), StarError> {
    for k in (nzlo + 1)..=kmax {
        for i in 0..nc {
            let lg = log10_g_rad[k * nc + i];
            if lg.to_bits() == LOG10_G_RAD_UNSET_BITS {
                return Err(StarError::InvalidInput(format!(
                    "update_rad_accel_face reads log10_g_rad({}, {}), which \
                     calc_g_rad_hu leaves unset below min_T_for_radaccel \
                     (diffusion_procs.f90:1540-1546, 1703; #169, \
                     #929)",
                    i + 1,
                    k + 1
                )));
            }
            rad_accel_face[k * m + i] = spyres_math::pow(10.0, lg);
        }
        rad_accel_face[k * m + nc] = 0.0;
    }
    for j in 0..m {
        rad_accel_face[nzlo * m + j] = rad_accel_face[(nzlo + 1) * m + j];
    }
    Ok(())
}

/// Maps diffused class mass fractions `X` back onto individual network
/// isotopes `xa` proportionally to `X / X_init` and renormalizes each zone
/// (`diffusion_procs.f90:1716-1744`).
///
/// # Errors
///
/// Returns [`StarError::ConvergenceFailure`] if any `X_init` entry or
/// post-update zone mass-fraction sum is non-positive or non-finite.
#[allow(clippy::too_many_arguments)]
pub fn set_new_xa(
    nzlo: usize,
    nzhi: usize,
    species: usize,
    nc: usize,
    m: usize,
    class: &[usize],
    x_init: &[f64],
    x: &[f64],
    xa: &mut [f64],
) -> Result<(), StarError> {
    for k in nzlo..=nzhi {
        for (j, &cls) in class.iter().enumerate().take(species) {
            let xi0 = x_init[k * nc + cls];
            if xi0 <= 0.0 || !xi0.is_finite() {
                return Err(StarError::ConvergenceFailure(format!(
                    "non-positive or non-finite X_init({cls},{k})={xi0:e} in set_new_xa"
                )));
            }
            xa[k * species + j] = xa[k * species + j] * x[k * m + cls] / xi0;
        }
        let mut tmp = 0.0;
        for j in 0..species {
            tmp += xa[k * species + j];
        }
        if tmp <= 0.0 || !tmp.is_finite() {
            return Err(StarError::ConvergenceFailure(format!(
                "invalid mass-fraction sum {tmp:e} at zone {k} in set_new_xa"
            )));
        }
        for j in 0..species {
            xa[k * species + j] /= tmp;
        }
    }
    Ok(())
}
