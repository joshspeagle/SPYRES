// SPDX-License-Identifier: GPL-3.0-or-later
//! Shared pulsation grid construction, cell-to-face interpolation, composition
//! double-point splitting, $T(\tau)$ atmosphere attachment, and central
//! $r \to 0$ parabolic extrapolation (`star/private/pulse_utils.f90` and
//! `star_utils.f90`, resolving Issue #4).

use spyres_const::{FOUR_THIRDS_PI, PI, PI4};
use spyres_eos::{I_GAMMA1, NUM_EOS_BASIC_RESULTS};

use crate::pulse::gyre_data::{GyreDataError, GyreDataInput};
use crate::state::model::StarModel;

/// Canonical 16 light-element species exported across `FGONG` and `OSC`.
pub const PULSE_ISO_NAMES: [&str; 16] = [
    "h1", "h2", "he3", "he4", "li7", "be7", "be9", "c12", "c13", "n14", "n15",
    "o16", "o17", "o18", "ne20", "si28",
];

/// Configuration options for constructing a [`PulsePoint`] sequence (`pulse_utils.f90`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulseExportOptions {
    /// Prepend central point ($r = 0$) via parabolic extrapolation.
    pub add_center_point: bool,
    /// Retain outermost photospheric/surface point in exported grid.
    pub keep_surface_point: bool,
    /// Attach integrated $T(\tau)$ atmosphere grid above $k = 0$.
    pub add_atmosphere: bool,
    /// Insert composition-discontinuity double points where $|\nabla_\mu| > \text{grad\_mu\_threshold}$.
    pub add_double_points: bool,
    /// Minimum $|\nabla_\mu|$ threshold triggering composition double points.
    pub grad_mu_threshold: f64,
    /// Maximum number of composition double points (`0` for unlimited).
    pub max_double_points: usize,
    /// Interpolate $\rho$ at double points rather than reconstructing via EOS.
    pub interpolate_rho: bool,
}

impl Default for PulseExportOptions {
    fn default() -> Self {
        Self {
            add_center_point: true,
            keep_surface_point: true,
            add_atmosphere: false,
            add_double_points: false,
            grad_mu_threshold: 10.0,
            max_double_points: 0,
            interpolate_rho: true,
        }
    }
}

/// Pulsation profile point containing physical, thermodynamic, nuclear, and
/// dimensionless Dziembowski variables $(V, V_g, A_*, U, c_1)$.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PulsePoint {
    /// Radius $r$ ($\mathrm{cm}$).
    pub r: f64,
    /// Interior mass $m(r)$ ($\mathrm{g}$).
    pub m: f64,
    /// Luminosity $L(r)$ ($\mathrm{erg\,s^{-1}}$).
    pub lum: f64,
    /// Total pressure $P$ ($\mathrm{dyn\,cm^{-2}}$).
    pub p: f64,
    /// Gas pressure $P_{\mathrm{gas}}$ ($\mathrm{dyn\,cm^{-2}}$).
    pub pgas: f64,
    /// Temperature $T$ ($\mathrm{K}$).
    pub t: f64,
    /// Mass density $\rho$ ($\mathrm{g\,cm^{-3}}$).
    pub rho: f64,
    /// Actual temperature gradient $\nabla_T$.
    pub grad_t: f64,
    /// Radiative temperature gradient $\nabla_{\mathrm{rad}}$.
    pub grad_r: f64,
    /// Squared Brunt-Vaisala buoyancy frequency $N^2$ ($\mathrm{s^{-2}}$).
    pub n2: f64,
    /// First adiabatic exponent $\Gamma_1$.
    pub gamma1: f64,
    /// Adiabatic temperature gradient $\nabla_{\mathrm{ad}}$.
    pub grad_ad: f64,
    /// Thermal expansion coefficient $\delta = -(\partial\ln\rho/\partial\ln T)_P$.
    pub delta: f64,
    /// Specific heat at constant volume $c_V$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub cv: f64,
    /// Specific heat at constant pressure $c_P$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub cp: f64,
    /// Density logarithmic pressure derivative $\chi_\rho = (\partial\ln P/\partial\ln\rho)_T$.
    pub chi_rho: f64,
    /// Temperature logarithmic pressure derivative $\chi_T = (\partial\ln P/\partial\ln T)_\rho$.
    pub chi_t: f64,
    /// Reciprocal mean molecular weight per free electron $1/\mu_e$.
    pub rec_mu_e: f64,
    /// Specific entropy $s$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub entropy: f64,
    /// Rosseland mean opacity $\kappa$ ($\mathrm{cm^2\,g^{-1}}$).
    pub kap: f64,
    /// Temperature opacity derivative $\kappa_T = (\partial\ln\kappa/\partial\ln T)_\rho$.
    pub kap_t: f64,
    /// Density opacity derivative $\kappa_\rho = (\partial\ln\kappa/\partial\ln\rho)_T$.
    pub kap_rho: f64,
    /// Nuclear energy generation rate $\epsilon_{\mathrm{nuc}}$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eps_nuc: f64,
    /// Total energy generation rate $\epsilon_{\mathrm{nuc}} + \epsilon_{\mathrm{grav}}$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eps: f64,
    /// Temperature derivative of nuclear heating $(\partial\epsilon_{\mathrm{nuc}}/\partial\ln T)_\rho$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eps_t: f64,
    /// Density derivative of nuclear heating $(\partial\epsilon_{\mathrm{nuc}}/\partial\ln\rho)_T$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eps_rho: f64,
    /// Gravothermal energy generation rate $\epsilon_{\mathrm{grav}}$ ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
    pub eps_grav: f64,
    /// Angular rotation frequency $\Omega$ ($\mathrm{rad\,s^{-1}}$).
    pub omega: f64,
    /// Optical depth $\tau$.
    pub tau: f64,
    /// Pressure scale height $H_P$ ($\mathrm{cm}$).
    pub scale_height: f64,
    /// Hydrogen mass fraction $X$.
    pub x_h1: f64,
    /// Helium-4 mass fraction $Y$.
    pub x_he4: f64,
    /// Metal mass fraction $Z$.
    pub z_metal: f64,
    /// Radius times hydrogen mass fraction $r X$ ($\mathrm{cm}$).
    pub r_x_h1: f64,
    /// Composition derivative $(\partial\ln\Gamma_1/\partial\ln\rho)_P$.
    pub dln_gamma1_dlnrho: f64,
    /// Pressure derivative $(\partial\ln\Gamma_1/\partial\ln P)_\rho$.
    pub dln_gamma1_dlnp: f64,
    /// Helium derivative $(\partial\ln\Gamma_1/\partial Y)_P$.
    pub dln_gamma1_dy: f64,
    /// Mass fractions for the 16 canonical [`PULSE_ISO_NAMES`] species.
    pub x_iso: [f64; 16],
    /// Dimensionless homology variable $V = G m \rho / (r P)$.
    pub v_dziem: f64,
    /// Dimensionless homology variable $V_g = V / \Gamma_1$.
    pub v_g: f64,
    /// Dimensionless Schwarzschild discriminant $A_* = r N^2 / g$.
    pub a_star: f64,
    /// Dimensionless homology variable $U = 4\pi r^3 \rho / m$.
    pub u_dziem: f64,
    /// Dimensionless dynamical frequency squared ratio $c_1 = (r/R_*)^3 (M_*/m)$.
    pub c_1: f64,
}

/// Parabolically extrapolates $v(r) = v_c + a r^2$ to $r = 0$
/// (`eval_center`, `star/private/pulse_utils.f90:354-404`).
#[must_use]
pub fn eval_center_parabolic(
    r_in: f64,
    r_out: f64,
    v_in: f64,
    v_out: f64,
) -> f64 {
    let (r2_in, r2_out) = (r_in * r_in, r_out * r_out);
    (v_in * r2_out - v_out * r2_in) / (r2_out - r2_in)
}

/// Evaluates $\mathrm{d}^2 v / \mathrm{d}r^2|_{r=0}$ from the parabolic fit
/// (`eval_center_d2`, `star/private/pulse_utils.f90:485-523`).
#[must_use]
pub fn eval_center_d2(r_in: f64, r_out: f64, v_in: f64, v_out: f64) -> f64 {
    2.0 * (v_out - v_in) / (r_out * r_out - r_in * r_in)
}

/// Evaluates the mass-conserving central density $\rho_c$
/// (`eval_center_rho`, `star/private/pulse_utils.f90:463-482`).
#[must_use]
pub fn eval_center_rho(model: &StarModel, k_b: usize) -> f64 {
    let r1 = model.rmid[k_b];
    let rho1 = model.rho[k_b];
    let m1 = model.m[k_b] - 0.5 * model.dm[k_b];
    3.0 * (5.0 * m1 / (PI * r1 * r1 * r1) - 4.0 * rho1) / 8.0
}

/// 1-based `set_segment_indices(s, k_a, k_b, include_last_face)`
/// (`star/private/pulse_utils.f90:42-133`), including
/// `max_number_of_double_points > 0` capping via `spyres_num::qsort_index`.
///
/// Returns `(k_a, k_b)` 1-based segment index vectors of shape `(n_sg,)`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `add_double_points_to_pulse_data`
/// is enabled on a model with fewer than 2 zones.
pub fn set_segment_indices_strict(
    s: &GyreDataInput<'_>,
    include_last_face: bool,
) -> Result<(Vec<usize>, Vec<usize>), GyreDataError> {
    let nz = s.r.len();
    let mut mask = vec![false; nz + 1];
    if s.add_double_points_to_pulse_data {
        if nz < 2 {
            return Err(GyreDataError::Upstream(
                "set_segment_indices: nz < 2 with add_double_points_to_pulse_data",
            ));
        }
        let mut grad_mu = vec![0.0_f64; nz + 1];
        grad_mu[1] = 0.0;
        for k in 2..nz {
            grad_mu[k] = spyres_math::log(s.mu[k - 1] / s.mu[k - 2])
                / spyres_math::log(s.peos[k - 1] / s.peos[k - 2]);
        }
        // After `do k = 2, s%nz-1`, k = s%nz (`star/private/pulse_utils.f90:72-76`).
        grad_mu[nz] = if include_last_face {
            spyres_math::log(s.mu[nz - 1] / s.mu[nz - 2])
                / spyres_math::log(s.peos[nz - 1] / s.peos[nz - 2])
        } else {
            0.0
        };
        for k in 1..=nz {
            mask[k] = grad_mu[k].abs() > s.threshold_grad_mu_for_double_point;
        }
        if s.max_number_of_double_points > 0 {
            let n_mk = usize::try_from(s.max_number_of_double_points)
                .unwrap_or(0)
                .min(nz);
            let keys: Vec<f64> =
                grad_mu[1..=nz].iter().map(|&g| -g.abs()).collect();
            let order = spyres_num::qsort_index(&keys);
            for &idx0 in &order[n_mk..] {
                mask[idx0 + 1] = false;
            }
        }
    }
    let mut k_a = vec![1usize];
    let mut k_b = Vec::new();
    for k in 1..=nz {
        if mask[k] {
            k_b.push(k - 1);
            k_a.push(k);
        }
    }
    k_b.push(nz);
    Ok((k_a, k_b))
}

/// `interp_val_to_pt(v, k, sz, dq, str)` (`star/private/star_utils.f90:779-811`)
/// on 1-based slices `v`, `dq` of length `sz`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `interp_4_to_1` fails.
pub(crate) fn interp_val_to_pt_strict(
    v: &[f64],
    k: usize,
    sz: usize,
    dq: &[f64],
) -> Result<f64, GyreDataError> {
    if k == 1 {
        return Ok(v[0]);
    }
    if k > 2 && k < sz {
        return spyres_interp1d::interp_4_to_1(
            0.5 * (dq[k - 3] + dq[k - 2]),
            0.5 * (dq[k - 2] + dq[k - 1]),
            0.5 * (dq[k - 1] + dq[k]),
            0.5 * dq[k - 3] + dq[k - 2],
            v[k - 3],
            v[k - 2],
            v[k - 1],
            v[k],
        )
        .map_err(|_| GyreDataError::Upstream("interp_val_to_pt"));
    }
    Ok((v[k - 1] * dq[k - 2] + v[k - 2] * dq[k - 1]) / (dq[k - 2] + dq[k - 1]))
}

/// 1-based `eval_face(dq, v, k, k_a, k_b, v_lo, v_hi)`
/// (`star/private/pulse_utils.f90:136-189`), where `dq` and `v` have shape
/// `(nz,)` (dimensionless mass fractions and arbitrary units).
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `k_b < k_a`, `k` is out of
/// `k_a..=k_b + 1`, or cubic interpolation fails.
pub fn eval_face_opt(
    dq: &[f64],
    v: &[f64],
    k: usize,
    k_a: usize,
    k_b: usize,
    v_lo: Option<f64>,
    v_hi: Option<f64>,
) -> Result<f64, GyreDataError> {
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_face: invalid segment indices",
        ));
    }
    if k < k_a || k > k_b + 1 {
        return Err(GyreDataError::Upstream(
            "eval_face: out-of-bounds interpolation",
        ));
    }
    let mut v_face = if k_b == k_a {
        v[k_a - 1]
    } else if k == k_a {
        v[k_a - 1]
            - dq[k_a - 1] * (v[k_a] - v[k_a - 1]) / (dq[k_a] + dq[k_a - 1])
    } else if k == k_a + 1 {
        v[k_a - 1]
            + dq[k_a - 1] * (v[k_a] - v[k_a - 1]) / (dq[k_a] + dq[k_a - 1])
    } else if k == k_b {
        v[k_b - 1]
            - dq[k_b - 1] * (v[k_b - 1] - v[k_b - 2])
                / (dq[k_b - 1] + dq[k_b - 2])
    } else if k == k_b + 1 {
        v[k_b - 1]
            + dq[k_b - 1] * (v[k_b - 1] - v[k_b - 2])
                / (dq[k_b - 1] + dq[k_b - 2])
    } else {
        interp_val_to_pt_strict(
            &v[k_a - 1..k_b],
            k - k_a + 1,
            k_b - k_a + 1,
            &dq[k_a - 1..k_b],
        )?
    };
    if let Some(lo) = v_lo {
        v_face = if v_face > lo { v_face } else { lo };
    }
    if let Some(hi) = v_hi {
        v_face = if v_face < hi { v_face } else { hi };
    }
    Ok(v_face)
}

/// 1-based `eval_face(dq, v, k, k_a, k_b)` with no limits
/// (`star/private/pulse_utils.f90:136-189`), where `dq` and `v` have shape
/// `(nz,)`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `k_b < k_a`, `k` is out of
/// `k_a..=k_b + 1`, or cubic interpolation fails.
pub fn eval_face_strict(
    dq: &[f64],
    v: &[f64],
    k: usize,
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    eval_face_opt(dq, v, k, k_a, k_b, None, None)
}

/// 1-based `eval_face_X(s, i, k, k_a, k_b)`
/// (`star/private/pulse_utils.f90:192-245`), where `xa` has shape
/// `(nz * species,)` stored row-major as
/// `xa[(zone_1based - 1) * species + (i_1based - 1)]`, `dq` has shape `(nz,)`,
/// and `i_1based == 0` represents an absent species (`0.0`).
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] on invalid segment bounds or
/// out-of-bounds `k`.
pub fn eval_face_x(
    xa: &[f64],
    species: usize,
    i_1based: usize,
    dq: &[f64],
    k: usize,
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_face_X: invalid segment indices",
        ));
    }
    if k < k_a || k > k_b + 1 {
        return Err(GyreDataError::Upstream(
            "eval_face_X: out-of-bounds interpolation",
        ));
    }
    if i_1based == 0 {
        return Ok(0.0);
    }
    let j = i_1based - 1;
    let x_at = |zone: usize| xa[(zone - 1) * species + j];
    let x_face = if k_b == k_a {
        x_at(k_a)
    } else if k == k_a {
        x_at(k_a)
            - dq[k_a - 1] * (x_at(k_a + 1) - x_at(k_a))
                / (dq[k_a] + dq[k_a - 1])
    } else if k == k_a + 1 {
        x_at(k_a)
            + dq[k_a - 1] * (x_at(k_a + 1) - x_at(k_a))
                / (dq[k_a] + dq[k_a - 1])
    } else if k == k_b {
        x_at(k_b)
            - dq[k_b - 1] * (x_at(k_b) - x_at(k_b - 1))
                / (dq[k_b - 1] + dq[k_b - 2])
    } else if k == k_b + 1 {
        x_at(k_b)
            + dq[k_b - 1] * (x_at(k_b) - x_at(k_b - 1))
                / (dq[k_b - 1] + dq[k_b - 2])
    } else {
        let col: Vec<f64> = (k_a..=k_b).map(x_at).collect();
        interp_val_to_pt_strict(
            &col,
            k - k_a + 1,
            k_b - k_a + 1,
            &dq[k_a - 1..k_b],
        )?
    };
    Ok(limit(x_face, 0.0, 1.0))
}

/// 1-based `eval_face_A_ast(s, k, k_a, k_b)` (dimensionless)
/// (`star/private/pulse_utils.f90:248-298`).
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] on invalid segment bounds,
/// out-of-bounds `k`, or when `calculate_Brunt_N2` is false.
pub fn eval_face_a_ast_strict(
    s: &GyreDataInput<'_>,
    k: usize,
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_face_A_ast: invalid segment indices",
        ));
    }
    if k < k_a || k > k_b + 1 {
        return Err(GyreDataError::Upstream(
            "eval_face_A_ast: out-of-bounds interpolation",
        ));
    }
    if !s.calculate_brunt_n2 {
        return Err(GyreDataError::Upstream(
            "eval_face_A_ast: must have calculate_Brunt_N2 = .true.",
        ));
    }
    let a_at = |f: usize| s.brunt_n2[f - 1] * s.r[f - 1] / s.grav[f - 1];
    Ok(if k_b == k_a {
        a_at(k)
    } else if k == k_a {
        let a1 = a_at(k_a + 1);
        let a2 = a_at(k_a + 2);
        a1 - s.dq[k_a - 1] * (a2 - a1) / s.dq[k_a]
    } else if k == k_b + 1 {
        let a1 = s.brunt_n2[k_b - 2] * s.r[k_b - 2] / s.grav[k_b - 1];
        let a2 = s.brunt_n2[k_b - 1] * s.r[k_b - 1] / s.grav[k_b - 1];
        a2 + s.dq[k_b - 1] * (a2 - a1) / s.dq[k_b - 2]
    } else {
        a_at(k)
    })
}

/// 1-based `eval_face_rho(s, k, k_a, k_b)` ($\mathrm{g\,cm^{-3}}$)
/// (`star/private/pulse_utils.f90:301-351`).
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] on invalid segment bounds or
/// out-of-bounds `k`.
pub fn eval_face_rho_strict(
    s: &GyreDataInput<'_>,
    k: usize,
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_face_rho: invalid segment indices",
        ));
    }
    if k < k_a || k > k_b + 1 {
        return Err(GyreDataError::Upstream(
            "eval_face_rho: out-of-bounds interpolation",
        ));
    }
    if k_b == k_a {
        return Ok(s.rho[k - 1]);
    }
    let (r, dm, dlnr) = if k == k_a {
        let r = s.r[k_a - 1];
        (r, 0.5 * s.dm[k_a - 1], 1.0 - s.rmid[k_a - 1] / r)
    } else if k == k_b + 1 {
        let r = s.r[k_b];
        (r, 0.5 * s.dm[k_b - 1], s.rmid[k_b - 1] / r - 1.0)
    } else {
        let r = s.r[k - 1];
        (
            r,
            0.5 * (s.dm[k - 1] + s.dm[k - 2]),
            (s.rmid[k - 2] - s.rmid[k - 1]) / r,
        )
    };
    Ok(dm / (PI4 * r * r * r * dlnr))
}

/// `MAX(v, lo)` and `MIN(v, hi)` of optional bounds (`star/private/pulse_utils.f90:178-184`).
pub(crate) fn limit(v: f64, lo: f64, hi: f64) -> f64 {
    let v = if v > lo { v } else { lo };
    if v < hi {
        v
    } else {
        hi
    }
}

/// 1-based `eval_center(r, v, k_a, k_b, v_lo, v_hi)`
/// (`star/private/pulse_utils.f90:354-404`), where `r` ($\mathrm{cm}$) and `v`
/// have shape `(nz,)`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `k_b < k_a`.
pub fn eval_center_opt(
    r: &[f64],
    v: &[f64],
    k_a: usize,
    k_b: usize,
    v_lo: Option<f64>,
    v_hi: Option<f64>,
) -> Result<f64, GyreDataError> {
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_center: invalid segment indices",
        ));
    }
    let mut v_center = if k_a == k_b {
        v[k_a - 1]
    } else {
        let r_1 = r[k_b - 1];
        let r_2 = r[k_b - 2];
        let v_1 = v[k_b - 1];
        let v_2 = v[k_b - 2];
        (v_1 * r_2 * r_2 - v_2 * r_1 * r_1) / (r_2 * r_2 - r_1 * r_1)
    };
    if let Some(lo) = v_lo {
        v_center = if v_center > lo { v_center } else { lo };
    }
    if let Some(hi) = v_hi {
        v_center = if v_center < hi { v_center } else { hi };
    }
    Ok(v_center)
}

/// 1-based `eval_center(r, v, k_a, k_b)` with no limits
/// (`star/private/pulse_utils.f90:354-404`), where `r` ($\mathrm{cm}$) and `v`
/// have shape `(nz,)`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `k_b < k_a`.
pub fn eval_center_strict(
    r: &[f64],
    v: &[f64],
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    eval_center_opt(r, v, k_a, k_b, None, None)
}

/// 1-based `eval_center_X(s, i, k_a, k_b)` (dimensionless mass fraction)
/// (`star/private/pulse_utils.f90:407-460`), where `xa` has shape
/// `(nz * species,)`, `rmid` ($\mathrm{cm}$) has shape `(nz,)`, and
/// `i_1based == 0` returns `0.0`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `i_1based >= 1` and `k_b < k_a`.
pub fn eval_center_x(
    xa: &[f64],
    species: usize,
    i_1based: usize,
    rmid: &[f64],
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    if i_1based == 0 {
        return Ok(0.0);
    }
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_center: invalid segment indices",
        ));
    }
    let j = i_1based - 1;
    let x_at = |zone: usize| xa[(zone - 1) * species + j];
    let x_center = if k_a == k_b {
        x_at(k_a)
    } else {
        let r_1 = rmid[k_b - 1];
        let r_2 = rmid[k_b - 2];
        let x_1 = x_at(k_b);
        let x_2 = x_at(k_b - 1);
        (x_1 * r_2 * r_2 - x_2 * r_1 * r_1) / (r_2 * r_2 - r_1 * r_1)
    };
    Ok(limit(x_center, 0.0, 1.0))
}

/// 1-based `eval_center_rho(s, k_b)` ($\mathrm{g\,cm^{-3}}$)
/// (`star/private/pulse_utils.f90:463-482`).
#[must_use]
pub fn eval_center_rho_strict(s: &GyreDataInput<'_>, k_b: usize) -> f64 {
    let r_1 = s.rmid[k_b - 1];
    let rho_1 = s.rho[k_b - 1];
    let m_1 = s.m[k_b - 1] - 0.5 * s.dm[k_b - 1];
    3.0 * (5.0 * m_1 / (PI * r_1 * r_1 * r_1) - 4.0 * rho_1) / 8.0
}

/// 1-based `eval_center_d2(r, v, k_a, k_b)` ($\mathrm{cm^{-2}}$ times units of
/// `v`) (`star/private/pulse_utils.f90:485-523`), where `r` ($\mathrm{cm}$) and
/// `v` have shape `(nz,)`.
///
/// # Errors
///
/// Returns [`GyreDataError::Upstream`] if `k_b < k_a`.
pub fn eval_center_d2_strict(
    r: &[f64],
    v: &[f64],
    k_a: usize,
    k_b: usize,
) -> Result<f64, GyreDataError> {
    if k_b < k_a {
        return Err(GyreDataError::Upstream(
            "eval_center_d2: invalid segment indices",
        ));
    }
    Ok(if k_a == k_b {
        0.0
    } else {
        let r_1 = r[k_b - 1];
        let r_2 = r[k_b - 2];
        let v_1 = v[k_b - 1];
        let v_2 = v[k_b - 2];
        2.0 * (v_2 - v_1) / (r_2 * r_2 - r_1 * r_1)
    })
}

/// Partitions `0..nz` into continuous composition segments `(k_a, k_b)` split at
/// faces where $|\nabla_\mu(k)| > \text{grad\_mu\_threshold}$ (`set_segment_indices`,
/// `star/private/pulse_utils.f90:42-133`).
#[must_use]
pub fn set_segment_indices(
    model: &StarModel,
    add_double_points: bool,
    grad_mu_threshold: f64,
    max_double_points: usize,
    include_last_face: bool,
) -> Vec<(usize, usize)> {
    let nz = model.nz;
    if nz == 0 {
        return Vec::new();
    }
    if !add_double_points || nz < 2 {
        return vec![(0, nz - 1)];
    }
    let k_end = if include_last_face { nz } else { nz - 1 };
    let mut grad_mu = vec![0.0_f64; nz];
    for k in 1..k_end {
        grad_mu[k] = if (model.peos[k] - model.peos[k - 1]).abs() > 0.0
            && model.peos[k] > 0.0
            && model.peos[k - 1] > 0.0
            && model.mu[k] > 0.0
            && model.mu[k - 1] > 0.0
        {
            spyres_math::log(model.mu[k] / model.mu[k - 1])
                / spyres_math::log(model.peos[k] / model.peos[k - 1])
        } else {
            0.0
        };
    }
    let mut mask = vec![false; nz];
    for k in 1..k_end {
        mask[k] = grad_mu[k].abs() > grad_mu_threshold;
    }
    if max_double_points > 0 {
        let n_mk = max_double_points.min(nz);
        let keys: Vec<f64> = grad_mu.iter().map(|&g| -g.abs()).collect();
        let order = spyres_num::qsort_index(&keys);
        for &idx in &order[n_mk..] {
            mask[idx] = false;
        }
    }
    let mut segs = Vec::new();
    let mut k_a = 0;
    for (k, &is_dp) in mask.iter().enumerate() {
        if is_dp && k > k_a {
            segs.push((k_a, k - 1));
            k_a = k;
        }
    }
    segs.push((k_a, nz - 1));
    segs
}

/// Evaluates cell-centered slice `v` at face `k` (0-based) using cells `k_a..=k_b`
/// (`eval_face`, `star/private/pulse_utils.f90:136-189`).
#[must_use]
pub fn eval_face(
    dq: &[f64],
    v: &[f64],
    k: usize,
    k_a: usize,
    k_b: usize,
    v_lo: Option<f64>,
    v_hi: Option<f64>,
) -> f64 {
    let k_eff = k.clamp(k_a, k_b + 1);
    eval_face_opt(dq, v, k_eff + 1, k_a + 1, k_b + 1, v_lo, v_hi)
        .unwrap_or(v[k_a])
}

/// Evaluates $A^* = r N^2 / g$ at 0-based face `k` within segment `(k_a, k_b)`
/// (`eval_face_A_ast`, `star/private/pulse_utils.f90:248-298`).
#[must_use]
pub fn eval_face_a_ast(
    model: &StarModel,
    k: usize,
    k_a: usize,
    k_b: usize,
) -> f64 {
    let a_at =
        |idx: usize| model.brunt_n2[idx] * model.r[idx] / model.grav[idx];
    if k_a >= k_b {
        a_at(k.min(model.nz - 1))
    } else if k <= k_a {
        if k_a + 2 < model.nz {
            let (a1, a2) = (a_at(k_a + 1), a_at(k_a + 2));
            a1 - model.dq[k_a] * (a2 - a1) / model.dq[k_a + 1]
        } else {
            a_at(k_a)
        }
    } else if k == k_b + 1 && k_b >= 1 {
        let a1 = model.brunt_n2[k_b - 1] * model.r[k_b - 1] / model.grav[k_b];
        let a2 = model.brunt_n2[k_b] * model.r[k_b] / model.grav[k_b];
        a2 + model.dq[k_b] * (a2 - a1) / model.dq[k_b - 1]
    } else {
        a_at(k.min(model.nz - 1))
    }
}

fn zone_iso_fractions(
    model: &StarModel,
    k: usize,
) -> (f64, f64, f64, [f64; 16]) {
    let spec = model.species;
    let mut x_iso = [0.0_f64; 16];
    for (idx, &name) in PULSE_ISO_NAMES.iter().enumerate() {
        if let Some(j) = model.iso_names.iter().position(|s| s == name) {
            x_iso[idx] = model.xa[k * spec + j].clamp(0.0, 1.0);
        }
    }
    let fallback_h = if x_iso[0] > 0.0 {
        x_iso[0]
    } else {
        model.xa.get(k * spec).copied().unwrap_or(0.7)
    };
    let fallback_he = if x_iso[3] > 0.0 {
        x_iso[3]
    } else {
        model.xa.get(k * spec + 2).copied().unwrap_or(0.28)
    };
    let x_h1 = model
        .xh_mass
        .get(k)
        .copied()
        .filter(|&v| v > 0.0)
        .unwrap_or(fallback_h);
    let x_he4 = model
        .yhe_mass
        .get(k)
        .copied()
        .filter(|&v| v > 0.0)
        .unwrap_or(fallback_he);
    if x_iso[0] <= 0.0 {
        x_iso[0] = x_h1;
    }
    if x_iso[3] <= 0.0 {
        x_iso[3] = x_he4;
    }
    (
        x_h1,
        x_he4,
        (1.0 - x_h1 - x_he4 - x_iso[2]).clamp(0.0, 1.0),
        x_iso,
    )
}

fn eval_gamma1_partials(model: &StarModel, k: usize) -> (f64, f64, f64) {
    let (g1, cr, ct) = (
        model.gamma1[k].max(1.0),
        model.chi_rho[k].max(1.0e-30),
        model.chi_t[k].max(1.0e-30),
    );
    let dg1_dlnd = model
        .eos_d_dlnd
        .get(k)
        .filter(|r| r.len() == NUM_EOS_BASIC_RESULTS)
        .map_or(0.0, |r| r[I_GAMMA1]);
    let dg1_dlnt = model
        .eos_d_dlnt
        .get(k)
        .filter(|r| r.len() == NUM_EOS_BASIC_RESULTS)
        .map_or(0.0, |r| r[I_GAMMA1]);
    let dln_g1_dlnrho = (dg1_dlnd - dg1_dlnt * (cr / ct)) / g1;
    let dln_g1_dlnp = dg1_dlnt / (g1 * ct);
    (dln_g1_dlnrho, dln_g1_dlnp, -0.625 * dln_g1_dlnp)
}

pub(crate) fn make_pulse_point_on_segment(
    model: &StarModel,
    face_k: usize,
    k_a: usize,
    k_b: usize,
    r_tot: f64,
    m_tot: f64,
    interp_rho: bool,
) -> PulsePoint {
    let nz = model.nz;
    let (gk, tk) = (face_k.min(nz - 1), face_k.clamp(k_a, k_b));
    let r = if face_k < nz {
        model.r[face_k].max(1.0e-10)
    } else {
        model.r_center.max(0.5 * model.r[nz - 1]).max(1.0e-10)
    };
    let m = if face_k < nz {
        model.m_grav[face_k].max(model.m[face_k]).max(1.0e-30)
    } else {
        model.m_center.max(0.5 * model.m[nz - 1]).max(1.0e-30)
    };
    let lum = if face_k < nz {
        model.lum[face_k]
    } else {
        model.l_center
    };
    let f_all = |v: &[f64], lo: Option<f64>| {
        eval_face(&model.dq, v, face_k, 0, nz - 1, lo, None)
    };
    let f_seg = |v: &[f64], lo: Option<f64>| {
        eval_face(&model.dq, v, face_k, k_a, k_b, lo, None)
    };
    let (p, pgas, t) = (
        f_all(&model.peos, Some(1.0e-30)),
        f_all(&model.pgas, Some(1.0e-30)),
        f_all(&model.t, Some(1.0)),
    );
    let rho = if interp_rho {
        f_seg(&model.rho, Some(1.0e-99))
    } else {
        model.rho[tk].max(1.0e-99)
    };
    let (gamma1, grad_ad, chi_t, chi_rho) = (
        f_seg(&model.gamma1, Some(1.0)),
        f_seg(&model.grada, None),
        f_seg(&model.chi_t, Some(1.0e-10)),
        f_seg(&model.chi_rho, Some(1.0e-30)),
    );
    let delta = (chi_t / chi_rho).max(1.0e-10);
    let (cv, cp, rec_mu_e, entropy) = (
        f_seg(&model.cv, Some(1.0e-30)),
        f_seg(&model.cp, Some(1.0e-30)),
        spyres_math::exp(f_seg(&model.lnfree_e, None)),
        // `star/private/pulse_cafein.f90:454` computes CGS
        // `exp(eval_face(lnS))` directly, ignoring `do_report` units.
        spyres_math::exp(f_seg(&model.ln_s, None)),
    );
    let (kap, kap_t, kap_rho) = (
        f_seg(&model.opacity, Some(1.0e-30)),
        f_seg(&model.d_opacity_dlnt, None),
        f_seg(&model.d_opacity_dlnd, None),
    );
    let eps_nuc = f_seg(&model.eps_nuc, None);
    let eps = eps_nuc - f_seg(&model.non_nuc_neu, None);
    let eps_t = f_seg(&model.d_epsnuc_dlnt, None)
        - f_seg(&model.d_non_nuc_neu_dlnt, None);
    let eps_rho = f_seg(&model.d_epsnuc_dlnd, None)
        - f_seg(&model.d_non_nuc_neu_dlnd, None);
    let eps_grav = model.eps_grav_ad.get(tk).map_or(0.0, |a| a.val);
    let (x_h1, x_he4, z_metal, x_iso) = zone_iso_fractions(model, tk);
    let r_x_h1 = model
        .iso_names
        .iter()
        .position(|s| s == "h1")
        .and_then(|j| model.dxdt_nuc.get(tk * model.species + j).copied())
        .unwrap_or(0.0);
    let (dln_gamma1_dlnrho, dln_gamma1_dlnp, dln_gamma1_dy) =
        eval_gamma1_partials(model, tk);
    let g = (model.cgrav[gk] * m / (r * r)).max(1.0e-30);
    let a_star = eval_face_a_ast(model, gk, k_a, k_b);
    let (n2, v_dziem) = (a_star * g / r, g * r * rho / p);

    PulsePoint {
        r,
        m,
        lum,
        p,
        pgas,
        t,
        rho,
        grad_t: model.gradt[gk],
        grad_r: model.gradr[gk],
        n2,
        gamma1,
        grad_ad,
        delta,
        cv,
        cp,
        chi_rho,
        chi_t,
        rec_mu_e,
        entropy,
        kap,
        kap_t,
        kap_rho,
        eps_nuc,
        eps,
        eps_t,
        eps_rho,
        eps_grav,
        omega: model.omega[gk],
        tau: model.tau[gk],
        scale_height: model.scale_height[gk],
        x_h1,
        x_he4,
        z_metal,
        r_x_h1,
        dln_gamma1_dlnrho,
        dln_gamma1_dlnp,
        dln_gamma1_dy,
        x_iso,
        v_dziem,
        v_g: v_dziem / gamma1,
        a_star,
        u_dziem: PI4 * spyres_math::pow3(r) * rho / m,
        c_1: spyres_math::pow3(r / r_tot) / (m / m_tot),
    }
}

pub use crate::pulse::pulse::build_pulse_atmosphere_points;

/// Builds the center-to-surface sequence of [`PulsePoint`] records for `model`.
#[must_use]
pub fn build_pulse_points_with_options(
    model: &StarModel,
    opts: &PulseExportOptions,
) -> Vec<PulsePoint> {
    let nz = model.nz;
    if nz == 0 {
        return Vec::new();
    }
    let m_tot = model
        .m_grav
        .first()
        .copied()
        .unwrap_or(model.mstar)
        .max(1.0e-30);
    let r_tot = model.r[0].max(1.0e-30);
    let rho_mean = m_tot / (FOUR_THIRDS_PI * spyres_math::pow3(r_tot));
    let segs = set_segment_indices(
        model,
        opts.add_double_points,
        opts.grad_mu_threshold,
        opts.max_double_points,
        opts.add_center_point,
    );
    let mut pts = Vec::with_capacity(nz + segs.len() + 16);
    if opts.add_center_point && model.r_center <= 0.0 && nz >= 2 {
        let &(ka, kb) = segs.last().unwrap_or(&(0, nz - 1));
        let (k_in, k_out) = (nz - 1, nz - 2);
        let r_in = model.rmid.get(k_in).copied().unwrap_or(model.r[k_in]);
        let r_out = model.rmid.get(k_out).copied().unwrap_or(model.r[k_out]);
        let mut p_c = make_pulse_point_on_segment(
            model,
            k_in,
            ka,
            kb,
            r_tot,
            m_tot,
            opts.interpolate_rho,
        );
        p_c.r = 0.0;
        p_c.m = 0.0;
        p_c.lum = 0.0;
        p_c.rho = if opts.interpolate_rho {
            eval_center_rho(model, k_in)
        } else {
            eval_center_parabolic(
                r_in,
                r_out,
                model.rho[k_in],
                model.rho[k_out],
            )
            .max(1.0e-99)
        };
        let d2p =
            -FOUR_THIRDS_PI * model.cgrav[k_in] * spyres_math::pow2(p_c.rho);
        p_c.p = (model.peos[k_in] - 0.5 * d2p * spyres_math::pow2(r_in))
            .max(1.0e-30);
        p_c.t =
            eval_center_parabolic(r_in, r_out, model.t[k_in], model.t[k_out])
                .max(1.0);
        p_c.n2 = 0.0;
        p_c.v_dziem = 0.0;
        p_c.v_g = 0.0;
        p_c.a_star = 0.0;
        p_c.u_dziem = 3.0;
        p_c.c_1 = (rho_mean / p_c.rho).max(1.0e-30);
        pts.push(p_c);
    }
    for &(k_a, k_b) in segs.iter().rev() {
        for k in (k_a..=k_b).rev() {
            if k == 0 && !opts.keep_surface_point {
                continue;
            }
            pts.push(make_pulse_point_on_segment(
                model,
                k,
                k_a,
                k_b,
                r_tot,
                m_tot,
                opts.interpolate_rho,
            ));
        }
        if k_a > 0 {
            let &(ka_o, kb_o) = segs
                .iter()
                .find(|&&(_, kb)| kb + 1 == k_a)
                .unwrap_or(&(0, k_a - 1));
            pts.push(make_pulse_point_on_segment(
                model,
                k_a,
                ka_o,
                kb_o,
                r_tot,
                m_tot,
                opts.interpolate_rho,
            ));
        }
    }
    if opts.add_atmosphere {
        pts.extend(build_pulse_atmosphere_points(model, r_tot, m_tot, 8));
    }
    pts
}

/// Builds the center-to-surface sequence of [`PulsePoint`] records for `model`.
#[must_use]
pub fn build_pulse_points(
    model: &StarModel,
    add_center_point: bool,
    add_double_points: bool,
    grad_mu_threshold: f64,
) -> Vec<PulsePoint> {
    let opts = PulseExportOptions {
        add_center_point,
        add_double_points,
        grad_mu_threshold,
        ..PulseExportOptions::default()
    };
    build_pulse_points_with_options(model, &opts)
}
