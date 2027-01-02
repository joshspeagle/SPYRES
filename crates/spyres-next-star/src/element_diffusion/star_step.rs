// SPDX-License-Identifier: GPL-3.0-or-later
//! Element diffusion over one step of the star (`#2225`): MESA's
//! `do_element_diffusion` (`star/private/element_diffusion.f90:34-420`)
//! around the engine's own operator ([`super::operator::step`]).
//!
//! What follows MESA:
//! - skipped below `diffusion_dt_limit`;
//! - the region: from the surface past `diffusion_min_T_at_surface`,
//!   `diffusion_min_dq_ratio_at_surface` and `diffusion_min_dq_at_surface`,
//!   backed into a mixed outer zone by 4/5 of its depth and into a mixed
//!   core by 1/4 (`element_diffusion.f90:144-219`), a face mixed where
//!   `D_mix > D_mix_ignore_diffusion`; then moved in to the first cell
//!   above `diffusion_T_full_off` (`diffusion.f90:216-222`);
//! - the cells above the region merged into its first cell, mass
//!   weighted, and set to its result afterwards (`diffusion.f90:317-330,
//!   410-420`);
//! - typical charges from each cell's own state, smoothed
//!   (`diffusion_nsmooth_typical_charge`);
//! - species scaled by their class's change and renormalised
//!   (`set_new_xa`, `diffusion_procs.f90:1716-1744`);
//! - with `do_WD_sedimentation_heating`, the heat of each species'
//!   sedimentation (`element_diffusion.f90:381-397`), from the total
//!   velocities and electric field at the faces evaluated once more at
//!   the classes' mass fractions after the call (MESA takes them from its
//!   solver's last evaluation).
//!
//! What the engine takes from its own state: `eta` and `free_e` from the
//! EOS at the cell's state and composition when diffusion starts; `P`,
//! `chi_T` and `chi_rho` from the start of the step ([`Derived`]); and
//! `grad_T` as the cell-to-cell `d ln T / d ln P` of the state, in place of
//! MESA's MLT `gradT` (equal where the temperature row is solved).
//!
//! Layout: cells `0..nz` outermost first, as [`State`]; face `k` is the
//! outer face of cell `k`. CGS units.

use std::sync::Arc;

use spyres_next_engine::state::{Derived, State};
use spyres_next_eos::FastEos;
use spyres_next_num::MathPolicy;

use super::charge::{smooth, typical_charge};
use super::operator::{
    e_over_amu_g, face_field, face_fields, step, Column, StepControls, Stepped,
};
use super::{class_map, FaceControls, Paquette, TINY_X};
use crate::consts::{AMU, AVO, BOLTZM, G, M_ELECTRON, M_SUN, PI, Q_ELECTRON};

/// The case's diffusion controls the engine reads.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionSetup {
    /// `diffusion_class_representative` (`nc`), species names of the
    /// network.
    pub class_rep: Vec<String>,
    /// `diffusion_use_full_net`: one class per species of the network,
    /// the species itself its representative, in place of `class_rep`
    /// and `class_a_max` (`element_diffusion.f90:117-123`, `221-224`).
    pub full_net: bool,
    /// `diffusion_class_A_max` (`nc`).
    pub class_a_max: Vec<f64>,
    /// `D_mix_ignore_diffusion` (cm^2 s^-1).
    pub d_mix_ignore: f64,
    /// `diffusion_dt_limit` (s): no diffusion in a shorter step.
    pub dt_limit: f64,
    /// `diffusion_T_full_on`, `diffusion_T_full_off` (K).
    pub t_full: (f64, f64),
    /// `diffusion_gamma_full_on`, `diffusion_gamma_full_off`.
    pub gamma_full: (f64, f64),
    /// `diffusion_min_T_at_surface` (K).
    pub min_t_at_surface: f64,
    /// `diffusion_min_dq_ratio_at_surface`.
    pub min_dq_ratio_at_surface: f64,
    /// `diffusion_min_dq_at_surface`.
    pub min_dq_at_surface: f64,
    /// `diffusion_nsmooth_typical_charge`.
    pub nsmooth_charge: usize,
    /// The face kernel's controls.
    pub face: FaceControls,
    /// The operator's error control.
    pub step: StepControls,
    /// `do_diffusion_heating`: the energy of the composition change by
    /// diffusion at fixed density and temperature is heat
    /// (`star/private/hydro_energy.f90:252-256`); how the structure
    /// accounts for it depends on its start energy
    /// ([`crate::recipe::StarConfig::diffusion_heat`]).
    pub heating: bool,
    /// `do_WD_sedimentation_heating` (`None`: off, MESA's default).
    pub sedimentation: Option<Sedimentation>,
    /// `diffusion_AD_dm_full_on` (`Msun`, `-1` default: off).
    pub ad_dm_full_on: f64,
    /// `diffusion_AD_dm_full_off` (`Msun`, `-1` default: off).
    pub ad_dm_full_off: f64,
    /// `diffusion_AD_boost_factor` (`0` default: off).
    pub ad_boost_factor: f64,
    /// `diffusion_upwind_abs_v_limit` (`cm s^-1`, `1e99` default: off).
    pub upwind_abs_v_limit: f64,
    /// Radiative levitation controls (`None`: off when
    /// `diffusion_max_T_for_radaccel <= 0`).
    pub radaccel: Option<RadAccel>,
}

/// Radiative levitation controls (`diffusion_*_radaccel`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadAccel {
    /// `diffusion_min_T_for_radaccel` (K).
    pub min_t: f64,
    /// `diffusion_max_T_for_radaccel` (K).
    pub max_t: f64,
    /// `diffusion_min_Z_for_radaccel`.
    pub min_z: i32,
    /// `diffusion_max_Z_for_radaccel`.
    pub max_z: i32,
    /// `diffusion_screening_for_radaccel`.
    pub screening: bool,
}

/// MESA's white-dwarf sedimentation heating
/// (`star/private/element_diffusion.f90:381-397`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Sedimentation {
    /// `min_xa_for_WD_sedimentation_heating` (1e-5): species at or below
    /// this mass fraction give no heat.
    pub min_xa: f64,
    /// `eps_WD_sedimentation_factor` (1).
    pub factor: f64,
}

/// MESA's `max_num_diffusion_classes`, the largest network
/// `diffusion_use_full_net` takes (`element_diffusion.f90:118`).
const MAX_FULL_NET: usize = 100;

/// What one call did.
#[derive(Debug, Clone, PartialEq)]
pub struct DiffusionCall {
    /// The region, first and last cell (`None`: skipped, `dt` below
    /// `diffusion_dt_limit`).
    pub region: Option<(usize, usize)>,
    /// The operator's work and error estimate.
    pub stepped: Option<Stepped>,
    /// Wall time of the EOS calls for `eta` and `free_e` (s).
    pub eos_s: f64,
    /// Wall time of the whole call (s).
    pub wall_s: f64,
    /// MESA's `eps_WD_sedimentation` per cell (erg g^-1 s^-1; empty
    /// without sedimentation heating or when the call was skipped).
    pub eps_wd_sedimentation: Vec<f64>,
    /// `e E / (amu g)` at `m = 0.5 Msun`, when `0.5 Msun` falls inside the
    /// diffused region.
    pub core_e_over_amu_g: Option<f64>,
}

impl DiffusionCall {
    /// One line for the step's diagnostics.
    #[must_use]
    pub fn line(&self) -> String {
        match (&self.region, &self.stepped) {
            (Some((lo, hi)), Some(s)) => format!(
                "cells {lo}..={hi}, {} passes, {} faces, {} sub-calls, {} retried, \
                 estimate {:.2e}, moved {:.2e} g, eos {:.2} ms, wall {:.2} ms",
                s.passes,
                s.faces,
                s.sub_calls,
                s.rejected,
                s.est,
                s.clipped.iter().sum::<f64>(),
                self.eos_s * 1e3,
                self.wall_s * 1e3
            ),
            (Some((lo, hi)), None) => format!(
                "skipped: region {lo}..={hi} has fewer than two cells \
                 (MESA n <= 1)"
            ),
            _ => "skipped: dt below diffusion_dt_limit".to_owned(),
        }
    }
}

/// Classifies a diffusion region `lo..=hi`:
/// - `Ok(false)` when `hi <= lo` (empty/inverted or single-cell,
///   matching MESA's `if (n <= 1) return` at `diffusion.f90:246-254`),
///   so diffusion is skipped cleanly without error;
/// - `Err(...)` when the region has exactly two cells, because MESA's
///   typical-charge smoothing needs at least three (`#288`);
/// - `Ok(true)` when the region has at least three cells.
fn check_region(lo: usize, hi: usize) -> Result<bool, String> {
    if hi <= lo {
        return Ok(false);
    }
    if hi - lo < 2 {
        return Err(format!(
            "diffusion region {lo}..={hi} has fewer than three cells (#288)"
        ));
    }
    Ok(true)
}

/// MESA's diffusion region, first and last cell (0-based), from the cell
/// temperatures `t`, mass fractions `dq`, compositions `xa` (`(nz, ns)`)
/// and face mixing coefficients `d_face` (`element_diffusion.f90:144-219`
/// and `diffusion.f90:216-222`).
fn region(
    s: &DiffusionSetup,
    t: &[f64],
    dq: &[f64],
    xa: &[f64],
    ns: usize,
    d_face: &[f64],
) -> (usize, usize) {
    let nz = t.len();
    let maxloc = |k: usize| {
        let x = &xa[k * ns..(k + 1) * ns];
        let mut b = 0;
        for j in 1..ns {
            if x[j] > x[b] {
                b = j;
            }
        }
        b
    };
    let mixed = |k: usize| d_face[k] > s.d_mix_ignore;
    let mut nzlo = 0;
    let mut k = 0;
    while k + 1 < nz && t[k] < s.min_t_at_surface {
        k += 1;
        nzlo = k;
    }
    let mut dqsum: f64 = dq[..=nzlo].iter().sum();
    k = nzlo;
    while k + 1 < nz && dqsum < s.min_dq_ratio_at_surface * dq[k + 1] {
        k += 1;
        dqsum += dq[k];
        nzlo = k;
    }
    let mut dqsum: f64 = dq[..=nzlo].iter().sum();
    k = nzlo;
    while k + 1 < nz && dqsum < s.min_dq_at_surface {
        k += 1;
        if maxloc(k) != maxloc(k - 1) {
            break;
        }
        dqsum += dq[k];
        nzlo = k;
    }
    if mixed(nzlo) {
        let kk = nzlo;
        for k in nzlo.max(1)..nz - 1 {
            if maxloc(k) != maxloc(k - 1) || !mixed(k + 1) {
                nzlo = k;
                break;
            }
        }
        nzlo = kk + (nzlo - kk) * 4 / 5;
    }
    let mut nzhi = nz - 1;
    if mixed(nzhi) {
        for k in (1..nz).rev() {
            if !mixed(k - 1) {
                nzhi = k;
                break;
            }
        }
        nzhi = (3 * nzhi + (nz - 1)) / 4;
    }
    // diffusion.f90:216-222.
    for (k, &tk) in t.iter().enumerate().take(nzhi + 1).skip(nzlo) {
        if tk > s.t_full.1 {
            nzlo = k;
            break;
        }
    }
    (nzlo, nzhi)
}

/// MESA's face limit coefficients over faces `lo + 1..=hi`
/// (`get_limit_coeffs`, `diffusion_procs.f90:985-1039`): the last cell
/// `k_max` with positive diffusion above the cutoff and the face
/// coefficients (entry `k - lo`, truncated to `k_max - lo + 1`), combining
/// plasma coupling `gam`, temperature `t`, and each cell's frozen phase
/// fraction `phase` (`lim = gamma_term * T_term * (1 - phase[k])`) via
/// MESA's cosine blend `0.5 * (1 - cospi(lim))`.
fn limit_coeffs(
    s: &DiffusionSetup,
    lo: usize,
    hi: usize,
    gam: &[f64],
    t: &[f64],
    phase: &[f64],
) -> Result<(usize, Vec<f64>), String> {
    let (g_on, g_off) = s.gamma_full;
    let (t_on, t_off) = s.t_full;
    let mut out = vec![0.0; hi - lo + 1];
    let mut k_max = hi;
    for k in (lo + 1..=hi).rev() {
        let g = gam[k].max(gam[k - 1]);
        let g_term = if g >= g_off {
            0.0
        } else if g <= g_on {
            1.0
        } else {
            (g_off - g) / (g_off - g_on)
        };
        let tm = t[k].min(t[k - 1]);
        let t_term = if tm >= t_on {
            1.0
        } else if tm <= t_off {
            0.0
        } else {
            (t_off - tm) / (t_off - t_on)
        };
        let ph = phase[k];
        if !gam[k].is_finite()
            || !gam[k - 1].is_finite()
            || !t[k].is_finite()
            || !t[k - 1].is_finite()
            || !ph.is_finite()
        {
            return Err(format!(
                "diffusion limit_coeffs: non-finite input at face {k} \
                 (gam=({:e},{:e}), t=({:e},{:e}), phase={ph:e})",
                gam[k - 1],
                gam[k],
                t[k - 1],
                t[k]
            ));
        }
        let lim = g_term * t_term * (1.0 - ph);
        if !lim.is_finite() {
            return Err(format!(
                "diffusion limit_coeffs: non-finite limit at face {k} \
                 (g_term={g_term:e}, t_term={t_term:e}, phase={ph:e})"
            ));
        }
        if lim <= 0.0 {
            out[k - lo] = 0.0;
            k_max = k - 1;
        } else if lim >= 1.0 {
            out[k - lo] = 1.0;
        } else {
            out[k - lo] = 0.5 * (1.0 - spyres_math::cospi(lim));
        }
    }
    out.truncate(k_max - lo + 1);
    Ok((k_max, out))
}

/// Failure of a diffusion call, preserving [`StepError`] so callers can
/// retry recoverable operator failures with a shorter star step.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum DiffuseError {
    /// The diffusion operator failed.
    Operator(super::operator::StepError),
    /// A setup, EOS, radiative-acceleration, or normalization failure.
    Other(String),
}

impl core::fmt::Display for DiffuseError {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        match self {
            Self::Operator(e) => write!(f, "diffusion operator: {e:?}"),
            Self::Other(s) => f.write_str(s),
        }
    }
}

impl std::error::Error for DiffuseError {}

/// Applies element diffusion over `dt` (s) to `state`'s composition.
/// `derived` is the start of the step's microphysics, `d_face` the
/// mixing's face coefficients (cm^2 s^-1, length `nz`), `species_a` and
/// `species_z` the species' mass and charge numbers, `rep` the
/// `(A, Z)` of each class's representative.
///
/// # Errors
///
/// When the region has exactly two cells (too few for MESA's smoothing
/// of the typical charges; MESA does not check), the EOS fails, an input
/// to `limit_coeffs` is non-finite, or the operator does not finish.
/// Empty, inverted, or single-cell regions (`hi <= lo`) skip cleanly,
/// matching MESA's `if (n <= 1) return` (`diffusion.f90:246-254`).
// `dlnp_dm`, `dlnt_dm`: the operator's own field names.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names
)]
pub fn diffuse<M: MathPolicy>(
    s: &DiffusionSetup,
    state: &mut State,
    derived: &Derived,
    d_face: &[f64],
    grad_t: &[f64],
    eos: &FastEos,
    species_a: &[f64],
    species_z: &[f64],
    rep: &[(f64, f64)],
    dt: f64,
    first: f64,
    core_merge: Option<(usize, Option<f64>)>,
) -> Result<DiffusionCall, String> {
    diffuse_with_op_mono::<M>(
        s,
        state,
        derived,
        d_face,
        grad_t,
        eos,
        species_a,
        species_z,
        rep,
        dt,
        first,
        core_merge,
        None,
        &[],
    )
    .map_err(|e| e.to_string())
}

/// As [`diffuse`], passing optional OP mono runtime and per-class opacity
/// factors for radiative levitation.
#[allow(
    clippy::too_many_lines,
    clippy::too_many_arguments,
    clippy::similar_names
)]
pub fn diffuse_with_op_mono<M: MathPolicy>(
    s: &DiffusionSetup,
    state: &mut State,
    derived: &Derived,
    d_face: &[f64],
    grad_t: &[f64],
    eos: &FastEos,
    species_a: &[f64],
    species_z: &[f64],
    rep: &[(f64, f64)],
    dt: f64,
    first: f64,
    core_merge: Option<(usize, Option<f64>)>,
    op_mono: Option<&spyres_next_micro::OpMonoRuntime>,
    op_mono_class_factors: &[f64],
) -> Result<DiffusionCall, DiffuseError> {
    let t_call = std::time::Instant::now();
    if dt < s.dt_limit {
        return Ok(DiffusionCall {
            region: None,
            stepped: None,
            eos_s: 0.0,
            wall_s: t_call.elapsed().as_secs_f64(),
            eps_wd_sedimentation: Vec::new(),
            core_e_over_amu_g: None,
        });
    }
    let nz = state.n_zones();
    let ns = species_a.len();
    let nc = rep.len();
    if s.full_net && (nc != ns || ns > MAX_FULL_NET) {
        // MESA stops above 100 species (`element_diffusion.f90:118-120`).
        return Err(DiffuseError::Other(format!(
            "diffusion_use_full_net with {ns} species and {nc} classes: one \
             class per species, at most {MAX_FULL_NET}"
        )));
    }
    if d_face.len() != nz || grad_t.len() != nz {
        return Err(DiffuseError::Other(format!(
            "diffusion needs the mixing's {nz} face coefficients and \
             gradients, got {} and {}",
            d_face.len(),
            grad_t.len()
        )));
    }
    // Cells: (nz, ns) mass fractions, structure.
    let mut xa = vec![0.0; nz * ns];
    for k in 0..nz {
        for j in 0..ns {
            xa[k * ns + j] = state.x.get(j, k);
        }
    }
    let t: Vec<f64> = state.ln_t.iter().map(|&v| M::exp(v)).collect();
    let rho: Vec<f64> = state.ln_rho.iter().map(|&v| M::exp(v)).collect();
    let r: Vec<f64> = state.ln_r.iter().map(|&v| M::exp(v)).collect();
    let p: Vec<f64> = derived.eos.ln_p.val.iter().map(|&v| M::exp(v)).collect();
    let total: f64 = state.dm.iter().sum();
    let dq: Vec<f64> = state.dm.iter().map(|d| d / total).collect();
    let m_inner = state.inner.m;
    let mut m_face = vec![0.0; nz];
    let mut acc = total + m_inner;
    for k in 0..nz {
        m_face[k] = acc;
        acc -= state.dm[k];
    }
    let (lo, hi_region) = region(s, &t, &dq, &xa, ns, d_face);
    let merge_hi = resolve_core_merge(core_merge, lo, nz, &m_face);
    let hi0 = merge_hi.unwrap_or(hi_region);
    let merge_bottom = merge_hi.is_some();
    if !check_region(lo, hi0).map_err(DiffuseError::Other)? {
        return Ok(DiffusionCall {
            region: Some((lo, hi0)),
            stepped: None,
            eos_s: 0.0,
            wall_s: t_call.elapsed().as_secs_f64(),
            eps_wd_sedimentation: Vec::new(),
            core_e_over_amu_g: None,
        });
    }
    // Plasma coupling (micro.f90), abar and zbar per cell.
    let mut abar = vec![0.0; nz];
    let mut gam = vec![0.0; nz];
    for k in 0..nz {
        let x = &xa[k * ns..(k + 1) * ns];
        let ya: f64 = (0..ns).map(|j| x[j] / species_a[j]).sum();
        abar[k] = 1.0 / ya;
        let zbar = abar[k]
            * (0..ns)
                .map(|j| species_z[j] * x[j] / species_a[j])
                .sum::<f64>();
        let z53bar = abar[k]
            * (0..ns)
                .map(|j| M::pow(species_z[j], 5.0 / 3.0) * x[j] / species_a[j])
                .sum::<f64>();
        gam[k] = z53bar
            * Q_ELECTRON
            * Q_ELECTRON
            * M::pow(4.0 / 3.0 * PI * AVO * rho[k] * zbar / abar[k], 1.0 / 3.0)
            / (BOLTZM * t[k]);
    }
    // EOS for eta, free_e, and frozen phase fraction over the candidate
    // region `lo..=hi0` (start-of-step pre-solve state, matching MESA's
    // `evolve.f90:626,634-636`, `micro.f90:485`, `diffusion.f90:241-248`).
    let t_eos = std::time::Instant::now();
    let n0 = hi0 - lo + 1;
    let mut eta = vec![0.0; n0];
    let mut free_e = vec![0.0; n0];
    let mut phase = vec![0.0; nz];
    for k in lo..=hi0 {
        let x = &xa[k * ns..(k + 1) * ns];
        let z = eos
            .eval_zone(state.ln_rho[k], state.ln_t[k], x, k)
            .map_err(|e| {
                DiffuseError::Other(format!(
                    "EOS for diffusion at cell {k}: {e}"
                ))
            })?;
        let (_, side) = spyres_next_micro::finish_zone(
            &z,
            state.ln_rho[k],
            state.ln_t[k],
            x,
        );
        eta[k - lo] = side.eta[0];
        free_e[k - lo] = M::exp(side.lnfree_e[0]);
        phase[k] = z.res[spyres_eos::I_PHASE];
    }
    let eos_s = t_eos.elapsed().as_secs_f64();
    let (hi, limit) = limit_coeffs(s, lo, hi0, &gam, &t, &phase)
        .map_err(DiffuseError::Other)?;
    // If `limit_coeffs` truncates the region above a convective core boundary,
    // the column ends at the diffusion cutoff face rather than the core.
    let merge_bottom = merge_bottom && hi == hi0;
    if !check_region(lo, hi).map_err(DiffuseError::Other)? {
        return Ok(DiffusionCall {
            region: Some((lo, hi)),
            stepped: None,
            eos_s,
            wall_s: t_call.elapsed().as_secs_f64(),
            eps_wd_sedimentation: Vec::new(),
            core_e_over_amu_g: None,
        });
    }
    let n = hi - lo + 1;
    eta.truncate(n);
    free_e.truncate(n);
    // Classes.
    let class = class_map(species_a, &s.class_a_max, nc, s.full_net);
    let class_z: Vec<usize> = rep
        .iter()
        .map(|&(_, z)| {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let z = z.round() as usize;
            z
        })
        .collect();
    let mut a: Vec<f64> = rep.iter().map(|&(a, _)| a).collect();
    a.push(M_ELECTRON / AMU);
    // Merge cells 0..=lo (diffusion.f90:317-330). With a convective core,
    // mirror the merge over `hi..nz` into a single bottom node (exact core
    // reservoir with no stiff mixing penalty in the diffusion solve).
    let mtop: f64 = state.dm[..=lo].iter().sum();
    let mut xa_top = vec![0.0; ns];
    for j in 0..ns {
        let mut acc = 0.0;
        for k in 0..=lo {
            acc += state.dm[k] * xa[k * ns + j];
        }
        xa_top[j] = acc / mtop;
    }
    xa[lo * ns..(lo + 1) * ns].copy_from_slice(&xa_top);
    let mbot = if merge_bottom {
        let (m, xa_bot) = merge_slice_xa(&state.dm[hi..nz], &xa[hi * ns..], ns);
        xa[hi * ns..(hi + 1) * ns].copy_from_slice(&xa_bot);
        m
    } else {
        state.dm[hi]
    };
    // Class mass fractions of each cell from the species floored at
    // `tiny_X`, normalised (diffusion.f90:296-315); the merged cell takes
    // the mass-weighted average of the merged cells' classes, normalised
    // (diffusion.f90:322-330). Read from the cells before the merge.
    let class_x = |k: usize| {
        let mut x = vec![0.0; nc];
        for j in 0..ns {
            x[class[j]] += state.x.get(j, k).max(TINY_X);
        }
        for v in &mut x {
            if *v <= 0.0 {
                *v = TINY_X;
            }
        }
        let tmp: f64 = x.iter().sum();
        for v in &mut x {
            *v /= tmp;
        }
        x
    };
    let mut x = vec![0.0; n * nc];
    for k in lo + 1..=hi {
        x[(k - lo) * nc..(k - lo + 1) * nc].copy_from_slice(&class_x(k));
    }
    let mut top = vec![0.0; nc];
    for (k, &dmk) in state.dm.iter().enumerate().take(lo + 1) {
        for (t, xi) in top.iter_mut().zip(class_x(k)) {
            *t += dmk * xi;
        }
    }
    for v in &mut top {
        *v /= mtop;
    }
    let sumx: f64 = top.iter().sum();
    for (i, v) in top.iter().enumerate() {
        x[i] = v / sumx;
    }
    if merge_bottom {
        let mut bot = vec![0.0; nc];
        for (k, &dmk) in state.dm.iter().enumerate().skip(hi) {
            for (b, xi) in bot.iter_mut().zip(class_x(k)) {
                *b += dmk * xi;
            }
        }
        for v in &mut bot {
            *v /= mbot;
        }
        let sumx: f64 = bot.iter().sum();
        for (i, v) in bot.iter().enumerate() {
            x[(n - 1) * nc + i] = v / sumx;
        }
    }
    let x_init = x.clone();
    let _ = &x_init;
    // Typical charges.
    let mut charge = vec![0.0; n * nc];
    for k in lo..=hi {
        for i in 0..nc {
            charge[(k - lo) * nc + i] = typical_charge::<M>(
                class_z[i],
                abar[k],
                free_e[k - lo],
                t[k],
                state.ln_t[k],
                rho[k],
                state.ln_rho[k],
            );
        }
    }
    smooth(&mut charge, n, nc, s.nsmooth_charge)
        .map_err(DiffuseError::Other)?;
    // Faces: radius, gradients (element_diffusion.f90:270-295, 551-566):
    // dlnP/dm from hydrostatic equilibrium, dlnT/dm from it and the
    // convection's face gradT (`m_face` computed above).
    let grav: Vec<f64> =
        (0..nz).map(|k| G * m_face[k] / (r[k] * r[k])).collect();
    let mut dlnp_dm = vec![0.0; n];
    let mut dlnt_dm = vec![0.0; n];
    let mut dlnrho_dm = vec![0.0; n];
    for k in lo + 1..=hi {
        let area = 4.0 * PI * r[k] * r[k];
        let p_face = 0.5 * (p[k] + p[k - 1]);
        let dp = -grav[k] / (area * p_face);
        let alfa = state.dm[k - 1] / (state.dm[k] + state.dm[k - 1]);
        let chi_t = alfa * derived.eos.chi_t.val[k]
            + (1.0 - alfa) * derived.eos.chi_t.val[k - 1];
        let chi_rho = alfa * derived.eos.chi_rho.val[k]
            + (1.0 - alfa) * derived.eos.chi_rho.val[k - 1];
        dlnp_dm[k - lo] = dp;
        dlnt_dm[k - lo] = grad_t[k] * dp;
        dlnrho_dm[k - lo] = (1.0 - chi_t * grad_t[k]) / chi_rho * dp;
    }
    let r_center = state.inner.r;
    let r_mid: Vec<f64> = (lo..=hi)
        .map(|k| {
            let ri = if k + 1 < nz { r[k + 1] } else { r_center };
            M::pow(0.5 * (r[k] * r[k] * r[k] + ri * ri * ri), 1.0 / 3.0)
        })
        .collect();
    let (dm, dm_bar, alfa) =
        column_masses(&state.dm, lo, hi, mtop, mbot, merge_bottom);
    let mut xm = vec![0.0; n];
    for k in 1..n {
        xm[k] = xm[k - 1] + dm[k - 1];
    }
    let mut r_face = r[lo..=hi].to_vec();
    r_face[0] = r[0];
    let rad_accel = match &s.radaccel {
        None => Vec::new(),
        Some(ra) => {
            let rt = op_mono
                .ok_or_else(|| {
                    "radiative levitation (diffusion_max_T_for_radaccel > 0) \
                 requires active OP mono opacities (op_mono_method = 'hu')"
                        .to_owned()
                })
                .map_err(DiffuseError::Other)?;
            let class_z_i32: Vec<i32> = class_z
                .iter()
                .map(|&z| {
                    i32::try_from(z).map_err(|_| {
                        format!("radaccel: class Z {z} overflows i32")
                    })
                })
                .collect::<Result<_, _>>()
                .map_err(DiffuseError::Other)?;
            let mut iz_rad = Vec::new();
            for &z in &class_z_i32 {
                if z >= ra.min_z && z <= ra.max_z && !iz_rad.contains(&z) {
                    iz_rad.push(z);
                }
            }
            let factors: Vec<f64> = if op_mono_class_factors.is_empty() {
                vec![1.0; nc]
            } else {
                op_mono_class_factors.to_vec()
            };
            let class_a_vec = &a[..nc];
            let mut out = vec![0.0_f64; n * nc];
            let mut x_face = vec![0.0_f64; nc];
            for c in 1..n {
                if limit[c] <= 0.0 {
                    continue;
                }
                let t_face =
                    alfa[c] * t[lo + c] + (1.0 - alfa[c]) * t[lo + c - 1];
                if t_face < ra.min_t || t_face > ra.max_t {
                    continue;
                }
                let rho_face =
                    alfa[c] * rho[lo + c] + (1.0 - alfa[c]) * rho[lo + c - 1];
                for i in 0..nc {
                    x_face[i] = alfa[c] * x[c * nc + i]
                        + (1.0 - alfa[c]) * x[(c - 1) * nc + i];
                }
                let rf = r_face[c];
                let flux = state.lum[lo + c] / (4.0 * PI * rf * rf);
                let g = rt
                    .eval_radacc_hu(
                        &x_face,
                        class_a_vec,
                        &class_z_i32,
                        &factors,
                        &iz_rad,
                        flux,
                        M::log10(t_face),
                        M::log10(rho_face),
                        ra.screening,
                    )
                    .map_err(DiffuseError::Other)?;
                out[c * nc..(c + 1) * nc].copy_from_slice(&g);
            }
            out
        }
    };
    let col = Arc::new(Column {
        a,
        dm,
        dm_bar,
        alfa,
        t: t[lo..=hi].to_vec(),
        rho: rho[lo..=hi].to_vec(),
        eta,
        gam: gam[lo..=hi].to_vec(),
        r_face,
        r_mid,
        dlnp_dm,
        dlnt_dm,
        dlnrho_dm,
        grav: grav[lo..=hi].to_vec(),
        limit_coeff: limit,
        xm,
        charge,
        star_dt: dt,
        ad_dm_full_on: s.ad_dm_full_on,
        ad_dm_full_off: s.ad_dm_full_off,
        ad_boost_factor: s.ad_boost_factor,
        upwind_abs_v_limit: s.upwind_abs_v_limit,
        rad_accel,
    });
    let ctl = Arc::new(s.face.clone());
    let sc = StepControls { first, ..s.step };
    let stepped =
        step::<M, Paquette<M>>(&col, &mut x, dt, &ctl, &Paquette::new(), &sc)
            .map_err(DiffuseError::Operator)?;
    // set_new_xa (conserving per-class mass even when a cell starts empty;
    // departure from diffusion_procs.f90:1733), then the merged cells take
    // the first cell's result.
    set_new_xa_conserving(lo, hi, ns, nc, &class, &col.dm, &x, &mut xa)?;
    let core_e_over_amu_g = (0..m_face.len())
        .find(|&k| m_face[k] < 0.5 * M_SUN)
        .filter(|&k| k > lo && k <= hi)
        .and_then(|k| {
            let c = k - lo;
            face_field::<M, Paquette<M>>(&col, &x, &ctl, &Paquette::new(), c)
                .ok()
                .flatten()
                .map(|f| e_over_amu_g(f.e_field, col.grav[c]))
        });
    if crate::diag::enabled() {
        crate::diag::set(
            "diffusion_field",
            field_probe::<M>(&col, &x, &ctl, &m_face, (lo, hi)),
        );
    }
    let eps_wd_sedimentation = match &s.sedimentation {
        None => Vec::new(),
        Some(sed) => sedimentation_heat::<M>(
            sed,
            &col,
            &x,
            &ctl,
            (lo, hi, nz),
            (&xa, species_a, species_z, &class),
        )
        .map_err(DiffuseError::Other)?,
    };
    for k in 0..lo {
        for j in 0..ns {
            xa[k * ns + j] = xa[lo * ns + j];
        }
    }
    if merge_bottom {
        for k in hi + 1..nz {
            for j in 0..ns {
                xa[k * ns + j] = xa[hi * ns + j];
            }
        }
    }
    let write_end = if merge_bottom { nz } else { hi + 1 };
    for k in 0..write_end {
        for j in 0..ns {
            state.x.set(j, k, xa[k * ns + j]);
        }
    }
    Ok(DiffusionCall {
        region: Some((lo, hi)),
        stepped: Some(stepped),
        eos_s,
        wall_s: t_call.elapsed().as_secs_f64(),
        eps_wd_sedimentation,
        core_e_over_amu_g,
    })
}

/// Mass-conserving write-back from solved class fractions `x` (`(n, nc)`) to
/// species fractions `xa` (`(nz, ns)` over rows `lo..=hi`).
///
/// Departs from MESA `diffusion_procs.f90:1733` (`xa_old * x / x_init`), which
/// drops mass diffused into any cell that started empty of a class. For each
/// cell and class:
/// - If the cell holds positive mass of the class (`class_raw > 0`), the new
///   class mass fraction `x[row, i]` is split by the cell's old species shares
///   `xa_old[j] / class_raw`.
/// - If the cell holds none (`class_raw == 0`), `x[row, i]` is split by the
///   column's mass-weighted donor shares across cells that held the class
///   before the step (zero if no cell held any physical mass of the class, so
///   the `TINY_X` floor is never handed out as mass).
#[allow(clippy::too_many_arguments)]
fn set_new_xa_conserving(
    lo: usize,
    hi: usize,
    ns: usize,
    nc: usize,
    class: &[usize],
    dm: &[f64],
    x: &[f64],
    xa: &mut [f64],
) -> Result<(), DiffuseError> {
    let n = hi - lo + 1;
    // Column-wide mass-weighted donor shares per class (before write-back).
    let mut class_donor_total = vec![0.0_f64; nc];
    let mut species_donor_mass = vec![0.0_f64; ns];
    for row in 0..n {
        let k = lo + row;
        let dmk = dm[row];
        for j in 0..ns {
            let xkj = xa[k * ns + j];
            if xkj > 0.0 {
                let m = dmk * xkj;
                species_donor_mass[j] += m;
                class_donor_total[class[j]] += m;
            }
        }
    }
    let mut class_raw = vec![0.0_f64; nc];
    let mut new_row = vec![0.0_f64; ns];
    for row in 0..n {
        let k = lo + row;
        let row_xa = &mut xa[k * ns..(k + 1) * ns];
        class_raw.fill(0.0);
        for j in 0..ns {
            let xkj = row_xa[j];
            if !xkj.is_finite() {
                return Err(DiffuseError::Other(format!(
                    "species {j} at cell {k} starts at {xkj}"
                )));
            }
            if xkj > 0.0 {
                class_raw[class[j]] += xkj;
            }
        }
        let mut sum = 0.0_f64;
        for j in 0..ns {
            let i = class[j];
            let x_new = x[row * nc + i];
            if !x_new.is_finite() || x_new < 0.0 {
                return Err(DiffuseError::Other(format!(
                    "class {i} at cell {k} solved to {x_new}"
                )));
            }
            let v = if class_raw[i] > 0.0 {
                x_new * (row_xa[j].max(0.0) / class_raw[i])
            } else if class_donor_total[i] > 0.0 {
                x_new * (species_donor_mass[j] / class_donor_total[i])
            } else {
                // Pure TINY_X floor with zero physical mass in the column:
                // never hand the 1e-50 floor out as mass.
                0.0
            };
            new_row[j] = v;
            sum += v;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(DiffuseError::Other(format!(
                "species at cell {k} sum to {sum}"
            )));
        }
        for j in 0..ns {
            row_xa[j] = new_row[j] / sum;
        }
    }
    Ok(())
}

/// `e E / (amu g)` after the call at the first face inside each whole
/// tenth of a solar mass (MESA's `k0` of `m(k) < m`, the location
/// `wd_diffusion`'s check reads), for the lab's step records.
fn field_probe<M: MathPolicy>(
    col: &Column,
    x: &[f64],
    ctl: &FaceControls,
    m_face: &[f64],
    (lo, hi): (usize, usize),
) -> String {
    let mut out = Vec::new();
    for tenth in 1..=20_u32 {
        let m = f64::from(tenth) * 0.1 * M_SUN;
        let Some(k) = (0..m_face.len()).find(|&k| m_face[k] < m) else {
            continue;
        };
        if k <= lo || k > hi {
            continue;
        }
        let c = k - lo;
        let v = match face_field::<M, Paquette<M>>(
            col,
            x,
            ctl,
            &Paquette::new(),
            c,
        ) {
            Ok(Some(f)) => {
                format!("{:.6}", e_over_amu_g(f.e_field, col.grav[c]))
            }
            Ok(None) => "off".to_owned(),
            Err(e) => format!("failed ({})", e.0),
        };
        out.push(format!("{:.1} Msun (cell {k}) {v}", f64::from(tenth) * 0.1));
    }
    format!("eE/(amu g) at m < {}", out.join(", "))
}

/// MESA's `eps_WD_sedimentation` (erg g^-1 s^-1, length `nz`) over the
/// region's cells `lo + 1..=hi` (0 elsewhere), from the column `col`, the
/// classes' mass fractions `x` after the call and the species' mass
/// fractions `xa` (`(nz, ns)`, after the call), mass numbers, charges and
/// classes: per species above `min_xa`, `factor (A - Z e E / (amu g))
/// sign(-v) min(v_max, |v|) X g / A`, with `v` its class's total velocity,
/// `E` the electric field and `g` gravity at the cell's outer face
/// (`element_diffusion.f90:383-397`).
#[allow(clippy::type_complexity)]
fn sedimentation_heat<M: MathPolicy>(
    sed: &Sedimentation,
    col: &Column,
    x: &[f64],
    ctl: &FaceControls,
    (lo, hi, nz): (usize, usize, usize),
    (xa, species_a, species_z, class): (&[f64], &[f64], &[f64], &[usize]),
) -> Result<Vec<f64>, String> {
    let ns = species_a.len();
    let fields = face_fields::<M, Paquette<M>>(col, x, ctl, &Paquette::new())
        .map_err(|e| format!("sedimentation heating: {}", e.0))?;
    let mut eps = vec![0.0; nz];
    for k in lo + 1..=hi {
        let Some(f) = &fields[k - lo] else {
            continue;
        };
        let g = col.grav[k - lo];
        for j in 0..ns {
            let xj = xa[k * ns + j];
            if xj > sed.min_xa {
                let amass = species_a[j];
                let zcharge = species_z[j];
                let edv = f.v_total[class[j]];
                eps[k] += sed.factor
                    * (amass - zcharge * Q_ELECTRON * f.e_field / (AMU * g))
                    * 1.0_f64.copysign(-edv)
                    * ctl.v_max.min(edv.abs())
                    * xj
                    * g
                    / amass;
            }
        }
    }
    Ok(eps)
}

/// Returns the outermost cell index `kb_eff` of the convective core to merge
/// into a single bottom node (`kb_eff..nz`), or `None` when there is no
/// convective core, fewer than 2 core cells exist, or the column would shrink
/// below the three cells typical-charge smoothing requires. Clamps `kb_eff` at
/// `kb` so a growing core edge never folds an unmixed radiative cell above
/// `kb` into the core before `mixing.apply()`.
fn resolve_core_merge(
    core_merge: Option<(usize, Option<f64>)>,
    lo: usize,
    nz: usize,
    m_face: &[f64],
) -> Option<usize> {
    let (kb, m_edge) = core_merge?;
    let kb_eff = match m_edge {
        Some(me) => (1..nz).find(|&k| m_face[k] < me).unwrap_or(nz - 1).max(kb),
        None => kb,
    };
    (kb_eff < nz - 1 && kb_eff >= lo + 2).then_some(kb_eff)
}

/// Mass-weighted merge of a cell slice `dm` and its row-major compositions
/// `xa` (`(dm.len(), ns)`), returning `(m_total, xa_mean)`.
fn merge_slice_xa(dm: &[f64], xa: &[f64], ns: usize) -> (f64, Vec<f64>) {
    let m_tot: f64 = dm.iter().sum();
    let mut out = vec![0.0; ns];
    for (k, &dmk) in dm.iter().enumerate() {
        for (o, &xkj) in out.iter_mut().zip(&xa[k * ns..(k + 1) * ns]) {
            *o += dmk * xkj;
        }
    }
    for o in &mut out {
        *o /= m_tot;
    }
    (m_tot, out)
}

/// Builds column reservoir masses `dm`, face spacings `dm_bar`, and face
/// interpolation weights `alfa` on `lo..=hi`. When `merge_bottom` is true,
/// `dm[n - 1]` holds the merged core reservoir `mbot` for exact flux
/// capacitance (`F / dm[n - 1]`), while `dm_bar[n - 1]` and `alfa[n - 1]` keep
/// the local physical cell spacing across face `hi` so back-diffusion is not
/// suppressed and face interpolation stays centred at the core boundary.
fn column_masses(
    state_dm: &[f64],
    lo: usize,
    hi: usize,
    mtop: f64,
    mbot: f64,
    merge_bottom: bool,
) -> (Vec<f64>, Vec<f64>, Vec<f64>) {
    let nz = state_dm.len();
    let n = hi - lo + 1;
    let mut dm: Vec<f64> = state_dm[lo..=hi].to_vec();
    dm[0] = mtop;
    if merge_bottom {
        dm[n - 1] = mbot;
    }
    let mut dm_bar = vec![0.0; n];
    for k in 1..n {
        dm_bar[k] = 0.5 * (state_dm[lo + k - 1] + state_dm[lo + k]);
    }
    if n > 1 {
        dm_bar[1] = 0.5 * (dm[0] + dm[1]);
    }
    if hi == nz - 1 {
        // MESA's innermost dm_bar takes the whole centre cell's half.
        dm_bar[n - 1] += 0.5 * state_dm[nz - 1];
    }
    let alfa: Vec<f64> = (0..n)
        .map(|k| {
            if k == 0 {
                1.0
            } else {
                state_dm[lo + k - 1] / (state_dm[lo + k] + state_dm[lo + k - 1])
            }
        })
        .collect();
    (dm, dm_bar, alfa)
}

#[cfg(test)]
mod tests {
    use super::{
        check_region, column_masses, merge_slice_xa, resolve_core_merge,
        smooth, PI,
    };
    use crate::element_diffusion::operator::{
        advance, assemble, class_masses, Column, FaceCoefficients,
    };

    /// Guards [`check_region`]: empty/inverted (including `309..=183`) and
    /// single-cell regions skip cleanly (`Ok(false)`, matching MESA's
    /// `if (n <= 1) return` at `diffusion.f90:246-254`), two-cell regions
    /// are refused with the region named (`#288`), and three-cell regions
    /// proceed (`Ok(true)`).
    #[test]
    fn empty_and_one_cell_regions_skip_two_cells_refused_three_pass() {
        for (lo, hi) in [(5, 4), (309, 183), (5, 5)] {
            assert_eq!(check_region(lo, hi), Ok(false), "region {lo}..={hi}");
        }
        let e = check_region(5, 6).expect_err("two-cell region refused");
        assert!(e.contains("5..=6"), "{e}");
        assert_eq!(check_region(5, 7), Ok(true));
    }

    #[test]
    fn smoothing_keeps_a_uniform_charge_and_refuses_two_cells() {
        let mut c = vec![2.0; 5 * 2];
        smooth(&mut c, 5, 2, 10).unwrap();
        assert!(c.iter().all(|&v| (v - 2.0).abs() < 1e-15));
        let mut c = vec![1.0; 2 * 2];
        assert!(smooth(&mut c, 2, 2, 1).is_err());
    }

    #[test]
    fn resolve_core_merge_handles_no_core_edge_motion_and_min_column() {
        let m_face = [10.0, 9.0, 8.0, 7.0, 6.0, 5.0, 4.0, 3.0, 2.0, 1.0];
        // No convective core: disabled (path bit-identical).
        assert_eq!(resolve_core_merge(None, 0, 10, &m_face), None);
        // Edge off: uses formed convective core boundary kb = 6.
        assert_eq!(
            resolve_core_merge(Some((6, None)), 0, 10, &m_face),
            Some(6)
        );
        // Steady / growing inside cell 5 (m_face[6]=4 < 4.5 <= m_face[5]=5).
        assert_eq!(
            resolve_core_merge(Some((6, Some(4.5))), 0, 10, &m_face),
            Some(6)
        );
        // Growing past cell 5 (m_face[5]=5 < 5.5 <= m_face[4]=6) clamps at
        // kb=6 so unmixed radiative cell 5 is never merged before mixing.
        assert_eq!(
            resolve_core_merge(Some((6, Some(5.5))), 0, 10, &m_face),
            Some(6)
        );
        // Shrinking core (m_face[7]=3 < 3.5 <= m_face[6]=4).
        assert_eq!(
            resolve_core_merge(Some((6, Some(3.5))), 0, 10, &m_face),
            Some(7)
        );
        // Too few core cells (kb_eff == nz - 1) or column < 3 cells.
        assert_eq!(resolve_core_merge(Some((9, None)), 0, 10, &m_face), None);
        assert_eq!(resolve_core_merge(Some((4, None)), 3, 10, &m_face), None);
    }

    #[test]
    fn one_node_core_merge_conserves_mass_to_machine_precision_and_is_exact() {
        let (nz, lo, kb, ns) = (12, 0, 5, 3);
        let hi = kb; // cells 5..12 merged into single bottom node 5
        let n = hi - lo + 1;
        #[allow(clippy::cast_precision_loss)]
        let dm_full: Vec<f64> =
            (0..nz).map(|k| 1.0e30 + 2.0e28 * k as f64).collect();
        let xa0: Vec<f64> = (0..nz)
            .flat_map(|k| {
                if k < kb {
                    [0.7, 0.28, 0.02]
                } else if k == kb {
                    [0.5, 0.45, 0.05]
                } else {
                    [0.15, 0.77, 0.08]
                }
            })
            .collect();
        let m0 = class_masses(&dm_full, &xa0, ns);

        let (mbot, xa_bot) =
            merge_slice_xa(&dm_full[hi..nz], &xa0[hi * ns..], ns);
        let (dm, dm_bar, alfa) =
            column_masses(&dm_full, lo, hi, dm_full[lo], mbot, true);
        let mut xm = vec![0.0; n];
        for k in 1..n {
            xm[k] = xm[k - 1] + dm[k - 1];
        }
        let col = Column {
            a: vec![1.0, 4.0, 12.0, 5.485_799e-4],
            dm,
            dm_bar,
            alfa,
            t: vec![1.5e7; n],
            rho: vec![10.0; n],
            eta: vec![-1.0; n],
            gam: vec![0.1; n],
            r_face: vec![1.0e10; n],
            r_mid: vec![1.0e10; n],
            dlnp_dm: vec![0.0; n],
            dlnt_dm: vec![0.0; n],
            dlnrho_dm: vec![0.0; n],
            grav: vec![1.0e4; n],
            limit_coeff: vec![1.0; n],
            xm,
            charge: vec![1.0; n * ns],
            star_dt: 1.0e13,
            ad_dm_full_on: -1.0,
            ad_dm_full_off: -1.0,
            ad_boost_factor: 0.0,
            upwind_abs_v_limit: 1.0e99,
            rad_accel: Vec::new(),
        };
        let mut x = xa0[lo * ns..(hi + 1) * ns].to_vec();
        x[(n - 1) * ns..n * ns].copy_from_slice(&xa_bot);
        // Include physical diffusive + advective flux into the merged core node.
        let fc = FaceCoefficients::from_parts(
            ns,
            vec![1.0e-9; n * ns],
            vec![1.0e-10; n * ns * ns],
        );
        let lin = assemble(&col, &fc, &x);
        advance(&lin, &mut x, col.star_dt, 2).expect("advance");

        let mut xa1 = xa0.clone();
        xa1[lo * ns..(hi + 1) * ns].copy_from_slice(&x);
        for k in hi + 1..nz {
            xa1[k * ns..(k + 1) * ns].copy_from_slice(&x[(n - 1) * ns..n * ns]);
        }
        // Full-star (0..nz) species mass conservation < 1e-13 (no stiff penalty).
        let m1 = class_masses(&dm_full, &xa1, ns);
        for j in 0..ns {
            let rel = (m1[j] - m0[j]).abs() / m0[j];
            assert!(
                rel < 1.0e-13,
                "species {j} full-star rel mass err {rel:e}"
            );
        }
        // Inner core (kb..nz) is identically uniform (< 1e-15).
        for j in 0..ns {
            let ref_val = xa1[kb * ns + j];
            for k in kb + 1..nz {
                assert!(
                    (xa1[k * ns + j] - ref_val).abs() < 1.0e-15,
                    "species {j} cell {k}: got {}, want {ref_val}",
                    xa1[k * ns + j]
                );
            }
        }
    }

    #[test]
    fn bottom_merge_keeps_local_dm_bar_and_alfa_and_conserves_large_core() {
        let (nz, lo, kb, ns) = (12, 0, 5, 3);
        let hi = kb;
        let n = hi - lo + 1;
        #[allow(clippy::cast_precision_loss)]
        let dm_small: Vec<f64> =
            (0..nz).map(|k| 1.0e30 + 2.0e28 * k as f64).collect();
        let mut dm_large = dm_small.clone();
        for d in &mut dm_large[hi + 1..nz] {
            *d *= 100.0;
        }
        let mbot_small: f64 = dm_small[hi..nz].iter().sum();
        let mbot_large: f64 = dm_large[hi..nz].iter().sum();
        let (dm_s, dm_bar_s, alfa_s) =
            column_masses(&dm_small, lo, hi, dm_small[lo], mbot_small, true);
        let (dm_l, dm_bar_l, alfa_l) =
            column_masses(&dm_large, lo, hi, dm_large[lo], mbot_large, true);
        // Enlarging the merged core reservoir updates only dm[n - 1], never
        // the boundary-face spacing dm_bar[n - 1] or interpolation alfa[n - 1].
        assert!(dm_l[n - 1] > 50.0 * dm_s[n - 1]);
        #[allow(clippy::float_cmp)]
        {
            assert_eq!(dm_l[n - 1], mbot_large);
            assert_eq!(dm_bar_l[n - 1], dm_bar_s[n - 1]);
            assert_eq!(alfa_l[n - 1], alfa_s[n - 1]);
            assert_eq!(
                dm_bar_l[n - 1],
                0.5 * (dm_large[hi - 1] + dm_large[hi])
            );
            assert_eq!(
                alfa_l[n - 1],
                dm_large[hi - 1] / (dm_large[hi] + dm_large[hi - 1])
            );
        }

        // Verify conservation (< 1e-13) and core uniformity (< 1e-15) with
        // the 100x larger core reservoir and local face spacing/weight.
        let xa0: Vec<f64> = (0..nz)
            .flat_map(|k| {
                if k < kb {
                    [0.7, 0.28, 0.02]
                } else if k == kb {
                    [0.5, 0.45, 0.05]
                } else {
                    [0.15, 0.77, 0.08]
                }
            })
            .collect();
        let m0 = class_masses(&dm_large, &xa0, ns);
        let (_mbot, xa_bot) =
            merge_slice_xa(&dm_large[hi..nz], &xa0[hi * ns..], ns);
        let mut xm = vec![0.0; n];
        for k in 1..n {
            xm[k] = xm[k - 1] + dm_l[k - 1];
        }
        let col = Column {
            a: vec![1.0, 4.0, 12.0, 5.485_799e-4],
            dm: dm_l,
            dm_bar: dm_bar_l,
            alfa: alfa_l,
            t: vec![1.5e7; n],
            rho: vec![10.0; n],
            eta: vec![-1.0; n],
            gam: vec![0.1; n],
            r_face: vec![1.0e10; n],
            r_mid: vec![1.0e10; n],
            dlnp_dm: vec![0.0; n],
            dlnt_dm: vec![0.0; n],
            dlnrho_dm: vec![0.0; n],
            grav: vec![1.0e4; n],
            limit_coeff: vec![1.0; n],
            xm,
            charge: vec![1.0; n * ns],
            star_dt: 1.0e13,
            ad_dm_full_on: -1.0,
            ad_dm_full_off: -1.0,
            ad_boost_factor: 0.0,
            upwind_abs_v_limit: 1.0e99,
            rad_accel: Vec::new(),
        };
        let mut x = xa0[lo * ns..(hi + 1) * ns].to_vec();
        x[(n - 1) * ns..n * ns].copy_from_slice(&xa_bot);
        let fc = FaceCoefficients::from_parts(
            ns,
            vec![1.0e-9; n * ns],
            vec![1.0e-10; n * ns * ns],
        );
        let lin = assemble(&col, &fc, &x);
        advance(&lin, &mut x, col.star_dt, 2).expect("advance");

        let mut xa1 = xa0;
        xa1[lo * ns..(hi + 1) * ns].copy_from_slice(&x);
        for k in hi + 1..nz {
            xa1[k * ns..(k + 1) * ns].copy_from_slice(&x[(n - 1) * ns..n * ns]);
        }
        let m1 = class_masses(&dm_large, &xa1, ns);
        for j in 0..ns {
            let rel = (m1[j] - m0[j]).abs() / m0[j];
            assert!(
                rel < 1.0e-13,
                "species {j} full-star rel mass err {rel:e}"
            );
            let ref_val = xa1[kb * ns + j];
            for k in kb + 1..nz {
                assert!(
                    (xa1[k * ns + j] - ref_val).abs() < 1.0e-15,
                    "species {j} cell {k}: got {}, want {ref_val}",
                    xa1[k * ns + j]
                );
            }
        }
    }

    /// Exact scaled complementary error function `exp(z^2) erfc(z)` for
    /// `|z| < 1` via the alternating Maclaurin series of `erf(z)`.
    fn erfcx_small(z: f64) -> f64 {
        let mut term = z;
        let mut sum = z;
        for k in 1..30_u32 {
            term *= -(z * z) / f64::from(k);
            sum += term / f64::from(2 * k + 1);
        }
        let erf_z = (2.0 / PI.sqrt()) * sum;
        spyres_math::exp(z * z) * (1.0 - erf_z)
    }

    /// Uniform two-class column with equal atomic weights (`C/X == 1`),
    /// `4 pi r^2 rho == 1`, zero advection, and diagonal `sigma_00 == 1`
    /// so the trace class obeys `dX/dt = d^2X/dm^2` (`kappa == 1`).
    fn uniform_diff_column(
        dm: Vec<f64>,
        dm_bar: Vec<f64>,
        alfa: Vec<f64>,
        dt: f64,
    ) -> (Column, FaceCoefficients) {
        let n = dm.len();
        let ns = 2;
        let mut xm = vec![0.0; n];
        for k in 1..n {
            xm[k] = xm[k - 1] + dm[k - 1];
        }
        let col = Column {
            a: vec![1.0, 1.0, 5.485_799e-4],
            dm,
            dm_bar,
            alfa,
            t: vec![1.0; n],
            rho: vec![1.0 / (4.0 * PI); n],
            eta: vec![-1.0; n],
            gam: vec![0.1; n],
            r_face: vec![1.0; n],
            r_mid: vec![1.0; n],
            dlnp_dm: vec![0.0; n],
            dlnt_dm: vec![0.0; n],
            dlnrho_dm: vec![0.0; n],
            grav: vec![1.0; n],
            limit_coeff: vec![1.0; n],
            xm,
            charge: vec![1.0; n * ns],
            star_dt: dt,
            ad_dm_full_on: -1.0,
            ad_dm_full_off: -1.0,
            ad_boost_factor: 0.0,
            upwind_abs_v_limit: 1.0e99,
            rad_accel: Vec::new(),
        };
        let sigma: Vec<f64> =
            (0..n).flat_map(|_| [1.0, 0.0, 0.0, 0.0]).collect();
        let fc = FaceCoefficients::from_parts(ns, vec![0.0; n * ns], sigma);
        (col, fc)
    }

    /// Closed-form two-region oracle: a uniform diffusive envelope
    /// (`m = 0..160`, `X_e = 0.25`) coupled to a well-mixed core reservoir
    /// (`M_c = 160`, `X_c = 0.10`) with `kappa = 1` over `dt = 625`
    /// (`sqrt(kappa dt) = 25`, `z = 0.15625`).
    /// Exact continuum mass transferred into the core:
    /// `dM_exact = M_c (X_e - X_c) (1 - erfcx(sqrt(kappa dt) / M_c))`.
    ///
    /// Checks through real `column_masses` + `assemble` + `advance`:
    /// 1. The 1-node merged core (`merge_bottom = true`) matches `dM_exact`
    ///    within 2% at `dx = 1` and converges at first order (`~2x` smaller
    ///    error at `dx = 0.5`, reflecting the half-cell centre offset).
    /// 2. The unmixed split operator (`merge_bottom = false`, mixing the core
    ///    between `nc = 1, 4, 16, 64` sub-calls) strictly under-predicts
    ///    `dM_exact` with an `O(sqrt(dt_call))` lag whose ratio per `4x`
    ///    sub-call refinement climbs monotonically toward `2.0`.
    #[test]
    fn two_region_one_node_core_matches_erfcx_and_split_lags_sqrt_dt() {
        let (m_env, m_core, dt, xe, xc) =
            (160.0_f64, 160.0_f64, 625.0_f64, 0.25_f64, 0.10_f64);
        let ns = 2;
        let z = dt.sqrt() / m_core;
        let dm_exact = m_core * (xe - xc) * (1.0 - erfcx_small(z));

        let run_merged = |refine: usize, substeps: usize| -> f64 {
            let n_env = 160 * refine;
            let n_core = 160 * refine;
            let nz = n_env + n_core;
            #[allow(clippy::cast_precision_loss)]
            let dx = m_env / n_env as f64;
            let hi = n_env;
            let dm_full = vec![dx; nz];
            let xa0: Vec<f64> = (0..nz)
                .flat_map(|k| {
                    if k < hi {
                        [xe, 1.0 - xe]
                    } else {
                        [xc, 1.0 - xc]
                    }
                })
                .collect();
            let m0 = class_masses(&dm_full, &xa0, ns);
            let (mbot, xa_bot) =
                merge_slice_xa(&dm_full[hi..nz], &xa0[hi * ns..], ns);
            let (dm, dm_bar, alfa) =
                column_masses(&dm_full, 0, hi, dx, mbot, true);
            let (col, fc) = uniform_diff_column(dm, dm_bar, alfa, dt);
            let mut x = xa0[..(hi + 1) * ns].to_vec();
            x[hi * ns..(hi + 1) * ns].copy_from_slice(&xa_bot);
            let lin = assemble(&col, &fc, &x);
            advance(&lin, &mut x, dt, substeps).expect("advance merged");
            let mut xa1 = xa0;
            xa1[..(hi + 1) * ns].copy_from_slice(&x);
            for k in hi + 1..nz {
                xa1[k * ns..(k + 1) * ns]
                    .copy_from_slice(&x[hi * ns..(hi + 1) * ns]);
            }
            let m1 = class_masses(&dm_full, &xa1, ns);
            for j in 0..ns {
                let rel = (m1[j] - m0[j]).abs() / m0[j];
                assert!(rel < 1.0e-13, "merged mass err {rel:e}");
            }
            m_core * (x[hi * ns] - xc)
        };

        let err_v1 = (run_merged(1, 8) - dm_exact) / dm_exact;
        let err_v2 = (run_merged(2, 16) - dm_exact) / dm_exact;
        assert!(err_v1.abs() < 0.02, "dx=1.0 rel err {err_v1:+.5}");
        assert!(err_v2.abs() < 0.01, "dx=0.5 rel err {err_v2:+.5}");
        let mesh_ratio = err_v1 / err_v2;
        assert!(
            (1.9..2.1).contains(&mesh_ratio),
            "expected ~2x spatial refinement ratio, got {mesh_ratio:.4}"
        );

        let n_env = 160;
        let n_core = 160;
        let nz = n_env + n_core;
        let dx = 1.0;
        let dm_full = vec![dx; nz];
        let (dm, dm_bar, alfa) =
            column_masses(&dm_full, 0, nz - 1, dx, dx, false);
        let xa0: Vec<f64> = (0..nz)
            .flat_map(|k| {
                if k < n_env {
                    [xe, 1.0 - xe]
                } else {
                    [xc, 1.0 - xc]
                }
            })
            .collect();
        let m0 = class_masses(&dm_full, &xa0, ns);

        let counts = [1_usize, 4, 16, 64];
        let mut errs = [0.0_f64; 4];
        for (idx, &nc) in counts.iter().enumerate() {
            #[allow(clippy::cast_precision_loss)]
            let dt_call = dt / nc as f64;
            let (col, fc) = uniform_diff_column(
                dm.clone(),
                dm_bar.clone(),
                alfa.clone(),
                dt_call,
            );
            let mut x = xa0.clone();
            let lin = assemble(&col, &fc, &x);
            for call in 0..nc {
                if call > 0 {
                    let (_, mean) = merge_slice_xa(
                        &dm_full[n_env..nz],
                        &x[n_env * ns..],
                        ns,
                    );
                    for k in n_env..nz {
                        x[k * ns..(k + 1) * ns].copy_from_slice(&mean);
                    }
                }
                advance(&lin, &mut x, dt_call, 2).expect("advance split");
            }
            let (_, mean) =
                merge_slice_xa(&dm_full[n_env..nz], &x[n_env * ns..], ns);
            for k in n_env..nz {
                x[k * ns..(k + 1) * ns].copy_from_slice(&mean);
            }
            let m1 = class_masses(&dm_full, &x, ns);
            for j in 0..ns {
                let rel = (m1[j] - m0[j]).abs() / m0[j];
                assert!(rel < 1.0e-13, "split nc={nc} mass err {rel:e}");
            }
            let dm_split = m_core * (mean[0] - xc);
            errs[idx] = (dm_exact - dm_split) / dm_exact;
        }
        assert!(errs[3] > 0.0, "split must under-predict exact flux");
        assert!(
            errs[0] > errs[1] && errs[1] > errs[2] && errs[2] > errs[3],
            "split errors must decrease strictly: {errs:?}"
        );
        let r01 = errs[0] / errs[1];
        let r12 = errs[1] / errs[2];
        let r23 = errs[2] / errs[3];
        for r in [r01, r12, r23] {
            assert!(
                (1.5..2.2).contains(&r),
                "expected O(sqrt(dt)) ratio ~2 per 4x nc, got {r:.4} ({errs:?})"
            );
        }
        assert!(
            r01 < r12 && r12 < r23,
            "ratios should approach 2.0 monotonically: [{r01:.4}, {r12:.4}, {r23:.4}]"
        );
        assert!(
            errs[3] > 4.0 * err_v1.abs(),
            "even nc=64 split ({:.4}) should lag merged core ({:.4}) by >4x",
            errs[3],
            err_v1.abs()
        );
    }

    /// Reproduces MESA `diffusion_procs.f90:1733` (`xa_old * x / x_init`) for
    /// side-by-side before/after regression evidence in the unit tests.
    fn old_set_new_xa(
        lo: usize,
        hi: usize,
        ns: usize,
        nc: usize,
        class: &[usize],
        x_init: &[f64],
        x: &[f64],
        xa: &mut [f64],
    ) {
        for k in lo..=hi {
            let row = k - lo;
            let mut sum = 0.0;
            for j in 0..ns {
                let i = class[j];
                let v = xa[k * ns + j] * x[row * nc + i] / x_init[row * nc + i];
                xa[k * ns + j] = v;
                sum += v;
            }
            for j in 0..ns {
                xa[k * ns + j] /= sum;
            }
        }
    }

    fn floored_x_init(
        xa: &[f64],
        ns: usize,
        nc: usize,
        class: &[usize],
    ) -> Vec<f64> {
        use super::TINY_X;
        let n = xa.len() / ns;
        let mut out = vec![0.0; n * nc];
        for k in 0..n {
            for j in 0..ns {
                out[k * nc + class[j]] += xa[k * ns + j].max(TINY_X);
            }
            let s: f64 = out[k * nc..(k + 1) * nc].iter().sum();
            for v in &mut out[k * nc..(k + 1) * nc] {
                *v /= s;
            }
        }
        out
    }

    #[test]
    fn writeback_conserves_class_mass_with_empty_cell_and_floor() {
        use super::{set_new_xa_conserving, TINY_X};
        // 2 cells, 2 classes, 1 species per class; cell 1 starts empty of class 0.
        // Solver moves 0.15 of class 0 from cell 0 into cell 1 (conserving total).
        let (ns, nc) = (2, 2);
        let class = [0, 1];
        let dm = [1.0, 2.0];
        let xa0 = vec![0.6, 0.4, 0.0, 1.0];
        let x_init = floored_x_init(&xa0, ns, nc, &class);
        let x_new = vec![0.3, 0.7, 0.15, 0.85];
        let m0 = class_masses(&dm, &xa0, ns);

        // Old 1568ed54d formula loses all 0.30 of class 0 that entered cell 1!
        let mut xa_old = xa0.clone();
        old_set_new_xa(0, 1, ns, nc, &class, &x_init, &x_new, &mut xa_old);
        let m_old = class_masses(&dm, &xa_old, ns);
        let lost_old = (m_old[0] - m0[0]).abs();
        assert!(
            lost_old > 0.29,
            "expected old formula to lose ~0.30 of class 0, got {lost_old:e}"
        );
        eprintln!(
            "TEST1 old_1568ed54d lost_class0={lost_old:.6e} (m0={m0:?}, m_old={m_old:?})"
        );

        // New conserving formula preserves every class to machine rounding.
        let mut xa_new = xa0;
        set_new_xa_conserving(0, 1, ns, nc, &class, &dm, &x_new, &mut xa_new)
            .expect("conserving writeback");
        let m_new = class_masses(&dm, &xa_new, ns);
        for i in 0..nc {
            let rel = (m_new[i] - m0[i]).abs() / m0[i];
            assert!(rel <= 1.0e-15, "class {i} mass rel err {rel:e}");
        }
        eprintln!(
            "TEST1 new max_rel={:.3e}",
            (0..nc)
                .map(|i| (m_new[i] - m0[i]).abs() / m0[i])
                .fold(0.0_f64, f64::max)
        );

        // Zero physical mass of class 2 in entire column: TINY_X floor is NOT handed out.
        let (ns3, nc3) = (3, 3);
        let class3 = [0, 1, 2];
        let xa_floor = vec![0.6, 0.4, 0.0, 0.5, 0.5, 0.0];
        let x_floor = vec![0.6, 0.4, TINY_X, 0.5, 0.5, TINY_X];
        let mut xa_f = xa_floor;
        set_new_xa_conserving(
            0, 1, ns3, nc3, &class3, &dm, &x_floor, &mut xa_f,
        )
        .expect("floor-only writeback");
        assert_eq!(xa_f[2], 0.0);
        assert_eq!(xa_f[5], 0.0);
    }

    #[test]
    fn writeback_conserves_two_species_sharing_one_class() {
        use super::set_new_xa_conserving;
        // 3 cells, 2 classes, 3 species: species (0, 1) share class 0, species 2 in class 1.
        // Cell 2 starts empty of class 0; cells 0 and 1 carry different (s0, s1) ratios.
        let (ns, nc) = (3, 2);
        let class = [0, 0, 1];
        let dm = [1.0, 3.0, 2.0];
        let xa0 = vec![
            0.4, 0.2, 0.4, // cell 0: class0=0.6 (2/3 s0, 1/3 s1)
            0.1, 0.3, 0.6, // cell 1: class0=0.4 (1/4 s0, 3/4 s1)
            0.0, 0.0, 1.0, // cell 2: class0=0.0 (empty!)
        ];
        // Mass-conserving class shift into cell 2:
        // total class0 mass = 1*0.6 + 3*0.4 = 1.8 = 1*0.4 + 3*0.3 + 2*0.25.
        let x_new = vec![0.4, 0.6, 0.3, 0.7, 0.25, 0.75];
        let x_init = floored_x_init(&xa0, ns, nc, &class);

        let mut xa_old = xa0.clone();
        old_set_new_xa(0, 2, ns, nc, &class, &x_init, &x_new, &mut xa_old);
        let m0 = class_masses(&dm, &xa0, ns);
        let m_old_c0 = (0..3)
            .map(|k| dm[k] * (xa_old[k * ns] + xa_old[k * ns + 1]))
            .sum::<f64>();
        let m0_c0 = m0[0] + m0[1];
        eprintln!(
            "TEST2 old_1568ed54d lost_class0={:.6e}",
            (m_old_c0 - m0_c0).abs()
        );
        assert!((m_old_c0 - m0_c0).abs() > 0.49);

        let mut xa_new = xa0;
        set_new_xa_conserving(0, 2, ns, nc, &class, &dm, &x_new, &mut xa_new)
            .expect("2-species class writeback");
        let m1 = class_masses(&dm, &xa_new, ns);
        let c0_err = ((m1[0] + m1[1]) - m0_c0).abs() / m0_c0;
        let c1_err = (m1[2] - m0[2]).abs() / m0[2];
        assert!(c0_err <= 1.0e-15, "class 0 err {c0_err:e}");
        assert!(c1_err <= 1.0e-15, "class 1 err {c1_err:e}");
        // Cell 2 splits 0.25 by column donor shares (s0: 0.7/1.8, s1: 1.1/1.8).
        let s0_share = (1.0 * 0.4 + 3.0 * 0.1) / 1.8;
        let s1_share = (1.0 * 0.2 + 3.0 * 0.3) / 1.8;
        assert!((xa_new[2 * ns] - 0.25 * s0_share).abs() <= 1.0e-15);
        assert!((xa_new[2 * ns + 1] - 0.25 * s1_share).abs() <= 1.0e-15);
        eprintln!("TEST2 new c0_err={c0_err:.3e} c1_err={c1_err:.3e}");
    }

    #[test]
    fn writeback_positive_cell_matches_old_to_rounding() {
        use super::set_new_xa_conserving;
        let (ns, nc) = (3, 2);
        let class = [0, 0, 1];
        let dm = [1.5, 2.5];
        let xa0 = vec![0.2, 0.3, 0.5, 0.15, 0.25, 0.6];
        let x_init = floored_x_init(&xa0, ns, nc, &class);
        let x_new = vec![0.45, 0.55, 0.43, 0.57];
        let mut xa_old = xa0.clone();
        old_set_new_xa(0, 1, ns, nc, &class, &x_init, &x_new, &mut xa_old);
        let mut xa_new = xa0;
        set_new_xa_conserving(0, 1, ns, nc, &class, &dm, &x_new, &mut xa_new)
            .expect("positive-cell writeback");
        let max_diff = xa_old
            .iter()
            .zip(&xa_new)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(max_diff <= 1.0e-15, "max_diff={max_diff:e}");
        eprintln!("TEST3 positive_cell max_abs_diff={max_diff:.3e}");
    }

    fn test_diffusion_setup(
        gamma_full: (f64, f64),
        t_full: (f64, f64),
    ) -> super::DiffusionSetup {
        use super::{DiffusionSetup, FaceControls, StepControls};
        DiffusionSetup {
            class_rep: Vec::new(),
            full_net: false,
            class_a_max: Vec::new(),
            d_mix_ignore: 1.0e99,
            dt_limit: 0.0,
            t_full,
            gamma_full,
            min_t_at_surface: 0.0,
            min_dq_ratio_at_surface: 0.0,
            min_dq_at_surface: 0.0,
            nsmooth_charge: 0,
            face: FaceControls::mesa_default(3),
            step: StepControls::default_controls(),
            heating: false,
            sedimentation: None,
            ad_dm_full_on: -1.0,
            ad_dm_full_off: -1.0,
            ad_boost_factor: 0.0,
            upwind_abs_v_limit: 1.0e99,
            radaccel: None,
        }
    }

    /// Verifies MESA `get_limit_coeffs` (`diffusion_procs.f90:985-1039`):
    /// `lim = gamma_term * T_term * (1 - phase)` with cosine blend
    /// `0.5 * (1 - cospi(lim))`, cutoff truncation `k_max`, all-frozen skip,
    /// and loud failure on non-finite phase.
    #[test]
    fn limit_coeffs_phase_gamma_t_and_cosine_blend_match_mesa() {
        use super::limit_coeffs;

        let setup = test_diffusion_setup((1.0e99, 1.0e99), (1.0e3, 1.0e3));
        let gam = vec![50.0; 7];
        let t = vec![1.0e7; 7];
        let phase = [0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];

        let (k_max, lim) =
            limit_coeffs(&setup, 0, 6, &gam, &t, &phase).expect("limit_coeffs");
        assert_eq!(k_max, 4, "frozen cells 5..=6 must truncate k_max to 4");
        assert_eq!(lim.len(), 5);
        assert!((lim[1] - 1.0).abs() <= 1.0e-15);
        let want_q = 0.5 * (1.0 + 0.5_f64.sqrt());
        let want_3q = 0.5 * (1.0 - 0.5_f64.sqrt());
        assert!(
            (lim[2] - want_q).abs() <= 1.0e-15,
            "phase=0.25: got {}, want {want_q}",
            lim[2]
        );
        assert!(
            (lim[3] - 0.5).abs() <= 1.0e-15,
            "phase=0.5: got {}, want 0.5",
            lim[3]
        );
        assert!(
            (lim[4] - want_3q).abs() <= 1.0e-15,
            "phase=0.75: got {}, want {want_3q}",
            lim[4]
        );

        // Combined gamma_term (0.5) * T_term (0.5) * (1 - 0) = 0.25 -> cosine blend.
        let setup_gt = test_diffusion_setup((100.0, 200.0), (2.0e6, 1.0e6));
        let gam_gt = [50.0, 150.0, 250.0, 50.0];
        let t_gt = [3.0e6, 1.5e6, 3.0e6, 3.0e6];
        let phase_gt = [0.0; 4];
        let (k_gt, lim_gt) =
            limit_coeffs(&setup_gt, 0, 3, &gam_gt, &t_gt, &phase_gt)
                .expect("gamma*T blend");
        assert_eq!(k_gt, 1, "gamma >= g_off at face 2 cuts k_max to 1");
        assert!((lim_gt[1] - want_3q).abs() <= 1.0e-15);

        // All-frozen column truncates to `k_max == lo`, skipping cleanly.
        let all_solid = [1.0; 7];
        let (k_solid, lim_solid) =
            limit_coeffs(&setup, 2, 6, &gam, &t, &all_solid)
                .expect("all solid");
        assert_eq!(k_solid, 2);
        assert_eq!(lim_solid, vec![0.0]);
        assert_eq!(check_region(2, k_solid), Ok(false));

        // Non-finite phase fails loudly.
        let bad_phase = [0.0, 0.0, f64::NAN, 0.0];
        assert!(
            limit_coeffs(&setup, 0, 3, &gam[..4], &t[..4], &bad_phase).is_err()
        );
    }

    #[allow(clippy::cast_precision_loss)]
    fn wd_column(
        n: usize,
        limit_coeff: Vec<f64>,
        dt: f64,
    ) -> (Column, Vec<f64>) {
        use super::{AMU, M_ELECTRON};
        let nc = 3;
        let dm = vec![1.0e30_f64; n];
        let mut dm_bar = vec![0.0_f64; n];
        let mut alfa = vec![1.0_f64; n];
        let mut xm = vec![0.0_f64; n];
        for k in 1..n {
            dm_bar[k] = 0.5 * (dm[k - 1] + dm[k]);
            alfa[k] = dm[k - 1] / (dm[k] + dm[k - 1]);
            xm[k] = xm[k - 1] + dm[k - 1];
        }
        let r_face: Vec<f64> = (0..n)
            .map(|k| 8.0e8 - 3.0e8 * (k as f64) / ((n - 1).max(1) as f64))
            .collect();
        let r_mid: Vec<f64> = (0..n)
            .map(|k| {
                let r_in = if k + 1 < n {
                    r_face[k + 1]
                } else {
                    0.9 * r_face[k]
                };
                0.5 * (r_face[k] + r_in)
            })
            .collect();
        let rho = vec![1.0e5_f64; n];
        let t = vec![1.0e7_f64; n];
        let grav = vec![1.0e8_f64; n];
        let mut dlnp_dm = vec![0.0_f64; n];
        let mut dlnrho_dm = vec![0.0_f64; n];
        for k in 1..n {
            let area = 4.0 * PI * r_face[k] * r_face[k];
            dlnp_dm[k] = -grav[k] / (area * 1.0e22);
            dlnrho_dm[k] = 0.6 * dlnp_dm[k];
        }
        let charge: Vec<f64> =
            (0..n).flat_map(|_| [6.0_f64, 8.0, 10.0]).collect();
        let x: Vec<f64> = (0..n)
            .flat_map(|k| {
                let f = (k as f64) / ((n - 1).max(1) as f64);
                let c12 = 0.45 - 0.10 * f;
                let ne22 = 0.02 + 0.01 * f;
                let o16 = 1.0 - c12 - ne22;
                [c12, o16, ne22]
            })
            .collect();
        let col = Column {
            a: vec![12.0, 16.0, 22.0, M_ELECTRON / AMU],
            dm,
            dm_bar,
            alfa,
            t,
            rho,
            eta: vec![20.0; n],
            gam: vec![50.0; n],
            r_face,
            r_mid,
            dlnp_dm,
            dlnt_dm: vec![0.0; n],
            dlnrho_dm,
            grav,
            limit_coeff,
            xm,
            charge,
            star_dt: dt,
            ad_dm_full_on: -1.0,
            ad_dm_full_off: -1.0,
            ad_boost_factor: 0.0,
            upwind_abs_v_limit: 1.0e99,
            rad_accel: Vec::new(),
        };
        assert_eq!(x.len(), n * nc);
        (col, x)
    }

    /// Exact physics checks on the diffusion face operator (`#2486`):
    /// (a) frozen layer (`phase = 1`): exact zero velocity, diffusion matrix,
    ///     and species flux across the face;
    /// (b) halfway frozen (`phase = 0.5`): exact `0.5x` velocity, diffusion
    ///     matrix, and species flux across the face;
    /// (c) quarter frozen (`phase = 0.25`): exact `0.5 * (1 - cospi(0.75))`
    ///     cosine-blend scaling.
    #[test]
    fn frozen_face_has_zero_flow_and_halfway_phase_has_exact_half_flow() {
        use std::sync::Arc;

        use spyres_next_num::Exact;

        use super::{limit_coeffs, FaceControls, Paquette};
        use crate::element_diffusion::operator::face_coefficients;

        let n = 6_usize;
        let face_k = 3_usize;
        let dt = 1.0e12_f64;
        let setup = test_diffusion_setup((1.0e99, 1.0e99), (1.0e3, 1.0e3));
        let gam = vec![50.0; n];
        let t = vec![1.0e7; n];
        let ctl = Arc::new(FaceControls {
            v_max: 1.0e10,
            vlimit: 0.0,
            ..FaceControls::mesa_default(3)
        });
        let pairs = Paquette::<Exact>::new();

        let eval_flux = |phase_k: f64| -> (Vec<f64>, Vec<f64>, Vec<f64>) {
            let mut phase = vec![0.0_f64; n];
            phase[face_k] = phase_k;
            let (k_max, mut lim) =
                limit_coeffs(&setup, 0, n - 1, &gam, &t, &phase)
                    .expect("limit_coeffs");
            if k_max < n - 1 {
                lim.resize(n, 0.0);
            }
            let (col, x) = wd_column(n, lim, dt);
            let col = Arc::new(col);
            let fc = face_coefficients::<Exact, Paquette<Exact>>(
                &col, &x, &ctl, &pairs,
            )
            .expect("face_coefficients");
            let lin = assemble(&col, &fc, &x);
            let (v, sig) = fc.parts();
            (
                v[face_k * 3..(face_k + 1) * 3].to_vec(),
                sig[face_k * 9..(face_k + 1) * 9].to_vec(),
                lin.flux(&x, face_k),
            )
        };

        let (vel_full, sig_full, flux_full) = eval_flux(0.0);
        let flux_scale =
            flux_full.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
        assert!(flux_scale > 0.0, "expected non-zero liquid diffusive flux");

        // (a) Frozen layer (`phase = 1.0`): exact zero flow.
        let (vel_solid, sig_solid, flux_solid) = eval_flux(1.0);
        assert!(
            vel_solid.iter().all(|&v| v == 0.0)
                && sig_solid.iter().all(|&s| s == 0.0)
                && flux_solid.iter().all(|&f| f == 0.0),
            "frozen face must carry exact zero flow: v={vel_solid:?} f={flux_solid:?}"
        );

        // (b) Halfway (`phase = 0.5`): exact 0.5x flow.
        let (vel_half, sig_half, flux_half) = eval_flux(0.5);
        for i in 0..3 {
            let err_vel = (vel_half[i] - 0.5 * vel_full[i]).abs()
                / vel_full[i].abs().max(1.0e-30);
            let err_flux =
                (flux_half[i] - 0.5 * flux_full[i]).abs() / flux_scale;
            assert!(
                err_vel <= 1.0e-14 && err_flux <= 1.0e-14,
                "class {i} phase=0.5 not 0.5x: err_vel={err_vel:e} err_flux={err_flux:e}"
            );
        }
        for m in 0..9 {
            let err_sigma = (sig_half[m] - 0.5 * sig_full[m]).abs()
                / sig_full[m].abs().max(1.0e-30);
            assert!(
                err_sigma <= 1.0e-14,
                "sigma[{m}] phase=0.5 err={err_sigma:e}"
            );
        }

        // (c) Cosine blend at `phase = 0.25` (`lim = 0.75`).
        let w = 0.5 * (1.0 - spyres_math::cospi(0.75));
        let (_, _, flux_q) = eval_flux(0.25);
        for i in 0..3 {
            let err_flux = (flux_q[i] - w * flux_full[i]).abs() / flux_scale;
            assert!(
                err_flux <= 1.0e-14,
                "class {i} phase=0.25 cosine blend err={err_flux:e}"
            );
        }
    }

    fn truncate_column(c: &Column, n: usize, limit_coeff: Vec<f64>) -> Column {
        let nc = c.a.len() - 1;
        Column {
            a: c.a.clone(),
            dm: c.dm[..n].to_vec(),
            dm_bar: c.dm_bar[..n].to_vec(),
            alfa: c.alfa[..n].to_vec(),
            t: c.t[..n].to_vec(),
            rho: c.rho[..n].to_vec(),
            eta: c.eta[..n].to_vec(),
            gam: c.gam[..n].to_vec(),
            r_face: c.r_face[..n].to_vec(),
            r_mid: c.r_mid[..n].to_vec(),
            dlnp_dm: c.dlnp_dm[..n].to_vec(),
            dlnt_dm: c.dlnt_dm[..n].to_vec(),
            dlnrho_dm: c.dlnrho_dm[..n].to_vec(),
            grav: c.grav[..n].to_vec(),
            limit_coeff,
            xm: c.xm[..n].to_vec(),
            charge: c.charge[..n * nc].to_vec(),
            star_dt: c.star_dt,
            ad_dm_full_on: c.ad_dm_full_on,
            ad_dm_full_off: c.ad_dm_full_off,
            ad_boost_factor: c.ad_boost_factor,
            upwind_abs_v_limit: c.upwind_abs_v_limit,
            rad_accel: Vec::new(),
        }
    }

    /// Full multi-zone step with a crystallizing core (`phase = 0` liquid
    /// envelope, `0.25 / 0.5 / 0.75` transition, `1.0` frozen core):
    /// verifies `limit_coeffs` truncation (`hi < hi0`), zero composition
    /// change in frozen core cells, active diffusion in liquid/blended cells,
    /// per-element mass conservation `<= 1e-12`, and per-cell `sum X = 1`
    /// `<= 1e-12`.
    #[test]
    fn phase_truncated_column_freezes_solid_core_and_conserves_every_element_to_1e_minus_12(
    ) {
        use std::sync::Arc;

        use spyres_next_num::Exact;

        use super::{
            limit_coeffs, set_new_xa_conserving, step, FaceControls, Paquette,
            StepControls,
        };

        let (nz, ns, dt) = (10_usize, 3_usize, 1.0e13_f64);
        let setup = test_diffusion_setup((1.0e99, 1.0e99), (1.0e3, 1.0e3));
        let gam = vec![50.0; nz];
        let t = vec![1.0e7; nz];
        let phase = [0.0, 0.0, 0.0, 0.0, 0.0, 0.25, 0.5, 0.75, 1.0, 1.0];

        let (hi, limit) = limit_coeffs(&setup, 0, nz - 1, &gam, &t, &phase)
            .expect("limit_coeffs");
        assert_eq!(hi, 7);
        assert_eq!(limit.len(), 8);

        let (full_col, xa0) = wd_column(nz, vec![1.0; nz], dt);
        let dm_full = full_col.dm.clone();
        let m0 = class_masses(&dm_full, &xa0, ns);
        let n = hi + 1;
        let col = Arc::new(truncate_column(&full_col, n, limit));
        let ctl = Arc::new(FaceControls {
            v_max: 1.0e10,
            vlimit: 0.0,
            ..FaceControls::mesa_default(ns)
        });
        let mut x = xa0[..n * ns].to_vec();
        step::<Exact, Paquette<Exact>>(
            &col,
            &mut x,
            dt,
            &ctl,
            &Paquette::<Exact>::new(),
            &StepControls::default_controls(),
        )
        .expect("phase-truncated diffusion step");

        let mut xa1 = xa0.clone();
        set_new_xa_conserving(0, hi, ns, ns, &[0, 1, 2], &col.dm, &x, &mut xa1)
            .expect("conserving writeback");

        // Frozen core cells `8..=9` must stay bit-for-bit untouched.
        for k in (hi + 1)..nz {
            for j in 0..ns {
                assert_eq!(
                    xa1[k * ns + j].to_bits(),
                    xa0[k * ns + j].to_bits(),
                    "frozen cell {k} species {j} changed"
                );
            }
        }
        // Liquid/blended cells must have diffused noticeably.
        let max_dx = xa1[..n * ns]
            .iter()
            .zip(&xa0[..n * ns])
            .map(|(a, b)| (a - b).abs())
            .fold(0.0_f64, f64::max);
        assert!(
            max_dx > 1.0e-7,
            "expected measurable diffusion in liquid cells, max_dx={max_dx:e}"
        );
        // Full-star per-element mass conservation `<= 1e-12` and per-cell `sum X = 1`.
        let m1 = class_masses(&dm_full, &xa1, ns);
        for j in 0..ns {
            let rel = (m1[j] - m0[j]).abs() / m0[j];
            assert!(
                rel <= 1.0e-12,
                "species {j} full-star rel mass err {rel:e}"
            );
        }
        for k in 0..nz {
            let sum_x: f64 = (0..ns).map(|j| xa1[k * ns + j]).sum();
            assert!((sum_x - 1.0).abs() <= 1.0e-12, "cell {k} sum_x={sum_x}");
        }
    }
}
