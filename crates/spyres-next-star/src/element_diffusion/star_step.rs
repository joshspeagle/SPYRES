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
            _ => "skipped: dt below diffusion_dt_limit".to_owned(),
        }
    }
}

/// A region `lo..=hi` of at least three cells, or the error: MESA's
/// smoothing of the typical charges needs three (`#288`), and an empty
/// region (`lo > hi`) has nothing to diffuse; MESA checks neither.
fn check_region(lo: usize, hi: usize) -> Result<(), String> {
    if hi < lo + 2 {
        return Err(format!(
            "diffusion region {lo}..={hi} has fewer than three cells (#288)"
        ));
    }
    Ok(())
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
/// (`get_limit_coeffs`, `diffusion_procs.f90`): the last face with a
/// positive coefficient and the coefficients (entry `k - lo`).
fn limit_coeffs(
    s: &DiffusionSetup,
    lo: usize,
    hi: usize,
    gam: &[f64],
    t: &[f64],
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
        let lim = g_term * t_term;
        if lim <= 0.0 {
            k_max = k - 1;
        } else if lim >= 1.0 {
            out[k - lo] = 1.0;
        } else {
            return Err(format!(
                "face {k} is between the full-on and full-off limits of diffusion \
                 (coefficient {lim}), where MESA blends with a cosine the engine does not have"
            ));
        }
    }
    Ok((k_max, out))
}

/// Applies element diffusion over `dt` (s) to `state`'s composition.
/// `derived` is the start of the step's microphysics, `d_face` the
/// mixing's face coefficients (cm^2 s^-1, length `nz`), `species_a` and
/// `species_z` the species' mass and charge numbers, `rep` the
/// `(A, Z)` of each class's representative.
///
/// # Errors
///
/// When the region has fewer than three cells (none, or too few for
/// MESA's smoothing of the typical charges; MESA does not check), a face
/// needs a blended limit, the EOS fails, or the
/// operator does not finish.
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
) -> Result<DiffusionCall, String> {
    let t_call = std::time::Instant::now();
    if dt < s.dt_limit {
        return Ok(DiffusionCall {
            region: None,
            stepped: None,
            eos_s: 0.0,
            wall_s: t_call.elapsed().as_secs_f64(),
            eps_wd_sedimentation: Vec::new(),
        });
    }
    let nz = state.n_zones();
    let ns = species_a.len();
    let nc = rep.len();
    if s.full_net && (nc != ns || ns > MAX_FULL_NET) {
        // MESA stops above 100 species (`element_diffusion.f90:118-120`).
        return Err(format!(
            "diffusion_use_full_net with {ns} species and {nc} classes: one \
             class per species, at most {MAX_FULL_NET}"
        ));
    }
    if d_face.len() != nz || grad_t.len() != nz {
        return Err(format!(
            "diffusion needs the mixing's {nz} face coefficients and \
             gradients, got {} and {}",
            d_face.len(),
            grad_t.len()
        ));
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
    let (lo, hi0) = region(s, &t, &dq, &xa, ns, d_face);
    check_region(lo, hi0)?;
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
    let (hi, limit) = limit_coeffs(s, lo, hi0, &gam, &t)?;
    if hi < hi0 {
        return Err(format!(
            "diffusion's limit coefficients end the region at cell {hi} above {hi0}, \
             which the engine does not handle yet"
        ));
    }
    let n = hi - lo + 1;
    // EOS for eta and free_e over the region's cells.
    let t_eos = std::time::Instant::now();
    let mut eta = vec![0.0; n];
    let mut free_e = vec![0.0; n];
    for k in lo..=hi {
        let x = &xa[k * ns..(k + 1) * ns];
        let z = eos
            .eval_zone(state.ln_rho[k], state.ln_t[k], x, k)
            .map_err(|e| format!("EOS for diffusion at cell {k}: {e}"))?;
        let (_, side) = spyres_next_micro::finish_zone(
            &z,
            state.ln_rho[k],
            state.ln_t[k],
            x,
        );
        eta[k - lo] = side.eta[0];
        free_e[k - lo] = M::exp(side.lnfree_e[0]);
    }
    let eos_s = t_eos.elapsed().as_secs_f64();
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
    // Merge cells 0..=lo (diffusion.f90:317-330).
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
    let x_init = x.clone();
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
    smooth(&mut charge, n, nc, s.nsmooth_charge)?;
    // Faces: mass, radius, gradients (element_diffusion.f90:270-295,
    // 551-566): dlnP/dm from hydrostatic equilibrium, dlnT/dm from it and
    // the convection's face gradT.
    let m_inner = state.inner.m;
    let mut m_face = vec![0.0; nz];
    let mut acc = total + m_inner;
    for k in 0..nz {
        m_face[k] = acc;
        acc -= state.dm[k];
    }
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
    let mut dm: Vec<f64> = state.dm[lo..=hi].to_vec();
    dm[0] = mtop;
    let mut dm_bar = vec![0.0; n];
    for k in 1..n {
        dm_bar[k] = 0.5 * (state.dm[lo + k - 1] + state.dm[lo + k]);
    }
    if n > 1 {
        dm_bar[1] = 0.5 * (dm[0] + dm[1]);
    }
    if hi == nz - 1 {
        // MESA's innermost dm_bar takes the whole centre cell's half.
        dm_bar[n - 1] += 0.5 * state.dm[nz - 1];
    }
    let mut xm = vec![0.0; n];
    for k in 1..n {
        xm[k] = xm[k - 1] + dm[k - 1];
    }
    let mut r_face = r[lo..=hi].to_vec();
    r_face[0] = r[0];
    let col = Arc::new(Column {
        a,
        dm,
        dm_bar,
        alfa: (0..n)
            .map(|k| {
                if k == 0 {
                    1.0
                } else {
                    state.dm[lo + k - 1]
                        / (state.dm[lo + k] + state.dm[lo + k - 1])
                }
            })
            .collect(),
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
    });
    let ctl = Arc::new(s.face.clone());
    let sc = StepControls { first, ..s.step };
    let stepped =
        step::<M, Paquette<M>>(&col, &mut x, dt, &ctl, &Paquette::new(), &sc)
            .map_err(|e| format!("diffusion operator: {e:?}"))?;
    // set_new_xa, then the merged cells take the first cell's result.
    for k in lo..=hi {
        let row = k - lo;
        let mut sum = 0.0;
        for j in 0..ns {
            let i = class[j];
            let x0 = x_init[row * nc + i];
            if x0 <= 0.0 || !x0.is_finite() {
                return Err(format!("class {i} at cell {k} starts at {x0}"));
            }
            let v = xa[k * ns + j] * x[row * nc + i] / x0;
            xa[k * ns + j] = v;
            sum += v;
        }
        if sum <= 0.0 || !sum.is_finite() {
            return Err(format!("species at cell {k} sum to {sum}"));
        }
        for j in 0..ns {
            xa[k * ns + j] /= sum;
        }
    }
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
        )?,
    };
    for k in 0..lo {
        for j in 0..ns {
            xa[k * ns + j] = xa[lo * ns + j];
        }
    }
    for k in 0..=hi {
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
    })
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

#[cfg(test)]
mod tests {
    use super::{check_region, smooth};

    /// Guards [`check_region`]: an empty region and regions of one and
    /// two cells are refused with the region named, three cells pass.
    #[test]
    fn an_empty_one_cell_or_two_cell_region_is_refused_and_three_cells_pass() {
        for (lo, hi) in [(5, 4), (5, 5), (5, 6)] {
            let e = check_region(lo, hi).expect_err("refused");
            assert!(e.contains(&format!("{lo}..={hi}")), "{e}");
        }
        assert!(check_region(5, 7).is_ok());
    }

    #[test]
    fn smoothing_keeps_a_uniform_charge_and_refuses_two_cells() {
        let mut c = vec![2.0; 5 * 2];
        smooth(&mut c, 5, 2, 10).unwrap();
        assert!(c.iter().all(|&v| (v - 2.0).abs() < 1e-15));
        let mut c = vec![1.0; 2 * 2];
        assert!(smooth(&mut c, 2, 2, 1).is_err());
    }
}
