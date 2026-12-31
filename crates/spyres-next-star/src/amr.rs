// SPDX-License-Identifier: GPL-3.0-or-later
//! Hydrodynamic split-merge adaptive mesh refinement (AMR).
//!
//! Direct port of MESA `26.4.1` `star/private/adjust_mesh_split_merge.f90`
//! (lines 1-1461) for `use_split_merge_amr`. Cells are indexed surface-first
//! (`0` at the outer boundary, `nz - 1` at the inner boundary).
//!
//! The caller provides an [`AmrEos`] inverter matching MESA's
//! `set_lnT_for_energy` so this module stays pure `float64` and directly
//! testable against exact analytic equations of state as well as pluggable
//! into `StarMesh` once `u_flag` cell velocities are present.

use spyres_math::{exp, log};

use crate::consts::{LN10, PI};

const PI4: f64 = 4.0 * PI;
const FOUR_THIRDS_PI: f64 = (4.0 / 3.0) * PI;
const EMERGENCY_MAX_ITERS: usize = 100;

/// Controls for split-merge AMR (`star/defaults/controls.defaults:6559-6743`).
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct AmrControls {
    /// `use_split_merge_amr` (`false`).
    pub use_split_merge_amr: bool,
    /// `split_merge_amr_logtau_zoning` (`false`).
    pub split_merge_amr_logtau_zoning: bool,
    /// `split_merge_amr_log_zoning` (`true`).
    pub split_merge_amr_log_zoning: bool,
    /// `split_merge_amr_hybrid_zoning` (`false`).
    pub split_merge_amr_hybrid_zoning: bool,
    /// `split_merge_amr_flipped_hybrid_zoning` (`false`).
    pub split_merge_amr_flipped_hybrid_zoning: bool,
    /// `split_merge_amr_nz_baseline` (`1000`).
    pub split_merge_amr_nz_baseline: i64,
    /// `split_merge_amr_nz_r_core` (`0`).
    pub split_merge_amr_nz_r_core: i64,
    /// `split_merge_amr_nz_r_core_fraction` (`0.0`).
    pub split_merge_amr_nz_r_core_fraction: f64,
    /// `split_merge_amr_mesh_delta_coeff` (`1.0`).
    pub split_merge_amr_mesh_delta_coeff: f64,
    /// `split_merge_amr_MaxLong` (`1.5`).
    pub split_merge_amr_max_long: f64,
    /// `split_merge_amr_MaxShort` (`1.5`).
    pub split_merge_amr_max_short: f64,
    /// `merge_amr_max_abs_du_div_cs` (`0.1`).
    pub merge_amr_max_abs_du_div_cs: f64,
    /// `merge_amr_du_div_cs_limit_only_for_compression` (`false`).
    pub merge_amr_du_div_cs_limit_only_for_compression: bool,
    /// `merge_amr_inhibit_at_jumps` (`false`).
    pub merge_amr_inhibit_at_jumps: bool,
    /// `merge_amr_ignore_surface_cells` (`true`).
    pub merge_amr_ignore_surface_cells: bool,
    /// `merge_amr_k_for_ignore_surface_cells` (`2`, 1-based MESA count).
    pub merge_amr_k_for_ignore_surface_cells: usize,
    /// `merge_amr_ignore_core_cells` (`false`).
    pub merge_amr_ignore_core_cells: bool,
    /// `merge_amr_logT_for_ignore_core_cells` (`1e99`).
    pub merge_amr_logt_for_ignore_core_cells: f64,
    /// `split_amr_ignore_core_cells` (`false`).
    pub split_amr_ignore_core_cells: bool,
    /// `split_amr_logT_for_ignore_core_cells` (`1e99`).
    pub split_amr_logt_for_ignore_core_cells: f64,
    /// `split_merge_amr_avoid_repeated_remesh` (`false`).
    pub split_merge_amr_avoid_repeated_remesh: bool,
    /// `split_merge_amr_dq_min` (`1e-14`).
    pub split_merge_amr_dq_min: f64,
    /// `split_merge_amr_dq_max` (`1.0`).
    pub split_merge_amr_dq_max: f64,
    /// `split_merge_amr_r_core_cm` (`1e8`, cm).
    pub split_merge_amr_r_core_cm: f64,
    /// `split_merge_amr_max_iters` (`100`).
    pub split_merge_amr_max_iters: usize,
    /// `split_merge_amr_okay_to_split_1` (`true`).
    pub split_merge_amr_okay_to_split_1: bool,
    /// `split_merge_amr_okay_to_split_nz` (`true`).
    pub split_merge_amr_okay_to_split_nz: bool,
    /// `equal_split_density_amr` (`false`).
    pub equal_split_density_amr: bool,
    /// `trace_split_merge_amr` (`false`).
    pub trace_split_merge_amr: bool,
}

impl Default for AmrControls {
    fn default() -> Self {
        Self {
            use_split_merge_amr: false,
            split_merge_amr_logtau_zoning: false,
            split_merge_amr_log_zoning: true,
            split_merge_amr_hybrid_zoning: false,
            split_merge_amr_flipped_hybrid_zoning: false,
            split_merge_amr_nz_baseline: 1000,
            split_merge_amr_nz_r_core: 0,
            split_merge_amr_nz_r_core_fraction: 0.0,
            split_merge_amr_mesh_delta_coeff: 1.0,
            split_merge_amr_max_long: 1.5,
            split_merge_amr_max_short: 1.5,
            merge_amr_max_abs_du_div_cs: 0.1,
            merge_amr_du_div_cs_limit_only_for_compression: false,
            merge_amr_inhibit_at_jumps: false,
            merge_amr_ignore_surface_cells: true,
            merge_amr_k_for_ignore_surface_cells: 2,
            merge_amr_ignore_core_cells: false,
            merge_amr_logt_for_ignore_core_cells: 1.0e99,
            split_amr_ignore_core_cells: false,
            split_amr_logt_for_ignore_core_cells: 1.0e99,
            split_merge_amr_avoid_repeated_remesh: false,
            split_merge_amr_dq_min: 1.0e-14,
            split_merge_amr_dq_max: 1.0,
            split_merge_amr_r_core_cm: 1.0e8,
            split_merge_amr_max_iters: 100,
            split_merge_amr_okay_to_split_1: true,
            split_merge_amr_okay_to_split_nz: true,
            equal_split_density_amr: false,
            trace_split_merge_amr: false,
        }
    }
}

/// Surface-first stellar mesh buffer operated on by [`remesh_split_merge`].
#[derive(Debug, Clone)]
pub struct AmrState {
    /// Cell masses (`g`), length `nz`.
    pub dm: Vec<f64>,
    /// Exterior-boundary enclosed masses (`g`), length `nz`.
    pub m: Vec<f64>,
    /// Fractional cell masses (`dm / xmstar`), length `nz`.
    pub dq: Vec<f64>,
    /// Exterior-boundary fractional masses, length `nz`.
    pub q: Vec<f64>,
    /// Outer-face radii (`cm`), length `nz`.
    pub r: Vec<f64>,
    /// Volume-midpoint cell radii (`cm`), length `nz`.
    pub rmid: Vec<f64>,
    /// Natural log of outer-face radii, length `nz`.
    pub ln_r: Vec<f64>,
    /// Natural log of cell temperatures (`ln K`), length `nz`.
    pub ln_t: Vec<f64>,
    /// Cell temperatures (`K`), length `nz`.
    pub t: Vec<f64>,
    /// Cell densities (`g cm^-3`), length `nz`.
    pub rho: Vec<f64>,
    /// Natural log of cell densities (`ln(g cm^-3)`), length `nz`.
    pub lnd: Vec<f64>,
    /// Specific internal energies (`erg g^-1`), length `nz`.
    pub energy: Vec<f64>,
    /// Outer-face luminosities (`erg s^-1`), length `nz`.
    pub lum: Vec<f64>,
    /// Mass fractions, cell-major (`xa[k][s]`), length `nz x n_species`.
    pub xa: Vec<Vec<f64>>,
    /// Cell-centered radial velocities (`cm s^-1`) when `u_flag` is set.
    pub u: Option<Vec<f64>>,
    /// Face-centered radial velocities (`cm s^-1`) when `v_flag` is set.
    pub v: Option<Vec<f64>>,
    /// Inner-boundary velocity (`cm s^-1`) for `v_flag`.
    pub v_center: f64,
    /// Specific angular momentum (`cm^2 s^-1`) when `rotation_flag` is set.
    pub j_rot: Option<Vec<f64>>,
    /// Rayleigh-Taylor turbulence parameter `alpha_RTI` when `RTI_flag` is set.
    pub alpha_rti: Option<Vec<f64>>,
    /// Local gravitational constant (`cm^3 g^-1 s^-2`), length `nz`.
    pub cgrav: Vec<f64>,
    /// Mixing-length alpha, length `nz`.
    pub alpha_mlt: Vec<f64>,
    /// Mixing diffusion coefficient (`cm^2 s^-1`), length `nz`.
    pub d_mix: Vec<f64>,
    /// Face convective velocity (`cm s^-1`), length `nz`.
    pub mlt_vc: Vec<f64>,
    /// Sound speed (`cm s^-1`), length `nz`.
    pub csound: Vec<f64>,
    /// Optical depth at outer face, length `nz`.
    pub tau: Vec<f64>,
    /// Rosseland mean opacity (`cm^2 g^-1`), length `nz`.
    pub opacity: Vec<f64>,
    /// Per-cell flag for `split_merge_amr_avoid_repeated_remesh`, length `nz`.
    pub has_undergone_remesh: Vec<bool>,
    /// Inner-boundary radius (`cm`).
    pub r_center: f64,
    /// Inner-boundary mass (`g`).
    pub m_center: f64,
    /// Inner-boundary luminosity (`erg s^-1`).
    pub l_center: f64,
    /// Total mass above the inner boundary (`g`).
    pub xmstar: f64,
    /// Cumulative merge counter.
    pub num_hydro_merges: u64,
    /// Cumulative split counter.
    pub num_hydro_splits: u64,
}

impl AmrState {
    /// Number of zones.
    #[must_use]
    pub fn nz(&self) -> usize {
        self.dm.len()
    }

    /// Number of species.
    #[must_use]
    pub fn species(&self) -> usize {
        self.xa.first().map_or(0, Vec::len)
    }

    /// Checks that all per-zone arrays have consistent lengths.
    ///
    /// # Errors
    /// Returns an error naming the mismatched field.
    pub fn validate(&self) -> Result<(), String> {
        let nz = self.nz();
        if nz == 0 {
            return Err("amr: state has zero zones".to_owned());
        }
        let checks = [
            ("m", self.m.len()),
            ("dq", self.dq.len()),
            ("q", self.q.len()),
            ("r", self.r.len()),
            ("rmid", self.rmid.len()),
            ("ln_r", self.ln_r.len()),
            ("ln_t", self.ln_t.len()),
            ("t", self.t.len()),
            ("rho", self.rho.len()),
            ("lnd", self.lnd.len()),
            ("energy", self.energy.len()),
            ("lum", self.lum.len()),
            ("xa", self.xa.len()),
            ("cgrav", self.cgrav.len()),
            ("alpha_mlt", self.alpha_mlt.len()),
            ("d_mix", self.d_mix.len()),
            ("mlt_vc", self.mlt_vc.len()),
            ("csound", self.csound.len()),
            ("tau", self.tau.len()),
            ("opacity", self.opacity.len()),
            ("has_undergone_remesh", self.has_undergone_remesh.len()),
        ];
        for (name, len) in checks {
            if len != nz {
                return Err(format!("amr: {name} length {len} != nz {nz}"));
            }
        }
        if let Some(u) = &self.u {
            if u.len() != nz {
                return Err(format!("amr: u length {} != nz {nz}", u.len()));
            }
        }
        if let Some(v) = &self.v {
            if v.len() != nz {
                return Err(format!("amr: v length {} != nz {nz}", v.len()));
            }
        }
        if let Some(j) = &self.j_rot {
            if j.len() != nz {
                return Err(format!(
                    "amr: j_rot length {} != nz {nz}",
                    j.len()
                ));
            }
        }
        if let Some(a) = &self.alpha_rti {
            if a.len() != nz {
                return Err(format!(
                    "amr: alpha_rti length {} != nz {nz}",
                    a.len()
                ));
            }
        }
        if !(self.xmstar.is_finite() && self.xmstar > 0.0) {
            return Err(format!("amr: invalid xmstar={}", self.xmstar));
        }
        Ok(())
    }
}

/// EOS inversion callback matching `mesh_adjust::set_lnT_for_energy`.
pub trait AmrEos {
    /// Returns `ln T` (`ln K`) giving specific internal energy `energy`
    /// (`erg g^-1`) at density `rho` (`g cm^-3`) and composition `xa`.
    ///
    /// # Errors
    /// Returns an error if the EOS inversion fails to converge.
    fn solve_ln_t_for_energy(
        &mut self,
        cell: usize,
        xa: &[f64],
        rho: f64,
        energy: f64,
        ln_t_guess: f64,
    ) -> Result<f64, String>;
}

/// Energy breakdown of one cell (`get_cell_energies`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct CellEnergies {
    /// `ie + ke + pe` (`erg`).
    pub e_tot: f64,
    /// Kinetic energy (`erg`).
    pub ke: f64,
    /// Gravitational potential energy (`erg`).
    pub pe: f64,
    /// Internal energy (`erg`).
    pub ie: f64,
}

/// Extremal oversize/undersize ratios returned by [`biggest_smallest`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoningExtrema {
    /// Largest `dx_actual / dx_baseline` eligible for split.
    pub too_big: f64,
    /// Largest `max(dx_baseline / dx_actual, dq_min / dq)` eligible for merge.
    pub too_small: f64,
    /// 0-based index of the cell achieving `too_big`, if any.
    pub i_too_big: Option<usize>,
    /// 0-based index of the cell achieving `too_small`, if any.
    pub i_too_small: Option<usize>,
}

/// Summary returned by [`remesh_split_merge`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct AmrStats {
    /// Zone count before AMR.
    pub nz_old: usize,
    /// Zone count after AMR.
    pub nz_new: usize,
    /// Splits performed in the main alternating loop.
    pub num_split: usize,
    /// Merges performed in the main alternating loop.
    pub num_merge: usize,
    /// Splits performed in the emergency loop.
    pub emergency_splits: usize,
    /// Merges performed in the emergency loop.
    pub emergency_merges: usize,
}

/// Three-point minmod slope limiter (`adjust_mesh_split_merge.f90:1369-1384`).
#[must_use]
pub fn minmod(a: f64, b: f64, c: f64) -> f64 {
    let mut m = a;
    if a * b < 0.0 {
        return 0.0;
    }
    if b.abs() < m.abs() {
        m = b;
    }
    if b * c < 0.0 {
        return 0.0;
    }
    if c.abs() < m.abs() {
        m = c;
    }
    m
}

/// Minmod-limited gradient across `(v_l, v_c, v_r)`
/// (`adjust_mesh_split_merge.f90:1387-1402`).
#[must_use]
pub fn get1_grad(
    v_l: f64,
    v_c: f64,
    v_r: f64,
    d_left: f64,
    d_cntr: f64,
    d_rght: f64,
) -> f64 {
    if d_left <= 0.0 || d_cntr <= 0.0 || d_rght <= 0.0 {
        return 0.0;
    }
    let s_l = (v_c - v_l) / d_left;
    let s_r = (v_r - v_c) / d_rght;
    let s_c = (v_r - v_l) / d_cntr;
    minmod(s_l, s_c, s_r)
}

/// Volume (`cm^3`) of cell `k` (`adjust_mesh_split_merge.f90:1357-1366`).
#[must_use]
pub fn get_dv(r: &[f64], r_center: f64, k: usize) -> f64 {
    let r_out = r[k];
    let r_in = if k + 1 == r.len() { r_center } else { r[k + 1] };
    FOUR_THIRDS_PI * (r_out * r_out * r_out - r_in * r_in * r_in)
}

/// Volume-conserving non-negative linear split (`split1_non_negative`,
/// `adjust_mesh_split_merge.f90:792-814`). Returns `(new_val_l, new_val_r)`.
#[must_use]
pub fn split1_non_negative(
    val: f64,
    grad: f64,
    dr: f64,
    dv: f64,
    dvr: f64,
    dvl: f64,
) -> (f64, f64) {
    if val < 1.0e-99 || grad == 0.0 {
        return (val, val);
    }
    let x_l = (val - grad * dr / 4.0).clamp(0.0, 1.0);
    let x_r = (val + grad * dr / 4.0).clamp(0.0, 1.0);
    let x_ml = x_l * dvl;
    let x_mr = x_r * dvr;
    let x_m = val * dv;
    if x_m < 1.0e-99 || x_ml + x_mr < 1.0e-99 {
        (val, val)
    } else {
        let f = x_m / (x_ml + x_mr);
        (f * x_l, f * x_r)
    }
}

/// Total gravitational potential energy (`erg`, `get_star_PE`,
/// `adjust_mesh_split_merge.f90:716-733`).
#[must_use]
pub fn get_star_pe(state: &AmrState) -> f64 {
    let nz = state.nz();
    let mut tot_pe = 0.0_f64;
    for k in 0..nz {
        let r_l = if k + 1 == nz {
            state.r_center
        } else {
            state.r[k + 1]
        };
        let r_c = 0.5 * (r_l + state.r[k]);
        let dm = state.dm[k];
        let m_c = state.m[k] - 0.5 * dm;
        tot_pe += -state.cgrav[k] * m_c * dm / r_c;
    }
    tot_pe
}

/// Total kinetic energy (`erg`, `total_KE`,
/// `adjust_mesh_split_merge.f90:1405-1423`).
#[must_use]
pub fn total_ke(state: &AmrState) -> f64 {
    let nz = state.nz();
    let mut ke = 0.0_f64;
    if let Some(u) = &state.u {
        for k in 0..nz {
            ke += 0.5 * state.dm[k] * u[k] * u[k];
        }
    } else if let Some(v) = &state.v {
        for k in 0..nz.saturating_sub(1) {
            ke += 0.25 * state.dm[k] * (v[k] * v[k] + v[k + 1] * v[k + 1]);
        }
        if nz > 0 {
            let k = nz - 1;
            ke += 0.25
                * state.dm[k]
                * (v[k] * v[k] + state.v_center * state.v_center);
        }
    }
    ke
}

/// Total internal energy (`erg`, `total_IE`,
/// `adjust_mesh_split_merge.f90:1441-1451`).
#[must_use]
pub fn total_ie(state: &AmrState) -> f64 {
    state
        .dm
        .iter()
        .zip(&state.energy)
        .map(|(&dm, &e)| dm * e)
        .sum()
}

/// Cell energy decomposition (`get_cell_energies`,
/// `adjust_mesh_split_merge.f90:736-789`).
///
/// # Errors
/// Returns an error if `ie <= 0`, `ke < 0`, or any component is non-finite.
pub fn get_cell_energies(
    state: &AmrState,
    k: usize,
) -> Result<CellEnergies, String> {
    let nz = state.nz();
    let dm = state.dm[k];
    let ke = if let Some(u) = &state.u {
        0.5 * dm * u[k] * u[k]
    } else if let Some(v) = &state.v {
        let v0 = v[k];
        let v1 = if k + 1 < nz { v[k + 1] } else { state.v_center };
        0.25 * dm * (v0 * v0 + v1 * v1)
    } else {
        0.0
    };
    let ie = state.energy[k] * dm;
    let pe = if state.cgrav[k] == 0.0 {
        0.0
    } else {
        let r_l = if k + 1 == nz {
            state.r_center
        } else {
            state.r[k + 1]
        };
        let r_c = 0.5 * (r_l + state.r[k]);
        let m_c = state.m[k] - 0.5 * dm;
        -state.cgrav[k] * m_c * dm / r_c
    };
    let e_tot = ie + ke + pe;
    if !(e_tot + ie + ke + pe).is_finite() || ie <= 0.0 || ke < 0.0 {
        return Err(format!(
            "amr: bad cell energies at k={k} (nz={nz}): e_tot={e_tot:e} \
             ie={ie:e} ke={ke:e} pe={pe:e}"
        ));
    }
    Ok(CellEnergies { e_tot, ke, pe, ie })
}

/// Rescales radii to preserve gravitational potential energy
/// (`revise_star_radius`, `adjust_mesh_split_merge.f90:698-713`).
pub fn revise_star_radius(state: &mut AmrState, star_pe0: f64, star_pe1: f64) {
    if star_pe1 == 0.0 || star_pe0 == star_pe1 {
        return;
    }
    let frac = star_pe1 / star_pe0;
    for k in 0..state.nz() {
        state.r[k] *= frac;
        state.ln_r[k] = log(state.r[k]);
    }
    state.r_center *= frac;
}

/// Smallest cell below `split_merge_amr_dq_min` (`emergency_merge`, `:215-226`).
#[must_use]
pub fn emergency_merge(state: &AmrState, ctl: &AmrControls) -> Option<usize> {
    let (k_min, &dq_min) = state
        .dq
        .iter()
        .enumerate()
        .min_by(|a, b| a.1.total_cmp(b.1))?;
    (dq_min < ctl.split_merge_amr_dq_min).then_some(k_min)
}

/// Largest cell above `split_merge_amr_dq_max` (`emergency_split`, `:229-240`).
#[must_use]
pub fn emergency_split(state: &AmrState, ctl: &AmrControls) -> Option<usize> {
    let (k_max, &dq_max) = state
        .dq
        .iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))?;
    (dq_max > ctl.split_merge_amr_dq_max).then_some(k_max)
}

/// Finds the cells with the largest oversize and undersize ratios
/// (`biggest_smallest`, `adjust_mesh_split_merge.f90:243-478`).
#[must_use]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
pub fn biggest_smallest(
    state: &AmrState,
    ctl: &AmrControls,
    tau_center: f64,
) -> ZoningExtrema {
    let nz = state.nz();
    let hybrid = ctl.split_merge_amr_hybrid_zoning;
    let flipped = ctl.split_merge_amr_flipped_hybrid_zoning;
    let log_zoning = ctl.split_merge_amr_log_zoning;
    let logtau = ctl.split_merge_amr_logtau_zoning;
    let mut nz_baseline = ctl.split_merge_amr_nz_baseline as f64;
    let mut nz_r_core = ctl.split_merge_amr_nz_r_core as f64;
    if ctl.split_merge_amr_mesh_delta_coeff != 1.0 {
        nz_baseline =
            (nz_baseline / ctl.split_merge_amr_mesh_delta_coeff).trunc();
        nz_r_core = (nz_r_core / ctl.split_merge_amr_mesh_delta_coeff).trunc();
    }
    let r_core_cm = if ctl.split_merge_amr_r_core_cm > 0.0 {
        ctl.split_merge_amr_r_core_cm
    } else if ctl.split_merge_amr_nz_r_core_fraction > 0.0 {
        state.r_center
            + ctl.split_merge_amr_nz_r_core_fraction
                * (state.r[0] - state.r_center)
    } else {
        state.r_center
    };
    let dq_min = ctl.split_merge_amr_dq_min;
    let dq_max = ctl.split_merge_amr_dq_max;

    let (v_slice, r_for_v): (Option<&[f64]>, Option<&[f64]>) =
        if let Some(u) = &state.u {
            (Some(u.as_slice()), Some(state.rmid.as_slice()))
        } else if let Some(v) = &state.v {
            (Some(v.as_slice()), Some(state.r.as_slice()))
        } else {
            (None, None)
        };

    let (
        xmin,
        inner_dx_baseline,
        target_dr_core,
        target_dln_r_env,
        target_dln_r_core,
    ) = if hybrid {
        (
            state.r_center,
            0.0,
            (r_core_cm - state.r_center) / nz_r_core,
            (state.ln_r[0] - log(r_core_cm.max(1.0)))
                / (nz_baseline - nz_r_core),
            0.0,
        )
    } else if flipped {
        (
            state.r_center,
            0.0,
            (state.r[0] - r_core_cm) / nz_r_core,
            0.0,
            (log(r_core_cm.max(1.0)) - state.r_center)
                / (nz_baseline - nz_r_core),
        )
    } else if logtau {
        let xmin = log(tau_center);
        let xmax = log(state.tau[0]);
        (xmin, (xmin - xmax) / nz_baseline, 0.0, 0.0, 0.0)
    } else if log_zoning {
        let xmin = log(state.r_center.max(1.0));
        let xmax = state.ln_r[0];
        (xmin, (xmax - xmin) / nz_baseline, 0.0, 0.0, 0.0)
    } else {
        let xmin = state.r_center;
        let xmax = state.r[0];
        (xmin, (xmax - xmin) / nz_baseline, 0.0, 0.0, 0.0)
    };

    let mut too_big = 0.0_f64;
    let mut too_small = 0.0_f64;
    let mut i_too_big = None;
    let mut i_too_small = None;
    let mut x_r = xmin;

    for k in (0..nz).rev() {
        let mut x_l = x_r;
        let mut dx_baseline = inner_dx_baseline;
        if hybrid {
            if state.r[k] < r_core_cm {
                x_r = state.r[k];
                x_l = if k + 1 == nz {
                    state.r_center
                } else {
                    state.r[k + 1]
                };
                dx_baseline = target_dr_core;
            } else {
                x_r = log(state.r[k]);
                x_l = if k + 1 == nz {
                    log(state.r_center.max(1.0))
                } else {
                    log(state.r[k + 1])
                };
                dx_baseline = target_dln_r_env;
            }
        } else if flipped {
            if state.r[k] <= r_core_cm {
                x_r = log(state.r[k]);
                x_l = if k + 1 == nz {
                    log(state.r_center.max(1.0))
                } else {
                    log(state.r[k + 1])
                };
                dx_baseline = target_dln_r_core;
            } else {
                x_r = state.r[k];
                x_l = if k + 1 == nz {
                    state.r_center
                } else {
                    state.r[k + 1]
                };
                dx_baseline = target_dr_core;
            }
        } else if logtau {
            x_r = log(state.tau[k]);
        } else if log_zoning {
            x_r = log(state.r[k]);
        } else {
            x_r = state.r[k];
        }

        if ctl.split_merge_amr_avoid_repeated_remesh
            && state.has_undergone_remesh[k]
        {
            continue;
        }
        let mut dx_actual = x_r - x_l;
        if logtau {
            dx_actual = -dx_actual;
        }

        if ctl.split_amr_ignore_core_cells
            && state.ln_t[k] / LN10 >= ctl.split_amr_logt_for_ignore_core_cells
        {
            continue;
        }

        let oversize_ratio = dx_actual / dx_baseline;
        if too_big < oversize_ratio && state.dq[k] > 5.0 * dq_min {
            let ok_inner = k + 1 < nz || ctl.split_merge_amr_okay_to_split_nz;
            let ok_outer = k > 0 || ctl.split_merge_amr_okay_to_split_1;
            if ok_inner && ok_outer {
                too_big = oversize_ratio;
                i_too_big = Some(k);
            }
        }

        if ctl.merge_amr_ignore_surface_cells
            && (k + 1) <= ctl.merge_amr_k_for_ignore_surface_cells
        {
            continue;
        }
        if ctl.merge_amr_ignore_core_cells
            && state.ln_t[k] / LN10 >= ctl.merge_amr_logt_for_ignore_core_cells
        {
            continue;
        }

        let mut undersize_ratio = if dx_actual.abs() > 0.0 {
            (dx_baseline / dx_actual).max(dq_min / state.dq[k])
        } else {
            dq_min / state.dq[k]
        };

        if ctl.merge_amr_max_abs_du_div_cs >= 0.0 {
            let du_flag = if !ctl.merge_amr_du_div_cs_limit_only_for_compression
            {
                true
            } else if let (Some(v), Some(rv)) = (v_slice, r_for_v) {
                let comp_in = k + 1 < nz
                    && v[k + 1] * rv[k + 1] * rv[k + 1] > v[k] * rv[k] * rv[k];
                let comp_out = !comp_in
                    && k > 0
                    && v[k] * rv[k] * rv[k] > v[k - 1] * rv[k - 1] * rv[k - 1];
                comp_in || comp_out
            } else {
                false
            };

            let abs_du_div_cs = if du_flag {
                if let Some(v) = v_slice {
                    let du = if k == 0 {
                        (v[0] - v[1]).abs()
                    } else if k + 1 == nz {
                        (v[nz - 2] - v[nz - 1]).abs()
                    } else {
                        (v[k] - v[k + 1]).abs().max((v[k] - v[k - 1]).abs())
                    };
                    du / state.csound[k]
                } else {
                    0.0
                }
            } else {
                0.0
            };

            if du_flag {
                if ctl.merge_amr_inhibit_at_jumps {
                    if abs_du_div_cs > ctl.merge_amr_max_abs_du_div_cs {
                        undersize_ratio *=
                            ctl.merge_amr_max_abs_du_div_cs / abs_du_div_cs;
                    }
                    if too_small < undersize_ratio && state.dq[k] < dq_max / 5.0
                    {
                        too_small = undersize_ratio;
                        i_too_small = Some(k);
                    }
                } else if too_small < undersize_ratio
                    && abs_du_div_cs <= ctl.merge_amr_max_abs_du_div_cs
                    && state.dq[k] < dq_max / 5.0
                {
                    too_small = undersize_ratio;
                    i_too_small = Some(k);
                }
            } else if too_small < undersize_ratio && state.dq[k] < dq_max / 5.0
            {
                too_small = undersize_ratio;
                i_too_small = Some(k);
            }
        } else if too_small < undersize_ratio && state.dq[k] < dq_max / 5.0 {
            too_small = undersize_ratio;
            i_too_small = Some(k);
        }
    }

    ZoningExtrema {
        too_big,
        too_small,
        i_too_big,
        i_too_small,
    }
}

fn dominant_species(xa: &[f64]) -> usize {
    xa.iter()
        .enumerate()
        .max_by(|a, b| a.1.total_cmp(b.1))
        .map_or(0, |(idx, _)| idx)
}

fn set_rmid_cell(state: &mut AmrState, k: usize) {
    let r_out = state.r[k];
    let r_in = if k + 1 == state.nz() {
        state.r_center
    } else {
        state.r[k + 1]
    };
    state.rmid[k] = spyres_next_num::roots::cbrt_near(
        0.5 * (r_in * r_in * r_in + r_out * r_out * r_out),
    );
}

fn update_cell_eos<E: AmrEos>(
    state: &mut AmrState,
    i: usize,
    eos: &mut E,
) -> Result<(), String> {
    let rho = state.dm[i] / get_dv(&state.r, state.r_center, i);
    state.rho[i] = rho;
    state.lnd[i] = log(rho);
    let new_ln_t = eos.solve_ln_t_for_energy(
        i,
        &state.xa[i],
        rho,
        state.energy[i],
        state.ln_t[i],
    )?;
    state.ln_t[i] = new_ln_t;
    state.t[i] = exp(new_ln_t);
    Ok(())
}

/// Merges cell `i_merge` with its neighbor (`do_merge`,
/// `adjust_mesh_split_merge.f90:481-695`).
///
/// Returns `Ok(false)` if skipped due to
/// `split_merge_amr_avoid_repeated_remesh`.
///
/// # Errors
/// Returns an error if `nz < 2`, cell energies are invalid, or EOS inversion
/// fails.
#[allow(clippy::too_many_lines)]
pub fn do_merge<E: AmrEos>(
    state: &mut AmrState,
    ctl: &AmrControls,
    i_merge: usize,
    eos: &mut E,
) -> Result<bool, String> {
    let nz_old = state.nz();
    if nz_old < 2 {
        return Err("amr: cannot merge with nz < 2".to_owned());
    }
    let star_pe0 = get_star_pe(state);
    let mut i = i_merge;
    state.num_hydro_merges += 1;

    if i > 0 && i < nz_old - 1 {
        let qi_max = dominant_species(&state.xa[i]);
        let qim_max = dominant_species(&state.xa[i - 1]);
        if qi_max == qim_max {
            let dr_l = if i + 1 == nz_old - 1 {
                state.r[nz_old - 1] - state.r_center
            } else {
                state.r[i] - state.r[i + 1]
            };
            let dr_r = state.r[i - 1] - state.r[i];
            if dr_r < dr_l {
                i -= 1;
            }
        }
    }
    if i == nz_old - 1 {
        i -= 1;
    }
    let ip = i + 1;

    if ctl.split_merge_amr_avoid_repeated_remesh
        && (state.has_undergone_remesh[i] || state.has_undergone_remesh[ip])
    {
        state.has_undergone_remesh[i] = true;
        state.has_undergone_remesh[ip] = true;
        return Ok(false);
    }

    let e_i = get_cell_energies(state, i)?;
    let e_ip = get_cell_energies(state, ip)?;

    let rot_update = state.j_rot.as_ref().map(|j_rot| {
        let dmbar_old = if i == 0 {
            0.5 * state.dm[i]
        } else {
            0.5 * (state.dm[i] + state.dm[i - 1])
        };
        if ip != nz_old - 1 {
            let dmbar_p1_old = 0.5 * (state.dm[ip] + state.dm[ip - 1]);
            let dmbar_p2_old = if ip + 1 != nz_old - 1 {
                0.5 * (state.dm[ip + 1] + state.dm[ip])
            } else {
                state.dm[nz_old - 1] + 0.5 * state.dm[nz_old - 2]
            };
            let dmbar_new = dmbar_old + dmbar_p1_old - 0.5 * state.dm[i];
            let dmbar_p1_new = dmbar_p2_old + 0.5 * state.dm[i];
            let j_pair = dmbar_old * j_rot[i] + dmbar_p1_old * j_rot[ip];
            let j_new = j_pair / (dmbar_old + dmbar_p1_old);
            let j_total = j_pair + dmbar_p2_old * j_rot[ip + 1];
            let j_p1_new = (j_total - j_new * dmbar_new) / dmbar_p1_new;
            (j_new, Some(j_p1_new))
        } else {
            let dmbar_p1_old =
                state.dm[nz_old - 1] + 0.5 * state.dm[nz_old - 2];
            let dmbar_new = dmbar_old + dmbar_p1_old;
            let j_new =
                (dmbar_old * j_rot[i] + dmbar_p1_old * j_rot[ip]) / dmbar_new;
            (j_new, None)
        }
    });

    let dm_i = state.dm[i];
    let dm_ip = state.dm[ip];
    let dm = dm_i + dm_ip;
    state.dm[i] = dm;
    state.dq[i] = dm / state.xmstar;

    let ns = state.species();
    for q in 0..ns {
        state.xa[i][q] = (dm_i * state.xa[i][q] + dm_ip * state.xa[ip][q]) / dm;
    }
    if let Some(a) = state.alpha_rti.as_mut() {
        a[i] = (dm_i * a[i] + dm_ip * a[ip]) / dm;
    }

    let ke = e_i.ke + e_ip.ke;
    if let Some(u) = state.u.as_mut() {
        let mut speed = (ke / (0.5 * dm)).sqrt();
        if u[i] < 0.0 {
            speed = -speed;
        }
        u[i] = speed;
    }
    state.energy[i] = (e_i.ie + e_ip.ie) / dm;

    if let (Some(j_rot), Some((j_new, j_p1_new))) =
        (state.j_rot.as_mut(), rot_update)
    {
        j_rot[i] = j_new;
        if let Some(jp) = j_p1_new {
            j_rot[ip + 1] = jp;
        }
    }

    // Remove cell `ip`, shifting `ip+1..nz_old` down by 1.
    state.xa.remove(ip);
    state.r.remove(ip);
    state.rmid.remove(ip);
    state.ln_r.remove(ip);
    state.dm.remove(ip);
    state.m.remove(ip);
    state.dq.remove(ip);
    state.q.remove(ip);
    state.lum.remove(ip);
    state.energy.remove(ip);
    state.cgrav.remove(ip);
    state.alpha_mlt.remove(ip);
    state.ln_t.remove(ip);
    state.t.remove(ip);
    state.rho.remove(ip);
    state.lnd.remove(ip);
    state.d_mix.remove(ip);
    state.mlt_vc.remove(ip);
    state.csound.remove(ip);
    state.tau.remove(ip);
    state.opacity.remove(ip);
    state.has_undergone_remesh.remove(ip);
    if let Some(u) = state.u.as_mut() {
        u.remove(ip);
    }
    if let Some(v) = state.v.as_mut() {
        v.remove(ip);
    }
    if let Some(j_rot) = state.j_rot.as_mut() {
        j_rot.remove(ip);
    }
    if let Some(a) = state.alpha_rti.as_mut() {
        a.remove(ip);
    }
    state.has_undergone_remesh[i] = true;

    update_cell_eos(state, i, eos)?;
    set_rmid_cell(state, i);

    let star_pe1 = get_star_pe(state);
    revise_star_radius(state, star_pe0, star_pe1);
    Ok(true)
}

/// Splits cell mass fractions conservatively by mass (`X_L dm_L + X_R dm_R = X dm`),
/// using one common gradient factor `alpha in [0, 1]` across all species so both
/// halves remain in `[0, 1]` and sum to `1` without per-species clamping or
/// renormalization (issue #2446; departs from MESA `adjust_mesh_split_merge.f90`).
///
/// # Errors
/// Returns an error if `grad_xa.len() != xa.len()` or if `dr`, `dm_l`, `dm_r`,
/// or `dm_l + dm_r` is non-finite or non-positive.
pub fn split_xa_mass_conservative(
    xa: &[f64],
    grad_xa: &[f64],
    dr: f64,
    dm_l: f64,
    dm_r: f64,
) -> Result<(Vec<f64>, Vec<f64>, f64), String> {
    let ns = xa.len();
    if grad_xa.len() != ns {
        return Err(format!(
            "amr: split_xa_mass_conservative species mismatch ({} vs {})",
            grad_xa.len(),
            ns
        ));
    }
    if ns == 0 {
        return Ok((Vec::new(), Vec::new(), 0.0));
    }
    let dm = dm_l + dm_r;
    if !(dr.is_finite() && dr > 0.0)
        || !(dm_l.is_finite() && dm_l > 0.0)
        || !(dm_r.is_finite() && dm_r > 0.0)
        || !(dm.is_finite() && dm > 0.0)
    {
        return Err(format!(
            "amr: split_xa_mass_conservative invalid geometry/mass \
             (dr={dr:e}, dm_l={dm_l:e}, dm_r={dm_r:e}, dm={dm:e})"
        ));
    }

    let mut g = grad_xa.to_vec();
    let sum_g: f64 = g.iter().sum();
    let adj = if sum_g > 0.0 {
        g.iter()
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx)
    } else {
        g.iter()
            .enumerate()
            .min_by(|a, b| a.1.total_cmp(b.1))
            .map_or(0, |(idx, _)| idx)
    };
    g[adj] = 0.0;
    g[adj] = -g.iter().sum::<f64>();

    let scale_r = (dm_l / dm) * (0.5 * dr);
    let scale_l = -(dm_r / dm) * (0.5 * dr);
    let mut delta_r = vec![0.0_f64; ns];
    let mut delta_l = vec![0.0_f64; ns];
    let mut alpha = 1.0_f64;
    for q in 0..ns {
        let x = xa[q];
        let dr_q = scale_r * g[q];
        let dl_q = scale_l * g[q];
        delta_r[q] = dr_q;
        delta_l[q] = dl_q;
        for d in [dr_q, dl_q] {
            if d < 0.0 {
                let bound = if x <= 0.0 { 0.0 } else { x / (-d) };
                alpha = alpha.min(bound);
            } else if d > 0.0 {
                let bound = if x >= 1.0 { 0.0 } else { (1.0 - x) / d };
                alpha = alpha.min(bound);
            }
        }
    }
    alpha = alpha.clamp(0.0, 1.0);
    if alpha > 0.0 && alpha < 1.0 {
        let oob = (0..ns).any(|q| {
            let xr = xa[q] + alpha * delta_r[q];
            let xl = xa[q] + alpha * delta_l[q];
            !(0.0..=1.0).contains(&xr) || !(0.0..=1.0).contains(&xl)
        });
        if oob {
            alpha *= 1.0 - 4.0 * f64::EPSILON;
        }
    }

    let xa_l: Vec<f64> = (0..ns).map(|q| xa[q] + alpha * delta_l[q]).collect();
    let xa_r: Vec<f64> = (0..ns).map(|q| xa[q] + alpha * delta_r[q]).collect();
    Ok((xa_l, xa_r, alpha))
}

/// Splits cell `i_split` at its midpoint radius (`do_split`,
/// `adjust_mesh_split_merge.f90:817-1324`).
///
/// # Errors
/// Returns an error if `nz < 3`, cell energies/optical depths are invalid,
/// mass conservation fails, or EOS inversion fails.
#[allow(clippy::too_many_lines)]
pub fn do_split<E: AmrEos>(
    state: &mut AmrState,
    ctl: &AmrControls,
    i_split: usize,
    tau_center: f64,
    eos: &mut E,
) -> Result<bool, String> {
    let nz_old = state.nz();
    if nz_old < 3 {
        return Err("amr: cannot split with nz < 3".to_owned());
    }
    let star_pe0 = get_star_pe(state);
    state.num_hydro_splits += 1;

    let i = i_split;
    let ip = i + 1;
    let _ = get_cell_energies(state, i)?;

    let j_pair_old = state.j_rot.as_ref().and_then(|j_rot| {
        if i + 1 >= nz_old {
            return None;
        }
        let dmbar_old = if i == 0 {
            0.5 * state.dm[i]
        } else {
            0.5 * (state.dm[i] + state.dm[i - 1])
        };
        let dmbar_p1_old = if ip != nz_old - 1 {
            0.5 * (state.dm[ip] + state.dm[ip - 1])
        } else {
            state.dm[ip] + 0.5 * state.dm[ip - 1]
        };
        Some(dmbar_old * j_rot[i] + dmbar_p1_old * j_rot[ip])
    });

    let r_r = state.r[i];
    let mlt_vc_r = state.mlt_vc[i];
    let (r_l, mlt_vc_l, tau_l) = if i == nz_old - 1 {
        (state.r_center, 0.0, tau_center)
    } else {
        (state.r[ip], state.mlt_vc[ip], state.tau[ip])
    };
    let tau_r = state.tau[i];
    if !(tau_l + tau_r).is_finite() {
        return Err(format!(
            "amr: non-finite optical depth at split i={i} (tau_l={tau_l}, tau_r={tau_r})"
        ));
    }

    let dr = r_r - r_l;
    let r_c = 0.5 * (r_r + r_l);
    let dv = FOUR_THIRDS_PI * (r_r * r_r * r_r - r_l * r_l * r_l);
    let dvr = FOUR_THIRDS_PI * (r_r * r_r * r_r - r_c * r_c * r_c);
    let dvl = dv - dvr;

    let dm = state.dm[i];
    let rho = dm / dv;
    let (u_i, u2) = match &state.u {
        Some(u) => (u[i], u[i] * u[i]),
        None => (0.0, 0.0),
    };
    let energy = state.energy[i];

    let (i_r, i_c, i_l) = if i > 0 && i < nz_old - 1 {
        (i - 1, i, i + 1)
    } else if i == 0 {
        (0, 1, 2)
    } else {
        (nz_old - 3, nz_old - 2, nz_old - 1)
    };

    let d_left = if i_l == nz_old - 1 {
        0.5 * (state.r[i_c] - state.r_center)
    } else {
        0.5 * (state.r[i_c] - state.r[i_l + 1])
    };
    let d_rght = 0.5 * (state.r[i_r] - state.r[i_l]);
    let d_cntr = d_left + d_rght;

    let rho_r0 = state.dm[i_r] / get_dv(&state.r, state.r_center, i_r);
    let rho_c0 = state.dm[i_c] / get_dv(&state.r, state.r_center, i_c);
    let rho_l0 = state.dm[i_l] / get_dv(&state.r, state.r_center, i_l);
    let grad_rho = if ctl.equal_split_density_amr {
        0.0
    } else {
        get1_grad(rho_l0, rho_c0, rho_r0, d_left, d_cntr, d_rght)
    };
    let grad_energy = get1_grad(
        state.energy[i_l],
        state.energy[i_c],
        state.energy[i_r],
        d_left,
        d_cntr,
        d_rght,
    );
    let grad_v2 = match &state.u {
        Some(u) => {
            let v_r = u[i_r];
            let v_c = u[i_c];
            let v_l = u[i_l];
            if (v_l - v_c) * (v_c - v_r) <= 0.0 {
                0.0
            } else {
                get1_grad(
                    v_l * v_l,
                    v_c * v_c,
                    v_r * v_r,
                    d_left,
                    d_cntr,
                    d_rght,
                )
            }
        }
        None => 0.0,
    };
    let v_face_pair = state.v.as_ref().map(|v| {
        let v_l = if i_l == nz_old - 1 {
            state.v_center
        } else {
            v[ip]
        };
        let v_r = v[i];
        (v_l * v_l, v_r * v_r)
    });

    let ns = state.species();
    let mut grad_xa = Vec::with_capacity(ns);
    for q in 0..ns {
        grad_xa.push(get1_grad(
            state.xa[i_l][q],
            state.xa[i_c][q],
            state.xa[i_r][q],
            d_left,
            d_cntr,
            d_rght,
        ));
    }

    // Insert the new cell at `ip`, duplicating cell `i`'s scalars.
    macro_rules! dup_insert {
        ($vec:expr) => {
            let val = $vec[i].clone();
            $vec.insert(ip, val);
        };
    }
    dup_insert!(state.xa);
    dup_insert!(state.r);
    dup_insert!(state.rmid);
    dup_insert!(state.ln_r);
    dup_insert!(state.dm);
    dup_insert!(state.m);
    dup_insert!(state.dq);
    dup_insert!(state.q);
    dup_insert!(state.lum);
    dup_insert!(state.energy);
    dup_insert!(state.cgrav);
    dup_insert!(state.alpha_mlt);
    dup_insert!(state.ln_t);
    dup_insert!(state.t);
    dup_insert!(state.rho);
    dup_insert!(state.lnd);
    dup_insert!(state.d_mix);
    dup_insert!(state.mlt_vc);
    dup_insert!(state.csound);
    dup_insert!(state.tau);
    dup_insert!(state.opacity);
    dup_insert!(state.has_undergone_remesh);
    if let Some(u) = state.u.as_mut() {
        let val = u[i];
        u.insert(ip, val);
    }
    if let Some(v) = state.v.as_mut() {
        let val = v[i];
        v.insert(ip, val);
    }
    if let Some(j_rot) = state.j_rot.as_mut() {
        let val = j_rot[i];
        j_rot.insert(ip, val);
    }
    if let Some(a) = state.alpha_rti.as_mut() {
        let val = a[i];
        a.insert(ip, val);
    }
    state.has_undergone_remesh[i] = true;
    state.has_undergone_remesh[ip] = true;

    let nz = nz_old + 1;
    let d_m = rho * dv;
    let mut rho_l = rho - grad_rho * dr / 4.0;
    let mut rho_r = rho + grad_rho * dr / 4.0;
    let (mut d_ml, mut d_mr) =
        if grad_rho == 0.0 || rho_l <= 0.0 || rho_r <= 0.0 {
            let ml = rho * dvl;
            (ml, d_m - ml)
        } else {
            let ml0 = rho_l * dvl;
            let mr0 = rho_r * dvr;
            let f = d_m / (ml0 + mr0);
            rho_l *= f;
            rho_r *= f;
            let ml = rho_l * dvl;
            let mr = rho_r * dvr;
            if (ml + mr - d_m).abs() > 1.0e-14 * d_m {
                return Err(format!(
                    "amr: split mass conservation error {} at i={i}",
                    (ml + mr - d_m) / d_m
                ));
            }
            (ml, d_m - ml)
        };
    let min_dm = ctl.split_merge_amr_dq_min * state.xmstar;
    if d_ml < min_dm || d_mr < min_dm {
        d_ml = rho * dvl;
        d_mr = d_m - d_ml;
    }

    let mut energy_r = energy + grad_energy * dr / 4.0;
    let mut energy_l = (dm * energy - d_mr * energy_r) / d_ml;
    if energy_r < 0.0 || energy_l < 0.0 {
        energy_r = energy;
        energy_l = energy;
    }
    state.energy[i] = energy_r;
    state.energy[ip] = energy_l;

    if let Some(u) = state.u.as_mut() {
        let mut v2_r = u2 + grad_v2 * dr / 4.0;
        let mut v2_l = (dm * u2 - d_mr * v2_r) / d_ml;
        if v2_r < 0.0 || v2_l < 0.0 {
            v2_r = u2;
            v2_l = u2;
        }
        let sgn = if u_i < 0.0 { -1.0 } else { 1.0 };
        u[i] = sgn * v2_r.sqrt();
        u[ip] = sgn * v2_l.sqrt();
    } else if let (Some(v), Some((v2_l, v2_r))) =
        (state.v.as_mut(), v_face_pair)
    {
        v[ip] = (0.5 * (v2_l + v2_r)).sqrt();
    }

    state.mlt_vc[ip] = mlt_vc_r + (mlt_vc_l - mlt_vc_r) * d_mr / d_m;
    state.tau[ip] = tau_r + (tau_l - tau_r) * d_mr / d_m;
    if !state.tau[ip].is_finite() {
        return Err(format!("amr: non-finite tau at ip={ip}"));
    }

    let dm_r = dm - d_ml;
    if i > 0 && ns > 0 {
        let (xa_l, xa_r, _) =
            split_xa_mass_conservative(&state.xa[i], &grad_xa, dr, d_ml, dm_r)?;
        state.xa[i] = xa_r;
        state.xa[ip] = xa_l;
    }

    state.dm[i] = dm_r;
    state.dq[i] = dm_r / state.xmstar;
    state.r[ip] = r_c;
    state.ln_r[ip] = log(r_c);
    state.m[ip] = state.m[i] - state.dm[i];
    state.q[ip] = state.q[i] - state.dq[i];
    state.dm[ip] = d_ml;
    state.dq[ip] = d_ml / state.xmstar;

    if let (Some(j_rot), Some(j_old)) = (state.j_rot.as_mut(), j_pair_old) {
        let dmbar_new = if i == 0 {
            0.5 * state.dm[i]
        } else {
            0.5 * (state.dm[i] + state.dm[i - 1])
        };
        let dmbar_p1_new = if ip != nz - 1 {
            0.5 * (state.dm[ip] + state.dm[ip - 1])
        } else {
            state.dm[ip] + 0.5 * state.dm[ip - 1]
        };
        let dmbar_p2_new = if ip + 1 != nz - 1 {
            0.5 * (state.dm[ip + 1] + state.dm[ip])
        } else {
            state.dm[ip + 1] + 0.5 * state.dm[ip]
        };
        j_rot[ip] =
            (j_old - dmbar_new * j_rot[i] - dmbar_p2_new * j_rot[ip + 1])
                / dmbar_p1_new;
    }

    state.lum[ip] = if i < nz_old - 1 {
        0.5 * (state.lum[i] + state.lum[ip + 1])
    } else {
        0.5 * (state.lum[i] + state.l_center)
    };

    update_cell_eos(state, i, eos)?;
    update_cell_eos(state, ip, eos)?;
    set_rmid_cell(state, i);
    set_rmid_cell(state, ip);

    let star_pe1 = get_star_pe(state);
    revise_star_radius(state, star_pe0, star_pe1);
    Ok(true)
}

/// Runs the full split-merge AMR cycle (`remesh_split_merge` + `amr`,
/// `adjust_mesh_split_merge.f90:36-212`).
///
/// # Errors
/// Returns an error on invalid state, energy/EOS failure, or mass mismatch.
pub fn remesh_split_merge<E: AmrEos>(
    state: &mut AmrState,
    ctl: &AmrControls,
    eos: &mut E,
) -> Result<AmrStats, String> {
    state.validate()?;
    let nz_old = state.nz();
    state.has_undergone_remesh.fill(false);

    let mut stats = AmrStats {
        nz_old,
        nz_new: nz_old,
        ..AmrStats::default()
    };
    let k_bot = nz_old - 1;
    let tau_center = state.tau[k_bot]
        + state.dm[k_bot] * state.opacity[k_bot]
            / (PI4 * state.rmid[k_bot] * state.rmid[k_bot]);

    for iter in 1..=ctl.split_merge_amr_max_iters {
        let ex = biggest_smallest(state, ctl, tau_center);
        let did_any = if iter % 2 == 0 {
            if let Some(k) = ex
                .i_too_small
                .filter(|_| ex.too_small > ctl.split_merge_amr_max_short)
            {
                let _ = do_merge(state, ctl, k, eos)?;
                stats.num_merge += 1;
                true
            } else if let Some(k) = ex
                .i_too_big
                .filter(|_| ex.too_big > ctl.split_merge_amr_max_long)
            {
                let _ = do_split(state, ctl, k, tau_center, eos)?;
                stats.num_split += 1;
                true
            } else {
                false
            }
        } else if let Some(k) = ex
            .i_too_big
            .filter(|_| ex.too_big > ctl.split_merge_amr_max_long)
        {
            let _ = do_split(state, ctl, k, tau_center, eos)?;
            stats.num_split += 1;
            true
        } else if let Some(k) = ex
            .i_too_small
            .filter(|_| ex.too_small > ctl.split_merge_amr_max_short)
        {
            let _ = do_merge(state, ctl, k, eos)?;
            stats.num_merge += 1;
            true
        } else {
            false
        };
        if !did_any {
            break;
        }
    }

    for _ in 0..EMERGENCY_MAX_ITERS {
        let Some(k) = emergency_merge(state, ctl) else {
            break;
        };
        if ctl.split_merge_amr_avoid_repeated_remesh
            && state.has_undergone_remesh[k]
        {
            break;
        }
        let _ = do_merge(state, ctl, k, eos)?;
        stats.emergency_merges += 1;
    }

    for _ in 0..EMERGENCY_MAX_ITERS {
        let Some(k) = emergency_split(state, ctl) else {
            break;
        };
        if ctl.split_merge_amr_avoid_repeated_remesh
            && state.has_undergone_remesh[k]
        {
            break;
        }
        let _ = do_split(state, ctl, k, tau_center, eos)?;
        stats.emergency_splits += 1;
    }

    let nz_new = state.nz();
    let last = nz_new - 1;
    state.q[last] = state.dq[last];
    state.m[last] = state.dm[last] + state.m_center;
    stats.nz_new = nz_new;
    Ok(stats)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Exact ideal-gas EOS oracle: `e = CV * T`, so `ln T = ln(e / CV)`.
    struct IdealGasEos {
        cv: f64,
    }

    impl AmrEos for IdealGasEos {
        fn solve_ln_t_for_energy(
            &mut self,
            _cell: usize,
            _xa: &[f64],
            _rho: f64,
            energy: f64,
            _ln_t_guess: f64,
        ) -> Result<f64, String> {
            if !(energy.is_finite() && energy > 0.0) {
                return Err(format!("non-positive energy {energy}"));
            }
            Ok(log(energy / self.cv))
        }
    }

    fn uniform_state(
        r_edges_cm: &[f64],
        with_u: bool,
        with_j: bool,
    ) -> AmrState {
        let nz = r_edges_cm.len();
        let r_center = 1.0e9;
        let m_center = 1.0e32;
        let rho0 = 1.0e-3;
        let cv = 1.0e8;
        let mut dm = Vec::with_capacity(nz);
        let mut r = r_edges_cm.to_vec();
        r.sort_by(|a, b| b.total_cmp(a));
        for k in 0..nz {
            dm.push(rho0 * get_dv(&r, r_center, k));
        }
        let xmstar: f64 = dm.iter().sum();
        let mut m = vec![0.0; nz];
        let mut q = vec![0.0; nz];
        let mut dq = vec![0.0; nz];
        let mut acc = m_center;
        for k in (0..nz).rev() {
            acc += dm[k];
            m[k] = acc;
            dq[k] = dm[k] / xmstar;
            q[k] = (acc - m_center) / xmstar;
        }
        let rmid: Vec<f64> = (0..nz)
            .map(|k| {
                let r_in = if k + 1 == nz { r_center } else { r[k + 1] };
                (0.5 * (r_in.powi(3) + r[k].powi(3))).cbrt()
            })
            .collect();
        let ln_r: Vec<f64> = r.iter().map(|&rv| log(rv)).collect();
        let t: Vec<f64> = (0..nz).map(|k| 1.0e5 + 1.0e4 * (k as f64)).collect();
        let ln_t: Vec<f64> = t.iter().map(|&tv| log(tv)).collect();
        let energy: Vec<f64> = t.iter().map(|&tv| cv * tv).collect();
        let rho = vec![rho0; nz];
        let lnd = vec![log(rho0); nz];
        let xa: Vec<Vec<f64>> = (0..nz)
            .map(|k| {
                let h = 0.7 - 0.01 * (k as f64).min(20.0);
                vec![h, 0.28, 0.02 + 0.01 * (k as f64).min(20.0)]
            })
            .collect();
        let lum: Vec<f64> = vec![1.0e38; nz];
        let u = with_u
            .then(|| (0..nz).map(|k| 1.0e6 + 1.0e5 * (k as f64)).collect());
        let j_rot = with_j.then(|| {
            (0..nz).map(|k| 1.0e16 * (1.0 + 0.1 * (k as f64))).collect()
        });
        AmrState {
            dm,
            m,
            dq,
            q,
            r,
            rmid,
            ln_r,
            ln_t,
            t,
            rho,
            lnd,
            energy,
            lum,
            xa,
            u,
            v: None,
            v_center: 0.0,
            j_rot,
            alpha_rti: None,
            cgrav: vec![6.6743e-8; nz],
            alpha_mlt: vec![1.9; nz],
            d_mix: vec![0.0; nz],
            mlt_vc: vec![0.0; nz],
            csound: vec![1.0e7; nz],
            tau: (0..nz).map(|k| 0.67 + 10.0 * (k as f64)).collect(),
            opacity: vec![0.34; nz],
            has_undergone_remesh: vec![false; nz],
            r_center,
            m_center,
            l_center: 1.0e38,
            xmstar,
            num_hydro_merges: 0,
            num_hydro_splits: 0,
        }
    }

    fn total_j(state: &AmrState) -> f64 {
        let j_rot = state.j_rot.as_ref().expect("rotation enabled");
        let nz = state.nz();
        let mut tot = 0.0;
        for k in 0..nz {
            let dm_bar = if k == 0 {
                0.5 * state.dm[0]
            } else if k + 1 == nz {
                state.dm[k] + 0.5 * state.dm[k - 1]
            } else {
                0.5 * (state.dm[k] + state.dm[k - 1])
            };
            tot += dm_bar * j_rot[k];
        }
        tot
    }

    fn species_mass(state: &AmrState, s: usize) -> f64 {
        state
            .dm
            .iter()
            .zip(&state.xa)
            .map(|(&dm, x)| dm * x[s])
            .sum()
    }

    #[test]
    fn amr_controls_default_matches_mesa_26_4_1() {
        let c = AmrControls::default();
        assert!(!c.use_split_merge_amr);
        assert!(c.split_merge_amr_log_zoning);
        assert!(!c.split_merge_amr_logtau_zoning);
        assert_eq!(c.split_merge_amr_nz_baseline, 1000);
        assert_eq!(c.split_merge_amr_max_long, 1.5);
        assert_eq!(c.split_merge_amr_max_short, 1.5);
        assert_eq!(c.split_merge_amr_max_iters, 100);
        assert_eq!(c.merge_amr_max_abs_du_div_cs, 0.1);
        assert!(c.merge_amr_ignore_surface_cells);
        assert_eq!(c.merge_amr_k_for_ignore_surface_cells, 2);
        assert_eq!(c.split_merge_amr_dq_min, 1.0e-14);
        assert_eq!(c.split_merge_amr_dq_max, 1.0);
        assert_eq!(c.split_merge_amr_r_core_cm, 1.0e8);
    }

    #[test]
    fn minmod_and_get1_grad_match_fortran_formulas() {
        assert_eq!(minmod(2.0, 1.0, 3.0), 1.0);
        assert_eq!(minmod(-2.0, -0.5, -3.0), -0.5);
        assert_eq!(minmod(1.0, -1.0, 2.0), 0.0);
        assert_eq!(minmod(1.0, 2.0, -0.1), 0.0);
        let g = get1_grad(1.0, 3.0, 4.0, 1.0, 2.0, 1.0);
        assert!((g - 1.0).abs() <= 1.0e-15);
        assert_eq!(get1_grad(1.0, 3.0, 4.0, 0.0, 2.0, 1.0), 0.0);
    }

    #[test]
    fn biggest_smallest_picks_expected_cells_and_respects_du_div_cs() {
        let edges = [1.0e10, 9.0e9, 4.0e9, 3.9e9, 2.0e9];
        let mut st = uniform_state(&edges, true, false);
        let ctl = AmrControls {
            use_split_merge_amr: true,
            split_merge_amr_log_zoning: false,
            split_merge_amr_nz_baseline: 5,
            merge_amr_ignore_surface_cells: false,
            merge_amr_max_abs_du_div_cs: -1.0,
            ..AmrControls::default()
        };
        let ex = biggest_smallest(&st, &ctl, 100.0);
        // Widest cell is [4e9, 9e9] -> index 1; thinnest is [3.9e9, 4.0e9] -> index 2.
        assert_eq!(ex.i_too_big, Some(1));
        assert_eq!(ex.i_too_small, Some(2));
        assert!(ex.too_big > 1.5);
        assert!(ex.too_small > 1.5);

        // Now enforce a strict velocity-jump limit across cell 2.
        st.u.as_mut().unwrap()[2] = 5.0e7;
        let ctl_du = AmrControls {
            merge_amr_max_abs_du_div_cs: 0.1,
            ..ctl
        };
        let ex_du = biggest_smallest(&st, &ctl_du, 100.0);
        assert_ne!(ex_du.i_too_small, Some(2));
    }

    #[test]
    fn do_merge_conserves_mass_species_ie_ke_and_j_rot() {
        let edges = [1.0e10, 8.0e9, 6.0e9, 5.5e9, 4.0e9, 2.0e9];
        let mut st = uniform_state(&edges, true, true);
        let ctl = AmrControls::default();
        let mut eos = IdealGasEos { cv: 1.0e8 };

        let m0: f64 = st.dm.iter().sum();
        let ie0 = total_ie(&st);
        let ke0 = total_ke(&st);
        let j0 = total_j(&st);
        let x0: Vec<f64> =
            (0..st.species()).map(|s| species_mass(&st, s)).collect();

        let merged = do_merge(&mut st, &ctl, 2, &mut eos).expect("merge ok");
        assert!(merged);
        assert_eq!(st.nz(), 5);

        let m1: f64 = st.dm.iter().sum();
        let ie1 = total_ie(&st);
        let ke1 = total_ke(&st);
        let j1 = total_j(&st);
        assert!((m1 - m0).abs() <= 1.0e-14 * m0);
        assert!((ie1 - ie0).abs() <= 1.0e-14 * ie0);
        assert!((ke1 - ke0).abs() <= 1.0e-14 * ke0);
        assert!((j1 - j0).abs() <= 1.0e-14 * j0);
        for (s, &xm0) in x0.iter().enumerate() {
            let xm1 = species_mass(&st, s);
            assert!((xm1 - xm0).abs() <= 1.0e-14 * m0);
        }
    }

    #[test]
    fn do_split_conserves_mass_species_ie_ke_and_j_rot() {
        let edges = [1.0e10, 8.0e9, 5.0e9, 3.5e9, 2.0e9];
        let mut st = uniform_state(&edges, true, true);
        let ctl = AmrControls::default();
        let mut eos = IdealGasEos { cv: 1.0e8 };

        let m0: f64 = st.dm.iter().sum();
        let ie0 = total_ie(&st);
        let ke0 = total_ke(&st);
        let j0 = total_j(&st);
        let x0: Vec<f64> =
            (0..st.species()).map(|s| species_mass(&st, s)).collect();

        let split =
            do_split(&mut st, &ctl, 2, 100.0, &mut eos).expect("split ok");
        assert!(split);
        assert_eq!(st.nz(), 6);

        let m1: f64 = st.dm.iter().sum();
        let ie1 = total_ie(&st);
        let ke1 = total_ke(&st);
        let j1 = total_j(&st);
        assert!((m1 - m0).abs() <= 1.0e-14 * m0);
        assert!((ie1 - ie0).abs() <= 1.0e-14 * ie0);
        assert!((ke1 - ke0).abs() <= 1.0e-14 * ke0);
        assert!((j1 - j0).abs() <= 1.0e-14 * j0);
        for (s, &xm0) in x0.iter().enumerate() {
            let xm1 = species_mass(&st, s);
            assert!((xm1 - xm0).abs() <= 1.0e-14 * m0);
        }
    }

    #[test]
    fn do_split_steep_composition_edge_uses_common_slope_factor() {
        let edges = [1.0e10, 8.0e9, 5.0e9, 3.5e9, 2.0e9];
        let mut st = uniform_state(&edges, true, true);
        let ctl = AmrControls::default();
        let mut eos = IdealGasEos { cv: 1.0e8 };

        // Vary both density and composition steeply across cell i=2 so a
        // common gradient factor alpha < 1 is required to keep [0, 1].
        let rhos = [1.0e-4, 4.0e-4, 1.0e-3, 3.0e-3, 8.0e-3];
        let xas = [
            vec![0.99, 0.01, 0.0],
            vec![0.95, 0.04, 0.01],
            vec![0.50, 0.49, 0.01],
            vec![0.01, 0.01, 0.98],
            vec![0.0, 0.0, 1.0],
        ];
        let mut acc = st.m_center;
        for k in (0..st.nz()).rev() {
            st.rho[k] = rhos[k];
            st.lnd[k] = log(rhos[k]);
            st.dm[k] = rhos[k] * get_dv(&st.r, st.r_center, k);
            st.xa[k] = xas[k].clone();
            acc += st.dm[k];
            st.m[k] = acc;
        }
        st.xmstar = st.dm.iter().sum();
        for k in 0..st.nz() {
            st.dq[k] = st.dm[k] / st.xmstar;
            st.q[k] = (st.m[k] - st.m_center) / st.xmstar;
        }

        let i_split = 2;
        let dr = st.r[i_split] - st.r[i_split + 1];
        let dv = get_dv(&st.r, st.r_center, i_split);
        let r_c = 0.5 * (st.r[i_split] + st.r[i_split + 1]);
        let dvl =
            FOUR_THIRDS_PI * (r_c * r_c * r_c - st.r[i_split + 1].powi(3));
        let dm_l = st.rho[i_split] * dvl;
        let dm_r = st.rho[i_split] * dv - dm_l;
        // Steep gradient pushing both halves outside [0, 1] unless limited by
        // one common alpha in (0, 1).
        let grad_steep = [3.0 / dr, -3.0 / dr, 0.0];
        let (xl, xr, alpha) = split_xa_mass_conservative(
            &st.xa[i_split],
            &grad_steep,
            dr,
            dm_l,
            dm_r,
        )
        .expect("steep mass-conservative split ok");
        assert!(
            alpha > 0.0 && alpha < 1.0,
            "expected common limiter 0 < alpha < 1, got {alpha}"
        );
        for q in 0..st.species() {
            assert!((0.0..=1.0).contains(&xl[q]));
            assert!((0.0..=1.0).contains(&xr[q]));
            let m_before = st.xa[i_split][q] * (dm_l + dm_r);
            let m_after = xl[q] * dm_l + xr[q] * dm_r;
            assert!((m_after - m_before).abs() <= 1.0e-14 * (dm_l + dm_r));
        }
        assert!((xl.iter().sum::<f64>() - 1.0).abs() <= 1.0e-14);
        assert!((xr.iter().sum::<f64>() - 1.0).abs() <= 1.0e-14);
        assert!(
            split_xa_mass_conservative(&[0.5, 0.5], &[0.0], 1.0, 1.0, 1.0)
                .is_err()
        );
        assert!(split_xa_mass_conservative(
            &[0.5, 0.5],
            &[0.0, 0.0],
            0.0,
            1.0,
            1.0
        )
        .is_err());
        assert!(split_xa_mass_conservative(
            &[0.5, 0.5],
            &[0.0, 0.0],
            1.0,
            -1.0,
            2.0
        )
        .is_err());
        assert!(split_xa_mass_conservative(
            &[0.5, 0.5],
            &[0.0, 0.0],
            1.0,
            1.0,
            f64::NAN
        )
        .is_err());

        let m0: f64 = st.dm.iter().sum();
        let x0: Vec<f64> =
            (0..st.species()).map(|s| species_mass(&st, s)).collect();
        let split = do_split(&mut st, &ctl, i_split, 100.0, &mut eos)
            .expect("steep split ok");
        assert!(split);
        for cell in [i_split, i_split + 1] {
            for &xq in &st.xa[cell] {
                assert!((0.0..=1.0).contains(&xq), "xa out of [0,1]: {xq}");
            }
            let s: f64 = st.xa[cell].iter().sum();
            assert!((s - 1.0).abs() <= 1.0e-14, "xa sum={s}");
        }
        for (s, &xm0) in x0.iter().enumerate() {
            let xm1 = species_mass(&st, s);
            assert!(
                (xm1 - xm0).abs() <= 1.0e-14 * m0,
                "species {s} drift: {} vs {}",
                xm1 - xm0,
                1.0e-14 * m0
            );
        }
    }

    #[test]
    fn remesh_split_merge_converges_and_preserves_totals() {
        let edges = [1.0e10, 9.5e9, 5.0e9, 4.9e9, 4.8e9, 2.0e9];
        let mut st = uniform_state(&edges, true, false);
        let ctl = AmrControls {
            use_split_merge_amr: true,
            split_merge_amr_log_zoning: false,
            split_merge_amr_nz_baseline: 6,
            split_merge_amr_max_long: 1.5,
            split_merge_amr_max_short: 1.5,
            split_merge_amr_max_iters: 50,
            merge_amr_ignore_surface_cells: false,
            merge_amr_max_abs_du_div_cs: -1.0,
            ..AmrControls::default()
        };
        let mut eos = IdealGasEos { cv: 1.0e8 };

        let m0: f64 = st.dm.iter().sum();
        let ie0 = total_ie(&st);
        let ke0 = total_ke(&st);
        let stats =
            remesh_split_merge(&mut st, &ctl, &mut eos).expect("amr ok");
        assert!(stats.num_split > 0);
        assert!(stats.num_merge > 0);
        assert_eq!(stats.nz_new, st.nz());
        let m1: f64 = st.dm.iter().sum();
        let ie1 = total_ie(&st);
        let ke1 = total_ke(&st);
        assert!((m1 - m0).abs() <= 1.0e-13 * m0);
        assert!((ie1 - ie0).abs() <= 1.0e-13 * ie0);
        assert!((ke1 - ke0).abs() <= 1.0e-13 * ke0);
    }
}
