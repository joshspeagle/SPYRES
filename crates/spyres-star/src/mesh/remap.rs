// SPDX-License-Identifier: GPL-3.0-or-later
//! Upstream MESA `26.4.1` conservative Lagrangian profile remapping
//! (`do_mesh_adjust`, `get1_lpp`, `get_xq_integral`, `do_lnR_and_lnd`, `do_xa`,
//! `do1_lnT`, `set_lnT_for_energy`, `adjust_omega`, `do_v`, `do_u`, `do_etrb`,
//! and `do_prune_mesh_surface` in `star/private/mesh_adjust.f90:1-2889` and
//! `star/private/adjust_mesh.f90:36-580`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_const::{FOUR_THIRDS_PI, LN10, ONE_THIRD, STANDARD_CGRAV};
use spyres_eos::{eos_dt_get_t, I_LN_E};
use spyres_interp1d::interpolate_vector_pm;
use spyres_utils::is_bad;

use crate::controls::StarError;
use crate::hydro::vars::set_hydro_vars;
use crate::mesh::adjust::PlannedMeshOutcome;
use crate::mesh::support::{fortran_maxloc_0based, fortran_minloc_0based};
use crate::state::model::StarModel;

/// Electron degeneracy threshold above which `do1_lnT` skips EOS temperature
/// inversion (`eta_limit = -1d-6` in `star/private/mesh_adjust.f90:38, 1403`).
pub const ETA_LIMIT_FOR_MESH_ADJUST: f64 = -1.0e-6;

/// Classification of each remeshed cell relative to the parent grid
/// (`unchanged_type`, `split_type`, `merged_type`, `revised_type` in
/// `star/private/adjust_mesh.f90:519-579`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellType {
    /// Cell boundaries `[xq_new(k), xq_new(k+1)]` match parent cell `comes_from[k]`.
    Unchanged,
    /// Cell lies strictly within or subdivides a parent cell.
    Split,
    /// Cell spans two or more merged parent cells.
    Merged,
    /// Cell retained boundaries while thermodynamic state was revised.
    Revised,
}

/// Cached plan produced by `adjust_mesh` (`do_mesh_plan` + `set_types_of_new_cells`
/// in `star/private/adjust_mesh.f90:244-579`).
#[derive(Debug, Clone)]
pub struct StandardMeshPlan {
    /// Parent grid zone count (`nz_old`).
    pub nz_old: usize,
    /// Parent grid `dq` after `dq(nz) = 1 - sum(dq(1:nz-1))` (`adjust_mesh.f90:245-261`).
    pub dq_old: Vec<f64>,
    /// Original `model.dq` bits at `plan_mesh` entry for cache matching.
    pub raw_dq_old: Vec<f64>,
    /// Parent grid exterior mass fractions `xq_old`.
    pub xq_old: Vec<f64>,
    /// Planned new cell mass fractions `dq_new`.
    pub dq_new: Vec<f64>,
    /// Planned new exterior mass fractions `xq_new`.
    pub xq_new: Vec<f64>,
    /// 0-based parent zone index `comes_from[k]` in `0..nz_old`.
    pub comes_from: Vec<usize>,
    /// 1-based index of governing mesh function (`which_gval`).
    pub which_gval: Vec<usize>,
    /// Per-zone [`CellType`] classification (`len = nz_new`).
    pub cell_type: Vec<CellType>,
    /// Count of `Split` cells in `cell_type`.
    pub num_splits: usize,
    /// Count of `Merged` cells in `cell_type`.
    pub num_merges: usize,
    /// Whether `model.xa` was already cleaned in place prior to planning.
    pub(crate) xa_already_cleaned: bool,
}

#[inline]
pub(crate) fn f64_slices_bit_eq(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

/// Floors and renormalizes zone mass fractions matching `clean_up_fractions` /
/// `do_clean1` (`net/private/net_eval.f90:822-850`, `tiny_x = 1d-99`).
pub(crate) fn clean_up_fractions_slice(
    xa: &mut [f64],
    nz: usize,
    species: usize,
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), StarError> {
    const TINY_X: f64 = 1.0e-99;
    for k in 0..nz {
        let row = &mut xa[k * species..(k + 1) * species];
        if max_sum_abs > 1.0 {
            let sum_abs: f64 = row.iter().map(|x| x.abs()).sum();
            if !sum_abs.is_finite() || sum_abs > max_sum_abs {
                return Err(StarError::InvalidInput(format!(
                    "clean_up_fractions failed during adjust_mesh at zone {}: sum_abs={sum_abs}",
                    k + 1
                )));
            }
        }
        for x in row.iter_mut() {
            *x = f_min_mesa(f_max_mesa(TINY_X, *x), 1.0);
        }
        let xsum: f64 = row.iter().sum();
        if !xsum.is_finite() || (xsum - 1.0).abs() > xsum_tol {
            return Err(StarError::InvalidInput(format!(
                "clean_up_fractions failed during adjust_mesh at zone {}: sum={xsum}",
                k + 1
            )));
        }
        for x in row.iter_mut() {
            *x /= xsum;
        }
    }
    Ok(())
}

/// Maps `clean_up_fractions_slice` failures during remeshing to retriable
/// `StarError::MicrophysicsError` (`remesh = retry` in
/// `star/private/adjust_mesh.f90:109-116`).
/// Message prefix of the `clean_up_fractions` failure in `remesh`, the one
/// `remesh` failure that returns `retry` rather than `terminate`
/// (`star/private/adjust_mesh.f90:109-116`).
pub(crate) const CLEAN_UP_FRACTIONS_REMESH_FAILED: &str =
    "clean_up_fractions failed during adjust mesh";

pub(crate) fn clean_up_fractions_remesh(
    xa: &mut [f64],
    nz: usize,
    species: usize,
) -> Result<(), StarError> {
    clean_up_fractions_slice(xa, nz, species, 10.0, 1.0e-2).map_err(|e| {
        StarError::MicrophysicsError(format!(
            "{CLEAN_UP_FRACTIONS_REMESH_FAILED}: {e}"
        ))
    })
}

/// Computes `dq(nz) = 1 - sum(dq(1:nz-1))` with fallback normalization matching
/// `star/private/adjust_mesh.f90:244-261, 354-369`.
pub(crate) fn fix_tail_dq(dq: &mut [f64]) -> Result<(), StarError> {
    let nz = dq.len();
    if nz == 0 {
        return Ok(());
    }
    if nz == 1 {
        dq[0] = 1.0;
        return Ok(());
    }
    // gfortran `sum` accumulates left to right from `0d0`.
    let fortran_sum = |v: &[f64]| {
        let mut acc = 0.0_f64;
        for &x in v {
            acc += x;
        }
        acc
    };
    let tmp = dq[nz - 1];
    dq[nz - 1] = 1.0 - fortran_sum(&dq[..nz - 1]);
    if dq[nz - 1] <= 0.0 {
        dq[nz - 1] = tmp;
        let sum_all = fortran_sum(dq);
        for val in dq.iter_mut() {
            *val /= sum_all;
        }
        dq[nz - 1] = 1.0 - fortran_sum(&dq[..nz - 1]);
        if dq[nz - 1] <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "dq(nz) = {} <= 0 in adjust_mesh",
                dq[nz - 1]
            )));
        }
    }
    Ok(())
}

/// Computes exterior mass coordinates `xq` from `dq` (`set_xqs` in
/// `star/private/star_utils.f90:1557`).
#[must_use]
pub(crate) fn compute_xqs(dq: &[f64]) -> Vec<f64> {
    let nz = dq.len();
    let mut xq = vec![0.0_f64; nz];
    for k in 1..nz {
        xq[k] = xq[k - 1] + dq[k - 1];
    }
    xq
}

/// Classifies new zones against parent zones (`set_types_of_new_cells` in
/// `star/private/adjust_mesh.f90:519-579`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `xq_new[k] < xq_old[comes_from[k]]`.
pub fn classify_new_cells(
    xq_old: &[f64],
    xq_new: &[f64],
    comes_from: &[usize],
) -> Result<(Vec<CellType>, usize, usize, usize), StarError> {
    let nz_old = xq_old.len();
    let nz_new = xq_new.len();
    if comes_from.len() != nz_new {
        return Err(StarError::InvalidInput(String::from(
            "classify_new_cells: comes_from length mismatch",
        )));
    }
    let mut cell_type = Vec::with_capacity(nz_new);
    let mut unchanged = 0_usize;
    let mut split = 0_usize;
    let mut merged = 0_usize;

    for k in 0..nz_new {
        let k_old = comes_from[k];
        if k_old >= nz_old {
            return Err(StarError::InvalidInput(format!(
                "classify_new_cells: comes_from[{k}]={k_old} >= nz_old={nz_old}"
            )));
        }
        let ct = if xq_new[k] < xq_old[k_old] {
            return Err(StarError::InvalidInput(format!(
                "set_types_of_new_cells: xq_new({})={} < xq_old({})={}",
                k + 1,
                xq_new[k],
                k_old + 1,
                xq_old[k_old]
            )));
        } else if xq_new[k] > xq_old[k_old] {
            CellType::Split
        } else if k_old + 1 == nz_old {
            if k + 1 == nz_new {
                CellType::Unchanged
            } else {
                CellType::Split
            }
        } else if k + 1 == nz_new {
            CellType::Split
        } else if xq_new[k + 1] == xq_old[k_old + 1] {
            CellType::Unchanged
        } else if xq_new[k + 1] > xq_old[k_old + 1] {
            CellType::Merged
        } else {
            CellType::Split
        };
        match ct {
            CellType::Unchanged | CellType::Revised => unchanged += 1,
            CellType::Split => split += 1,
            CellType::Merged => merged += 1,
        }
        cell_type.push(ct);
    }

    if unchanged + split + merged != nz_new {
        return Err(StarError::InvalidInput(String::from(
            "set_types_of_new_cells count mismatch",
        )));
    }
    Ok((cell_type, unchanged, split, merged))
}

/// Counts net split and merge operations across minimal aligned mass intervals
/// so `splits + merges == 0` iff every cell is [`CellType::Unchanged`] and
/// `nz_old + splits - merges == nz_new` holds identically.
#[must_use]
pub(crate) fn count_plan_splits_and_merges(
    xq_old: &[f64],
    xq_new: &[f64],
    comes_from: &[usize],
    cell_type: &[CellType],
) -> (usize, usize) {
    let nz_old = xq_old.len();
    let nz_new = xq_new.len();
    if nz_old == 0 || nz_new == 0 {
        return (0, 0);
    }
    let mut splits = 0_usize;
    let mut merges = 0_usize;
    let mut k0 = 0_usize;
    let mut ko0 = 0_usize;
    for k in 1..=nz_new {
        let aligned_ko = if k == nz_new {
            Some(nz_old)
        } else {
            let ko = comes_from[k];
            (xq_new[k] == xq_old[ko]).then_some(ko)
        };
        let Some(ko1) = aligned_ko else {
            continue;
        };
        let new_cnt = k - k0;
        let old_cnt = ko1.saturating_sub(ko0);
        if new_cnt > old_cnt {
            splits += new_cnt - old_cnt;
        } else if old_cnt > new_cnt {
            merges += old_cnt - new_cnt;
        } else if new_cnt > 1
            || (new_cnt == 1 && cell_type[k0] != CellType::Unchanged)
        {
            splits += 1;
            merges += 1;
        }
        k0 = k;
        ko0 = ko1;
    }
    (splits, merges)
}

fn build_plan_for_given_dq(
    model: &StarModel,
    dq_new_in: &[f64],
) -> Result<StandardMeshPlan, StarError> {
    let nz_old = model.nz;
    let nz_new = dq_new_in.len();
    if nz_old < 2 || nz_new < 2 {
        return Err(StarError::InvalidInput(String::from(
            "dq_new and model must each have at least 2 zones",
        )));
    }
    let raw_dq_old = model.dq.clone();
    let mut dq_old = raw_dq_old.clone();
    fix_tail_dq(&mut dq_old)?;
    let xq_old = compute_xqs(&dq_old);

    let mut dq_new = dq_new_in.to_vec();
    fix_tail_dq(&mut dq_new)?;
    let xq_new = compute_xqs(&dq_new);

    let mut comes_from = vec![0_usize; nz_new];
    let mut ko = 0_usize;
    for k in 0..nz_new {
        let mut xk = xq_new[k];
        while ko + 1 < nz_old && xq_old[ko + 1] <= xk {
            ko += 1;
        }
        if ko + 1 < nz_old
            && (xk - xq_old[ko + 1]).abs() <= 1.0e-15 * dq_old[ko]
        {
            ko += 1;
            xk = xq_old[ko];
        }
        if (xk - xq_old[ko]).abs() <= 1.0e-15 * dq_old[ko] {
            let _ = xk;
        }
        comes_from[k] = ko;
    }

    let mut xq_aligned = xq_new;
    for k in 0..nz_new {
        let ko = comes_from[k];
        if (xq_aligned[k] - xq_old[ko]).abs()
            <= 1.0e-15 * f_max_mesa(dq_old[ko], 1.0e-30)
        {
            xq_aligned[k] = xq_old[ko];
        }
    }
    let (cell_type, _unch, _split_cells, _merged_cells) =
        classify_new_cells(&xq_old, &xq_aligned, &comes_from)?;
    let (num_splits, num_merges) = count_plan_splits_and_merges(
        &xq_old,
        &xq_aligned,
        &comes_from,
        &cell_type,
    );

    Ok(StandardMeshPlan {
        nz_old,
        dq_old,
        raw_dq_old,
        xq_old,
        dq_new,
        xq_new: xq_aligned,
        comes_from,
        which_gval: vec![0; nz_new],
        cell_type,
        num_splits,
        num_merges,
        xa_already_cleaned: false,
    })
}

pub use crate::hydro::cell_energy::{cell_specific_ke, cell_specific_pe};

/// Evaluates `total_angular_momentum` (`star/private/star_utils.f90:1835-1855`).
#[must_use]
pub fn total_angular_momentum(model: &StarModel) -> f64 {
    if !model.controls.rotation_flag {
        return 0.0;
    }
    model
        .dm_bar
        .iter()
        .zip(&model.j_rot)
        .map(|(dm_b, jr)| dm_b * jr)
        .sum()
}

/// Single-zone LPP-HARMOD reconstruction (`get1_lpp` in
/// `star/private/mesh_adjust.f90:1720-1807`, Stiriba 2003).
///
/// Reconstructs $f(\delta q) = c_0 + c_1\,\delta q + \tfrac{1}{2} c_2\,\delta q^2$
/// with $\delta q = q - q_{\mathrm{mid}} = x_{q,\mathrm{mid}} - x_q$.
#[must_use]
pub fn get1_lpp_zone(
    k: usize,
    nz: usize,
    species: usize,
    j: usize,
    dq: &[f64],
    v_zone_major: &[f64],
    quad: bool,
) -> (f64, f64, f64) {
    let v_at = |z: usize| v_zone_major[z * species + j];
    if k == 0 || k + 1 >= nz {
        return (v_at(k), 0.0, 0.0);
    }
    let sm1 = (v_at(k - 1) - v_at(k)) / ((dq[k - 1] + dq[k]) * 0.5);
    let s00 = (v_at(k) - v_at(k + 1)) / ((dq[k] + dq[k + 1]) * 0.5);
    let sprod = sm1 * s00;
    if sprod <= 0.0 {
        return (v_at(k), 0.0, 0.0);
    }

    let (c0, mut c1, mut c2) = if quad {
        let c1_h = (sprod * 2.0) / (s00 + sm1);
        let c2_h = if sm1.abs() <= s00.abs() {
            (sm1 - c1_h) / (2.0 * dq[k])
        } else {
            (c1_h - s00) / (2.0 * dq[k])
        };
        let c0_h = v_at(k) - (c2_h * dq[k] * dq[k]) / 24.0;
        (c0_h, c1_h, c2_h)
    } else {
        (v_at(k), (sm1 + s00) * 0.5, 0.0)
    };

    let dqhalf = dq[k] * 0.5;
    let vbdy1 = c0 + c1 * dqhalf + 0.5 * c2 * dqhalf * dqhalf;
    let vbdy2 = c0 - c1 * dqhalf + 0.5 * c2 * dqhalf * dqhalf;
    if (v_at(k - 1) - vbdy1) * (vbdy1 - v_at(k)) < 0.0
        || (v_at(k) - vbdy2) * (vbdy2 - v_at(k + 1)) < 0.0
    {
        c2 = 0.0;
        c1 = if sm1.abs() <= s00.abs() { sm1 } else { s00 };
    }
    (c0, c1, c2)
}

fn compute_upstream_xa_lpp(
    dq_old: &[f64],
    xa_old: &[f64],
    nz_old: usize,
    species: usize,
    k_start: usize,
    k_end_excl: usize,
) -> (Vec<f64>, Vec<f64>) {
    let mut xa_c0 = vec![0.0; nz_old * species];
    let mut xa_c1 = vec![0.0; nz_old * species];
    if nz_old == 0 || species == 0 {
        return (xa_c0, xa_c1);
    }

    for k in k_start..k_end_excl.min(nz_old) {
        let base = k * species;
        for j in 0..species {
            let (c0, c1, _c2) =
                get1_lpp_zone(k, nz_old, species, j, dq_old, xa_old, false);
            xa_c0[base + j] = c0;
            xa_c1[base + j] = c1;
        }
        let sumx: f64 = xa_old[base..base + species].iter().sum();
        if sumx > 0.0 {
            for j in 0..species {
                xa_c0[base + j] = xa_old[base + j] / sumx;
            }
        }

        let slope_row = &mut xa_c1[base..base + species];
        let slope_sum: f64 = slope_row.iter().sum();
        let j_piv = if slope_sum > 0.0 {
            fortran_maxloc_0based(slope_row)
        } else {
            fortran_minloc_0based(slope_row)
        };
        slope_row[j_piv] = 0.0;
        let rem_sum: f64 = slope_row.iter().sum();
        slope_row[j_piv] = -rem_sum;

        let half_dq = dq_old[k] * 0.5;
        let mut bad = false;
        for j in 0..species {
            let dxa = slope_row[j].abs() * half_dq;
            if xa_c0[base + j] + dxa > 1.0 || xa_c0[base + j] - dxa < 0.0 {
                bad = true;
                break;
            }
        }
        if bad {
            slope_row.fill(0.0);
        }
    }
    (xa_c0, xa_c1)
}

/// Integrates reconstructed polynomial `(c0, c1, c2)` over `[xq_outer, xq_outer + dq]`
/// (`get_xq_integral` in `star/private/mesh_adjust.f90:1810-1924`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `k_old_in` is past the old mesh:
/// upstream then reads `xq_old(k_old_in)` out of bounds (#169).
pub fn get_xq_integral_col(
    k_old_in: usize,
    nz_old: usize,
    xq_old: &[f64],
    xq_outer: f64,
    dq: f64,
    order: usize,
    species: usize,
    j: usize,
    c0: &[f64],
    c1: &[f64],
    c2: Option<&[f64]>,
) -> Result<f64, StarError> {
    check_k_old_in("get_xq_integral", k_old_in, nz_old)?;
    let mut k_old = k_old_in;
    while k_old > 0 && xq_old[k_old] > xq_outer {
        k_old -= 1;
    }
    let mut xq_inner = xq_outer + dq;
    let mut old_xq_inner = xq_old[k_old];
    let mut sum_dqs = 0.0_f64;
    let mut integral = 0.0_f64;

    for k in k_old..nz_old {
        if dq <= sum_dqs {
            break;
        }
        let old_xq_outer = old_xq_inner;
        old_xq_inner = if k + 1 == nz_old { 1.0 } else { xq_old[k + 1] };
        let xq_overlap_outer = f_max_mesa(xq_outer, old_xq_outer);
        let mut xq_overlap_inner = f_min_mesa(xq_inner, old_xq_inner);

        let dq1 = if sum_dqs == 0.0
            && xq_overlap_outer == xq_outer
            && xq_overlap_inner == xq_inner
        {
            xq_inner = xq_outer + dq;
            xq_overlap_inner = xq_inner;
            dq
        } else if old_xq_inner >= xq_inner {
            dq - sum_dqs
        } else {
            f_max_mesa(xq_overlap_inner - xq_overlap_outer, 0.0)
        };
        sum_dqs += dq1;

        let idx = k * species + j;
        let a = c0[idx];
        let b = c1[idx];
        let c = if order == 2 {
            c2.map_or(0.0, |arr| arr[idx])
        } else {
            0.0
        };

        let avg_value = if dq1 == 0.0 || (b == 0.0 && c == 0.0) || order == 0 {
            a
        } else {
            let old_xq_mid = (old_xq_outer + old_xq_inner) * 0.5;
            let dq_outer = old_xq_mid - xq_overlap_outer;
            let dq_inner = old_xq_mid - xq_overlap_inner;
            if order == 1 || c == 0.0 {
                let v_outer = a + dq_outer * b;
                let v_inner = a + dq_inner * b;
                (v_outer + v_inner) * 0.5
            } else {
                a + b * (dq_inner + dq_outer) * 0.5
                    + c * (dq_inner * dq_inner
                        + dq_inner * dq_outer
                        + dq_outer * dq_outer)
                        / 6.0
            }
        };
        integral += dq1 * avg_value;
        if old_xq_inner >= xq_inner {
            break;
        }
    }
    Ok(integral)
}

/// Integrates piecewise-constant cell profile `value_old` over
/// `[xq_outer, xq_outer + dq_range]` (`get_old_integral` in
/// `star/private/mesh_adjust.f90:1530-1624`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when `k_old_in` is past the old mesh:
/// upstream then reads `xq_old(k_old_in)` out of bounds (#169).
pub fn get_old_value_integral(
    k_old_in: usize,
    nz_old: usize,
    xq_old: &[f64],
    dq_old: &[f64],
    xq_outer: f64,
    dq_range: f64,
    value_old: &[f64],
) -> Result<f64, StarError> {
    check_k_old_in("get_old_integral", k_old_in, nz_old)?;
    let mut k_old = k_old_in;
    while k_old > 0 && xq_old[k_old] > xq_outer {
        k_old -= 1;
    }
    let xq_inner = xq_outer + dq_range;
    let mut old_xq_inner = xq_old[k_old];
    let mut sum_dqs = 0.0_f64;
    let mut integral = 0.0_f64;

    for k in k_old..nz_old {
        if dq_range <= sum_dqs {
            break;
        }
        let old_xq_outer = old_xq_inner;
        old_xq_inner = if k + 1 == nz_old { 1.0 } else { xq_old[k + 1] };
        let val = value_old[k];

        if old_xq_inner <= xq_inner && old_xq_outer >= xq_outer {
            sum_dqs += dq_old[k];
            integral += val * dq_old[k];
        } else if old_xq_inner >= xq_inner && old_xq_outer <= xq_outer {
            sum_dqs = dq_range;
            integral = val * dq_range;
        } else if xq_inner <= old_xq_inner {
            integral += val * (dq_range - sum_dqs);
            sum_dqs = dq_range;
        } else {
            let dq_overlap = f_max_mesa(old_xq_inner - xq_outer, 0.0);
            sum_dqs += dq_overlap;
            integral += val * dq_overlap;
        }
    }
    Ok(integral)
}

/// Upstream starts both integrals at `xq_old(k_old_in)` with no bound check
/// (`star/private/mesh_adjust.f90:1551-1559, 1832-1840`); a start past the
/// old mesh reads out of bounds, which has no defined value (#169).
fn check_k_old_in(
    routine: &str,
    k_old_in: usize,
    nz_old: usize,
) -> Result<(), StarError> {
    if k_old_in < nz_old {
        return Ok(());
    }
    Err(StarError::InvalidInput(format!(
        "{routine}: k_old_in = {} is past nz_old = {nz_old}; upstream reads xq_old out of bounds (star/private/mesh_adjust.f90:1551-1559; #169)",
        k_old_in + 1
    )))
}

/// `set_lnT_for_energy` (`star/private/mesh_adjust.f90:1627-1683`), with
/// upstream's own error handling: `Ok(None)` when it sets `ierr`, that is
/// when `solve_eos_given_DE` fails or `lnT` is bad (`:1676-1683`).
/// Unlike [`solve_cell_lnt_for_energy`] it checks neither the energy nor
/// `logRho` beforehand, nor the revised energy, which no caller reads here.
///
/// # Errors
/// Returns [`StarError`] if the EOS tables cannot be loaded, or when
/// `stop_for_bad_nums` is set and upstream calls `mesa_error` on the failure
/// (`star/private/mesh_adjust.f90:1676-1682`).
pub(crate) fn set_lnt_for_energy(
    model: &StarModel,
    xa_k: &[f64],
    log_rho: f64,
    energy: f64,
    lnt_guess: f64,
) -> Result<Option<f64>, StarError> {
    let ht = crate::micro::micro::builtin_helm_table()?;
    // `logT_tol = logE_tol = 1d-11`; `solve_eos_given_DE` passes
    // `logE*ln10` and `logE_tol*ln10` (`star/private/eos_support.f90:131-137`).
    let tol = 1.0e-11;
    let log_e = spyres_math::log10(energy);
    let Ok(inv) = eos_dt_get_t(
        ht,
        &model.chem_id,
        xa_k,
        log_rho,
        I_LN_E as isize,
        log_e * LN10,
        lnt_guess / LN10,
        tol,
        tol * LN10,
        100,
        &model.eos_config,
    ) else {
        return set_lnt_for_energy_failed(model, None);
    };
    let lnt = inv.log10_result * LN10;
    if is_bad(lnt) {
        return set_lnt_for_energy_failed(model, Some(lnt));
    }
    Ok(Some(lnt))
}

/// The `ierr /= 0 .or. is_bad_num(lnT)` branch of
/// `set_lnT_for_energy_with_tol` (`star/private/mesh_adjust.f90:1676-1682`):
/// `mesa_error` under `stop_for_bad_nums`, otherwise `ierr = -1`.
///
/// `lnt` is `None` when `solve_eos_given_DE` failed: upstream then prints
/// `logT*ln10` with whatever `logT` the failed `eosDT_get_T` left
/// (`:1665-1671`), which [`eos_dt_get_t`] does not return on error. The
/// value reaches only this fatal message, never a result, so the message
/// says it is unset instead of printing a made-up value (#1606).
fn set_lnt_for_energy_failed(
    model: &StarModel,
    lnt: Option<f64>,
) -> Result<Option<f64>, StarError> {
    if model.controls.stop_for_bad_nums {
        let detail = match lnt {
            Some(lnt) => format!("lnT = {lnt}"),
            None => String::from("lnT unset: solve_eos_given_DE failed"),
        };
        return Err(crate::solver::support::fatal_bad_num_error(
            "mesh adjust: do1_lnT (star/private/mesh_adjust.f90:1676-1682)",
            detail,
        ));
    }
    Ok(None)
}

/// Solves EOS $\ln T(\rho, e, \mathbf{X})$ at a single zone
/// (`set_lnT_for_energy_with_tol` in `star/private/mesh_adjust.f90:1641-1702`
/// and `solve_eos_given_DE` in `star/private/eos_support.f90:106-143`),
/// returning `(lnT, result_energy)` with `result_energy = exp(res(i_lnE))`
/// (`:1674`).
///
/// # Errors
/// Returns [`StarError`] where upstream sets `ierr`: the EOS inversion fails
/// or `lnT` is bad (`star/private/mesh_adjust.f90:1676-1682`); under
/// `stop_for_bad_nums` that is upstream's `mesa_error`.
pub fn solve_cell_lnt_for_energy(
    model: &StarModel,
    xa_k: &[f64],
    log_rho: f64,
    energy: f64,
    lnt_guess: f64,
    tol: f64,
) -> Result<(f64, f64), StarError> {
    let ht = crate::micro::micro::builtin_helm_table()?;
    let log_e = spyres_math::log10(energy);
    let inv = match eos_dt_get_t(
        ht,
        &model.chem_id,
        xa_k,
        log_rho,
        I_LN_E as isize,
        log_e * LN10,
        lnt_guess / LN10,
        tol,
        tol * LN10,
        100,
        &model.eos_config,
    ) {
        Ok(inv) => inv,
        Err(e) => {
            set_lnt_for_energy_failed(model, None)?;
            return Err(StarError::MicrophysicsError(format!(
                "solve_eos_given_DE failed: {e}"
            )));
        }
    };
    let lnt = inv.log10_result * LN10;
    let res_energy = spyres_math::exp(inv.eos.res[I_LN_E]);
    if is_bad(lnt) {
        set_lnt_for_energy_failed(model, Some(lnt))?;
        return Err(StarError::MicrophysicsError(format!(
            "set_lnT_for_energy: bad lnT = {lnt}"
        )));
    }
    Ok((lnt, res_energy))
}

pub(crate) fn dqbar_profile(dq: &[f64]) -> Vec<f64> {
    let n = dq.len();
    let mut dqbar = vec![0.0; n];
    if n == 0 {
        return dqbar;
    }
    if n == 1 {
        dqbar[0] = dq[0];
        return dqbar;
    }
    dqbar[0] = 0.5 * dq[0];
    for k in 1..(n - 1) {
        dqbar[k] = 0.5 * (dq[k - 1] + dq[k]);
    }
    dqbar[n - 1] = 0.5 * dq[n - 2] + dq[n - 1];
    dqbar
}

fn do_interp_pt_val(
    nz: usize,
    nz_old: usize,
    nzlo1: usize,
    nzhi1: usize,
    val_out: &mut [f64],
    val_old: &[f64],
    center_val: f64,
    xq_old_plus1: &[f64],
    xq_new_slice: &[f64],
    force_non_negative: bool,
) -> Result<(), StarError> {
    let mut val_old_plus1 = Vec::with_capacity(nz_old + 1);
    val_old_plus1.extend_from_slice(&val_old[..nz_old]);
    val_old_plus1.push(center_val);

    let val_new =
        interpolate_vector_pm(xq_old_plus1, &val_old_plus1, xq_new_slice)
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "mesh_adjust do_interp_pt_val failed: {e}"
                ))
            })?;

    for (idx, k1) in (nzlo1..=nzhi1).enumerate() {
        let mut v = val_new[idx];
        if force_non_negative {
            v = f_max_mesa(0.0, v);
        }
        val_out[k1 - 1] = v;
    }

    if nzlo1 > 1 {
        val_out[..(nzlo1 - 1)].copy_from_slice(&val_old[..(nzlo1 - 1)]);
    }
    if nzhi1 < nz {
        let n = nz - nzhi1 - 1;
        for k in 0..=n {
            val_out[nz - 1 - k] = val_old[nz_old - 1 - k];
        }
    }
    Ok(())
}

/// Cell-midpoint `interp_pm` interpolation (`do_interp_cell_val` in
/// `star/private/mesh_adjust.f90:874-961`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if spline construction fails.
pub fn do_interp_cell_val(
    nz: usize,
    nz_old: usize,
    nzlo1: usize,
    nzhi1: usize,
    val_out: &mut [f64],
    val_old: &[f64],
    xq: &[f64],
    xq_old_plus1: &[f64],
    dq: &[f64],
    dq_old: &[f64],
) -> Result<(), StarError> {
    let n = nzhi1 - nzlo1 + 1;
    let mut val_old_plus1 = vec![0.0; nz_old + 1];
    let mut mid_xq_old_plus1 = vec![0.0; nz_old + 1];
    for k in 0..nz_old {
        val_old_plus1[k] = val_old[k];
        mid_xq_old_plus1[k] = xq_old_plus1[k] + 0.5 * dq_old[k];
    }
    val_old_plus1[nz_old] = val_old_plus1[nz_old - 1];
    mid_xq_old_plus1[nz_old] = 1.0;

    let mut mid_xq_new = vec![0.0; n];
    for i in 0..n {
        let idx = nzlo1 - 1 + i;
        mid_xq_new[i] = xq[idx] + 0.5 * dq[idx];
    }

    let val_new =
        interpolate_vector_pm(&mid_xq_old_plus1, &val_old_plus1, &mid_xq_new)
            .map_err(|e| {
            StarError::InvalidInput(format!(
                "mesh_adjust do_interp_cell_val failed: {e}"
            ))
        })?;

    for i in 0..n {
        val_out[nzlo1 - 1 + i] = val_new[i];
    }
    if nzlo1 > 1 {
        val_out[..(nzlo1 - 1)].copy_from_slice(&val_old[..(nzlo1 - 1)]);
    }
    if nzhi1 < nz {
        let tail = nz - nzhi1 - 1;
        for i in 0..=tail {
            val_out[nz - 1 - i] = val_old[nz_old - 1 - i];
        }
    }
    Ok(())
}

fn do_lnr_and_lnd(
    nz: usize,
    nz_old: usize,
    nzlo1: usize,
    nzhi1: usize,
    cell_type: &[CellType],
    comes_from: &[usize],
    xmstar: f64,
    r_center: f64,
    lnr_old: &[f64],
    lnd_old: &[f64],
    old_r: &[f64],
    old_rho: &[f64],
    dq: &[f64],
    xq: &[f64],
    xq_old_plus1: &[f64],
    lnr_out: &mut [f64],
    lnd_out: &mut [f64],
    density_new_out: &mut [f64],
) -> Result<(), StarError> {
    let interp_lo1 = 1_usize.max(nzlo1.saturating_sub(1));
    let interp_hi1 = nz.min(nzhi1 + 1);

    let mut vol_old_plus1 = vec![0.0; nz_old + 1];
    for k in 0..nz_old {
        let rk = old_r[k];
        vol_old_plus1[k] = FOUR_THIRDS_PI * rk * rk * rk;
    }
    let vol_center = FOUR_THIRDS_PI * r_center * r_center * r_center;
    vol_old_plus1[nz_old] = vol_center;

    for k in 1..=nz_old {
        if vol_old_plus1[k] >= vol_old_plus1[k - 1] {
            return Err(StarError::InvalidInput(format!(
                "do_lnR_and_lnd: non-decreasing old volume at k={}",
                k + 1
            )));
        }
    }
    for k in 1..nz {
        if xq[k] <= xq[k - 1] {
            return Err(StarError::InvalidInput(format!(
                "do_lnR_and_lnd: non-increasing xq at k={}",
                k + 1
            )));
        }
    }

    let interp_xq = &xq[(interp_lo1 - 1)..interp_hi1];
    let interp_vol_new =
        interpolate_vector_pm(xq_old_plus1, &vol_old_plus1, interp_xq)
            .map_err(|e| {
                StarError::InvalidInput(format!(
                    "mesh_adjust do_lnR_and_lnd interp failed: {e}"
                ))
            })?;

    let sz = nz.max(nz_old) + 2;
    let mut vol_new = vec![0.0; sz];
    for (idx, k1) in (interp_lo1..=interp_hi1).enumerate() {
        vol_new[k1] = interp_vol_new[idx];
    }

    // Upstream reads `Vol_new(interp_lo+1)` and, to repair it,
    // `Vol_new(interp_lo+2)` (`star/private/mesh_adjust.f90:1049-1050`).
    // Past `interp_hi` those entries hold whatever an earlier interpolation
    // left in the work array: no defined value (#169).
    let stale = |k1: usize| {
        StarError::InvalidInput(format!(
            "do_lnR_and_lnd: Vol_new({k1}) is past interp_hi = {interp_hi1} and holds no defined value (star/private/mesh_adjust.f90:1049-1050; #169)"
        ))
    };
    if interp_lo1 + 1 > interp_hi1 {
        return Err(stale(interp_lo1 + 1));
    }
    if vol_new[interp_lo1 + 1] >= vol_new[interp_lo1] {
        if interp_lo1 + 2 > interp_hi1 {
            return Err(stale(interp_lo1 + 2));
        }
        vol_new[interp_lo1 + 1] =
            (vol_new[interp_lo1] + vol_new[interp_lo1 + 2]) * 0.5;
        if vol_new[interp_lo1 + 1] >= vol_new[interp_lo1] {
            return Err(StarError::InvalidInput(String::from(
                "do_lnR_and_lnd: Vol_new(interp_lo+1) >= Vol_new(interp_lo)",
            )));
        }
    }

    if interp_hi1 >= interp_lo1 + 2 {
        for k1 in (interp_lo1 + 1)..interp_hi1 {
            if vol_new[k1 + 1] >= vol_new[k1] || vol_new[k1] >= vol_new[k1 - 1]
            {
                let vol_min = f_min_mesa(
                    vol_new[k1 + 1],
                    f_min_mesa(
                        vol_new[k1],
                        f_min_mesa(vol_new[k1 - 1], f64::INFINITY),
                    ),
                );
                let vol_max = f_max_mesa(
                    vol_new[k1 + 1],
                    f_max_mesa(
                        vol_new[k1],
                        f_max_mesa(vol_new[k1 - 1], f64::NEG_INFINITY),
                    ),
                );
                if vol_min == vol_max
                    || !vol_min.is_finite()
                    || !vol_max.is_finite()
                {
                    return Err(StarError::InvalidInput(String::from(
                        "do_lnR_and_lnd: degenerate non-monotonic Vol_new",
                    )));
                }
                vol_new[k1 - 1] = vol_max;
                vol_new[k1] = (vol_max + vol_min) * 0.5;
                vol_new[k1 + 1] = vol_min;
                if vol_new[k1 + 1] >= vol_new[k1]
                    || vol_new[k1] >= vol_new[k1 - 1]
                {
                    return Err(StarError::InvalidInput(String::from(
                        "do_lnR_and_lnd: interpolation gave non-positive volume",
                    )));
                }
            }
        }
    }

    let mut new_r = vec![0.0; nz + 1];
    let mut density_new = vec![0.0; nz + 1];
    let set1_new_r = |k1: usize, vol_arr: &[f64]| -> f64 {
        if cell_type[k1 - 1] == CellType::Unchanged {
            old_r[comes_from[k1 - 1]]
        } else {
            spyres_math::pow(vol_arr[k1] / FOUR_THIRDS_PI, ONE_THIRD)
        }
    };

    new_r[nzlo1] = set1_new_r(nzlo1, &vol_new);
    let k_loop_end = nzhi1.min(nz.saturating_sub(1));
    for k1 in nzlo1..=k_loop_end {
        new_r[k1 + 1] = set1_new_r(k1 + 1, &vol_new);
        if cell_type[k1 - 1] == CellType::Unchanged {
            density_new[k1] = old_rho[comes_from[k1 - 1]];
            continue;
        }
        if new_r[k1] <= new_r[k1 + 1] {
            return Err(StarError::InvalidInput(format!(
                "do_lnR_and_lnd: new_r({k1}) <= new_r({})",
                k1 + 1
            )));
        }
        let cell_vol = vol_new[k1] - vol_new[k1 + 1];
        if cell_vol <= 0.0 || dq[k1 - 1] <= 0.0 {
            return Err(StarError::InvalidInput(format!(
                "do_lnR_and_lnd: non-positive cell_Vol={cell_vol} or dq={} at k={k1}",
                dq[k1 - 1]
            )));
        }
        density_new[k1] = (xmstar * dq[k1 - 1]) / cell_vol;
    }

    if nzlo1 > 1 {
        for k1 in 1..nzlo1 {
            new_r[k1] = old_r[k1 - 1];
            density_new[k1] = old_rho[k1 - 1];
            vol_new[k1] = FOUR_THIRDS_PI * new_r[k1] * new_r[k1] * new_r[k1];
        }
    }

    if nzhi1 < nz {
        let n = nz - nzhi1 - 1;
        for k in 0..=n {
            new_r[nz - k] = old_r[nz_old - 1 - k];
            density_new[nz - k] = old_rho[nz_old - 1 - k];
            let rk = new_r[nz - k];
            vol_new[nz - k] = FOUR_THIRDS_PI * rk * rk * rk;
        }
    } else {
        density_new[nz] = (xmstar * dq[nz - 1]) / (vol_new[nz] - vol_center);
        new_r[nz] = spyres_math::pow(vol_new[nz] / FOUR_THIRDS_PI, ONE_THIRD);
    }

    for k1 in 1..=nz {
        let from_k = comes_from[k1 - 1];
        lnr_out[k1 - 1] = if new_r[k1] == old_r[from_k] {
            lnr_old[from_k]
        } else {
            spyres_math::log(new_r[k1])
        };
        lnd_out[k1 - 1] = if density_new[k1] == old_rho[from_k] {
            lnd_old[from_k]
        } else {
            spyres_math::log(density_new[k1])
        };
        density_new_out[k1 - 1] = density_new[k1];
    }
    Ok(())
}

/// Conservative overlap integration on `xout_old` / `xout_new` matching
/// `adjust1_omega` and `adjust1_v` (`include_upstream_gap_fill = true`) and
/// `adjust1_u` and `adjust1_etrb` (`include_upstream_gap_fill = false`) in
/// `star/private/mesh_adjust.f90:1955-2887`.
fn adjust1_control_volume(
    k1: usize,
    nz: usize,
    nz_old: usize,
    comes_from: &[usize],
    xout_old: &[f64],
    xout_new: &[f64],
    old_mass_wt: &[f64],
    new_point_wt: f64,
    old_val: &[f64],
    include_upstream_gap_fill: bool,
    divide_by_old_wt: bool,
) -> Result<(f64, f64), StarError> {
    let xq_outer = xout_new[k1 - 1];
    let xq_inner = if k1 < nz {
        xq_outer + new_point_wt
    } else {
        1.0
    };
    let contrib = |idx: usize, dq: f64| -> f64 {
        if divide_by_old_wt {
            (old_val[idx] * dq) / old_mass_wt[idx]
        } else {
            old_val[idx] * dq
        }
    };

    let mut dq_sum = 0.0_f64;
    let mut accum = 0.0_f64;
    let k_outer1 = if xq_outer >= xout_old[nz_old - 1] {
        nz_old
    } else if k1 == 1 {
        1
    } else {
        comes_from[k1 - 2] + 1
    };

    for kk1 in k_outer1..=nz_old {
        let xq1 = if kk1 == nz_old { 1.0 } else { xout_old[kk1] };
        if xq1 <= xq_outer {
            continue;
        }
        let xq0 = xout_old[kk1 - 1];
        if include_upstream_gap_fill && xq0 >= xq_inner {
            if dq_sum < new_point_wt && kk1 > 1 {
                let dq = new_point_wt - dq_sum;
                dq_sum = new_point_wt;
                accum += contrib(kk1 - 2, dq);
            }
            break;
        }
        if xq1 < xq_outer {
            return Err(StarError::InvalidInput(String::from(
                "mesh_adjust control-volume overlap xq1 < xq_outer",
            )));
        }

        if xq0 >= xq_outer && xq1 <= xq_inner {
            let mut dq = old_mass_wt[kk1 - 1];
            dq_sum += dq;
            if dq_sum > new_point_wt {
                // Upstream `star/private/mesh_adjust.f90:2035, 2284, 2518, 2811`
                // computes `dq = dq - (target - dq_sum)` when `dq_sum > target`
                // (deferred bug #244); reproduced verbatim for MESA 26.4.1 parity.
                dq -= new_point_wt - dq_sum;
                dq_sum = new_point_wt;
            }
            accum += contrib(kk1 - 1, dq);
        } else if xq0 <= xq_outer && xq1 >= xq_inner {
            let dq = new_point_wt;
            dq_sum += dq;
            accum += contrib(kk1 - 1, dq);
        } else {
            let dq = if xq_inner <= xq1 {
                let rem = new_point_wt - dq_sum;
                dq_sum = new_point_wt;
                rem
            } else {
                let mut ov = f_max_mesa(xq1 - xq_outer, 0.0);
                if dq_sum + ov > new_point_wt {
                    ov = new_point_wt - dq_sum;
                }
                dq_sum += ov;
                ov
            };
            accum += contrib(kk1 - 1, dq);
            if dq <= 0.0 {
                return Err(StarError::InvalidInput(format!(
                    "mesh_adjust control-volume non-positive partial overlap dq={dq} at k={k1}"
                )));
            }
        }

        if dq_sum >= new_point_wt {
            break;
        }
    }
    Ok((accum, dq_sum))
}

#[inline]
/// `write(*,2) <label>, s% model_number, err, new_tot, old_tot` of the
/// `trace_mesh_adjust_error_in_conservation` blocks
/// (`star/private/mesh_adjust.f90:368, 2174, 2423, 2715`).
fn trace_conservation(label: &str, model_number: usize, vals: [f64; 3]) {
    println!(
        "{}",
        crate::solver::progress::fmt2(label, model_number as i64, &vals)
    );
}

/// `write(*,*) 'err too large'` and the `mesa_error` that follows it.
fn conservation_err_too_large(line: u32, what: &str) -> StarError {
    println!(" err too large");
    StarError::InvalidInput(format!(
        "mesa_error: {what} (star/private/mesh_adjust.f90:{line})"
    ))
}

/// `show_errors` (`star/private/mesh_adjust.f90:389-425`): the internal
/// energy error of each run of changed cells. `comes_from` is 0-based.
///
/// # Errors
/// `cell_type(2)` read in a one-cell model has no defined value (#169).
fn show_errors(
    cell_type: &[CellType],
    comes_from: &[usize],
    dq: &[f64],
    energy_new: &[f64],
    dq_old: &[f64],
    energy_old: &[f64],
    nz_old: usize,
) -> Result<(), StarError> {
    use crate::solver::progress::{fmt2, fmt_ints};
    let nz = dq.len();
    if nz < 2 {
        return Err(StarError::InvalidInput(String::from(
            "show_errors reads cell_type(2) in a one-cell model \
             (star/private/mesh_adjust.f90:400; #169)",
        )));
    }
    let dot = |a: &[f64], b: &[f64]| -> f64 {
        a.iter().zip(b).fold(0.0, |acc, (x, y)| acc + x * y)
    };
    // 1-based indices, as upstream.
    let mut k_outer = 2_usize;
    println!();
    loop {
        if cell_type[k_outer - 1] == CellType::Unchanged && k_outer != nz {
            k_outer += 1;
            continue;
        }
        let k0 = k_outer;
        let k0_from = comes_from[k_outer - 1] + 1;
        for k in (k0 + 1)..=nz {
            if cell_type[k - 1] != CellType::Unchanged && k != nz {
                continue;
            }
            let new_sum = dot(&dq[k0 - 1..k], &energy_new[k0 - 1..k]);
            let k_from = comes_from[k - 1] + 1;
            let (lo, hi) = (k0_from - 1, k_from.max(k0_from - 1));
            let old_sum = dot(&dq_old[lo..hi], &energy_old[lo..hi]);
            let err = (old_sum - new_sum).abs()
                / f_max_mesa(f_max_mesa(old_sum.abs(), new_sum.abs()), 1.0);
            println!(
                "{}",
                fmt_ints(
                    "section err",
                    &[k0 as i64, k as i64, k0_from as i64, k_from as i64],
                    &[err, old_sum, new_sum],
                )
            );
            k_outer = k;
            break;
        }
        if k_outer == nz {
            break;
        }
        k_outer += 1;
    }
    println!("{}", fmt2("nz_old", nz_old as i64, &[]));
    println!("{}", fmt2("nz", nz as i64, &[]));
    println!();
    Ok(())
}

fn unchanged_face_for_vel(k: usize, cell_type: &[CellType]) -> bool {
    matches!(cell_type[k], CellType::Unchanged | CellType::Revised)
        && (k == 0 || cell_type[k - 1] == CellType::Unchanged)
}

/// The value that stands for `s% omega(k)` where it is never read: no tidal
/// deformation hook is attached, so the blend is not evaluated
/// (`#796`).
pub(crate) const UNRECORDED_OMEGA_STAND_IN: f64 = 0.0;

/// Where an `i_rot` update reads `s% omega(k)` from.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum OmegaReadSite {
    /// `adjust1_omega` after the swap of `remesh`, with how the storage the
    /// star received was obtained.
    Remesh(crate::rotation::recycled_omega::IncomingOmegaStorage),
    /// The split/merge update, which reads the star's own storage
    /// (`star/private/adjust_mesh_split_merge.f90:165-173`).
    SplitMergeTail,
}

/// `s% omega(k)` as the `i_rot` update of a remesh reads it, before setting
/// it, in the tidal blend of `set1_i_rot`
/// (`star/private/hydro_rotation.f90:317-336`): `adjust1_omega`
/// (`star/private/mesh_adjust.f90:2101-2103`) and the split/merge update
/// (`star/private/adjust_mesh_split_merge.f90:165-173`). `held` is the value
/// upstream's storage holds at face `k` ([`crate::rotation::recycled_omega`]), `None`
/// where that storage was never written there.
///
/// Without a tidal deformation hook the blend is not evaluated
/// (`binary_other_irot` is not associated, `hydro_rotation.f90:330-334`), so
/// an unwritten value is never read and [`UNRECORDED_OMEGA_STAND_IN`] is
/// used. The binary attaches the hook only after the stars are set up
/// (`binary/private/run_binary_support.f90:269-275`).
///
/// With a tidal deformation hook attached, `FirstAllocation` (freshly
/// allocated storage at the first remesh after load/restart,
/// `star/private/alloc.f90:492-497`) and `Reused` unwritten tail faces
/// (`alloc.f90:1453-1456`) supply `remesh_omega_storage.uninitialized_fill`
/// (`0.0` in strict production runs; `#796`, `#1780`): MESA `26.4.1` restarts
/// under `unset`, `MALLOC_PERTURB_=90`, and `MALLOC_PERTURB_=170` are
/// bit-identical because `synchronicity` clamps the read onto `f_sync = 0` and
/// the pre-solver `set_rotation_info` Picard passes erase the perturbation
/// before the solver runs.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] when a hook is attached and upstream
/// reads memory with no defined value after a reallocation
/// (`alloc.f90:1457-1460`) or in a split/merge remesh
/// (`star/private/adjust_mesh_split_merge.f90:165-173`, `#169`, `#796`).
pub(crate) fn omega_read_by_i_rot_blend(
    model: &StarModel,
    held: Option<f64>,
    site: OmegaReadSite,
    k: usize,
) -> Result<f64, StarError> {
    use crate::rotation::recycled_omega::IncomingOmegaStorage;
    if let Some(omega) = held {
        return Ok(omega);
    }
    if model.aux.tidal_deformation.is_none() {
        return Ok(UNRECORDED_OMEGA_STAND_IN);
    }
    match site {
        OmegaReadSite::Remesh(
            kind @ (IncomingOmegaStorage::FirstAllocation
            | IncomingOmegaStorage::Reused),
        ) => {
            // Deferred upstream bug #1780 (#796): `adjust1_omega` reads
            // `s% omega(k)` via `set1_i_rot` (`star/private/mesh_adjust.f90:2102`)
            // before setting it; supply `uninitialized_fill` (`0.0` in strict runs).
            let fill = model.aux.remesh_omega_storage.uninitialized_fill;
            model
                .aux
                .remesh_omega_storage
                .record_uninitialized_fill_hit(kind, fill);
            Ok(fill)
        }
        OmegaReadSite::Remesh(IncomingOmegaStorage::Reallocated) => {
            let what = "remesh past the capacity of the recycled storage with a tidal \
             deformation hook attached: the storage is reallocated \
             (star/private/alloc.f90:1457-1460)";
            // Deferred issue #796.
            Err(StarError::InvalidInput(format!(
                "{what}; the i_rot blend reads s% omega({}) before setting it \
                 (star/private/mesh_adjust.f90:2101-2103; #169, #796; \
                 deferred issue #796)",
                k + 1
            )))
        }
        OmegaReadSite::SplitMergeTail => {
            let what = "split/merge remesh with a tidal deformation hook attached reads \
             a face its storage never held: uninitialised memory \
             (star/private/adjust_mesh_split_merge.f90:165-173, \
             alloc.f90:1771-1785)";
            // Deferred issue #796.
            Err(StarError::InvalidInput(format!(
                "{what}; the i_rot blend reads s% omega({}) before setting it \
                 (star/private/mesh_adjust.f90:2101-2103; #169, #796; \
                 deferred issue #796)",
                k + 1
            )))
        }
    }
}

pub(crate) fn execute_adjust_mesh_from_plan(
    model: &mut StarModel,
    plan: StandardMeshPlan,
) -> Result<(), StarError> {
    execute_adjust_mesh_from_plan_with(model, plan, true)
}

/// Executes the remap. With `finish = true` it ends by setting the variables
/// and storing the start and old values, so the model is complete for
/// stand-alone callers. With `finish = false`, as in the step loop, it ends
/// like upstream's `remesh` (`star/private/adjust_mesh.f90:36-512`): only
/// `need_to_setvars = .true.` is set, and `prepare_for_new_step` sets the
/// variables afterwards (`set_vars_if_needed`, `evolve.f90:1891`), before
/// `new_generation` stores the old values; `save_start_values` runs in
/// `do_struct_burn_mix` (`struct_burn_mix.f90:163`).
pub(crate) fn execute_adjust_mesh_from_plan_with(
    model: &mut StarModel,
    plan: StandardMeshPlan,
    finish: bool,
) -> Result<(), StarError> {
    let nz_old = plan.nz_old;
    let nz = plan.dq_new.len();
    let species = model.species;
    let mw = model.controls.mix_wind.clone();

    // `star/private/adjust_mesh.f90:78-80`; upstream never zeroes
    // `mesh_adjust_Eturb_conservation`, which only `do_etrb` sets
    // (`star/private/mesh_adjust.f90:2712`).
    model.aux.mesh_adjust_ke_conservation = 0.0;
    model.aux.mesh_adjust_ie_conservation = 0.0;
    model.aux.mesh_adjust_pe_conservation = 0.0;

    // `clean_up_fractions(1, nz, species, nz, s% xa, 10d0, 1d-2, ierr)`
    // (`adjust_mesh.f90:109-116`, `net/private/net_eval.f90:822-850`).
    if !plan.xa_already_cleaned {
        clean_up_fractions_remesh(&mut model.xa, nz_old, species)?;
    }

    let specific_pe_old: Vec<f64> =
        (0..nz_old).map(|k| cell_specific_pe(model, k)).collect();
    let specific_ke_old: Vec<f64> =
        (0..nz_old).map(|k| cell_specific_ke(model, k)).collect();
    model.aux.mesh_call_number += 1;
    crate::io::phase_tap::remesh_enter(model);
    crate::io::phase_tap::remesh_plan(model, &plan);

    let dq_old = plan.dq_old;
    let xq_old = plan.xq_old;
    let comes_from = plan.comes_from;
    let cell_type = plan.cell_type;

    let xa_old = model.xa.clone();
    let energy_old = model.energy.clone();
    let eta_old = model.eta.clone();
    let lnd_old = model.lnd.clone();
    let lnt_old = model.ln_t.clone();
    let lnr_old = model.ln_r.clone();
    let lum_old = model.lum.clone();
    let v_old = model.v.clone();
    let u_old = model.u.clone();
    let nvar = model.layout.nvar_hydro;
    let w_old: Vec<f64> = if model.controls.rsp2_flag {
        let iw = model
            .layout
            .i_w
            .filter(|_| model.xh.len() >= nz_old * nvar)
            .ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "do_etrb: rsp2_flag requires valid i_w slot and xh_old storage (#169)",
                ))
            })?;
        (0..nz_old).map(|k| model.xh[k * nvar + iw]).collect()
    } else {
        Vec::new()
    };
    let hp_face_old = model.aux.rsp.hp_face.clone();
    // `do_alpha_RTI` interpolates `xh_old(i_alpha_RTI,:)`, the unclamped
    // values (`star/private/mesh_adjust.f90:779`).
    let alpha_rti_xh_old: Vec<f64> = model.aux.alpha_rti_xh[..nz_old].to_vec();
    let dpdr_drhodr_old = model.aux.dpdr_drhodr_info.clone();
    let j_rot_old = model.j_rot.clone();
    // `resize_star_info_arrays` gives the star the arrays held in
    // `other_star_info`, which keeps the current ones for the next remesh
    // (`star/private/adjust_mesh.f90:306-319`, `alloc.f90:1444-1460`): the
    // `omega` that `adjust1_omega` reads is the one stored here by the
    // previous remesh, or fresh storage at the first (`alloc.f90:492-497`);
    // see [`crate::rotation::recycled_omega`].
    let omega_old_prefix: Vec<f64> =
        model.omega.iter().take(nz_old).copied().collect();
    model.aux.remesh_omega_storage.zero_when_allocate =
        model.controls.mix_wind.zero_when_allocate;
    let incoming = model
        .aux
        .remesh_omega_storage
        .swap_for_remesh(&omega_old_prefix, nz);
    let d_omega_old = model.aux.rotmix.d_omega.clone();
    let mlt_vc_old = model.mlt_vc.clone();
    let d_mix_old = model.d_mix.clone();
    let old_r = model.r.clone();
    let old_rho = model.rho.clone();
    let (age_old, dt_old, mstar_old) =
        (model.star_age_old, model.dt_old, model.mstar_old);
    let prev_okay_mlt_vc = model.aux.okay_to_set_mlt_vc;
    let prev_have_new_generation = model.aux.mixing.have_new_generation;

    model.resize_zones(nz);
    // `resize_star_info_arrays` (`star/private/adjust_mesh.f90:319`) runs
    // `star_info_arrays` with `do_copy_pointers_and_resize`, which sets
    // `s% cgrav(1:nz) = standard_cgrav` (`star/private/alloc.f90:965-969`).
    // The remap below (`cell_specific_PE` in `do1_lnT`,
    // `star/private/mesh_adjust.f90:1465`; `adjust1_omega`, `:2100`)
    // therefore sees `standard_cgrav` in every zone, also when
    // `use_other_cgrav` is set; the hook's values return at the next
    // `set_hydro_vars`.
    model.cgrav.fill(STANDARD_CGRAV);
    // The same resize sets `s% alpha_mlt(1:nz) = s% mixing_length_alpha`
    // (`star/private/alloc.f90:980-984`); `other_alpha_mlt` values return at
    // the next `set_hydro_vars` (`star/private/hydro_vars.f90:571-579`).
    model
        .aux
        .mixing
        .alpha_mlt
        .fill(model.controls.mixing_length_alpha);
    model.dq.copy_from_slice(&plan.dq_new);
    fix_tail_dq(&mut model.dq)?;
    model.set_qs()?;
    model.set_xqs()?;
    // Upstream returns `remesh = keep_going` here with `nz`, `dq` and `q`
    // already resized and the variables not yet remapped
    // (`star/private/adjust_mesh.f90:387-397`), leaving arrays whose new
    // tail was never written; there is no defined state to continue from
    // (#169).
    for k in 1..nz {
        if model.xq[k] <= model.xq[k - 1] {
            return Err(StarError::InvalidInput(format!(
                "bad xq_new before do_mesh_adjust at k={}: {} <= {} (star/private/adjust_mesh.f90:387-397; #169)",
                k + 1,
                model.xq[k],
                model.xq[k - 1]
            )));
        }
    }
    model.set_m_and_dm();

    for (k, &xk) in model.xq.iter().enumerate() {
        if !(0.0..=1.0).contains(&xk) {
            return Err(StarError::InvalidInput(format!(
                "do_mesh_adjust out-of-range xq[{}]={xk}",
                k + 1
            )));
        }
    }

    let mut nzlo1 = 0_usize;
    for (k, &ct) in cell_type.iter().enumerate() {
        if ct != CellType::Unchanged {
            nzlo1 = k + 1;
            break;
        }
    }
    if nzlo1 == 0 {
        nzlo1 = nz;
    }
    let mut nzhi1 = nzlo1;
    for k1 in (nzlo1..=nz).rev() {
        if cell_type[k1 - 1] != CellType::Unchanged {
            nzhi1 = k1;
            break;
        }
    }
    if nzhi1 < nz {
        nzhi1 += 1;
    }
    if nzlo1 > 1 {
        nzlo1 -= 1;
    }

    let nzlo_old0 = comes_from[nzlo1 - 1];
    let nzhi_old0 = if nzhi1 == nz {
        nz_old - 1
    } else {
        comes_from[nzhi1]
    };

    let dqbar = dqbar_profile(&model.dq);
    let dqbar_old = dqbar_profile(&dq_old);

    let mut xq_old_plus1 = Vec::with_capacity(nz_old + 1);
    xq_old_plus1.extend_from_slice(&xq_old);
    xq_old_plus1.push(1.0);

    let xq_new_slice = model.xq[(nzlo1 - 1)..nzhi1].to_vec();

    let mut xout_old = vec![0.0; nz_old];
    xout_old[0] = xq_old[0];
    for k in 1..nz_old {
        xout_old[k] = xout_old[k - 1] + dqbar_old[k - 1];
    }
    let mut xout_new = vec![0.0; nz];
    xout_new[0] = model.xq[0];
    for k in 1..nz {
        xout_new[k] = xout_new[k - 1] + dqbar[k - 1];
    }

    do_interp_pt_val(
        nz,
        nz_old,
        nzlo1,
        nzhi1,
        &mut model.lum,
        &lum_old,
        model.l_center,
        &xq_old_plus1,
        &xq_new_slice,
        false,
    )?;

    // `do_alpha_RTI` (`star/private/mesh_adjust.f90:757-810`): in the
    // remeshed range `xh = max(0d0, alpha_RTI_new)`, outside it `xh` copies
    // `xh_old`, and `alpha_RTI = max(0d0, xh)` follows when the variables
    // are unpacked (`hydro_vars.f90:343`).
    if model.controls.rti_flag {
        let mut alpha_rti_xh_new = vec![0.0; nz];
        do_interp_pt_val(
            nz,
            nz_old,
            nzlo1,
            nzhi1,
            &mut alpha_rti_xh_new,
            &alpha_rti_xh_old,
            0.0,
            &xq_old_plus1,
            &xq_new_slice,
            true,
        )?;
        for (a, &x) in model.aux.alpha_rti.iter_mut().zip(&alpha_rti_xh_new) {
            *a = f_max_mesa(0.0, x);
        }
        model.aux.alpha_rti_xh.clone_from(&alpha_rti_xh_new);
        do_interp_pt_val(
            nz,
            nz_old,
            nzlo1,
            nzhi1,
            &mut model.aux.dpdr_drhodr_info,
            &dpdr_drhodr_old,
            0.0,
            &xq_old_plus1,
            &xq_new_slice,
            true,
        )?;
    }

    let mut density_new = vec![0.0; nz];
    let dq_snap = model.dq.clone();
    let xq_snap = model.xq.clone();
    do_lnr_and_lnd(
        nz,
        nz_old,
        nzlo1,
        nzhi1,
        &cell_type,
        &comes_from,
        model.xmstar,
        model.r_center,
        &lnr_old,
        &lnd_old,
        &old_r,
        &old_rho,
        &dq_snap,
        &xq_snap,
        &xq_old_plus1,
        &mut model.ln_r,
        &mut model.lnd,
        &mut density_new,
    )?;
    crate::io::phase_tap::remesh_sub("post_lnr_lnd", model, None, false);

    if model.controls.v_flag {
        let mut old_ke = vec![0.0_f64; nz_old];
        let mut old_ke_tot = 0.0_f64;
        for k in 0..nz_old {
            old_ke[k] = dqbar_old[k] * v_old[k] * v_old[k];
            old_ke_tot += old_ke[k];
        }
        for k in 0..nz {
            if unchanged_face_for_vel(k, &cell_type) {
                model.v[k] = v_old[comes_from[k]];
                continue;
            }
            let (ke_sum, _dq_s) = adjust1_control_volume(
                k + 1,
                nz,
                nz_old,
                &comes_from,
                &xout_old,
                &xout_new,
                &dqbar_old,
                dqbar[k],
                &old_ke,
                true,
                true,
            )?;
            let mut v_new = (ke_sum / dqbar[k]).sqrt();
            if v_old[comes_from[k]] < 0.0 {
                v_new = -v_new;
            }
            model.v[k] = v_new;
        }
        let new_ke_tot: f64 = dqbar
            .iter()
            .zip(&model.v)
            .map(|(dqb, &v)| dqb * v * v)
            .sum();
        if (old_ke_tot - new_ke_tot).abs() > 1.0e-7 * new_ke_tot {
            return Err(StarError::InvalidInput(String::from(
                "failed kinetic-energy conservation check in mesh_adjust do_v",
            )));
        }
        let err = (old_ke_tot - new_ke_tot).abs()
            / f_max_mesa(f_max_mesa(new_ke_tot, 1.0), old_ke_tot);
        model.aux.mesh_adjust_ke_conservation = err;
        // `star/private/mesh_adjust.f90:2173-2180`.
        if mw.trace_mesh_adjust_error_in_conservation {
            trace_conservation(
                "mesh adjust error in conservation of KE",
                model.model_number,
                [err, new_ke_tot, old_ke_tot],
            );
            if err > 1.0e-10 {
                return Err(conservation_err_too_large(2178, "do_v"));
            }
        }
    }

    if model.controls.u_flag {
        let mut old_ke = vec![0.0_f64; nz_old];
        let mut old_ke_tot = 0.0_f64;
        for k in 0..nz_old {
            old_ke[k] = dq_old[k] * u_old[k] * u_old[k];
            old_ke_tot += old_ke[k];
        }
        for k in 0..nz {
            if unchanged_face_for_vel(k, &cell_type) {
                model.u[k] = u_old[comes_from[k]];
                continue;
            }
            let (ke_sum, _dq_s) = adjust1_control_volume(
                k + 1,
                nz,
                nz_old,
                &comes_from,
                &xout_old,
                &xout_new,
                &dq_old,
                model.dq[k],
                &old_ke,
                false,
                true,
            )?;
            let mut u_new = (ke_sum / model.dq[k]).sqrt();
            if u_old[comes_from[k]] < 0.0 {
                u_new = -u_new;
            }
            model.u[k] = u_new;
        }
        let new_ke_tot: f64 =
            model.dq.iter().zip(&model.u).map(|(d, &u)| d * u * u).sum();
        let err = (old_ke_tot - new_ke_tot).abs()
            / f_max_mesa(f_max_mesa(new_ke_tot, 1.0), old_ke_tot);
        model.aux.mesh_adjust_ke_conservation = err;
        // `star/private/mesh_adjust.f90:2422-2429`.
        if mw.trace_mesh_adjust_error_in_conservation {
            trace_conservation(
                "mesh adjust error in conservation of KE",
                model.model_number,
                [err, new_ke_tot, old_ke_tot],
            );
            if err > 1.0e-10 {
                return Err(conservation_err_too_large(2427, "do_u"));
            }
        }
    }
    crate::io::phase_tap::remesh_sub("post_vel", model, None, false);

    if model.controls.rsp2_flag {
        let mut old_et = vec![0.0_f64; nz_old];
        let mut old_et_tot = 0.0_f64;
        for k in 0..nz_old {
            old_et[k] = dq_old[k] * spyres_math::pow2(w_old[k]);
            old_et_tot += old_et[k];
        }
        for k in 0..nz {
            if unchanged_face_for_vel(k, &cell_type) {
                let wk = w_old[comes_from[k]];
                model.aux.rsp.w[k] = wk;
                model.aux.etrb[k] = spyres_math::pow2(wk);
                continue;
            }
            let (et_sum, _dq_s) = adjust1_control_volume(
                k + 1,
                nz,
                nz_old,
                &comes_from,
                &xout_old,
                &xout_new,
                &dq_old,
                model.dq[k],
                &old_et,
                false,
                true,
            )?;
            let wk = f_max_mesa(et_sum / model.dq[k], 0.0).sqrt();
            model.aux.rsp.w[k] = wk;
            model.aux.etrb[k] = spyres_math::pow2(wk);
        }
        let new_et_tot: f64 = model
            .dq
            .iter()
            .zip(&model.aux.etrb)
            .map(|(d, &et)| d * et)
            .sum();
        let err = (old_et_tot - new_et_tot).abs()
            / f_max_mesa(old_et_tot, f_max_mesa(new_et_tot, 1.0));
        model.aux.mesh_adjust_eturb_conservation = err;
        // `star/private/mesh_adjust.f90:2714-2721`.
        if mw.trace_mesh_adjust_error_in_conservation {
            trace_conservation(
                "mesh adjust error in conservation of turbulent energy",
                model.model_number,
                [err, new_et_tot, old_et_tot],
            );
            if err > 1.0e-10 {
                return Err(conservation_err_too_large(2719, "do_etrb"));
            }
        }

        if model.layout.i_hp.is_some() {
            let hp_center = *hp_face_old.get(nz_old - 1).ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "do_Hp_face: hp_face len {} < nz_old {} \
                     (star/private/mesh_adjust.f90:2626-2627; #169)",
                    hp_face_old.len(),
                    nz_old
                ))
            })?;
            do_interp_pt_val(
                nz,
                nz_old,
                nzlo1,
                nzhi1,
                &mut model.aux.rsp.hp_face,
                &hp_face_old,
                hp_center,
                &xq_old_plus1,
                &xq_new_slice,
                false,
            )?;
        }
    }

    // `adjust_omega` runs after `do_etrb`/`do_Hp_face` and before the
    // `mlt_vc` interpolation (`star/private/mesh_adjust.f90:232-242`).
    // Upstream runs `adjust1_omega` unconditionally for every face `k = 1..nz`
    // without a `cell_type` shortcut (`star/private/mesh_adjust.f90:232-236,
    // 1943-2112`), so `xout_new`/`dqbar` rounding enters `j_rot` even on
    // `CellType::Unchanged` faces.
    if model.controls.rotation_flag {
        let max_w = model.controls.mix_wind.w_div_wcrit_max;
        let max_w2 = model.controls.mix_wind.w_div_wcrit_max2;
        for k in 0..nz {
            let (j_tot, dq_s) = adjust1_control_volume(
                k + 1,
                nz,
                nz_old,
                &comes_from,
                &xout_old,
                &xout_new,
                &dqbar_old,
                dqbar[k],
                &j_rot_old,
                true,
                false,
            )?;
            // `s% j_rot(k) = j_tot/dq_sum` (`star/private/mesh_adjust.f90:2097`).
            let jr = j_tot / dq_s;
            // Verbatim `adjust1_omega` (`star/private/mesh_adjust.f90:2097-2103`):
            // compute `w_div_w_crit_roche` from `j_rot`, update `i_rot` from
            // `xh` (`ln_r`), and set `omega = j_rot / i_rot`.
            model.j_rot[k] = jr;
            let r00 = spyres_math::exp(model.ln_r[k]);
            model.aux.w_div_wc[k] = crate::hydro::rotation::w_div_w_roche_jrot(
                r00,
                model.m[k],
                model.j_rot[k],
                model.cgrav[k],
                max_w,
                max_w2,
                model.controls.w_div_wc_flag,
            );
            // `update1_i_rot_from_xh` blends with `s% omega(k)` before this
            // routine sets it (`mesh_adjust.f90:2102-2103`,
            // `hydro_rotation.f90:317-336`).
            let held = model.aux.remesh_omega_storage.read(k);
            model.omega[k] = omega_read_by_i_rot_blend(
                model,
                held,
                OmegaReadSite::Remesh(incoming),
                k,
            )?;
            crate::hydro::rotation::update1_i_rot_from_xh(model, k);
            model.omega[k] = model.j_rot[k] / model.aux.i_rot[k];
        }
        if model.controls.d_omega_flag {
            // `prv% D_omega` holds `nz_old` values whenever `D_omega_flag`
            // is set (`star/private/mesh_adjust.f90:237-241`); shorter
            // storage has no defined values to interpolate (#169).
            if d_omega_old.len() < nz_old {
                return Err(StarError::InvalidInput(format!(
                    "do_mesh_adjust: D_omega_flag is set but D_omega holds {} of nz_old = {nz_old} values (star/private/mesh_adjust.f90:237-241; #169)",
                    d_omega_old.len()
                )));
            }
            model.aux.rotmix.d_omega.resize(nz, 0.0);
            do_interp_pt_val(
                nz,
                nz_old,
                nzlo1,
                nzhi1,
                &mut model.aux.rotmix.d_omega,
                &d_omega_old,
                0.0,
                &xq_old_plus1,
                &xq_new_slice,
                true,
            )?;
        }
    }
    do_interp_pt_val(
        nz,
        nz_old,
        nzlo1,
        nzhi1,
        &mut model.mlt_vc,
        &mlt_vc_old,
        0.0,
        &xq_old_plus1,
        &xq_new_slice,
        true,
    )?;
    do_interp_pt_val(
        nz,
        nz_old,
        nzlo1,
        nzhi1,
        &mut model.d_mix,
        &d_mix_old,
        0.0,
        &xq_old_plus1,
        &xq_new_slice,
        true,
    )?;

    let (xa_c0, xa_c1) = compute_upstream_xa_lpp(
        &dq_old,
        &xa_old,
        nz_old,
        species,
        nzlo_old0,
        nzhi_old0 + 1,
    );

    let total_internal_energy1: f64 =
        dq_old.iter().zip(&energy_old).map(|(d, e)| d * e).sum();

    for k in 0..nz {
        if matches!(cell_type[k], CellType::Unchanged | CellType::Revised) {
            let ko = comes_from[k];
            model.xa[k * species..(k + 1) * species]
                .copy_from_slice(&xa_old[ko * species..(ko + 1) * species]);
            continue;
        }
        let xq_outer = model.xq[k];
        let cell_dq = if k + 1 == nz {
            1.0 - xq_outer
        } else {
            model.dq[k]
        };
        // `k_old = max(comes_from(k)-1,1)` (`star/private/mesh_adjust.f90:1247`).
        let k_old_start = comes_from[k].saturating_sub(1);
        let row = &mut model.xa[k * species..(k + 1) * species];
        for (j, slot) in row.iter_mut().enumerate() {
            let tot_j = get_xq_integral_col(
                k_old_start,
                nz_old,
                &xq_old,
                xq_outer,
                cell_dq,
                2,
                species,
                j,
                &xa_c0,
                &xa_c1,
                None,
            )?;
            *slot = tot_j / cell_dq;
        }
        // Any `ierr` from `do_xa` ends in `stop` (`star/private/mesh_adjust.f90:306-308`):
        // an abundance out of range (`:1270-1272`), a bad sum (`:1304-1310`)
        // or a sum away from 1 (`:1317-1320`).
        if let Some(bad) =
            row.iter().find(|&&x| x > 1.0 + 1.0e-8 || x < -1.0e-8)
        {
            return Err(StarError::InvalidInput(format!(
                "do_xa out-of-range abundance {bad} at zone {} (star/private/mesh_adjust.f90:1270-1272)",
                k + 1
            )));
        }
        let xa_sum: f64 = row.iter().sum();
        if is_bad(xa_sum) || (1.0 - xa_sum).abs() > 1.0e-3 {
            return Err(StarError::InvalidInput(format!(
                "do_xa sum deviation xa_sum={xa_sum} at zone {} (star/private/mesh_adjust.f90:1304-1320)",
                k + 1
            )));
        }
        for slot in row.iter_mut() {
            *slot /= xa_sum;
        }
    }

    let catalog = NuclideCatalog::builtin_ref();
    for k in 0..nz {
        let xa_k = &model.xa[k * species..(k + 1) * species];
        let comp = get_composition_info(
            catalog,
            &model.chem_id,
            xa_k,
            model.controls.use_mass_corrections,
        )
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "do_mesh_adjust composition error at zone {}: {e}",
                k + 1
            ))
        })?;
        model.xh_mass[k] = comp.xh;
        model.yhe_mass[k] = comp.xhe;
        model.z_mass[k] = comp.xz;
        model.abar[k] = comp.abar;
        model.zbar[k] = comp.zbar;
        model.z2bar[k] = comp.z2bar;
        model.z53bar[k] = comp.z53bar;
        model.ye[k] = comp.ye;
        model.aux.mass_correction[k] = comp.mass_correction;
        model.r[k] = spyres_math::exp(model.ln_r[k]);
    }
    model.set_m_grav_and_grav()?;

    crate::io::phase_tap::remesh_sub("post_comp_rot", model, None, true);

    let mut energy_new = vec![0.0; nz];
    for k in 0..nz {
        let k_old = comes_from[k];
        do1_lnt(
            model,
            k,
            k_old,
            nz_old,
            species,
            &cell_type,
            &xq_old,
            &dq_old,
            &eta_old,
            &energy_old,
            &lnt_old,
            &specific_pe_old,
            &specific_ke_old,
            &density_new,
            &mut energy_new,
        )?;
        // `star/private/mesh_adjust.f90:351-355`.
        if is_bad(energy_new[k]) || is_bad(model.dq[k]) {
            return Err(StarError::InvalidInput(format!(
                "mesh adjust: bad energy_new or dq at zone {}: energy_new = {}, dq = {} (star/private/mesh_adjust.f90:351-355)",
                k + 1,
                energy_new[k],
                model.dq[k]
            )));
        }
    }

    let total_internal_energy2: f64 =
        model.dq.iter().zip(&energy_new).map(|(d, e)| d * e).sum();
    let ie_err = (total_internal_energy1 - total_internal_energy2).abs()
        / f_max_mesa(
            f_max_mesa(1.0, total_internal_energy1.abs()),
            total_internal_energy2.abs(),
        );
    model.aux.mesh_adjust_ie_conservation = ie_err;
    // `star/private/mesh_adjust.f90:366-375`.
    if mw.trace_mesh_adjust_error_in_conservation {
        trace_conservation(
            "mesh adjust error in conservation of IE",
            model.model_number,
            [ie_err, total_internal_energy2, total_internal_energy1],
        );
        if ie_err > 1.0e-8 {
            show_errors(
                &cell_type,
                &comes_from,
                &model.dq[..nz],
                &energy_new,
                &dq_old,
                &energy_old,
                nz_old,
            )?;
            return Err(conservation_err_too_large(373, "mesh adjust"));
        }
    }
    crate::io::phase_tap::remesh_sub(
        "post_lnt",
        model,
        Some(&energy_new),
        true,
    );

    // `check_species_conservation` (`mesh_adjust.f90:469-498`).
    for j in 0..species {
        let old_total: f64 = (0..nz_old)
            .map(|k| xa_old[k * species + j] * dq_old[k])
            .sum();
        if old_total < 1.0e-9 {
            continue;
        }
        let new_total: f64 = (0..nz)
            .map(|k| model.xa[k * species + j] * model.dq[k])
            .sum();
        if (new_total - old_total).abs() > 1.0e-4 {
            return Err(StarError::InvalidInput(format!(
                "check_species_conservation failed for species index {j}: old={old_total}, new={new_total}"
            )));
        }
    }

    // Upstream compares `J_tot2` with `J_tot1` and on a mismatch sets its
    // local `ierr = -1` and returns `remesh = keep_going`
    // (`star/private/adjust_mesh.f90:490-505`): the remeshed model is kept and
    // the step goes on, so there is nothing to do here.

    model.pack_xh();
    crate::io::phase_tap::remesh_exit(model);
    if finish {
        model.aux.okay_to_set_mlt_vc = false;
        // `skip_set_cz_bdy_mass = .true.` as in the `set_vars` of
        // `prepare_for_new_step` (`evolve.f90:377, 1891`, `hydro_vars.f90:81`).
        model.aux.mixing.have_new_generation = false;
        let hydro_res = set_hydro_vars(model, false, false);
        model.aux.okay_to_set_mlt_vc = prev_okay_mlt_vc;
        model.aux.mixing.have_new_generation = prev_have_new_generation;
        hydro_res?;
    } else {
        // `remesh` sets `need_to_setvars` (`adjust_mesh_split_merge.f90:505`,
        // `evolve.f90:1973`) and leaves the variables to `prepare_for_new_step`.
        model.aux.need_to_setvars = true;
    }

    if finish {
        model.save_start_values()?;
        model.save_old_values();
        model.star_age_old = age_old;
        model.dt_old = dt_old;
        model.mstar_old = mstar_old;
    }
    Ok(())
}

/// Fails as upstream's `do1_lnT` does on a bad `energy_old(k_old)`:
/// `mesa_error` (`star/private/mesh_adjust.f90:1360-1363, 1396-1399,
/// 1406-1410`).
fn check_energy_old(energy_old: &[f64], k_old: usize) -> Result<(), StarError> {
    if is_bad(energy_old[k_old]) {
        return Err(StarError::InvalidInput(format!(
            "debug: mesh adjust: do1_lnT: energy_old({}) = {} (star/private/mesh_adjust.f90:1360-1363)",
            k_old + 1,
            energy_old[k_old]
        )));
    }
    Ok(())
}

/// `do1_lnT` (`star/private/mesh_adjust.f90:1327-1510`) for new cell `k`,
/// writing `ln_t(k)`, `energy(k)` and `energy_new(k)`. Any `ierr` it returns
/// ends in `mesa_error` in `do_mesh_adjust` (`:345-350`), so failures are
/// errors here.
#[allow(clippy::too_many_arguments)]
fn do1_lnt(
    model: &mut StarModel,
    k: usize,
    k_old: usize,
    nz_old: usize,
    species: usize,
    cell_type: &[CellType],
    xq_old: &[f64],
    dq_old: &[f64],
    eta_old: &[f64],
    energy_old: &[f64],
    lnt_old: &[f64],
    specific_pe_old: &[f64],
    specific_ke_old: &[f64],
    density_new: &[f64],
    energy_new: &mut [f64],
) -> Result<(), StarError> {
    let mw = &model.controls.mix_wind;
    let get_t_from_e = mw.mesh_adjust_get_t_from_e;
    let max_rel_delta_ie = mw.max_rel_delta_ie_for_mesh_total_energy_balance;
    if cell_type[k] == CellType::Unchanged {
        model.ln_t[k] = lnt_old[k_old];
        energy_new[k] = energy_old[k_old];
        model.energy[k] = energy_new[k];
        return check_energy_old(energy_old, k_old);
    }
    let xq_outer = model.xq[k];
    let cell_dq = model.dq[k];
    let avg_lnt = if cell_type[k] == CellType::Revised {
        // Upstream `star/private/mesh_adjust.f90:1371` indexes `xh_old(:, k)`
        // with the new cell index `k` instead of `k_old = comes_from(k)`.
        *lnt_old.get(k).ok_or_else(|| {
            StarError::InvalidInput(format!(
                "do1_lnT: CellType::Revised zone {} exceeds lnt_old len {} \
                 (star/private/mesh_adjust.f90:1371; #169, #1416)",
                k + 1,
                lnt_old.len()
            ))
        })?
    } else {
        get_old_value_integral(
            k_old, nz_old, xq_old, dq_old, xq_outer, cell_dq, lnt_old,
        )? / cell_dq
    };
    // `ierr = -1` (`mesa_error` under `stop_for_bad_nums`), then
    // `mesa_error` in the caller (`star/private/mesh_adjust.f90:1384-1391`).
    if is_bad(avg_lnt) || avg_lnt < 0.0 || avg_lnt > 100.0 {
        return Err(StarError::InvalidInput(format!(
            "mesh adjust: do1_lnT: avg_lnT = {avg_lnt} at zone {} (star/private/mesh_adjust.f90:1384-1391)",
            k + 1
        )));
    }

    if !get_t_from_e || eta_old[k_old] >= ETA_LIMIT_FOR_MESH_ADJUST {
        model.ln_t[k] = avg_lnt;
        energy_new[k] = energy_old[k_old];
        model.energy[k] = energy_new[k];
        return check_energy_old(energy_old, k_old);
    }

    let avg_energy = if cell_type[k] == CellType::Revised {
        energy_old[k_old]
    } else {
        get_old_value_integral(
            k_old, nz_old, xq_old, dq_old, xq_outer, cell_dq, energy_old,
        )? / cell_dq
    };

    let target_e = if max_rel_delta_ie == 0.0 {
        avg_energy
    } else {
        let avg_pe = if cell_type[k] == CellType::Revised {
            specific_pe_old[k_old]
        } else {
            get_old_value_integral(
                k_old,
                nz_old,
                xq_old,
                dq_old,
                xq_outer,
                cell_dq,
                specific_pe_old,
            )? / cell_dq
        };
        let avg_ke = if cell_type[k] == CellType::Revised {
            specific_ke_old[k_old]
        } else {
            get_old_value_integral(
                k_old,
                nz_old,
                xq_old,
                dq_old,
                xq_outer,
                cell_dq,
                specific_ke_old,
            )? / cell_dq
        };
        let new_pe = cell_specific_pe(model, k);
        let new_ke = cell_specific_ke(model, k);
        let max_delta = avg_energy * max_rel_delta_ie;
        let mut delta_e = avg_pe + avg_ke - (new_pe + new_ke);
        if delta_e.abs() > max_delta {
            // `sign(max_delta_energy,delta_energy)` (`mesh_adjust.f90:1477`).
            delta_e = max_delta.abs().copysign(delta_e);
        }
        let cand = avg_energy + delta_e;
        if cand <= 0.0 {
            avg_energy
        } else {
            cand
        }
    };
    energy_new[k] = target_e;

    let rho_k = density_new[k];
    let log_rho = spyres_math::log10(rho_k);
    let xa_k = model.xa[k * species..(k + 1) * species].to_vec();
    let new_lnt = if let Some(lnt_sol) =
        set_lnt_for_energy(model, &xa_k, log_rho, target_e, avg_lnt)?
    {
        lnt_sol
    } else {
        energy_new[k] = energy_old[k_old];
        avg_lnt
    };
    model.ln_t[k] = new_lnt;
    model.energy[k] = energy_new[k];
    Ok(())
}

/// Conservatively projects `model` onto `dq_new` (`remesh` / `do_mesh_adjust`
/// in `star/private/adjust_mesh.f90` and `star/private/mesh_adjust.f90`, or
/// `remesh_split_merge` when `use_split_merge_amr` is active).
///
/// # Errors
/// Returns [`StarError`] if `dq_new` has fewer than 2 zones, conservation checks
/// fail, or EOS inversion encounters an invalid state.
pub fn remap_onto_dq(
    model: &mut StarModel,
    dq_new: &[f64],
) -> Result<(), StarError> {
    if let Some(outcome) = model.aux.planned_mesh.take() {
        match outcome {
            PlannedMeshOutcome::DeferredError(err) => return Err(err),
            PlannedMeshOutcome::SplitMergeAmr { raw_dq_old }
                if f64_slices_bit_eq(&raw_dq_old, &model.dq) =>
            {
                let _ = crate::mesh::split_merge::remesh_split_merge(model)?;
                return Ok(());
            }
            PlannedMeshOutcome::Standard(plan)
                if plan.nz_old == model.nz
                    && f64_slices_bit_eq(&plan.raw_dq_old, &model.dq)
                    && (f64_slices_bit_eq(&plan.dq_new, dq_new)
                        || (plan.num_splits == 0
                            && plan.num_merges == 0
                            && f64_slices_bit_eq(
                                &plan.raw_dq_old,
                                dq_new,
                            ))) =>
            {
                // Upstream `star/private/adjust_mesh.f90:155-159, 280` copies
                // `mesh_max_allowed_ratio = s% mesh_max_allowed_ratio` before
                // clamping `s% mesh_max_allowed_ratio = 2.5d0`, so the first
                // remesh uses the unclamped value and subsequent calls see `2.5`
                // (`#250` under `#169`).
                if model.controls.mix_wind.mesh_max_allowed_ratio < 2.5 {
                    model.with_internal_controls_diff(
                        "adjust_mesh:mesh_max_allowed_ratio:l155",
                        "star/private/adjust_mesh.f90:155-159,280",
                        |c| c.mix_wind.mesh_max_allowed_ratio = 2.5,
                    );
                }
                return execute_adjust_mesh_from_plan(model, *plan);
            }
            _ => {}
        }
    }

    let plan = build_plan_for_given_dq(model, dq_new)?;
    execute_adjust_mesh_from_plan(model, plan)
}

/// Strips the outermost `nz_old - nz_new` zones from `model` without altering
/// interior zone values (`do_prune_mesh_surface` in
/// `star/private/mesh_adjust.f90:553-640`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nz_new == 0` or `nz_new > model.nz`.
pub fn do_prune_mesh_surface(
    model: &mut StarModel,
    nz_new: usize,
) -> Result<(), StarError> {
    let nz_old = model.nz;
    if nz_new == 0 || nz_new > nz_old {
        return Err(StarError::InvalidInput(format!(
            "do_prune_mesh_surface invalid nz_new={nz_new} for nz_old={nz_old}"
        )));
    }
    let skip = nz_old - nz_new;
    if skip == 0 {
        return Ok(());
    }
    let species = model.species;
    let nvar = model.layout.nvar_hydro;
    // `s% mstar = prv% m(1 + skip)`, `s% xmstar = s% mstar - prv% M_center`
    // (`star/private/remove_shells.f90:1087-1088`).
    let new_mstar = model.m[skip];
    let new_xmstar = new_mstar - model.m_center;
    let dm_kept: Vec<f64> = model.dm[skip..nz_old].to_vec();

    // Upstream copies `xh`, `xa`, `lnT`, `D_mix` and `mlt_vc` always, the
    // rotation arrays under `rotation_flag`, `D_omega` under `D_omega_flag`
    // and `dPdr_dRhodr_info` under `RTI_flag`
    // (`star/private/mesh_adjust.f90:584-618`). Storage shorter than
    // `nz_old` has no defined values to copy (#169).
    let short = |name: &str, len: usize, need: usize| {
        StarError::InvalidInput(format!(
            "do_prune_mesh_surface: {name} holds {len} of {need} values (star/private/mesh_adjust.f90:584-618; #169)"
        ))
    };
    if model.xh.len() < nz_old * nvar {
        return Err(short("xh", model.xh.len(), nz_old * nvar));
    }
    let mut required: Vec<(&str, usize)> = vec![
        ("lnT", model.ln_t.len()),
        ("D_mix", model.d_mix.len()),
        ("mlt_vc", model.mlt_vc.len()),
    ];
    if model.controls.rotation_flag {
        required.push(("j_rot", model.j_rot.len()));
        required.push(("i_rot", model.aux.i_rot.len()));
        required.push(("omega", model.omega.len()));
    }
    if model.controls.d_omega_flag {
        required.push(("D_omega", model.aux.rotmix.d_omega.len()));
    }
    if model.controls.rti_flag {
        required.push(("dPdr_dRhodr_info", model.aux.dpdr_drhodr_info.len()));
    }
    if let Some(&(name, len)) = required.iter().find(|(_, len)| *len < nz_old) {
        return Err(short(name, len, nz_old));
    }

    // `star/private/mesh_adjust.f90:584-592`: `xh` and `xa`.
    model
        .xa
        .copy_within((skip * species)..(nz_old * species), 0);
    model.xh.copy_within((skip * nvar)..(nz_old * nvar), 0);
    // `prune1` (`:622-629`) on exactly upstream's arrays and gates
    // (`:594-618`). The other arrays keep their first `nz` values, as
    // `resize_star_info_arrays` leaves them (`remove_shells.f90:1073`), until
    // `finish_load_model` sets them again.
    let prune1 = |p: &mut Vec<f64>| p.copy_within(skip..nz_old, 0);
    prune1(&mut model.ln_t);
    prune1(&mut model.d_mix);
    prune1(&mut model.mlt_vc);
    if model.controls.rotation_flag {
        prune1(&mut model.j_rot);
        // `prune1_ad(s% i_rot, ...)` (`:599, 631-638`).
        model.aux.i_rot.copy_within(skip..nz_old, 0);
        prune1(&mut model.omega);
        let rm = &mut model.aux.rotmix;
        for v in [
            &mut rm.nu_st,
            &mut rm.d_st,
            &mut rm.d_dsi,
            &mut rm.d_sh,
            &mut rm.d_ssi,
            &mut rm.d_es,
            &mut rm.d_gsf,
        ] {
            if v.len() < nz_old {
                return Err(short("rotation mixing", v.len(), nz_old));
            }
            prune1(v);
        }
    }
    if model.controls.d_omega_flag {
        prune1(&mut model.aux.rotmix.d_omega);
    }
    if model.controls.rti_flag {
        prune1(&mut model.aux.dpdr_drhodr_info);
    }
    // `resize_star_info_arrays` gives every array `nz` entries; `resize_zones`
    // does not cover these.
    let rm = &mut model.aux.rotmix;
    for v in [
        &mut rm.nu_st,
        &mut rm.d_st,
        &mut rm.d_dsi,
        &mut rm.d_sh,
        &mut rm.d_ssi,
        &mut rm.d_es,
        &mut rm.d_gsf,
        &mut rm.d_omega,
    ] {
        v.truncate(nz_new);
    }
    model.resize_zones(nz_new);
    model.mstar = new_mstar;
    model.xmstar = new_xmstar;
    model.q[0] = 1.0;
    for k in 0..nz_new {
        model.dq[k] = dm_kept[k] / new_xmstar;
        if k > 0 {
            model.q[k] = model.q[k - 1] - model.dq[k - 1];
        }
    }
    model.dq[nz_new - 1] = model.q[nz_new - 1];
    model.xq[0] = 0.0;
    for k in 0..nz_new {
        model.dm[k] = model.dq[k] * new_xmstar;
        model.m[k] = model.q[k] * new_xmstar + model.m_center;
        if k + 1 < nz_new {
            model.xq[k + 1] = model.xq[k] + model.dq[k];
        }
    }
    model.set_dm_bar();
    model.set_m_grav_and_grav()?;
    model.try_unpack_xh()?;
    Ok(())
}

#[cfg(test)]
#[path = "../unit_tests/inline/mesh_remap.rs"]
mod tests;
