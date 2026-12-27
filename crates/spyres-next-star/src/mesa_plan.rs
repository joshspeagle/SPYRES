// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's mesh planner (`#2225`, lab): `do_mesh_plan` of
//! `star/private/mesh_plan.f90` (`pick_new_points`, `pick_next_dq`,
//! `pick1_dq`, `round_off_xq`, `split1`, `smooth_new_points`) on the
//! remesher's mesh functions, as an alternative to the target-per-cell plan
//! of [`crate::remesh::StarMesh`].
//!
//! The walk starts at the surface and picks each new face as far inward as
//! every mesh function allows: a function may change by at most its
//! `delta_gval_max` from its value at the new face, read on the old cells'
//! values placed at their outer faces (`pick1_dq`). An old cell is merged
//! with the next only when the allowed step, cut to `0.9` of itself when it
//! exceeds `1.5` old cells, still passes the next old face; the ratio pass
//! then splits any new cell more than `mesh_max_allowed_ratio` times a
//! neighbour, undoing merges first (`split1`). MESA reads the functions
//! after three passes of a three-point average in cell index
//! (`smooth_gvals`, `adjust_mesh_support.f90:366-397`), so a pair of small
//! cells between larger ones keeps about one cell's change each and is
//! not merged.
//!
//! Arrays here are 1-based like the Fortran (index 0 unused), so that the
//! transcription can be read line by line against the source.

// MESA compares faces for exact equality (an old face copied into the new
// mesh), and the names follow the Fortran's.
#![allow(clippy::float_cmp, clippy::similar_names, clippy::needless_range_loop)]

use spyres_next_num::{Exact, MathPolicy};

/// Inputs of [`plan`], over `nz` old cells, surface first.
#[derive(Debug, Clone)]
pub struct PlanInput {
    /// Old cells' `dq` (fractions of the mass above the centre), `nz`.
    pub dq: Vec<f64>,
    /// Mesh functions, each `nz` values (already smoothed, see
    /// [`smooth_gvals`]).
    pub gvals: Vec<Vec<f64>>,
    /// Whether each function is a composition function (floor
    /// `min_dq_for_xa`).
    pub is_xa: Vec<bool>,
    /// Whether each function is a temperature function (floor
    /// `min_dq_for_logT`).
    pub is_log_t: Vec<bool>,
    /// Allowed change of every function per cell, times the effective
    /// `mesh_delta_coeff`, `nz`.
    pub delta_gval_max: Vec<f64>,
    /// `do_not_split` per cell, `nz` (`adjust_mesh.f90:231-236`).
    pub do_not_split: Vec<bool>,
    /// Mass fractions, cell-major (`xa[k * ns + j]`), `nz * ns`.
    pub xa: Vec<f64>,
    /// Number of species.
    pub ns: usize,
    /// Whether face `k` (the top of cell `k`) is convective (MESA's
    /// `mixing_type(k) == convective_mixing`), `nz`.
    pub convective: Vec<bool>,
    /// Whether `gradr(k) > grada(k)` (MESA's test for the convective
    /// composition floor, `mesh_plan.f90:643-649`), `nz`.
    pub gradr_above_grada: Vec<bool>,
    /// `min_dq_for_xa`.
    pub min_dq_for_xa: f64,
    /// `min_dq_for_xa_convective`.
    pub min_dq_for_xa_convective: f64,
    /// `max_delta_x_for_merge`.
    pub max_delta_x_for_merge: f64,
    /// Radii of the faces (cm), `nz` (face `k` the top of cell `k`).
    pub r: Vec<f64>,
    /// `ln r` of the faces, `nz`.
    pub ln_r: Vec<f64>,
    /// Radius of the inner boundary (cm).
    pub r_center: f64,
    /// Sound speed per cell (cm s^-1), `nz` (read only where
    /// `min_dr_div_cs` acts).
    pub csound: Vec<f64>,
    /// `mesh_min_dlnR`.
    pub min_dlnr: f64,
    /// `mesh_min_dr_div_cs` (off when not positive).
    pub min_dr_div_cs: f64,
    /// `mesh_min_dr_div_dRstar` (off when not positive).
    pub min_dr_div_drstar: f64,
    /// `merge_if_dlnR_too_small`.
    pub merge_if_dlnr_too_small: bool,
    /// `merge_if_dr_div_cs_too_small`.
    pub merge_if_dr_div_cs_too_small: bool,
    /// `merge_if_dr_div_dRstar_too_small`.
    pub merge_if_dr_div_drstar_too_small: bool,
    /// `min_dq`.
    pub min_dq: f64,
    /// `min_dq_for_split`.
    pub min_dq_for_split: f64,
    /// `min_dq_for_logT`.
    pub min_dq_for_log_t: f64,
    /// `max_dq * mesh_delta_coeff`.
    pub max_dq: f64,
    /// `mesh_max_allowed_ratio`.
    pub max_ratio: f64,
    /// `max_center_cell_dq * mesh_delta_coeff`.
    pub max_center_cell_dq: f64,
    /// `max_surface_cell_dq * mesh_delta_coeff`.
    pub max_surface_cell_dq: f64,
    /// `min_surface_cell_dq * mesh_delta_coeff`.
    pub min_surface_cell_dq: f64,
    /// `max_num_subcells`.
    pub max_num_subcells: usize,
    /// `max_num_merge_cells`.
    pub max_num_merge_cells: usize,
    /// `max_num_merge_surface_cells`.
    pub max_num_merge_surface_cells: usize,
    /// `max_allowed_nz` (`0`: no limit).
    pub max_allowed_nz: usize,
}

/// MESA's new mesh: `dq_new` and `comes_from` (0-based old cell of each
/// new cell's outer face), surface first.
#[derive(Debug, Clone, PartialEq)]
pub struct Plan {
    /// New cells' `dq`.
    pub dq: Vec<f64>,
    /// The old cell holding each new cell's outer face (0-based).
    pub comes_from: Vec<usize>,
    /// New cells' outer faces as fractions of the mass from the surface.
    pub xq: Vec<f64>,
}

/// Three passes of MESA's three-point average in cell index
/// (`smooth_gvals`, `adjust_mesh_support.f90:366-397`).
#[must_use]
pub fn smooth_gvals(g: &[f64]) -> Vec<f64> {
    let nz = g.len();
    if nz < 2 {
        return g.to_vec();
    }
    let pass = |src: &[f64], dst: &mut [f64]| {
        dst[0] = (2.0 * src[0] + src[1]) / 3.0;
        for k in 1..nz - 1 {
            dst[k] = (src[k - 1] + src[k] + src[k + 1]) / 3.0;
        }
        dst[nz - 1] = (2.0 * src[nz - 1] + src[nz - 2]) / 3.0;
    };
    let mut src = g.to_vec();
    let mut out = vec![0.0; nz];
    pass(&src, &mut out);
    pass(&out, &mut src);
    pass(&src, &mut out);
    out
}

/// Fortran's `maxloc`: the first index of the largest value.
fn maxloc(v: &[f64]) -> usize {
    let mut best = 0;
    for (i, x) in v.iter().enumerate() {
        if *x > v[best] {
            best = i;
        }
    }
    best
}

/// `find0` of `num_lib`: where the line through `(x1, y1)` and `(x2, y2)`
/// crosses zero.
fn find0(x1: f64, y1: f64, x2: f64, y2: f64) -> f64 {
    (x1 * y2 - x2 * y1) / (y2 - y1)
}

struct Old<'a> {
    inp: &'a PlanInput,
    nz: usize,
    /// 1-based.
    dq: Vec<f64>,
    xq: Vec<f64>,
}

impl<'a> Old<'a> {
    /// The old mesh as the planner reads it, 1-based: the centre cell
    /// takes the rest of 1 (`adjust_mesh.f90:242-262`), then `set_xqs`.
    fn new(inp: &'a PlanInput) -> Result<Self, String> {
        let nz = inp.dq.len();
        let mut dq = vec![0.0; nz + 1];
        dq[1..].copy_from_slice(&inp.dq);
        let rest: f64 = dq[1..nz].iter().sum();
        let tmp = dq[nz];
        dq[nz] = 1.0 - rest;
        if dq[nz] <= 0.0 {
            dq[nz] = tmp;
            let s: f64 = dq[1..].iter().sum();
            for d in &mut dq[1..] {
                *d /= s;
            }
            let rest: f64 = dq[1..nz].iter().sum();
            dq[nz] = 1.0 - rest;
            if dq[nz] <= 0.0 {
                return Err("mesa_plan: the centre cell's dq is not positive"
                    .to_owned());
            }
        }
        let mut xq = vec![0.0; nz + 1];
        for k in 2..=nz {
            xq[k] = xq[k - 1] + dq[k - 1];
        }
        Ok(Old { inp, nz, dq, xq })
    }

    /// `force_merge_with_one_more` (`mesh_plan.f90:817-880`) for the new
    /// cell from `x0` to the old face `k_old_next`.
    fn force_merge(&self, k_old: usize, k_old_next: usize, x0: f64) -> bool {
        let p = self.inp;
        let nz = self.nz;
        let min_dr = p.min_dr_div_drstar * (p.r[0] - p.r_center);
        let at_start = x0 <= self.xq[k_old];
        let to_centre = k_old_next == nz;
        let mut force = false;
        if self.dq[k_old] < p.min_dq {
            force = true;
        } else if p.merge_if_dlnr_too_small {
            if at_start
                && p.ln_r[k_old - 1] - p.ln_r[k_old_next - 1] < p.min_dlnr
            {
                force = true;
            } else if to_centre && p.r_center > 0.0 {
                force =
                    p.ln_r[k_old_next - 1] - Exact::ln(p.r_center) < p.min_dlnr;
            }
        }
        if !force && p.merge_if_dr_div_cs_too_small {
            if at_start
                && p.r[k_old - 1] - p.r[k_old_next - 1]
                    < p.min_dr_div_cs * p.csound[k_old - 1]
            {
                force = true;
            } else if to_centre {
                force = p.r[k_old_next - 1] - p.r_center
                    < p.min_dr_div_cs * p.csound[k_old_next - 1];
            }
        }
        if !force && p.merge_if_dr_div_drstar_too_small {
            if at_start && p.r[k_old - 1] - p.r[k_old_next - 1] < min_dr {
                force = true;
            } else if to_centre {
                force = p.r[k_old_next - 1] - p.r_center < min_dr;
            }
        }
        force
    }

    fn g(&self, k: usize, j: usize) -> f64 {
        self.inp.gvals[j][k - 1]
    }
    fn dgm(&self, k: usize) -> f64 {
        self.inp.delta_gval_max[k - 1]
    }
    fn do_not_split(&self, k: usize) -> bool {
        self.inp.do_not_split[k - 1]
    }

    /// `okay_to_split1` (`mesh_plan.f90:430-470`).
    fn okay_to_split1(
        &self,
        k_old: usize,
        dq_new: f64,
        remaining: f64,
    ) -> bool {
        let p = self.inp;
        if self.do_not_split(k_old) {
            return false;
        }
        if dq_new.max(remaining) < p.min_dq_for_split.max(2.0 * p.min_dq) {
            return false;
        }
        if 0.0 < remaining && dq_new > 0.99 * remaining {
            return false;
        }
        if k_old < self.nz {
            let r_r = p.r[k_old - 1];
            let r_l = p.r[k_old];
            let dr_old = r_r - r_l;
            let min_dr = p.csound[k_old - 1] * p.min_dr_div_cs;
            if dr_old * dq_new / self.dq[k_old] < 2.0 * min_dr {
                return false; // sound crossing time would be too small
            }
            let min_dr = p.min_dr_div_drstar * (p.r[0] - p.r_center);
            if dr_old * dq_new / self.dq[k_old] < 2.0 * min_dr {
                return false; // new dr would be too small
            }
            if p.min_dlnr > 0.0 {
                let dln_r_new =
                    Exact::ln((r_l + dr_old * dq_new / self.dq[k_old]) / r_l);
                if dln_r_new < 2.0 * p.min_dlnr {
                    return false;
                }
            }
        }
        true
    }

    /// The merge block at old face `kk` (1-based): a composition change
    /// above `max_delta_x_for_merge`, a change of the dominant species or
    /// a convective boundary (`mesh_plan.f90:785-797`; MESA's crystal
    /// boundary needs phase separation, which this engine does not run).
    fn no_merge_at(&self, kk: usize) -> bool {
        let p = self.inp;
        let ns = p.ns;
        let a = &p.xa[(kk - 1) * ns..kk * ns];
        let b = &p.xa[(kk - 2) * ns..(kk - 1) * ns];
        let dx = a
            .iter()
            .zip(b)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0_f64, f64::max);
        let bdy = kk != self.nz && p.convective[kk - 1] != p.convective[kk];
        dx > p.max_delta_x_for_merge || maxloc(a) != maxloc(b) || bdy
    }

    /// `round_off_xq` (`mesh_plan.f90:1248-1299`): `(xq, sz)`.
    fn round_off_xq(
        &self,
        k_old: usize,
        xq: f64,
    ) -> Result<(f64, f64), String> {
        let nz = self.nz;
        let knxt = if xq >= self.xq[nz] {
            nz + 1
        } else {
            let j = (1..=k_old).rev().find(|&k| self.xq[k] <= xq).ok_or_else(
                || "mesa_plan: round_off_xq: xq above the surface".to_owned(),
            )? + 1;
            if j <= 1 {
                return Err(
                    "mesa_plan: round_off_xq: no old face at or above xq"
                        .to_owned(),
                );
            }
            (j..=nz).find(|&k| self.xq[k] > xq).ok_or_else(|| {
                "mesa_plan: round_off_xq: no old face below xq".to_owned()
            })?
        };
        let n = self.inp.max_num_subcells;
        let dq = xq - self.xq[knxt - 1];
        #[allow(clippy::cast_precision_loss)]
        let sz = self.dq[knxt - 1] / n as f64;
        let tmp = (dq / sz).min(f64::from(i32::MAX));
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let mut i = (tmp.floor() as usize).max(1);
        if knxt > nz {
            i = i.min(n / 2);
        }
        #[allow(clippy::cast_precision_loss)]
        let dq = i as f64 * sz;
        if dq <= 0.0 {
            return Err(
                "mesa_plan: round_off_xq: subcell size not positive".to_owned()
            );
        }
        Ok((self.xq[knxt - 1] + dq, sz))
    }

    /// `pick1_dq` (`mesh_plan.f90:1081-1245`).
    #[allow(clippy::too_many_arguments)]
    fn pick1_dq(
        &self,
        j: usize,
        next_dq_max: f64,
        default: f64,
        k_old: usize,
        xq_new: f64,
        min_dq_for_xa: f64,
    ) -> Result<f64, String> {
        let p = self.inp;
        let nz = self.nz;
        let mut dq_sum = 0.0;
        let dval = self.g(k_old, j) - self.g(k_old + 1, j);
        let gnew = self.g(k_old + 1, j)
            + dval * (self.xq[k_old + 1] - xq_new) / self.dq[k_old];
        let dgnew = self.dgm(k_old).min(self.dgm(k_old + 1));
        let gmax = gnew + dgnew;
        let gmin = gnew - dgnew;
        let mut k = k_old + 1;
        while k <= nz {
            let gk = self.g(k, j);
            let gkm1 = self.g(k - 1, j);
            if gk <= gmax && gk >= gmin {
                if self.xq[k - 1] >= xq_new {
                    dq_sum += self.dq[k - 1];
                } else {
                    if dq_sum != 0.0 {
                        return Err("mesa_plan: pick1_dq: dq_sum not zero before the first cell".to_owned());
                    }
                    dq_sum = self.xq[k] - xq_new;
                }
                if !dq_sum.is_finite() {
                    return Err("mesa_plan: pick1_dq: bad dq_sum".to_owned());
                }
                if dq_sum >= next_dq_max {
                    break;
                }
                if dq_sum >= default {
                    dq_sum = default;
                    break;
                }
                if k < nz {
                    k += 1;
                    continue;
                }
                // Pick a location inside the centre zone.
                let dq_next = if gkm1 < gk {
                    find0(0.0, gkm1 - gmax, self.dq[k - 1], gk - gmax)
                } else if gkm1 > gk {
                    find0(0.0, gkm1 - gmin, self.dq[k - 1], gk - gmin)
                } else {
                    dq_sum = default;
                    break;
                };
                if dq_next > 1.0 - (xq_new + p.min_dq) {
                    dq_sum = default;
                } else {
                    dq_sum += dq_next;
                }
                break;
            }
            let dq_next = if gk > gmax {
                find0(0.0, gkm1 - gmax, self.dq[k - 1], gk - gmax)
            } else {
                find0(0.0, gkm1 - gmin, self.dq[k - 1], gk - gmin)
            };
            if !dq_next.is_finite() {
                return Err("mesa_plan: pick1_dq: bad dq_next".to_owned());
            }
            if self.xq[k - 1] >= xq_new {
                dq_sum += dq_next;
            } else {
                if dq_sum != 0.0 {
                    return Err("mesa_plan: pick1_dq: dq_sum not zero before the first cell".to_owned());
                }
                dq_sum = dq_next - (xq_new - self.xq[k - 1]);
            }
            break;
        }
        dq_sum = p.min_dq.max(dq_sum);
        let (xq, sz) = self.round_off_xq(k_old, xq_new + dq_sum)?;
        let mut out = p.min_dq.max(sz).max(xq - xq_new);
        if p.is_xa[j] && out < min_dq_for_xa {
            out = min_dq_for_xa;
        }
        if p.is_log_t[j] && out < p.min_dq_for_log_t {
            out = p.min_dq_for_log_t;
        }
        Ok(out)
    }
}

/// MESA's plan on `inp` (`do_mesh_plan`).
///
/// # Errors
///
/// Where MESA's `do_mesh_plan` returns an error (`ierr /= 0`).
///
/// # Panics
///
/// Fewer than three old cells, or inputs of different lengths.
#[allow(clippy::too_many_lines)] // one transcription of pick_new_points
pub fn plan(inp: &PlanInput) -> Result<Plan, String> {
    let nz = inp.dq.len();
    assert!(nz >= 3, "mesa_plan needs at least 3 cells");
    for g in &inp.gvals {
        assert_eq!(g.len(), nz);
    }
    let old = Old::new(inp)?;
    let p = inp;
    let min_dq = p.min_dq;
    let max_dq_cntr =
        1e-20_f64.max(p.max_center_cell_dq).max(0.75 * old.dq[nz]);
    let ng = p.gvals.len();

    // pick_new_points (mesh_plan.f90:600-960), 1-based new arrays.
    let mut xq_new = vec![0.0, 0.0];
    let mut dq_new = vec![0.0];
    let mut comes_from = vec![0, 1];
    let mut k_old = 1;
    let mut k_new = 1;
    loop {
        let k_old_init = k_old;
        let next_dq_max = if k_new == 1 {
            p.max_surface_cell_dq
        } else {
            dq_new[k_new - 1] * p.max_ratio
        };
        let x0: f64 = xq_new[k_new];
        let min_dq_for_xa = if p.gradr_above_grada[k_old - 1]
            && p.min_dq_for_xa_convective > 0.0
        {
            p.min_dq_for_xa_convective
        } else {
            p.min_dq_for_xa
        };
        // pick_next_dq (mesh_plan.f90:1004-1078).
        let mut next_dq = if k_new == 1 {
            1.0_f64.min(Exact::sqrt(min_dq))
        } else if k_new <= 20 {
            (1.0 - x0).min(10.0 * dq_new[k_new - 1])
        } else {
            1.0 - x0
        };
        if k_old == nz {
            let mut d = min_dq.max((1.0 - x0) - max_dq_cntr);
            for i in 1..=10_u32 {
                if 1.0 - x0 <= max_dq_cntr * f64::from(i) {
                    d = (1.0 - x0) / f64::from(i);
                    break;
                }
            }
            next_dq = d;
        } else {
            let default = next_dq;
            let mut least = f64::INFINITY;
            for j in 0..ng {
                let d = old.pick1_dq(
                    j,
                    next_dq_max,
                    default,
                    k_old,
                    x0,
                    min_dq_for_xa,
                )?;
                if d < least {
                    least = d;
                }
            }
            next_dq = min_dq.max(next_dq.min(least));
        }
        let max_merge = if k_new == 1 {
            p.max_num_merge_surface_cells
        } else {
            p.max_num_merge_cells
        };
        let remaining = if k_old < nz {
            old.xq[k_old + 1] - x0
        } else {
            1.0 - x0
        };
        if next_dq < remaining && !old.okay_to_split1(k_old, next_dq, remaining)
        {
            next_dq = remaining;
        }
        if next_dq > p.max_dq && x0 == old.xq[k_old] {
            for i in (k_old + 1..=nz).rev() {
                if old.xq[i] - x0 <= p.max_dq {
                    next_dq = old.xq[i] - x0;
                    break;
                }
            }
        }
        if next_dq > p.max_dq {
            next_dq = old.xq[k_old] + old.dq[k_old] - x0;
        }
        if k_new == 1 && next_dq > p.max_surface_cell_dq {
            next_dq = p.max_surface_cell_dq;
        }
        if k_old == 1 && next_dq < p.min_surface_cell_dq {
            next_dq = p.min_surface_cell_dq;
        }
        let mut next_xq = x0 + next_dq;
        if next_xq > 1.0 - min_dq {
            next_xq = f64::midpoint(1.0, x0);
            if k_old < nz && old.xq[k_old + 1] > next_xq {
                next_xq = old.xq[k_old + 1];
            }
            next_dq = next_xq - x0;
        }
        if k_old < nz {
            let k_old_next;
            if x0 == old.xq[k_old] && next_dq > old.dq[k_old] - min_dq / 2.0 {
                // Consider a merge (mesh_ok_to_merge, no k_old limits).
                if next_dq > 1.5 * old.dq[k_old] {
                    next_dq *= 0.9;
                    next_xq = x0 + next_dq;
                }
                let k_max = nz.min(k_old + max_merge);
                let mut kn = k_max;
                for kk in k_old + 1..=k_max {
                    if old.no_merge_at(kk) {
                        kn = kk - 1;
                        break;
                    } else if next_xq <= old.xq[kk] + min_dq / 2.0 {
                        kn = (k_old + 1).max(kk - 1);
                        break;
                    }
                }
                k_old_next = kn.max(k_old + 1);
                next_xq = old.xq[k_old_next];
                next_dq = next_xq - x0;
            } else if next_xq >= old.xq[k_old + 1] - min_dq / 2.0 {
                // The final subcell of a split finishes the parent cell.
                k_old_next = k_old + 1;
                next_xq = old.xq[k_old_next];
                next_dq = next_xq - x0;
            } else {
                k_old_next = k_old;
            }
            // force_merge_with_one_more (mesh_plan.f90:817-880).
            let mut k_old_next = k_old_next;
            if next_xq == old.xq[k_old_next]
                && old.force_merge(k_old, k_old_next, x0)
            {
                k_old_next += 1;
                next_xq = if k_old_next < nz {
                    old.xq[k_old_next]
                } else {
                    1.0
                };
                next_dq = next_xq - x0;
            }
            // A forced merge into the centre ends the walk (next_xq = 1).
            k_old = k_old_next.min(nz);
        }
        comes_from[k_new] = k_old_init;
        if 1.0 - x0 < max_dq_cntr || 1.0 - next_xq < min_dq {
            dq_new.push(1.0 - x0);
            break;
        }
        dq_new.push(next_dq);
        if next_xq < x0 {
            return Err("mesa_plan: next_xq below xq_new".to_owned());
        }
        let dq_sum: f64 = dq_new[1..=k_new].iter().sum();
        k_new += 1;
        if p.max_allowed_nz > 0 && k_new > p.max_allowed_nz {
            return Err(format!(
                "mesa_plan: tried to exceed max_allowed_nz {}",
                p.max_allowed_nz
            ));
        }
        xq_new.push(next_xq);
        comes_from.push(0);
        if (next_xq - dq_sum).abs() > 1e-6 {
            return Err(format!(
                "mesa_plan: |xq_new - sum of dq_new| = {} > 1e-6",
                (next_xq - dq_sum).abs()
            ));
        }
        while k_old < nz && old.xq[k_old + 1] <= next_xq {
            k_old += 1;
        }
    }

    let mut new = NewMesh {
        old: &old,
        xq: xq_new,
        dq: dq_new,
        cf: comes_from,
    };
    // do_mesh_plan: split the surface cell down to its limit, then smooth.
    while new.dq[1]
        > p.max_surface_cell_dq
            .max(2.0 * min_dq)
            .max(p.min_dq_for_split)
    {
        new.split1(1)?;
    }
    new.smooth_new_points()?;
    Ok(Plan {
        dq: new.dq[1..].to_vec(),
        comes_from: new.cf[1..].iter().map(|k| k - 1).collect(),
        xq: new.xq[1..].to_vec(),
    })
}

struct NewMesh<'a, 'b> {
    old: &'a Old<'b>,
    xq: Vec<f64>,
    dq: Vec<f64>,
    cf: Vec<usize>,
}

impl NewMesh<'_, '_> {
    fn nz_new(&self) -> usize {
        self.dq.len() - 1
    }

    /// `split1` (`mesh_plan.f90:300-420`).
    fn split1(&mut self, k: usize) -> Result<(), String> {
        let old = self.old;
        let nz_old = old.nz;
        let k_old = self.cf[k];
        let min_dq = old.inp.min_dq;
        let mut from_merger = self.xq[k] == old.xq[k_old]
            && self.dq[k] > old.dq[k_old] + min_dq * 1e-3;
        let mut k_old_last = 0;
        if from_merger {
            if k == self.nz_new() {
                k_old_last = nz_old;
            } else {
                let xq_end = self.xq[k + 1];
                for kk in k_old + 1..=nz_old {
                    if old.xq[kk] == xq_end {
                        k_old_last = kk - 1;
                        break;
                    }
                    if old.xq[kk] > xq_end {
                        return Err("mesa_plan: split1: old faces do not meet the merged cell's end".to_owned());
                    }
                }
                if k_old_last == k_old {
                    from_merger = false;
                } else if k_old_last < k_old {
                    return Err(
                        "mesa_plan: split1: last old cell before the first"
                            .to_owned(),
                    );
                }
            }
        }
        let max_allowed_nz = old.inp.max_allowed_nz;
        if max_allowed_nz > 0 && self.nz_new() + 1 > max_allowed_nz {
            return Err(format!(
                "mesa_plan: split1: tried to exceed max_allowed_nz {max_allowed_nz}"
            ));
        }
        self.xq.insert(k + 1, self.xq[k]);
        self.dq.insert(k + 1, self.dq[k]);
        self.cf.insert(k + 1, self.cf[k]);
        if from_merger {
            let xq_mid = self.xq[k] + self.dq[k] * 0.5;
            let mut split_at = k_old_last;
            for kk in k_old + 1..=k_old_last {
                if old.xq[kk] >= xq_mid {
                    split_at = if old.xq[kk] - xq_mid < xq_mid - old.xq[kk - 1]
                    {
                        kk
                    } else {
                        kk - 1
                    };
                    break;
                }
            }
            self.cf[k + 1] = split_at;
            self.xq[k + 1] = old.xq[split_at];
            self.dq[k] = old.dq[k_old..split_at].iter().sum();
            self.dq[k + 1] = old.dq[split_at..=k_old_last].iter().sum();
        } else {
            self.dq[k] *= 0.5;
            self.dq[k + 1] = self.dq[k];
            self.xq[k + 1] = self.xq[k] + self.dq[k];
            self.cf[k + 1] = nz_old;
            for ko in self.cf[k]..nz_old {
                if self.xq[k + 1] <= old.xq[ko + 1] {
                    self.cf[k + 1] = ko;
                    break;
                }
            }
        }
        Ok(())
    }

    /// `smooth_new_points` (`mesh_plan.f90:526-600`).
    fn smooth_new_points(&mut self) -> Result<(), String> {
        let alfa = self.old.inp.max_ratio;
        let max_dq = self.old.inp.max_dq;
        loop {
            if self.dq[1] > alfa * self.dq[2]
                && self.old.okay_to_split1(1, self.dq[1], 0.0)
            {
                self.split1(1)?;
                continue;
            }
            let mut done = true;
            let mut k = 2;
            while k != self.nz_new() {
                let k_old = self.cf[k];
                if self.old.okay_to_split1(k_old, self.dq[k], 0.0)
                    && (self.dq[k] > max_dq
                        || self.dq[k] > alfa * self.dq[k + 1]
                        || self.dq[k] > alfa * self.dq[k - 1])
                {
                    self.split1(k)?;
                    done = false;
                } else {
                    k += 1;
                }
            }
            if done {
                break;
            }
            done = true;
            let mut k = self.nz_new() - 1;
            while k != 1 {
                if self.old.okay_to_split1(self.cf[k], self.dq[k], 0.0)
                    && (self.dq[k] > alfa * self.dq[k + 1]
                        || self.dq[k] > alfa * self.dq[k - 1])
                {
                    self.split1(k)?;
                    done = false;
                    k += 1;
                } else {
                    k -= 1;
                }
            }
            if done {
                break;
            }
        }
        Ok(())
    }
}

/// One group of old cells in a plan: `(first old cell, new cells, old
/// cells)`.
pub type Fate = (usize, usize, usize);

/// MESA's merge decision alone (`pick_new_points`, `mesh_plan.f90:
/// 600-880`), for a plan that splits and keeps cells by its own rule: a
/// new cell that starts at an old cell's outer face takes as many old
/// cells as the walk there would give it. The allowed step is the
/// smallest of `pick1_dq` over the smoothed mesh functions, at most
/// `mesh_max_allowed_ratio` times the new cell above and floored at
/// `min_dq`; above `max_dq` it is cut to whole old cells within `max_dq`;
/// above 1.5 old cells it is cut to 0.9 of itself ("to avoid split-merge
/// flip-flops"); it then takes every old face it passes, up to
/// `max_num_merge_cells` and not across a merge block (`no_merge_at`),
/// plus one more where `force_merge_with_one_more` asks.
pub struct Merges<'a> {
    old: Old<'a>,
}

impl<'a> Merges<'a> {
    /// The decision on the old mesh of `inp`.
    ///
    /// # Errors
    ///
    /// The centre cell's share of the mass is not positive.
    pub fn new(inp: &'a PlanInput) -> Result<Self, String> {
        Ok(Merges {
            old: Old::new(inp)?,
        })
    }

    /// The number of old cells (`1`: no merge) of the new cell that starts
    /// at the outer face of old cell `k` (0-based, below the surface cell
    /// and above the centre cell), with `prev_dq` the fraction of the star
    /// in the new cell above it and `k_new` its 1-based index.
    ///
    /// # Errors
    ///
    /// `pick1_dq` fails as in [`plan`].
    pub fn count(
        &self,
        k: usize,
        prev_dq: f64,
        k_new: usize,
    ) -> Result<usize, String> {
        let old = &self.old;
        let p = old.inp;
        let nz = old.nz;
        let k_old = k + 1;
        if k_old <= 1 || k_old >= nz || k_new <= 1 {
            return Ok(1);
        }
        let min_dq = p.min_dq;
        let x0 = old.xq[k_old];
        let next_dq_max = prev_dq * p.max_ratio;
        let min_dq_for_xa = if p.gradr_above_grada[k_old - 1]
            && p.min_dq_for_xa_convective > 0.0
        {
            p.min_dq_for_xa_convective
        } else {
            p.min_dq_for_xa
        };
        let default = if k_new <= 20 {
            (1.0 - x0).min(10.0 * prev_dq)
        } else {
            1.0 - x0
        };
        let mut least = f64::INFINITY;
        for j in 0..p.gvals.len() {
            let d = old.pick1_dq(
                j,
                next_dq_max,
                default,
                k_old,
                x0,
                min_dq_for_xa,
            )?;
            if d < least {
                least = d;
            }
        }
        let mut next_dq = min_dq.max(default.min(least));
        // A step below the cell keeps or splits it (okay_to_split1 can
        // only raise it to the cell): no merge.
        if next_dq > p.max_dq {
            for i in (k_old + 1..=nz).rev() {
                if old.xq[i] - x0 <= p.max_dq {
                    next_dq = old.xq[i] - x0;
                    break;
                }
            }
        }
        if next_dq > p.max_dq {
            next_dq = old.dq[k_old];
        }
        let mut next_xq = x0 + next_dq;
        if next_xq > 1.0 - min_dq {
            next_xq = f64::midpoint(1.0, x0);
            if old.xq[k_old + 1] > next_xq {
                next_xq = old.xq[k_old + 1];
            }
            next_dq = next_xq - x0;
        }
        let mut k_old_next = k_old + 1;
        if next_dq > old.dq[k_old] - min_dq / 2.0 {
            if next_dq > 1.5 * old.dq[k_old] {
                next_dq *= 0.9;
                next_xq = x0 + next_dq;
            }
            let k_max = nz.min(k_old + p.max_num_merge_cells);
            let mut kn = k_max;
            for kk in k_old + 1..=k_max {
                if old.no_merge_at(kk) {
                    kn = kk - 1;
                    break;
                } else if next_xq <= old.xq[kk] + min_dq / 2.0 {
                    kn = (k_old + 1).max(kk - 1);
                    break;
                }
            }
            k_old_next = kn.max(k_old + 1);
        }
        if old.force_merge(k_old, k_old_next, x0) {
            k_old_next += 1;
        }
        Ok(k_old_next.min(nz) - k_old)
    }
}

/// The old cells' fates in `plan`, surface first: `(k, n_new, merged)` per
/// group, where a group is one old cell cut into `n_new` cells
/// (`merged = 1`) or `merged` old cells joined into one; `None` when a new
/// cell straddles an old face other than by a whole-cell merge. `equal`
/// reports whether every split cuts its old cell into equal parts.
#[must_use]
pub fn fates(old_dq: &[f64], plan: &Plan) -> Option<(Vec<Fate>, bool)> {
    let nz = old_dq.len();
    // Old faces as the planner saw them (set_xqs after the centre fix).
    let mut xq = vec![0.0; nz];
    let rest: f64 = old_dq[..nz - 1].iter().sum();
    let mut dq = old_dq.to_vec();
    dq[nz - 1] = 1.0 - rest;
    for k in 1..nz {
        xq[k] = xq[k - 1] + dq[k - 1];
    }
    let mut out = Vec::new();
    let mut equal = true;
    let n_new = plan.dq.len();
    let mut i = 0;
    let mut k = 0;
    while k < nz {
        if i >= n_new || plan.xq[i] != xq[k] {
            return None;
        }
        // New cells from i whose outer faces lie in old cell k.
        let end = if k + 1 < nz { xq[k + 1] } else { 1.0 };
        let mut j = i + 1;
        while j < n_new && plan.xq[j] < end && plan.comes_from[j] == k {
            j += 1;
        }
        if j - i > 1 {
            let first = plan.dq[i];
            if plan.dq[i..j]
                .iter()
                .any(|d| (d - first).abs() > 1e-12 * first)
            {
                equal = false;
            }
            out.push((k, j - i, 1));
            k += 1;
            i = j;
            continue;
        }
        // One new cell from face k: how many old cells it covers.
        let next = if i + 1 < n_new { plan.xq[i + 1] } else { 1.0 };
        let mut m = 1;
        while k + m < nz && xq[k + m] < next {
            m += 1;
        }
        if k + m < nz && xq[k + m] != next {
            return None;
        }
        out.push((k, 1, m));
        k += m;
        i += 1;
    }
    (i == n_new).then_some((out, equal))
}
