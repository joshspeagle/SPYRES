// SPDX-License-Identifier: GPL-3.0-or-later
//! Carry-the-gap-forward nuclear energy coupling (`STAR_BURN_ROW=carry` /
//! `carry_half`).
//!
//! Tracks the per-cell mismatch between the burn's released nuclear energy
//! `E_c[k]` and the bare structure nuclear energy `E_s_bare[k]` (erg/cell)
//! across accepted steps, and injects a constant-in-`(ln_rho, ln_t)` source
//! `eps_carry[k] = alpha * G_{n-1,remapped}[k] / (dm[k] * dt)` on the next
//! step:
//!
//! - `G_n[k] = (1 - alpha) * G_{n-1,remapped}[k] + (E_c[k] - E_s_bare[k])`
//! - `E_s_tot[k] = E_s_bare[k] + alpha * G_{n-1,remapped}[k]`
//! - Telescoping identity: `sum_{n=1..N} (E_s_tot - E_c) == -G_N` identically
//!   for every `alpha` (including `1.0` and `0.5`).
//!
//! Committed state is never mutated during a try or retry — only on permanent
//! acceptance after the step's energy-limit retry check passes.

use std::sync::{Arc, Mutex};

use crate::snap::{Reader, Writer};

/// Mode for `STAR_BURN_ROW=carry` / `carry_half`.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum CarryGapMode {
    /// Disabled (default): zero overhead, bit-identical to unmodified runs.
    #[default]
    Off,
    /// Full carry (`alpha = 1.0`).
    Full,
    /// Half carry (`alpha = 0.5`).
    Half,
}

impl CarryGapMode {
    /// Fraction of the committed gap injected on the next step.
    #[must_use]
    pub const fn alpha(self) -> f64 {
        match self {
            Self::Off => 0.0,
            Self::Full => 1.0,
            Self::Half => 0.5,
        }
    }

    /// Whether carry-the-gap-forward is active.
    #[must_use]
    pub const fn is_on(self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Cumulative ringing and conservation telemetry printed in `run.txt`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CarryGapTelemetry {
    /// Number of accepted steps committed.
    pub steps: u64,
    /// Sum of `E_c` (erg) over committed steps.
    pub sum_c: f64,
    /// Sum of `E_s_tot` (erg) over committed steps.
    pub sum_s_tot: f64,
    /// Sum of `E_s_tot - E_c` (erg) over committed steps.
    pub sum_gap: f64,
    /// Remaining committed gap `sum_k G_n[k]` (erg).
    pub carry_end: f64,
    /// Cell-level sign flips of `raw_gap` across consecutive active steps.
    pub cell_sign_flips: u64,
    /// Count of active cell pairs checked for sign flips.
    pub cell_active_pairs: u64,
    /// Step-level sign flips of `sum_k raw_gap[k]`.
    pub step_sign_flips: u64,
    /// Count of step pairs checked for sign flips.
    pub step_active_pairs: u64,
    /// Largest `|eps_carry[k] / eps_nuc_bare[k]|` on active burning cells.
    pub max_eps_carry_rel: f64,
}

impl CarryGapTelemetry {
    /// Formats the `run.txt` summary line.
    #[must_use]
    pub fn format_summary(&self, mode: CarryGapMode) -> String {
        let sum_gap_rel = if self.sum_c.abs() > 0.0 {
            self.sum_gap / self.sum_c
        } else {
            0.0
        };
        let carry_end_rel = if self.sum_c.abs() > 0.0 {
            self.carry_end / self.sum_c
        } else {
            0.0
        };
        let cell_pct = if self.cell_active_pairs > 0 {
            100.0 * self.cell_sign_flips as f64 / self.cell_active_pairs as f64
        } else {
            0.0
        };
        let step_pct = if self.step_active_pairs > 0 {
            100.0 * self.step_sign_flips as f64 / self.step_active_pairs as f64
        } else {
            0.0
        };
        format!(
            "burn_row (carry): alpha={} steps={} sum_gap/sum_c={sum_gap_rel:+.3e} carry_end/sum_c={carry_end_rel:+.3e} cell_sign_flips={}/{} ({cell_pct:.1}%) step_sign_flips={}/{} ({step_pct:.1}%) max_|eps_carry/eps_nuc|={:.3e}",
            mode.alpha(),
            self.steps,
            self.cell_sign_flips,
            self.cell_active_pairs,
            self.step_sign_flips,
            self.step_active_pairs,
            self.max_eps_carry_rel,
        )
    }

    fn write_snapshot(&self, w: &mut Writer) {
        w.count(self.steps as usize)
            .num(self.sum_c)
            .num(self.sum_s_tot)
            .num(self.sum_gap)
            .num(self.carry_end)
            .count(self.cell_sign_flips as usize)
            .count(self.cell_active_pairs as usize)
            .count(self.step_sign_flips as usize)
            .count(self.step_active_pairs as usize)
            .num(self.max_eps_carry_rel);
    }

    fn read_snapshot(r: &mut Reader<'_>) -> Result<Self, String> {
        Ok(Self {
            steps: r.count()? as u64,
            sum_c: r.num()?,
            sum_s_tot: r.num()?,
            sum_gap: r.num()?,
            carry_end: r.num()?,
            cell_sign_flips: r.count()? as u64,
            cell_active_pairs: r.count()? as u64,
            step_sign_flips: r.count()? as u64,
            step_active_pairs: r.count()? as u64,
            max_eps_carry_rel: r.num()?,
        })
    }
}

/// Committed carry-gap state (never mutated during a try) plus try-scoped
/// per-cell burn energy written by `compose`.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct CarryGapRecord {
    /// Cell masses (g, surface-first) of the committed mesh.
    pub dm_prev: Vec<f64>,
    /// Committed carried energy gap per cell (erg).
    pub gap_erg: Vec<f64>,
    /// Sign (`-1`, `0`, `+1`) of the previous accepted step's raw gap per cell.
    pub prev_raw_gap_sign: Vec<i8>,
    /// Sign (`-1`, `0`, `+1`) of the previous accepted step's summed raw gap.
    pub prev_step_gap_sign: i8,
    /// Whether `prev_step_gap_sign` holds a committed non-zero step sign.
    pub has_prev_step_sign: bool,
    /// Cumulative telemetry across accepted steps.
    pub telemetry: CarryGapTelemetry,
    /// Try-scoped mesh of the latest `compose` pass (never snapshotted).
    pub try_dm: Vec<f64>,
    /// Try-scoped per-cell burn energy `E_c[k]` (erg) from `compose`.
    pub try_e_comp: Vec<f64>,
}

/// Shared handle connecting `Composer`, `StarStructure`, and `run.rs`.
#[derive(Clone, Debug, Default)]
pub struct SharedCarryGap(pub Arc<Mutex<CarryGapRecord>>);

impl PartialEq for SharedCarryGap {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::ops::Deref for SharedCarryGap {
    type Target = Arc<Mutex<CarryGapRecord>>;

    fn deref(&self) -> &Self::Target {
        &self.0
    }
}

fn same_dm(a: &[f64], b: &[f64]) -> bool {
    a.len() == b.len()
        && a.iter().zip(b).all(|(x, y)| x.to_bits() == y.to_bits())
}

fn sign_i8(v: f64) -> i8 {
    if v > 0.0 {
        1
    } else if v < 0.0 {
        -1
    } else {
        0
    }
}

/// Cell mass edges `[inner, outer)` measured from the centre, surface-first.
fn cell_edges_from_center(dm: &[f64]) -> Vec<(f64, f64)> {
    let mut out = vec![(0.0, 0.0); dm.len()];
    let mut below = 0.0;
    for k in (0..dm.len()).rev() {
        out[k] = (below, below + dm[k]);
        below += dm[k];
    }
    out
}

/// Conservatively remaps an extensive per-cell quantity `gap_old` (erg/cell)
/// from `dm_old` to `dm_new` (both surface-first) by mass-overlap fraction
/// `(overlap_mass / dm_old[j]) * gap_old[j]`.
///
/// Whenever total mass matches, `sum_k out[k] == sum_j gap_old[j]` to rounding
/// (`<= 1e-15`). Extra mass beyond the old outer edge receives `0.0`.
#[must_use]
pub fn remap_extensive(
    dm_old: &[f64],
    gap_old: &[f64],
    dm_new: &[f64],
) -> Vec<f64> {
    let n_new = dm_new.len();
    let n_old = dm_old.len().min(gap_old.len());
    if n_new == 0 || n_old == 0 {
        return vec![0.0; n_new];
    }
    if same_dm(&dm_old[..n_old], dm_new) {
        return gap_old[..n_old].to_vec();
    }
    let old_e = cell_edges_from_center(&dm_old[..n_old]);
    let new_e = cell_edges_from_center(dm_new);
    let mut out = vec![0.0; n_new];
    let mut j = n_old; // walk from center (n_old - 1) toward surface (0)
    let mut k = n_new;
    while j > 0 && k > 0 {
        let (oj, nj) = (j - 1, k - 1);
        let (a0, a1) = old_e[oj];
        let (b0, b1) = new_e[nj];
        let lo = a0.max(b0);
        let hi = a1.min(b1);
        if hi > lo && dm_old[oj] > 0.0 {
            out[nj] += ((hi - lo) / dm_old[oj]) * gap_old[oj];
        }
        if a1 <= b1 {
            j -= 1;
        }
        if b1 <= a1 {
            k -= 1;
        }
    }
    out
}

/// Remaps discrete cell signs (`-1`, `0`, `+1`) by selecting the sign of the
/// old cell with the largest mass overlap with each new cell.
#[must_use]
pub fn remap_signs(
    dm_old: &[f64],
    signs_old: &[i8],
    dm_new: &[f64],
) -> Vec<i8> {
    let n_new = dm_new.len();
    let n_old = dm_old.len().min(signs_old.len());
    if n_new == 0 || n_old == 0 {
        return vec![0; n_new];
    }
    if same_dm(&dm_old[..n_old], dm_new) {
        return signs_old[..n_old].to_vec();
    }
    let old_e = cell_edges_from_center(&dm_old[..n_old]);
    let new_e = cell_edges_from_center(dm_new);
    let mut out = vec![0_i8; n_new];
    let mut best_ov = vec![0.0_f64; n_new];
    let mut j = n_old;
    let mut k = n_new;
    while j > 0 && k > 0 {
        let (oj, nj) = (j - 1, k - 1);
        let lo = old_e[oj].0.max(new_e[nj].0);
        let hi = old_e[oj].1.min(new_e[nj].1);
        let ov = hi - lo;
        if ov > best_ov[nj] {
            best_ov[nj] = ov;
            out[nj] = signs_old[oj];
        }
        if old_e[oj].1 <= new_e[nj].1 {
            j -= 1;
        }
        if new_e[nj].1 <= old_e[oj].1 {
            k -= 1;
        }
    }
    out
}

/// Computes the read-only per-cell carry heating rate
/// `eps_carry[k] = alpha * gap_remapped[k] / (dm[k] * dt)` (erg g^-1 s^-1)
/// for a try with cell masses `dm` and step `dt` without mutating committed
/// state.
#[must_use]
pub fn eps_carry_for_step(
    mode: CarryGapMode,
    state: &CarryGapRecord,
    dm: &[f64],
    dt: f64,
) -> Vec<f64> {
    let nz = dm.len();
    let alpha = mode.alpha();
    if alpha == 0.0 || dt <= 0.0 || state.gap_erg.is_empty() || nz == 0 {
        return vec![0.0; nz];
    }
    let remapped = remap_extensive(&state.dm_prev, &state.gap_erg, dm);
    (0..nz)
        .map(|k| {
            let m = dm[k];
            if m > 0.0 {
                alpha * remapped[k] / (m * dt)
            } else {
                0.0
            }
        })
        .collect()
}

impl CarryGapRecord {
    /// Records the latest `compose` try's per-cell burn energy `e_comp` (erg)
    /// without mutating committed gap state.
    pub fn record_try_comp(&mut self, dm: &[f64], e_comp: Vec<f64>) {
        self.try_dm.clear();
        self.try_dm.extend_from_slice(dm);
        self.try_e_comp = e_comp;
    }

    /// Commits an accepted step, updating `gap_erg`, sign history, and
    /// telemetry. Uses `try_e_comp` when `try_dm` matches `dm` bitwise (and
    /// zeroes otherwise, e.g. a still step with no burn/mix), clearing the
    /// try-scoped buffer afterwards.
    pub fn commit_step(
        &mut self,
        mode: CarryGapMode,
        dm: &[f64],
        dt: f64,
        e_struct_bare: &[f64],
        eps_carry: Option<&[f64]>,
    ) {
        if !mode.is_on() {
            return;
        }
        let nz = dm.len();
        let e_comp: Vec<f64> =
            if self.try_e_comp.len() == nz && same_dm(&self.try_dm, dm) {
                std::mem::take(&mut self.try_e_comp)
            } else {
                self.try_e_comp.clear();
                vec![0.0; nz]
            };
        self.try_dm.clear();
        self.commit_with_comp(mode, dm, dt, &e_comp, e_struct_bare, eps_carry);
    }

    /// Explicit commit entry point taking per-cell `e_comp` and `e_struct_bare`
    /// (erg/cell) directly.
    pub fn commit_with_comp(
        &mut self,
        mode: CarryGapMode,
        dm: &[f64],
        dt: f64,
        e_comp: &[f64],
        e_struct_bare: &[f64],
        eps_carry: Option<&[f64]>,
    ) {
        let alpha = mode.alpha();
        let nz = dm.len();
        let g_prev = remap_extensive(&self.dm_prev, &self.gap_erg, dm);
        let prev_signs =
            remap_signs(&self.dm_prev, &self.prev_raw_gap_sign, dm);

        let max_abs_ec =
            e_comp.iter().fold(0.0_f64, |acc, &v| acc.max(v.abs()));
        let active_floor = 1.0e-6 * max_abs_ec;

        let mut g_next = Vec::with_capacity(nz);
        let mut next_signs = Vec::with_capacity(nz);
        let mut sum_c = 0.0_f64;
        let mut sum_s_tot = 0.0_f64;
        let mut sum_raw_gap = 0.0_f64;
        let mut sum_g_next = 0.0_f64;

        for k in 0..nz {
            let ec = e_comp[k];
            let es_bare = e_struct_bare[k];
            let eps_c =
                eps_carry.and_then(|v| v.get(k)).copied().unwrap_or(0.0);
            let applied = if dt > 0.0 && dm[k] > 0.0 {
                dt * dm[k] * eps_c
            } else {
                0.0
            };
            let es_tot = es_bare + applied;
            let raw_gap = ec - es_bare;
            let gn = (1.0 - alpha) * g_prev[k] + raw_gap;

            g_next.push(gn);
            let sgn = sign_i8(raw_gap);
            next_signs.push(sgn);

            sum_c += ec;
            sum_s_tot += es_tot;
            sum_raw_gap += raw_gap;
            sum_g_next += gn;

            if max_abs_ec > 0.0 && ec.abs() > active_floor {
                let ps = prev_signs[k];
                if ps != 0 && sgn != 0 {
                    self.telemetry.cell_active_pairs += 1;
                    if ps * sgn < 0 {
                        self.telemetry.cell_sign_flips += 1;
                    }
                }
                if es_bare.abs() > 0.0 && dt > 0.0 && dm[k] > 0.0 {
                    let eps_nuc_bare = es_bare / (dt * dm[k]);
                    let rel = eps_c.abs() / eps_nuc_bare.abs();
                    if rel.is_finite() && rel > self.telemetry.max_eps_carry_rel
                    {
                        self.telemetry.max_eps_carry_rel = rel;
                    }
                }
            }
        }

        let step_sgn = sign_i8(sum_raw_gap);
        if self.has_prev_step_sign
            && self.prev_step_gap_sign != 0
            && step_sgn != 0
        {
            self.telemetry.step_active_pairs += 1;
            if self.prev_step_gap_sign * step_sgn < 0 {
                self.telemetry.step_sign_flips += 1;
            }
        }
        if step_sgn != 0 {
            self.prev_step_gap_sign = step_sgn;
            self.has_prev_step_sign = true;
        }

        self.telemetry.steps += 1;
        self.telemetry.sum_c += sum_c;
        self.telemetry.sum_s_tot += sum_s_tot;
        self.telemetry.sum_gap += sum_s_tot - sum_c;
        self.telemetry.carry_end = sum_g_next;

        self.dm_prev = dm.to_vec();
        self.gap_erg = g_next;
        self.prev_raw_gap_sign = next_signs;
    }

    /// Appends the committed state and telemetry (excluding try-scoped buffers)
    /// to a snapshot writer.
    pub fn write_snapshot(&self, w: &mut Writer) {
        w.vec(&self.dm_prev);
        w.vec(&self.gap_erg);
        w.count(self.prev_raw_gap_sign.len());
        for &s in &self.prev_raw_gap_sign {
            w.num(f64::from(s));
        }
        w.num(f64::from(self.prev_step_gap_sign));
        w.tag(self.has_prev_step_sign);
        self.telemetry.write_snapshot(w);
    }

    /// Restores committed state and telemetry from a snapshot reader.
    ///
    /// # Errors
    /// If the snapshot is truncated or contains invalid sign/count entries.
    pub fn read_snapshot(r: &mut Reader<'_>) -> Result<Self, String> {
        let dm_prev = r.vec()?;
        let gap_erg = r.vec()?;
        let ns = r.count()?;
        let mut prev_raw_gap_sign = Vec::with_capacity(ns);
        for _ in 0..ns {
            let v = r.num()?;
            let s = match v.to_bits() {
                b if b == (-1.0_f64).to_bits() => -1_i8,
                b if b == 0.0_f64.to_bits() => 0_i8,
                b if b == 1.0_f64.to_bits() => 1_i8,
                _ => {
                    return Err(format!(
                        "carry_gap snapshot: invalid sign {v}"
                    ));
                }
            };
            prev_raw_gap_sign.push(s);
        }
        let step_v = r.num()?;
        let prev_step_gap_sign = match step_v.to_bits() {
            b if b == (-1.0_f64).to_bits() => -1_i8,
            b if b == 0.0_f64.to_bits() => 0_i8,
            b if b == 1.0_f64.to_bits() => 1_i8,
            _ => {
                return Err(format!(
                    "carry_gap snapshot: invalid step sign {step_v}"
                ));
            }
        };
        let has_prev_step_sign = r.tag()?;
        let telemetry = CarryGapTelemetry::read_snapshot(r)?;
        Ok(Self {
            dm_prev,
            gap_erg,
            prev_raw_gap_sign,
            prev_step_gap_sign,
            has_prev_step_sign,
            telemetry,
            try_dm: Vec::new(),
            try_e_comp: Vec::new(),
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn remesh_conservation_preserves_total_gap_to_1e15() {
        let dm_old = vec![1.0e30, 2.5e30, 1.5e30, 3.0e30, 2.0e30];
        let gap_old = vec![1.2e45, -3.7e46, 8.1e45, 5.4e46, -2.2e45];
        let sum_old: f64 = gap_old.iter().sum();
        let abs_old: f64 = gap_old.iter().map(|v| v.abs()).sum();

        // Arbitrary splits and merges preserving total mass = 1.0e31 g.
        let meshes = [
            vec![0.5e30, 0.5e30, 1.0e30, 2.0e30, 1.0e30, 3.0e30, 2.0e30],
            vec![3.5e30, 4.5e30, 2.0e30],
            vec![1.7e30, 2.3e30, 0.9e30, 1.1e30, 2.6e30, 1.4e30],
            dm_old.clone(),
        ];
        for dm_new in meshes {
            let remapped = remap_extensive(&dm_old, &gap_old, &dm_new);
            assert_eq!(remapped.len(), dm_new.len());
            let sum_new: f64 = remapped.iter().sum();
            let err = (sum_new - sum_old).abs() / abs_old;
            assert!(
                err <= 1.0e-15,
                "remesh conservation err={err:.3e} for dm_new={dm_new:?}"
            );
        }
    }

    #[test]
    fn multi_step_telescoping_identity_for_full_and_half() {
        for mode in [CarryGapMode::Full, CarryGapMode::Half] {
            let mut rec = CarryGapRecord::default();
            let meshes = [
                vec![2.0e30, 3.0e30, 5.0e30],
                vec![1.0e30, 1.0e30, 2.5e30, 0.5e30, 5.0e30],
                vec![4.0e30, 2.0e30, 4.0e30],
                vec![2.0e30, 3.0e30, 5.0e30],
            ];
            let mut sum_diff = 0.0_f64;
            let mut scale = 0.0_f64;
            for step in 0..20_usize {
                let dm = &meshes[step % meshes.len()];
                let dt = 1.0e12 * (1.0 + 0.17 * ((step % 5) as f64));
                let eps_carry = eps_carry_for_step(mode, &rec, dm, dt);
                let e_comp: Vec<f64> = (0..dm.len())
                    .map(|k| {
                        1.0e47
                            * (1.0 + 0.3 * (k as f64))
                            * (1.0 + 0.05 * (step as f64))
                    })
                    .collect();
                let sign = if step % 3 == 0 { -1.0 } else { 1.0 };
                let e_struct_bare: Vec<f64> = e_comp
                    .iter()
                    .enumerate()
                    .map(|(k, &ec)| {
                        ec * (1.0 + sign * 0.008 * ((k + 1) as f64))
                    })
                    .collect();
                let e_s_tot: f64 = dm
                    .iter()
                    .enumerate()
                    .map(|(k, &m)| e_struct_bare[k] + dt * m * eps_carry[k])
                    .sum();
                let e_c_tot: f64 = e_comp.iter().sum();
                sum_diff += e_s_tot - e_c_tot;
                scale += e_c_tot.abs();
                rec.commit_with_comp(
                    mode,
                    dm,
                    dt,
                    &e_comp,
                    &e_struct_bare,
                    Some(&eps_carry),
                );
            }
            let g_end: f64 = rec.gap_erg.iter().sum();
            let rel = (sum_diff + g_end).abs() / scale;
            assert!(
                rel <= 1.0e-14,
                "mode={mode:?} telescoping rel={rel:.3e} sum_diff={sum_diff:.6e} g_end={g_end:.6e}"
            );
            let tel_rel = (rec.telemetry.sum_gap + rec.telemetry.carry_end)
                .abs()
                / rec.telemetry.sum_c.abs();
            assert!(tel_rel <= 1.0e-14, "telemetry rel={tel_rel:.3e}");
        }
    }

    #[test]
    fn retry_invariance_and_snapshot_round_trip() {
        let mut rec = CarryGapRecord::default();
        let dm = vec![1.0e30, 2.0e30, 3.0e30];
        let e_c = vec![1.0e47, 2.0e47, 0.5e47];
        let e_s = vec![0.98e47, 2.03e47, 0.49e47];
        rec.record_try_comp(&dm, e_c.clone());
        rec.commit_step(CarryGapMode::Half, &dm, 1.0e12, &e_s, None);
        let before = rec.clone();

        // Repeated retry evaluations with varying dt must never mutate state.
        let eps_a = eps_carry_for_step(CarryGapMode::Half, &rec, &dm, 2.0e12);
        let eps_b = eps_carry_for_step(CarryGapMode::Half, &rec, &dm, 0.5e12);
        let eps_c = eps_carry_for_step(CarryGapMode::Half, &rec, &dm, 2.0e12);
        assert_eq!(rec, before);
        assert_eq!(eps_a, eps_c);
        for k in 0..dm.len() {
            assert!(
                (eps_b[k] - 4.0 * eps_a[k]).abs() <= 1.0e-15 * eps_b[k].abs()
            );
        }

        // Snapshot/restore round-trip preserves committed state & telemetry bitwise.
        let mut w = Writer::default();
        rec.write_snapshot(&mut w);
        let mut r = Reader::new(&w.0);
        let restored =
            CarryGapRecord::read_snapshot(&mut r).expect("restore ok");
        assert!(r.finish().is_ok());
        assert_eq!(restored.dm_prev, rec.dm_prev);
        assert_eq!(restored.gap_erg, rec.gap_erg);
        assert_eq!(restored.prev_raw_gap_sign, rec.prev_raw_gap_sign);
        assert_eq!(restored.prev_step_gap_sign, rec.prev_step_gap_sign);
        assert_eq!(restored.has_prev_step_sign, rec.has_prev_step_sign);
        assert_eq!(restored.telemetry, rec.telemetry);
        assert!(restored.try_e_comp.is_empty());
    }
}
