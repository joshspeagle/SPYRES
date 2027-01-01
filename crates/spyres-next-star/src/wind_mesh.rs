// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed-mesh mass-change rules for stellar evolution (`WindMesh`).
//!
//! Two rules are selectable via [`WindMassRule`]:
//! - [`WindMassRule::ThickLayer`] (default): rescales the cells whose exterior
//!   mass is below `depth * |dm|` (at least the outer cell) by
//!   `(M_layer + dm) / M_layer`, keeping every cell's composition, `ln rho`,
//!   `ln T`, `r`, and `L` (a homologous starting guess). Earlier experiments
//!   showed that `redistribute_mass` (`max_factor = 1.5`) and
//!   `redistribute_mass_within` (`1.001`) with `StructureGuess::Midpoint`
//!   failed to converge when outer cells held `1e-10` of the star (124
//!   iterations, 5 tries on the first step).
//! - [`WindMassRule::MesaThreeRegion`]: exact port of MESA `26.4.1`
//!   `revise_q_and_dq` (`star/private/adjust_mass.f90:607-832`) using
//!   [`spyres_next_num::dd::Dd`] for both losses (`dm < 0`) and gains
//!   (`dm > 0`), paired with a conservative 3-region column remap using
//!   [`StructureGuess::Homologous`] (keeping each cell's `ln rho`, `ln T`,
//!   `r`, `L`, and velocity while remapping composition, `j_rot`, and
//!   conserved fields conservatively and emitting [`MassMap`]).

use std::sync::{Arc, Mutex};

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorBudget, ErrorSource, EstimatorTerm};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::mesh::{
    redistribute_mass_mapped, MassMap, MassRate, Mesh, MeshPlan, StructureGuess,
};
use spyres_next_engine::state::{RemapPolicy, State};
use spyres_next_engine::Component;
use spyres_next_num::dd::Dd;
use spyres_next_num::{CostCounters, MathPolicy};

use crate::consts::LN10;

const COMPONENT_NAME: &str = "fixed-mesh-thick-layer-wind";

/// Pre- and post-adjustment geometry handed from [`WindMesh::change_mass`] to
/// `StarStructure::prepare_structure` for once-per-try `eval_eps_mdot`.
#[derive(Debug, Clone, PartialEq)]
pub struct AdjustMassStepRecord {
    /// Cell masses before mass adjustment (`g`, length `nz`, surface first).
    pub dm_before: Vec<f64>,
    /// Upstream 1-based `k_below_const_q` (`k_a + 1`).
    pub k_below_const_q_1based: usize,
    /// Upstream 1-based `k_const_mass` (`k_b + 1`).
    pub k_const_mass_1based: usize,
    /// Fractional mass changes `[outer, mid, inner]`.
    pub frac_sub1: [f64; 3],
    /// Mass-change rate (`g s^-1`; negative for loss, positive for gain).
    pub mdot: f64,
    /// Whether `ln_r` was recomputed center-outward via [`update_radius`].
    pub radius_updated: bool,
    /// Trailing double-double parts of `ln_r` from [`update_radius_dd`]
    /// (length `nz` when `radius_updated`, empty otherwise).
    pub ln_r_lo0: Vec<f64>,
    /// Mass fractions right after the adjustment (the start composition
    /// remapped, before the try's burn and mixing), at which `eps_mdot`
    /// takes the post-adjust energy (`#2398`).
    pub x_after: spyres_next_engine::state::SpeciesMajor,
}

/// `pi` in double-double precision (~106 bits).
const PI_DD: Dd = Dd {
    hi: std::f64::consts::PI,
    lo: 1.224_646_799_147_353_2e-16,
};

/// `ln 2` in double-double precision (~106 bits).
const LN2_DD: Dd = Dd {
    hi: std::f64::consts::LN_2,
    lo: 2.319_046_813_846_299_6e-17,
};

/// Computes `exp(x)` in double-double precision (~100 bits) via range
/// reduction `x = k * ln(2) + r` (`|r| <= ln(2)/2`) and an 18-term Horner
/// Taylor series for `exp(r)` (no FMA, deterministic across architectures).
#[must_use]
pub(crate) fn exp_dd(x: Dd) -> Dd {
    let k = (x.to_f64() / std::f64::consts::LN_2).round();
    #[allow(clippy::cast_possible_truncation)]
    let ki = k as i32;
    let r = x - Dd::from_f64(k) * LN2_DD;
    let mut s = Dd::ONE;
    for n in (1..=18).rev() {
        s = Dd::ONE + r * s / Dd::from_f64(f64::from(n));
    }
    let scale = f64::from_bits(
        u64::try_from(ki + 1023).expect("exp_dd exponent in range") << 52,
    );
    Dd {
        hi: s.hi * scale,
        lo: s.lo * scale,
    }
}

/// Computes `ln(y)` for `y > 0` in double-double precision (~100 bits) via
/// one Newton step on `exp_dd(x) = y` from `Exact::ln(y.to_f64())`.
#[must_use]
pub(crate) fn ln_dd(y: Dd) -> Dd {
    let x0 = Dd::from_f64(spyres_next_num::Exact::ln(y.to_f64()));
    let e0 = exp_dd(x0);
    x0 + (y - e0) / e0
}

/// Computes `ln(1 + x)` in double-double precision (~100 bits): 16-term
/// Horner Taylor for `|x| < 1e-2` (`|err| < 1e-33`) and `ln_dd(1 + x)`
/// otherwise.
#[must_use]
pub(crate) fn log1p_dd(x: Dd) -> Dd {
    if x.to_f64().abs() < 1.0e-2 {
        let mut s = Dd::ZERO;
        for n in (1..=16).rev() {
            let term = Dd::ONE / Dd::from_f64(f64::from(n));
            s = term - x * s;
        }
        x * s
    } else {
        ln_dd(Dd::ONE + x)
    }
}

/// Moves outer face radii `ln_r` by the **volume change only** caused by a
/// mass adjustment (`#2206` Fix 3', departure from MESA's
/// `adjust_mass.f90:137-167` center-outward re-sum):
///
/// - `dV_k = sum_{j >= k} (dm_new[j]/rho_new[j] - dm_old[j]/rho_old[j])`
///   (exact zero whenever `dm` and `ln_rho` are bit-identical)
/// - `dln_k = ln(1 + dV_k / V_k) / 3` with `V_k = (4/3) pi exp(ln_r_old[k])^3`
/// - `ln_r_out[k] + lo0[k] = ln_r_old[k] + dln_k`
///
/// Every face below `k_const_mass` has `dV_k == 0`, so `ln_r_out[k]` stays
/// **bit-for-bit identical** to `ln_r_old[k]` with `lo0[k] == 0.0`.
///
/// If `dm_old.len() != dm_new.len()`, resets `dV` at any unmatched face from
/// the nearest matched face below (matched by face mass from the centre)
/// rather than re-summing from the centre.
/// # Errors
///
/// Returns [`EngineError`] if the implied volume factor `1 + dV / V_old` is
/// non-positive (or non-finite) at any face, or if `v_base <= 0` at an
/// unmatched face.
#[allow(clippy::too_many_arguments)]
pub fn update_radius_move_dd(
    dm_old: &[f64],
    dm_new: &[f64],
    ln_rho_old: &[f64],
    ln_rho_new: &[f64],
    ln_r_old: &[f64],
    ln_r_out: &mut [f64],
    _r_center: f64,
) -> Result<Vec<f64>, EngineError> {
    let nz = dm_new.len();
    let mut lo0 = vec![0.0_f64; nz];
    let four_thirds_pi = Dd::from_f64(4.0) * PI_DD / Dd::from_f64(3.0);
    let three = Dd::from_f64(3.0);
    let mut dv = Dd::ZERO;

    if dm_old.len() == nz
        && ln_rho_old.len() == nz
        && ln_rho_new.len() == nz
        && ln_r_old.len() == nz
    {
        for j in (0..nz).rev() {
            if dm_new[j].to_bits() != dm_old[j].to_bits()
                || ln_rho_new[j].to_bits() != ln_rho_old[j].to_bits()
            {
                let rho_n = spyres_next_num::Exact::exp(ln_rho_new[j]);
                if ln_rho_new[j].to_bits() == ln_rho_old[j].to_bits() {
                    dv += Dd::from_f64(dm_new[j] - dm_old[j])
                        / Dd::from_f64(rho_n);
                } else {
                    let rho_o = spyres_next_num::Exact::exp(ln_rho_old[j]);
                    dv += Dd::from_f64(dm_new[j]) / Dd::from_f64(rho_n)
                        - Dd::from_f64(dm_old[j]) / Dd::from_f64(rho_o);
                }
            }
            if dv == Dd::ZERO {
                ln_r_out[j] = ln_r_old[j];
                lo0[j] = 0.0;
            } else {
                let r_old = exp_dd(Dd::from_f64(ln_r_old[j]));
                let v_old = four_thirds_pi * r_old * r_old * r_old;
                let ratio = dv / v_old;
                let ratio_f = ratio.to_f64();
                if ratio_f.is_nan() || ratio_f <= -1.0 {
                    return Err(bad_mesh(format!(
                        "update_radius_move_dd: non-positive volume factor 1+dV/V={:.6e} at face j={j} (dV={:.6e}, V_old={:.6e}, ln_r_old={:.8e})",
                        1.0 + ratio_f,
                        dv.to_f64(),
                        v_old.to_f64(),
                        ln_r_old[j],
                    )));
                }
                let dln = log1p_dd(ratio) / three;
                let lnr = Dd::from_f64(ln_r_old[j]) + dln;
                ln_r_out[j] = lnr.hi;
                lo0[j] = lnr.lo;
            }
        }
    } else {
        // Fallback when face counts differ: sum volume changes above the
        // nearest matched old face below (by enclosed mass).
        let m_old = crate::physics::face_masses(dm_old);
        let m_new = crate::physics::face_masses(dm_new);
        let mut last_matched = 0usize;
        let mut matched_found = false;
        let mut v_acc = Dd::ZERO;
        for j in (0..nz).rev() {
            let rho_n = spyres_next_num::Exact::exp(ln_rho_new[j]);
            v_acc += Dd::from_f64(dm_new[j]) / Dd::from_f64(rho_n);
            let mk = m_new[j];
            let p = m_old.partition_point(|&x| x > mk);
            let hit = (p > 0)
                .then(|| p - 1)
                .filter(|&i| m_old[i].to_bits() == mk.to_bits())
                .or_else(|| {
                    (p < m_old.len() && m_old[p].to_bits() == mk.to_bits())
                        .then_some(p)
                });
            if let Some(jo) = hit {
                if matched_found {
                    // Compute old volume between last_matched and jo.
                    let mut v_old_seg = Dd::ZERO;
                    for i in jo..last_matched {
                        let rho_o = spyres_next_num::Exact::exp(ln_rho_old[i]);
                        v_old_seg +=
                            Dd::from_f64(dm_old[i]) / Dd::from_f64(rho_o);
                    }
                    dv += v_acc - v_old_seg;
                }
                v_acc = Dd::ZERO;
                last_matched = jo;
                matched_found = true;
                if dv == Dd::ZERO {
                    ln_r_out[j] = ln_r_old[jo];
                    lo0[j] = 0.0;
                } else {
                    let r_old = exp_dd(Dd::from_f64(ln_r_old[jo]));
                    let v_old = four_thirds_pi * r_old * r_old * r_old;
                    let ratio = dv / v_old;
                    let ratio_f = ratio.to_f64();
                    if ratio_f.is_nan() || ratio_f <= -1.0 {
                        return Err(bad_mesh(format!(
                            "update_radius_move_dd: non-positive volume factor 1+dV/V={:.6e} at matched face j={j} (jo={jo}, dV={:.6e}, V_old={:.6e}, ln_r_old={:.8e})",
                            1.0 + ratio_f,
                            dv.to_f64(),
                            v_old.to_f64(),
                            ln_r_old[jo],
                        )));
                    }
                    let dln = log1p_dd(ratio) / three;
                    let lnr = Dd::from_f64(ln_r_old[jo]) + dln;
                    ln_r_out[j] = lnr.hi;
                    lo0[j] = lnr.lo;
                }
            } else if matched_found {
                let r_base = exp_dd(Dd::from_f64(ln_r_old[last_matched]));
                let v_base =
                    four_thirds_pi * r_base * r_base * r_base + dv + v_acc;
                let v_base_f = v_base.to_f64();
                if v_base_f.is_nan() || v_base_f <= 0.0 {
                    return Err(bad_mesh(format!(
                        "update_radius_move_dd: non-positive v_base={v_base_f:.6e} at unmatched face j={j} (last_matched={last_matched}, dV={:.6e}, v_acc={:.6e})",
                        dv.to_f64(),
                        v_acc.to_f64(),
                    )));
                }
                let lnr = ln_dd(v_base / four_thirds_pi) / three;
                ln_r_out[j] = lnr.hi;
                lo0[j] = lnr.lo;
            }
        }
    }
    Ok(lo0)
}

/// Recomputes outer face radii `ln_r` center-outward from `dm` and `ln_rho`
/// above the inner boundary's radius `r_center` (cm; 0 at a true centre) in
/// double-double precision (`Dd`), writing the leading `f64` into `ln_r` and
/// returning the trailing low parts `lo0` (`ln_r_true = ln_r[j] + lo0[j]`).
///
/// Matches `adjust_mass::update_radius` (`star/private/adjust_mass.f90:
/// 148-160`, `#2225` G18) without losing volume precision inside tiny shells
/// resting on a large inner core (`vol_cell / vol_core ~ 1e-13`).
pub fn update_radius_dd(
    dm: &[f64],
    ln_rho: &[f64],
    ln_r: &mut [f64],
    r_center: f64,
) -> Vec<f64> {
    let four_thirds_pi = Dd::from_f64(4.0) * PI_DD / Dd::from_f64(3.0);
    let three = Dd::from_f64(3.0);
    let rc = Dd::from_f64(r_center);
    let mut vol = four_thirds_pi * rc * rc * rc;
    let mut lo0 = vec![0.0_f64; dm.len()];
    for j in (0..dm.len()).rev() {
        let rho = spyres_next_num::Exact::exp(ln_rho[j]);
        vol += Dd::from_f64(dm[j]) / Dd::from_f64(rho);
        let lnr = ln_dd(vol / four_thirds_pi) / three;
        ln_r[j] = lnr.hi;
        lo0[j] = lnr.lo;
    }
    lo0
}

/// Recomputes outer face radii `ln_r` center-outward from `dm` and `ln_rho`
/// above the inner boundary's radius `r_center` (cm; 0 at a true centre),
/// matching `adjust_mass::update_radius` (`star/private/adjust_mass.f90:
/// 148-160`, `#2225` G18).
pub fn update_radius(
    dm: &[f64],
    ln_rho: &[f64],
    ln_r: &mut [f64],
    r_center: f64,
) {
    let _ = update_radius_dd(dm, ln_rho, ln_r, r_center);
}

/// Mass-adjustment mesh rule used by [`WindMesh`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum WindMassRule {
    /// Rescale a thick outer layer of mass `depth * |dm|` (default, preserving
    /// prior behavior bit-for-bit).
    #[default]
    ThickLayer,
    /// MESA `26.4.1` three-region `revise_q_and_dq`
    /// (`star/private/adjust_mass.f90:607-832`) with a homologous starting
    /// guess, supporting both mass loss (`dm < 0`) and accretion (`dm > 0`).
    MesaThreeRegion,
}

/// Region-boundary controls for [`WindMassRule::MesaThreeRegion`], initialized
/// to MESA `26.4.1` defaults (`star/private/adjust_mass.f90:686-716`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AdjustMassControls {
    /// Lower `q` bound for Region I/II transition `k_below_const_q`
    /// (`min_q_for_k_below_const_q`).
    pub min_q_for_k_below_const_q: f64,
    /// Upper `q` bound for Region I/II transition `k_below_const_q`
    /// (`max_q_for_k_below_const_q`; overridden internally by `mold_o_mnew` as
    /// in `adjust_mass.f90:657`).
    pub max_q_for_k_below_const_q: f64,
    /// Upper `log10(T / K)` bound for Region I/II transition
    /// (`max_logT_for_k_below_const_q`).
    pub max_logt_for_k_below_const_q: f64,
    /// Lower `q` bound for Region II/III transition `k_const_mass`
    /// (`min_q_for_k_const_mass`).
    pub min_q_for_k_const_mass: f64,
    /// Upper `q` bound for Region II/III transition `k_const_mass`
    /// (`max_q_for_k_const_mass`).
    pub max_q_for_k_const_mass: f64,
    /// Upper `log10(T / K)` bound for Region II/III transition
    /// (`max_logT_for_k_const_mass`).
    pub max_logt_for_k_const_mass: f64,
}

impl Default for AdjustMassControls {
    fn default() -> Self {
        Self {
            min_q_for_k_below_const_q: 0.999,
            max_q_for_k_below_const_q: 1.0,
            max_logt_for_k_below_const_q: 5.0,
            min_q_for_k_const_mass: 0.995,
            max_q_for_k_const_mass: 1.0,
            max_logt_for_k_const_mass: 6.0,
        }
    }
}

/// Output of [`revise_q_and_dq`] (surface-first indexing, length `nz`).
#[derive(Debug, Clone, PartialEq)]
pub struct RevisedMassMesh {
    /// Zero-based first cell of the middle region (MESA `kA - 1`).
    pub k_a: usize,
    /// Zero-based first cell of the constant-mass region (MESA `kB - 1`).
    pub k_b: usize,
    /// One-based `k_below_const_q` (`k_a + 1`) for
    /// [`crate::eps_mdot::AdjustMassRegions`].
    pub k_below_const_q_1based: usize,
    /// One-based `k_const_mass` (`k_b + 1`) for
    /// [`crate::eps_mdot::AdjustMassRegions`].
    pub k_const_mass_1based: usize,
    /// Scaling ratio `qfrac` applied to middle-region `dq[k_a..k_b]`.
    pub qfrac: f64,
    /// Revised relative cell masses `dq` (sum `1.0`).
    pub dq: Vec<f64>,
    /// Revised exterior-mass-fraction coordinates `q` (`q[0] = 1.0`).
    pub q: Vec<f64>,
    /// Target cell masses `dq * new_xmstar` (`g`).
    pub dm_target: Vec<f64>,
    /// Fractional mass changes `[outer, mid, inner]`
    /// (`adjust_mass_{outer,mid,inner}_frac_sub1`).
    pub frac_sub1: [f64; 3],
}

fn bad_mesh(message: String) -> EngineError {
    EngineError::Component {
        component: COMPONENT_NAME,
        message,
    }
}

/// `q1/q2` with `q1 = xq_b_new - xq_a` and `q2 = max(1e-99, xq_b_old - xq_a)`,
/// formed in `f64` and divided in double-double precision
/// (`star/private/adjust_mass.f90:740-743`).
#[inline]
fn qfrac_dd(xq_b_new: f64, xq_a: f64, xq_b_old: f64) -> Dd {
    let denom = (xq_b_old - xq_a).max(1.0e-99);
    Dd::from_f64(xq_b_new - xq_a) / Dd::from_f64(denom)
}

/// Dominant species index of cell `k` (first species achieving the maximum
/// mass fraction; matches `dominant_species_index` in frozen
/// `spyres-star::state::core_boundaries`).
fn dominant_species_cell(state: &State, k: usize) -> usize {
    let ns = state.x.n_species();
    let mut best_j = 0_usize;
    let mut best_x = f64::NEG_INFINITY;
    for j in 0..ns {
        let x = state.x.get(j, k);
        if x > best_x {
            best_x = x;
            best_j = j;
        }
    }
    best_j
}

/// Scans `k_a` and `k_b` (both 0-based) and computes final `qfrac` matching
/// `star/private/adjust_mass.f90:686-760`.
fn scan_region_bounds(
    xq: &[f64],
    ln_t: &[f64],
    dom_species: &[usize],
    mold_o_mnew: f64,
    dq_acc: f64,
    ctrl: &AdjustMassControls,
) -> Result<(usize, usize, Dd), EngineError> {
    let nz = xq.len();
    for (name, v) in [
        ("max_q_for_k_below_const_q", mold_o_mnew),
        ("min_q_for_k_below_const_q", ctrl.min_q_for_k_below_const_q),
        ("max_q_for_k_const_mass", ctrl.max_q_for_k_const_mass),
        ("min_q_for_k_const_mass", ctrl.min_q_for_k_const_mass),
    ] {
        if !v.is_finite() {
            return Err(bad_mesh(format!("revise_q_and_dq: {name} = {v}")));
        }
    }
    // Upstream starts at `kA = min_kA = 5` (0-based 4) and reads `xq[kA]` and
    // `xq[kA + 1]` (`adjust_mass.f90:695-719`), past `xq[nz]` when `nz < 6`.
    if nz < 6 {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: nz = {nz} < 6 is unsupported"
        )));
    }

    let lnt_lim_a = LN10 * ctrl.max_logt_for_k_below_const_q;
    let lnt_lim_b = LN10 * ctrl.max_logt_for_k_const_mass;
    let mut k_best = 0_usize;
    let mut lnt_best = f64::NEG_INFINITY;
    let mut found = false;
    for (k, &x) in ln_t.iter().enumerate() {
        let update = if found {
            x > lnt_best
        } else {
            x >= f64::NEG_INFINITY
        };
        if update {
            lnt_best = x;
            k_best = k;
            found = true;
        }
    }
    let lnt_max = ln_t[k_best];
    let lnt_a = lnt_lim_a.min(lnt_max);
    let lnt_b = lnt_lim_b.min(lnt_max);

    let min_k_a = 4_usize;
    let mut k_a = min_k_a;
    for (k, (&xq_k, &lnt_k)) in xq
        .iter()
        .zip(ln_t.iter())
        .enumerate()
        .skip(min_k_a)
        .take(nz - 1 - min_k_a)
    {
        k_a = k;
        if 1.0 - xq_k > mold_o_mnew {
            continue;
        }
        if 1.0 - xq_k <= ctrl.min_q_for_k_below_const_q || lnt_k >= lnt_a {
            break;
        }
    }
    let xq_a = xq[k_a];

    let kb_start = k_a + 1;
    let mut k_b = kb_start;
    for (k, (&xq_k, &lnt_k)) in
        xq.iter().zip(ln_t.iter()).enumerate().skip(kb_start)
    {
        k_b = k;
        if 1.0 - xq_k > ctrl.max_q_for_k_const_mass {
            continue;
        }
        if 1.0 - xq_k <= ctrl.min_q_for_k_const_mass || lnt_k >= lnt_b {
            break;
        }
    }

    let mut xq_b_old = xq[k_b];
    let mut xq_b_new = dq_acc + xq_b_old * mold_o_mnew;
    let qf = loop {
        let qf_dd = qfrac_dd(xq_b_new, xq_a, xq_b_old);
        let qf_cur = qf_dd.to_f64();
        if k_b + 1 >= nz {
            break qf_dd;
        }
        if k_b - k_a > 10 {
            if qf_cur > 0.67 && qf_cur < 1.50 {
                break qf_dd;
            }
            if qf_cur > 0.50
                && qf_cur < 2.00
                && dom_species[k_b] != dom_species[k_b + 1]
            {
                // `adjust_mass.f90:753`: `kB = max(1, kB - 5)` (0-based),
                // keeping `qf_dd` from before backing up `k_b`.
                k_b = k_b.saturating_sub(5);
                break qf_dd;
            }
        }
        k_b += 1;
        xq_b_old = xq[k_b];
        xq_b_new = dq_acc + xq_b_old * mold_o_mnew;
    };
    Ok((k_a, k_b, qf))
}

/// Computes MESA `26.4.1`'s three-region adjusted mass coordinate
/// (`revise_q_and_dq`, `star/private/adjust_mass.f90:607-832`) for cell masses
/// `dm` (`g`, surface first), temperatures `ln_t`, dominant species indices
/// `dom_species`, and signed mass change `delta_m` (`g`; `< 0` loss, `> 0`
/// gain).
///
/// # Errors
/// Returns [`EngineError::Component`] when `nz < 6`, slice lengths mismatch,
/// `delta_m` or any cell mass/control is non-finite, `old_xmstar <= 0`,
/// `old_xmstar + delta_m <= 0`, or `dq` normalization fails.
pub fn revise_q_and_dq(
    dm: &[f64],
    ln_t: &[f64],
    dom_species: &[usize],
    delta_m: f64,
    ctrl: &AdjustMassControls,
) -> Result<RevisedMassMesh, EngineError> {
    let nz = dm.len();
    if ln_t.len() != nz || dom_species.len() != nz {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: length mismatch dm={nz} ln_t={} dom={}",
            ln_t.len(),
            dom_species.len()
        )));
    }
    if nz < 6 {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: nz = {nz} < 6 is unsupported"
        )));
    }
    if !delta_m.is_finite() {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: delta_m = {delta_m:e} is not finite"
        )));
    }
    let mut old_xmstar = 0.0_f64;
    for &d in dm {
        if !d.is_finite() || d <= 0.0 {
            return Err(bad_mesh(format!(
                "revise_q_and_dq: bad cell mass dm = {d:e}"
            )));
        }
        old_xmstar += d;
    }
    let new_xmstar = old_xmstar + delta_m;
    if !old_xmstar.is_finite()
        || !new_xmstar.is_finite()
        || old_xmstar <= 0.0
        || new_xmstar <= 0.0
    {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: invalid envelope mass old={old_xmstar:e}, new={new_xmstar:e}"
        )));
    }

    let mold_o_mnew_dd = Dd::from_f64(old_xmstar) / Dd::from_f64(new_xmstar);
    let mold_o_mnew = mold_o_mnew_dd.to_f64();
    let dq_acc = delta_m / new_xmstar;

    // Initial `dq` from `dm`, plain left-to-right renormalization
    // (`adjust_mass.f90:661-676`).
    let mut dq_raw = Vec::with_capacity(nz);
    let mut sum_dq_init = 0.0_f64;
    for &d in dm {
        let qk = d / old_xmstar;
        dq_raw.push(qk);
        sum_dq_init += qk;
    }
    let inv_sum_init = 1.0 / sum_dq_init;
    if !inv_sum_init.is_finite() {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: frac for initial renorm = {inv_sum_init}"
        )));
    }
    let mut dq: Vec<f64> =
        dq_raw.into_iter().map(|d| d * inv_sum_init).collect();

    let mut xq = vec![0.0_f64; nz];
    for k in 1..nz {
        xq[k] = xq[k - 1] + dq[k - 1];
    }

    let (k_a, k_b, qfrac_dd_final) =
        scan_region_bounds(&xq, ln_t, dom_species, mold_o_mnew, dq_acc, ctrl)?;
    let qfrac = qfrac_dd_final.to_f64();
    if !qfrac.is_finite() || qfrac <= 0.0 {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: invalid qfrac = {qfrac:e}"
        )));
    }

    // `adjust_mass.f90:764-772`.
    for val in &mut dq[k_a..k_b] {
        *val *= qfrac;
    }
    if !mold_o_mnew.is_finite() {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: frac for kA:kB-1 = {mold_o_mnew}"
        )));
    }
    for val in &mut dq[k_b..nz] {
        *val *= mold_o_mnew;
    }

    finish_revised_dq(
        dq,
        k_a,
        k_b,
        qfrac_dd_final,
        mold_o_mnew_dd,
        old_xmstar,
        new_xmstar,
    )
}

/// Applies final renormalization, computes `frac_sub1` and `q`, and checks
/// target cell masses (`star/private/adjust_mass.f90:791-832`).
fn finish_revised_dq(
    mut dq: Vec<f64>,
    k_a: usize,
    k_b: usize,
    qfrac_dd_final: Dd,
    mold_o_mnew_dd: Dd,
    old_xmstar: f64,
    new_xmstar: f64,
) -> Result<RevisedMassMesh, EngineError> {
    let nz = dq.len();
    let qfrac = qfrac_dd_final.to_f64();
    // Final plain left-to-right renormalization (`adjust_mass.f90:791-806`).
    let mut sum_dq = 0.0_f64;
    for &d in &dq {
        sum_dq += d;
    }
    let frac_dd = Dd::ONE / Dd::from_f64(sum_dq);
    let inv_sum = frac_dd.to_f64();
    if !inv_sum.is_finite() {
        return Err(bad_mesh(format!(
            "revise_q_and_dq: frac for renorm = {inv_sum}"
        )));
    }
    for val in &mut dq {
        *val *= inv_sum;
    }

    // `adjust_mass_{outer,mid,inner}_frac_sub1` (`adjust_mass.f90:773-776,
    // 808-810`).
    let new_dd = Dd::from_f64(new_xmstar);
    let old_dd = Dd::from_f64(old_xmstar);
    let sub1 =
        |adjust: Dd| (frac_dd * adjust * new_dd / old_dd - Dd::ONE).to_f64();
    let frac_sub1 = [sub1(Dd::ONE), sub1(qfrac_dd_final), sub1(mold_o_mnew_dd)];

    // Recompute `q` from `dq` and close `dq[nz - 1] = q[nz - 1]`
    // (`adjust_mass.f90:813-826`).
    let mut q = vec![0.0_f64; nz];
    q[0] = 1.0;
    let mut cum_dq = dq[0];
    for k in 1..(nz - 1) {
        q[k] = 1.0 - cum_dq;
        cum_dq += dq[k];
    }
    q[nz - 1] = 1.0 - cum_dq;
    dq[nz - 1] = q[nz - 1];

    let dm_target: Vec<f64> = dq.iter().map(|&d| d * new_xmstar).collect();
    for (k, &d) in dm_target.iter().enumerate() {
        if !d.is_finite() || d <= 0.0 {
            return Err(bad_mesh(format!(
                "revise_q_and_dq: invalid target cell mass dm_target[{k}] = {d:e}"
            )));
        }
    }
    Ok(RevisedMassMesh {
        k_a,
        k_b,
        k_below_const_q_1based: k_a + 1,
        k_const_mass_1based: k_b + 1,
        qfrac,
        dq,
        q,
        dm_target,
        frac_sub1,
    })
}

/// One piece of the old material column of the outer/middle region: mass (`g`)
/// and old cell index (`None` for accreted surface material).
#[derive(Debug, Clone, Copy)]
struct Segment {
    mass: f64,
    cell: Option<usize>,
}

fn build_column(
    dm_old: &[f64],
    region: usize,
    dm: f64,
) -> Result<Vec<Segment>, EngineError> {
    let mut column: Vec<Segment> = (0..region)
        .rev()
        .map(|k| Segment {
            mass: dm_old[k],
            cell: Some(k),
        })
        .collect();
    if dm < 0.0 {
        let mut cut = -dm;
        while let Some(top) = column.last_mut() {
            if top.mass > cut {
                top.mass -= cut;
                break;
            }
            cut -= top.mass;
            column.pop();
        }
    } else {
        column.push(Segment {
            mass: dm,
            cell: None,
        });
    }
    if column.is_empty() {
        return Err(bad_mesh(
            "revise_q_and_dq: empty material column after surface cut"
                .to_owned(),
        ));
    }
    Ok(column)
}

/// Conservative column remap of cells `0..region` onto `dm_target[..region]`
/// using [`StructureGuess::Homologous`] (keeping each cell's `ln rho`, `ln T`,
/// `ln r`, `lum`, `vel`, and intensive/lagged/face-point fields).
///
/// Cells `region..nz` keep their mass and all state fields bit-for-bit.
fn remap_three_region(
    state: &mut State,
    dm_target: &[f64],
    region: usize,
    dm: f64,
    rate: &MassRate,
) -> Result<(EstimatorTerm, MassMap), EngineError> {
    if region == 0 {
        return Ok((
            EstimatorTerm::zero(ErrorSource::Remap),
            MassMap::default(),
        ));
    }
    let ns = state.x.n_species();
    let total: f64 = state.dm.iter().sum();
    let column = build_column(&state.dm, region, dm)?;

    let old = state.clone();
    let x_of = |seg: Segment, s: usize| match seg.cell {
        Some(k) => old.x.get(s, k),
        None => rate.accreted_x[s],
    };
    let j_of =
        |seg: Segment, j: &[f64]| seg.cell.map_or(rate.accreted_j, |k| j[k]);
    let cell_of = |seg: Segment| seg.cell.unwrap_or(0);

    let mut acc_x = vec![0.0; ns];
    let mut acc_f = vec![0.0; old.fields.len()];
    let (mut idx, mut left) = (0_usize, column[0].mass);
    let mut smear = 0.0_f64;
    let mut cell_pieces: Vec<Vec<(Option<usize>, f64)>> =
        vec![Vec::new(); region];

    for k in (0..region).rev() {
        let need_total = dm_target[k];
        let mut need = need_total;
        let (mut acc_j, mut acc_lnt) = (0.0_f64, 0.0_f64);
        acc_x.fill(0.0);
        acc_f.fill(0.0);
        let first_seg = column[idx];
        let mut uniform = true;
        while need > 0.0 {
            let last = idx + 1 == column.len();
            let ov = if last { need } else { need.min(left) };
            let seg = column[idx];
            cell_pieces[k].push((seg.cell, ov));
            uniform = uniform
                && (0..ns).all(|s| {
                    x_of(seg, s).to_bits() == x_of(first_seg, s).to_bits()
                });
            for (s, a) in acc_x.iter_mut().enumerate() {
                *a += x_of(seg, s) * ov;
            }
            if let Some(j) = old.j_rot.as_deref() {
                acc_j += j_of(seg, j) * ov;
            }
            for (a, f) in acc_f.iter_mut().zip(&old.fields) {
                *a += f.values[cell_of(seg)] * ov;
            }
            acc_lnt += old.ln_t[cell_of(seg)] * ov;
            need -= ov;
            left -= ov;
            if left <= 0.0 && !last {
                idx += 1;
                left = column[idx].mass;
            }
        }
        state.dm[k] = need_total;
        for (s, a) in acc_x.iter().enumerate() {
            let v = if uniform {
                x_of(first_seg, s)
            } else {
                a / need_total
            };
            state.x.set(s, k, v);
        }
        if let Some(j) = state.j_rot.as_mut() {
            j[k] = acc_j / need_total;
        }
        for (f, a) in state.fields.iter_mut().zip(&acc_f) {
            if f.policy == RemapPolicy::Conserved {
                f.values[k] = a / need_total;
            }
        }
        // Homologous starting guess: keep cell `k`'s own `ln_rho`, `ln_t`,
        // `ln_r`, `lum`, `vel`, intensive, lagged, and face-point values.
        let d = acc_lnt / need_total - old.ln_t[k];
        smear += need_total * d * d;
    }

    let mut map = MassMap {
        region,
        starts: Vec::with_capacity(region + 1),
        pieces: Vec::new(),
        mdot: 0.0,
    };
    for p in cell_pieces {
        map.starts.push(map.pieces.len());
        map.pieces.extend(p);
    }
    map.starts.push(map.pieces.len());
    Ok((
        EstimatorTerm {
            source: ErrorSource::Remap,
            value: (smear / (total + dm)).sqrt(),
        },
        map,
    ))
}

/// Fixed mesh supporting thick-layer mass loss (default) and MESA `26.4.1`
/// three-region mass adjustment ([`WindMassRule::MesaThreeRegion`]).
#[derive(Debug, Clone)]
pub struct WindMesh {
    /// Layer mass in units of the step's `|dm|` (used by
    /// [`WindMassRule::ThickLayer`]).
    pub depth: f64,
    /// When `rule == ThickLayer`, use the engine's conservative remap with a
    /// homologous starting guess ([`redistribute_mass_mapped`], factor
    /// `1 + 1 / depth`) and hand physics the [`MassMap`]; `false` rescales
    /// layer cell masses keeping every value.
    pub engine_remap: bool,
    /// Active mass-adjustment rule (default: [`WindMassRule::ThickLayer`]).
    pub rule: WindMassRule,
    /// Region-boundary controls for [`WindMassRule::MesaThreeRegion`].
    pub adjust_mass: AdjustMassControls,
    /// When `rule == MesaThreeRegion`, recompute `ln_r` center-outward after
    /// `remap_three_region` (required when `eps_mdot_factor != 0.0`; kept
    /// `false` when `eps_mdot_factor == 0.0` so PR 1 runs stay bit-identical).
    pub update_radius_for_eps_mdot: bool,
    /// Shared slot publishing [`AdjustMassStepRecord`] to `StarStructure`
    /// once per step try (allocated only when `eps_mdot_factor != 0.0`).
    pub adjust_record: Option<Arc<Mutex<Option<AdjustMassStepRecord>>>>,
    map: Option<MassMap>,
    last_revised: Option<RevisedMassMesh>,
}

impl Default for WindMesh {
    fn default() -> Self {
        Self::new(false)
    }
}

impl WindMesh {
    /// Depth `1e3`, [`WindMassRule::ThickLayer`], with or without the
    /// engine's remap.
    #[must_use]
    pub fn new(engine_remap: bool) -> Self {
        Self {
            depth: 1e3,
            engine_remap,
            rule: WindMassRule::ThickLayer,
            adjust_mass: AdjustMassControls::default(),
            update_radius_for_eps_mdot: false,
            adjust_record: None,
            map: None,
            last_revised: None,
        }
    }

    /// Selects the mass-adjustment rule.
    #[must_use]
    pub fn with_rule(mut self, rule: WindMassRule) -> Self {
        self.rule = rule;
        self
    }

    /// Enables or disables center-outward [`update_radius`] after
    /// [`WindMassRule::MesaThreeRegion`].
    #[must_use]
    pub fn with_update_radius_for_eps_mdot(mut self, on: bool) -> Self {
        self.update_radius_for_eps_mdot = on;
        self
    }

    /// Installs the shared [`AdjustMassStepRecord`] slot consumed by
    /// `StarStructure::prepare_structure`.
    #[must_use]
    pub fn with_adjust_record(
        mut self,
        slot: Option<Arc<Mutex<Option<AdjustMassStepRecord>>>>,
    ) -> Self {
        self.adjust_record = slot;
        self
    }

    /// Overrides the [`AdjustMassControls`] used by
    /// [`WindMassRule::MesaThreeRegion`].
    #[must_use]
    pub fn with_adjust_mass_controls(
        mut self,
        ctrl: AdjustMassControls,
    ) -> Self {
        self.adjust_mass = ctrl;
        self
    }

    /// The revised mesh of the last three-region mass change of the try,
    /// kept (`None` before one, after `dm = 0`, or under another rule).
    #[must_use]
    pub fn last_revised(&self) -> Option<&RevisedMassMesh> {
        self.last_revised.as_ref()
    }

    /// Takes the most recent [`RevisedMassMesh`] produced by
    /// [`WindMassRule::MesaThreeRegion`].
    pub fn take_revised_mesh(&mut self) -> Option<RevisedMassMesh> {
        self.last_revised.take()
    }
}

impl Component for WindMesh {
    fn name(&self) -> &'static str {
        COMPONENT_NAME
    }

    fn on_reject(&mut self) {
        self.map = None;
        self.last_revised = None;
        if let Some(slot) = &self.adjust_record {
            if let Ok(mut g) = slot.lock() {
                *g = None;
            }
        }
    }
}

impl<P: MathPolicy> RowContributor<P> for WindMesh {
    type Scratch = ();
}

impl WindMesh {
    fn change_mass_three_region(
        &mut self,
        state: &mut State,
        dm: f64,
        rate: &MassRate,
    ) -> Result<EstimatorTerm, EngineError> {
        self.map = None;
        self.last_revised = None;
        if let Some(slot) = &self.adjust_record {
            if let Ok(mut g) = slot.lock() {
                *g = None;
            }
        }
        if !dm.is_finite() {
            return Err(bad_mesh(format!(
                "the mass change is not finite (dm = {dm:e})"
            )));
        }
        if dm == 0.0 {
            return Ok(EstimatorTerm::zero(ErrorSource::Remap));
        }
        if dm > 0.0 {
            rate.validate(state.x.n_species())?;
        }
        let dm_before = if self.adjust_record.is_some()
            || self.update_radius_for_eps_mdot
        {
            state.dm.clone()
        } else {
            Vec::new()
        };
        let (ln_rho_before, ln_r_before) = if self.update_radius_for_eps_mdot {
            (state.ln_rho.clone(), state.ln_r.clone())
        } else {
            (Vec::new(), Vec::new())
        };
        let dom: Vec<usize> = (0..state.n_zones())
            .map(|k| dominant_species_cell(state, k))
            .collect();
        let revised = revise_q_and_dq(
            &state.dm,
            &state.ln_t,
            &dom,
            dm,
            &self.adjust_mass,
        )?;
        let region_old_m: f64 = state.dm[..revised.k_b].iter().sum();
        let remap_region = if revised.frac_sub1[2].abs() > 1.0e-12
            || region_old_m + dm <= 0.0
        {
            state.n_zones()
        } else {
            revised.k_b
        };
        let (term, map) = remap_three_region(
            state,
            &revised.dm_target,
            remap_region,
            dm,
            rate,
        )?;
        let ln_r_lo0 = if self.update_radius_for_eps_mdot {
            update_radius_move_dd(
                &dm_before,
                &state.dm,
                &ln_rho_before,
                &state.ln_rho,
                &ln_r_before,
                &mut state.ln_r,
                state.inner.r,
            )?
        } else {
            Vec::new()
        };
        if let Some(slot) = &self.adjust_record {
            if let Ok(mut g) = slot.lock() {
                *g = Some(AdjustMassStepRecord {
                    dm_before,
                    k_below_const_q_1based: revised.k_below_const_q_1based,
                    k_const_mass_1based: revised.k_const_mass_1based,
                    frac_sub1: revised.frac_sub1,
                    mdot: rate.mdot,
                    radius_updated: self.update_radius_for_eps_mdot,
                    ln_r_lo0,
                    x_after: state.x.clone(),
                });
            }
        }
        self.map = Some(map);
        self.last_revised = Some(revised);
        Ok(term)
    }
}

impl<P: MathPolicy> Mesh<P> for WindMesh {
    fn plan(
        &mut self,
        _: &State,
        _: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        Ok(None)
    }

    fn remap(
        &mut self,
        _: &MeshPlan,
        _: &State,
        _: &mut State,
        _: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        Err(bad_mesh("never plans a remesh".to_owned()))
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }

    fn take_mass_map(&mut self) -> Option<MassMap> {
        self.map.take()
    }

    fn change_mass(
        &mut self,
        state: &mut State,
        dm: f64,
        rate: &MassRate,
        _work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        if self.rule == WindMassRule::MesaThreeRegion {
            return self.change_mass_three_region(state, dm, rate);
        }

        if self.engine_remap {
            let (term, map) = redistribute_mass_mapped(
                state,
                dm,
                rate,
                1.0 + 1.0 / self.depth,
                StructureGuess::Homologous,
            )?;
            self.map = Some(map);
            return Ok(term);
        }
        if !dm.is_finite() || dm > 0.0 {
            return Err(bad_mesh(format!(
                "only losses are supported (dm = {dm:e})"
            )));
        }
        if dm == 0.0 {
            return Ok(EstimatorTerm::zero(ErrorSource::Remap));
        }
        let want = self.depth * dm.abs();
        let mut layer = 0.0;
        let mut n = 0;
        while n < state.n_zones() && (n == 0 || layer < want) {
            layer += state.dm[n];
            n += 1;
        }
        if layer + dm <= 0.0 || n == state.n_zones() {
            return Err(bad_mesh(format!(
                "loss {dm:e} g is not small against the star"
            )));
        }
        let f = (layer + dm) / layer;
        for v in &mut state.dm[..n] {
            *v *= f;
        }
        Ok(EstimatorTerm::zero(ErrorSource::Remap))
    }
}

#[cfg(test)]
mod fix3_prime_tests {
    use super::*;
    use spyres_next_num::{Exact, MathPolicy};

    #[test]
    fn update_radius_move_dd_leaves_untouched_iron_cells_bit_exact_and_matches_outer(
    ) {
        // Inner 5 cells are untouched pure Fe on a large R_center core;
        // outer cell gains mass (accretion).
        let r_center = 3.158_511_108_891_399_6e6_f64;
        let dm_old = [1.0e22, 5.0e21, 1.0e18, 1.0e17, 1.0e16, 4.3e15];
        let dm_new = [1.2e22, 5.0e21, 1.0e18, 1.0e17, 1.0e16, 4.3e15];
        let ln_rho = [
            Exact::ln(1.0e6),
            Exact::ln(5.0e6),
            Exact::ln(6.36e8),
            Exact::ln(6.36e8),
            Exact::ln(6.36e8),
            Exact::ln(6.36e8),
        ];
        // Intentionally seed ln_r_old with a solver-like +5 ulp offset from
        // the center-outward sum so we prove Fix 3' does NOT re-sum!
        let mut ln_r_old = [0.0_f64; 6];
        let _ = update_radius_dd(&dm_old, &ln_rho, &mut ln_r_old, r_center);
        for v in &mut ln_r_old {
            *v += 5.0 * 1.776_356_839_400_250_5e-15;
        }
        let mut ln_r_move = ln_r_old;
        let lo0 = update_radius_move_dd(
            &dm_old,
            &dm_new,
            &ln_rho,
            &ln_rho,
            &ln_r_old,
            &mut ln_r_move,
            r_center,
        )
        .expect("valid mass gain");
        // Untouched inner cells (j = 1..6) must be bit-for-bit identical.
        for j in 1..6 {
            assert_eq!(
                ln_r_move[j].to_bits(),
                ln_r_old[j].to_bits(),
                "untouched cell {j} moved under update_radius_move_dd"
            );
            assert_eq!(lo0[j], 0.0, "untouched cell {j} has nonzero lo0");
        }
        // Outer cell (j = 0) must agree with full re-sum to well under 1e-13.
        let mut ln_r_resum = [0.0_f64; 6];
        let lo_resum =
            update_radius_dd(&dm_new, &ln_rho, &mut ln_r_resum, r_center);
        let err =
            ((ln_r_move[0] + lo0[0]) - (ln_r_resum[0] + lo_resum[0])).abs();
        assert!(err < 1.0e-13, "outer cell diverged from re-sum by {err:e}");
    }

    #[test]
    fn update_radius_move_dd_errors_when_volume_factor_non_positive_equal_counts(
    ) {
        let r_center = 0.0_f64;
        let dm_old = [2.0e20, 1.0e20];
        let dm_new = [1.0e20, 0.0];
        let ln_rho = [Exact::ln(1.0), Exact::ln(1.0)];
        let mut ln_r_old = [0.0_f64; 2];
        let _ = update_radius_dd(&dm_old, &ln_rho, &mut ln_r_old, r_center);
        let mut ln_r_out = ln_r_old;
        let err = update_radius_move_dd(
            &dm_old,
            &dm_new,
            &ln_rho,
            &ln_rho,
            &ln_r_old,
            &mut ln_r_out,
            r_center,
        )
        .expect_err("must error when 1 + dV/V <= 0")
        .to_string();
        assert!(err.contains("j=1"), "missing face index: {err}");
        assert!(err.contains("1+dV/V="), "missing volume factor: {err}");
        assert!(err.contains("dV="), "missing dV: {err}");
        assert!(err.contains("V_old="), "missing V_old: {err}");
        assert!(err.contains("ln_r_old="), "missing ln_r_old: {err}");
    }

    #[test]
    fn update_radius_move_dd_errors_when_volume_factor_non_positive_unequal_counts(
    ) {
        let r_center = 0.0_f64;
        let dm_old = [1.0e20, 2.0e20, 1.0e20];
        let ln_rho_old = [Exact::ln(1.0); 3];
        let mut ln_r_old = [0.0_f64; 3];
        let _ = update_radius_dd(&dm_old, &ln_rho_old, &mut ln_r_old, r_center);

        // Matched face j=0 (jo=0) sees huge negative dV from segment (1..3 -> 1..2):
        // m_old = [4e20, 3e20, 1e20], m_new = [4e20, 1e20] — split/merge segment shrinks
        // enormously via higher density.
        // Set ln_r_old[0] = ln(1.0) so V_old[0] < |dV| cleanly triggers
        // 1 + dV/V <= 0 at matched face j=0 (jo=0).
        ln_r_old[0] = 0.0;
        let dm_new = [3.0e20, 1.0e20];
        let ln_rho_new = [Exact::ln(1.0e10), Exact::ln(1.0)];
        let mut ln_r_out = [0.0_f64; 2];
        let err_matched = update_radius_move_dd(
            &dm_old,
            &dm_new,
            &ln_rho_old,
            &ln_rho_new,
            &ln_r_old,
            &mut ln_r_out,
            r_center,
        )
        .expect_err("must error on matched face with 1 + dV/V <= 0")
        .to_string();
        assert!(
            err_matched.contains("j=0") && err_matched.contains("jo=0"),
            "missing matched face indices: {err_matched}"
        );
        assert!(
            err_matched.contains("1+dV/V=")
                && err_matched.contains("dV=")
                && err_matched.contains("V_old=")
                && err_matched.contains("ln_r_old="),
            "missing values in matched error: {err_matched}"
        );
        // Explicitly trigger the unmatched-face `v_base <= 0` guard:
        // m_old = [4e20, 3e20, 2e20, 1e20], m_new = [4e20, 2.5e20, 1e20]
        // (j=2 matches jo=3 with dv=0; j=1 is unmatched above last_matched=3).
        let dm_old_u = [1.0e20, 1.0e20, 1.0e20, 1.0e20];
        let ln_rho_old_u = [Exact::ln(1.0); 4];
        let mut ln_r_old_u = [0.0_f64; 4];
        let _ =
            update_radius_dd(&dm_old_u, &ln_rho_old_u, &mut ln_r_old_u, 0.0);
        let dm_new_u = [1.5e20, -2.0e20, 1.0e20];
        let ln_rho_new_u = [Exact::ln(1.0); 3];
        let mut ln_r_out_u = [0.0_f64; 3];
        let err_unmatched = update_radius_move_dd(
            &dm_old_u,
            &dm_new_u,
            &ln_rho_old_u,
            &ln_rho_new_u,
            &ln_r_old_u,
            &mut ln_r_out_u,
            0.0,
        )
        .expect_err("must error on unmatched face with v_base <= 0")
        .to_string();
        assert!(
            err_unmatched.contains("j=1")
                && err_unmatched.contains("last_matched=3")
                && err_unmatched.contains("v_base=")
                && err_unmatched.contains("dV=")
                && err_unmatched.contains("v_acc="),
            "missing values in unmatched error: {err_unmatched}"
        );
    }
}
