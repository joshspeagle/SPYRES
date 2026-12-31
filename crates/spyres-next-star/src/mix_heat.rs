// SPDX-License-Identifier: GPL-3.0-or-later
//! Block-conserving enthalpy redistribution for convective/turbulent
//! composition mixing (`STAR_MIX_CARRIES_HEAT=1`, D2, off by default).
//!
//! Under Lie-split `compose` + held start energy (`e_start = e(X_start)`),
//! homogenization across a sharp composition cliff (such as the Fe/C boundary
//! in thin neutron-star carbon-burning shells) injects the entire composition enthalpy change
//! `q_k = dm_k [h(P_k, T_k, X_after_mix[k]) - h(P_k, T_k, X_before_mix[k])]`
//! into a single structure step independently of `dt`, creating a `1 / dt`
//! residual wall whenever `dt >> dr^2 / D_mix`.
//!
//! For each connected mixed block `[l..=r]` (`a[l] == 0`, `a[l+1..=r] > 0`,
//! `a[r+1] == 0`), D2 evaluates `q_k` at each cell's own start-of-step
//! `(P_k, T_k)` using only real pre-mix and post-mix compositions (burning
//! excluded), then distributes the small non-linearity mismatch
//! `S = sum_{k=l}^r q_k` across the block in proportion to heat capacity
//! `wt_k = dm_k cp_k T_k`:
//! `mix_heat[k] = (q_k - (wt_k / W) * S) / dt`.
//! The tiny rounding remainder is absorbed into the cell with largest `wt_k`,
//! so `sum_{k=l}^r mix_heat[k] == 0` to machine precision without altering
//! `L`, `gradr`, or MLT.

use std::fmt;
use std::sync::{Arc, Mutex, OnceLock};

use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{BatchKey, EosOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_micro::{finish_zone, OracleEos};
use spyres_next_num::{CostCounters, Exact, MathPolicy};

/// Error returned by the mixing-enthalpy evaluation (`#2457`).
///
/// Only [`MixHeatError::RoundingLimit`] is retryable at a shorter step; every
/// other defect (length mismatch, mass imbalance, non-finite inputs, EOS
/// failure, block matter-conservation violation) is wrapped in
/// [`MixHeatError::Fatal`] and stops the run.
#[derive(Debug, Clone, PartialEq)]
pub enum MixHeatError {
    /// Derived Form 2 rounding allowance
    /// `max(1.0e-9 * max(1, m), f64::EPSILON * gross_flow)` exceeded
    /// [`FORM2_SUM_DX_HARD_CAP`] (`1.0e-6`, finite).
    RoundingLimit {
        /// Global zone index (0-based, surface-first).
        zone: usize,
        /// `m = 0.5 * (sum_p + sum_m)`.
        m: f64,
        /// Requested tolerance `raw_tol > FORM2_SUM_DX_HARD_CAP`.
        raw_tol: f64,
        /// Gross nuclear flow estimate `g_jac` at `zone`.
        gross_flow: f64,
        /// Rounding floor `f64::EPSILON * gross_flow`.
        u_g: f64,
        /// Top 3 `(species_index, dx_mix_value)` entries sorted by `|dx_mix|`
        /// descending.
        top_dx_mix: Vec<(usize, f64)>,
    },
    /// Any non-retryable mixing-enthalpy defect.
    Fatal(MicroError),
}

impl MixHeatError {
    /// Formats the error including species names when available.
    #[must_use]
    pub fn format_with_species(&self, names: &[String]) -> String {
        match self {
            Self::RoundingLimit {
                zone,
                m,
                raw_tol,
                gross_flow,
                u_g,
                top_dx_mix,
            } => {
                let top = top_dx_mix
                    .iter()
                    .map(|&(idx, val)| {
                        let nm = names.get(idx).map_or("?", String::as_str);
                        format!("{nm}[{idx}]={val:+.3e}")
                    })
                    .collect::<Vec<_>>()
                    .join(", ");
                format!(
                    "form2 dx_mix rounding limit asks for more than \
                     {FORM2_SUM_DX_HARD_CAP:.1e} at zone {zone}: \
                     m={m:.3e} raw_tol={raw_tol:.3e} \
                     gross_flow={gross_flow:.3e} u_g={u_g:.3e} \
                     top_dx_mix=[{top}]"
                )
            }
            Self::Fatal(e) => e.to_string(),
        }
    }
}

impl fmt::Display for MixHeatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RoundingLimit { .. } => {
                write!(f, "{}", self.format_with_species(&[]))
            }
            Self::Fatal(e) => write!(f, "{e}"),
        }
    }
}

impl std::error::Error for MixHeatError {}

impl From<MicroError> for MixHeatError {
    fn from(e: MicroError) -> Self {
        Self::Fatal(e)
    }
}

/// Minimum `d ln P / d ln rho` accepted in the 1D `(P, T)` Newton denominator.
const CHI_RHO_FLOOR: f64 = 0.05;

/// Relative pressure convergence target `|ln P - ln P_f|` for
/// [`eval_h_at_pt`].
const PT_TOL: f64 = 1.0e-12;

/// Maximum Newton iterations using the floored slope `CHI_RHO_FLOOR`.
const PT_MAX_ITERS: usize = 25;

/// Additional Newton iterations using the true `d_lnp_dlnrho` slope when the
/// floored rounds have not yet converged (e.g. radiation-dominated zones).
const PT_RAD_TAIL_ITERS: usize = 25;

/// Total Newton iteration budget (`PT_MAX_ITERS + PT_RAD_TAIL_ITERS`).
const PT_TOTAL_ITERS: usize = PT_MAX_ITERS + PT_RAD_TAIL_ITERS;

/// Maximum `|d ln rho|` step per Newton iteration.
const PT_MAX_STEP: f64 = 0.5;

/// Real pre-mixing and post-mixing compositions (or coupled mixing increment
/// `dx_mix`) for one connected mixed block `[l..=r]` (`a[l] == 0`,
/// `a[l+1..=r] > 0`, `a[r+1] == 0`).
#[derive(Debug, Clone, PartialEq)]
pub struct MixBlock {
    /// Outer cell index `l` of the connected mixed block (inclusive).
    pub l: usize,
    /// Inner cell index `r` of the connected mixed block (inclusive).
    pub r: usize,
    /// Real pre-mixing mass fractions per cell in `l..=r` (length `r - l + 1`,
    /// each length `n_species`). Empty for coupled cells where `dx_mix[j]` is
    /// `Some`.
    pub x_before: Vec<Vec<f64>>,
    /// Real post-mixing mass fractions per cell in `l..=r` (length `r - l + 1`,
    /// each length `n_species`).
    pub x_after: Vec<Vec<f64>>,
    /// Optional unclipped, unrescaled coupled mixing mass-fraction increment
    /// `dx_mix = A * (y - y0a - dt_r * f_burn)` per cell in `l..=r`.
    /// Empty for pure/alone blocks (preserving the unchanged path).
    pub dx_mix: Vec<Option<Vec<f64>>>,
    /// Optional unclipped, unrescaled mixing increment recorded before
    /// `normalize_simplex` for `alone[cell]` and Form 1 coupled cells (`None`
    /// for Form 2 cells, which store the same increment in `dx_mix`; empty for
    /// pure blocks). Used by the block matter-conservation check so simplex
    /// renormalization does not masquerade as mass error.
    pub dx_raw: Vec<Option<Vec<f64>>>,
    /// Optional `m = 0.5 * (sum_p + sum_m)` per coupled cell (Form 1 and
    /// Form 2) for `max_m` tracking and Switch C (`STAR_MIX_HEAT_ZERO_M_GT`).
    /// Empty for pure/alone blocks.
    pub m_coupled: Vec<Option<f64>>,
    /// Per-cell dimensionless gross nuclear flow estimate
    /// `dt_r[k] * max_i sum_j (A_i * |J_{ij}| * |y_j|)` (empty for pure
    /// blocks; `0.0` for `alone` cells), bounding the `f64` rounding floor of
    /// Form 2's `sum(dx_mix)` check.
    pub gross_flow: Vec<f64>,
}

/// Realized connected mixed blocks recorded by one transport/compose call for
/// the immediately following structure solve.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MixBlocks {
    /// Number of zones `nz` the block indices refer to.
    pub nz: usize,
    /// Connected mixed blocks with `r > l`.
    pub blocks: Vec<MixBlock>,
}

/// Shared handle linking `ConvectiveMixing` / `Composer` to `StarStructure`.
pub type SharedMixBlocks = Arc<Mutex<Option<MixBlocks>>>;

/// Threshold on `neg_clipped = sum_{before_i < 0} (-before_i)` above which a
/// coupled cell switches from Form 1 (`h(after) - h(before)`) to Form 2
/// (normalized `Dp`/`Dm` convex-combination difference).
pub const FORM2_NEG_CLIP_THRESHOLD: f64 = 1.0e-12;

/// Maximum positive/negative mixing mass imbalance allowed in Form 2
/// relative to `max(1.0, m)`, floored at `f64::EPSILON * gross_flow` and
/// capped at [`FORM2_SUM_DX_HARD_CAP`].
///
/// Separate `Dp`/`Dm` normalization keeps matter and energy from leaking
/// between species and leaves `m` uncertain by `d/2`. During stiff burning
/// (`g_jac = 1.29e8 -> f64::EPSILON * g_jac = 2.9e-8`), the largest measured
/// `diff / (f64::EPSILON * g_jac)` was `0.059` (`17x` margin).
const FORM2_SUM_DX_REL_TOL: f64 = 1.0e-9;

/// Hard ceiling on the derived Form 2 rounding allowance
/// `max(FORM2_SUM_DX_REL_TOL * max(1, m), f64::EPSILON * gross_flow)`.
const FORM2_SUM_DX_HARD_CAP: f64 = 1.0e-6;

/// Warning/counter threshold on Form 2 `|sum_p - sum_m|` (counted in
/// `form2_sum_dx_over_1e9`).
const FORM2_SUM_DX_WARN_TOL: f64 = 1.0e-9;

/// Floor on `u_g = f64::EPSILON * gross_flow` below which `diff / u_g` is not
/// recorded into `max_sum_dx_over_ug` (avoids amplifying cool-cell noise).
pub const FORM2_UG_REPORT_FLOOR: f64 = 1.0e-9;

/// Hard block-and-species matter-conservation limit relative to `block_mass`.
///
/// Guards against lagged-rate or non-conservative mixing errors across active
/// blocks and species.
const BLOCK_CONS_REL_TOL: f64 = 1.0e-9;

/// Warning/counter threshold on block matter-conservation error relative to
/// `block_mass` (counted in `block_cons_over_1e9`).
const BLOCK_CONS_WARN_TOL: f64 = 1.0e-9;

/// Minimum `sum_dm_abs_dx / block_mass` for `max_cons_rel` reporting (dust
/// below this floor is excluded from `max_cons_rel`).
const CONS_REL_DUST_FLOOR: f64 = 1.0e-12;

/// Maximum convex-combination step `e = min(m, FORM2_MAX_E)` for Form 2.
pub const FORM2_MAX_E: f64 = 0.01;

fn check_half_e_enabled() -> bool {
    static ENABLED: OnceLock<bool> = OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("STAR_MIX_HEAT_CHECK_HALF_E")
            .ok()
            .is_some_and(|v| v == "1" || v.eq_ignore_ascii_case("true"))
    })
}

/// Returns whether a cell triggers Form 2 (`neg_clipped > 1e-12`).
fn neg_clipped_of(before: &[f64]) -> f64 {
    before.iter().filter(|&&b| b < 0.0).map(|&b| -b).sum()
}

/// Run-level diagnostic summary of the D2 block mismatch `S = sum q_k`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MixHeatSummary {
    /// Number of accepted evaluations with at least one active block.
    pub active_steps: u64,
    /// Largest single-block `|S| / (L_scale * dt)` encountered.
    pub max_abs_s_over_l_dt: f64,
    /// Model number where `max_abs_s_over_l_dt` occurred.
    pub max_model: u64,
    /// Block `[l..=r]` where `max_abs_s_over_l_dt` occurred.
    pub max_block: (usize, usize),
    /// Accumulated `sum |S|` (erg) over recorded evaluations.
    pub sum_abs_s: f64,
    /// Accumulated inner EOS evaluations (`eval_zone_pt_raw`) over recorded
    /// accepted evaluations.
    pub eos_calls: u64,
    /// Accumulated `s_before` evaluations skipped by `start_h` reuse over
    /// recorded accepted evaluations.
    pub start_h_hits: u64,
    /// Number of `prepare_structure` passes that reused `try_mix_heat`.
    pub cache_hits: u64,
    /// Number of accepted evaluations containing at least one active Form 2
    /// cell.
    pub form2_steps: u64,
    /// Total active Form 2 cells over recorded accepted evaluations.
    pub form2_cells: u64,
    /// Largest `m = 0.5 * (sum_p + sum_m)` observed across coupled cells.
    pub max_m: f64,
    /// Largest `|sum_p - sum_m|` observed across active coupled cells.
    pub max_sum_dx_diff: f64,
    /// `m = 0.5 * (sum_p + sum_m)` at `max_sum_dx_diff`.
    pub max_sum_dx_m: f64,
    /// Model number at `max_sum_dx_diff`.
    pub max_sum_dx_model: u64,
    /// Zone index at `max_sum_dx_diff`.
    pub max_sum_dx_zone: usize,
    /// Number of Form 2 cell evaluations with `|sum_p - sum_m| > 1.0e-9`.
    pub form2_sum_dx_over_1e9: u64,
    /// Largest `|sum_p - sum_m| / (f64::EPSILON * gross_flow)` over Form 2
    /// cells with `gross_flow > 0.0`.
    pub max_sum_dx_over_ug: f64,
    /// Model number at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_model: u64,
    /// Zone index at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_zone: usize,
    /// Largest `|q(e) - q(e/2)|` relative diff when
    /// `STAR_MIX_HEAT_CHECK_HALF_E=1`.
    pub half_e_max_rel: f64,
    /// Model number at `half_e_max_rel`.
    pub half_e_model: u64,
    /// Zone index at `half_e_max_rel`.
    pub half_e_zone: usize,
    /// Step size `e` at `half_e_max_rel`.
    pub half_e_e: f64,
    /// Mixing amplitude `m` at `half_e_max_rel`.
    pub half_e_m: f64,
    /// Number of Form 2 cells sampled by `STAR_MIX_HEAT_CHECK_HALF_E=1`.
    pub half_e_samples: u64,
    /// Largest `|sum_j dm_j dx_j[i]| / sum_j dm_j |dx_j[i]|` across active
    /// blocks and species.
    pub max_cons_rel: f64,
    /// Model number at `max_cons_rel`.
    pub cons_rel_model: u64,
    /// Block `[l..=r]` at `max_cons_rel`.
    pub cons_rel_block: (usize, usize),
    /// Species index at `max_cons_rel`.
    pub cons_rel_sp: usize,
    /// `sum_j dm_j dx_j[i]` (g) at `max_cons_rel`.
    pub cons_rel_sum_dm_dx: f64,
    /// `sum_j dm_j |dx_j[i]|` (g) at `max_cons_rel`.
    pub cons_rel_sum_dm_abs_dx: f64,
    /// Largest `|sum_j dm_j dx_j[i]| / sum_j dm_j` across active blocks and
    /// species.
    pub max_cons_over_mblk: f64,
    /// Model number at `max_cons_over_mblk`.
    pub cons_mblk_model: u64,
    /// Block `[l..=r]` at `max_cons_over_mblk`.
    pub cons_mblk_block: (usize, usize),
    /// Species index at `max_cons_over_mblk`.
    pub cons_mblk_sp: usize,
    /// `sum_j dm_j dx_j[i]` (g) at `max_cons_over_mblk`.
    pub cons_mblk_sum_dm_dx: f64,
    /// Block mass `sum_j dm_j` (g) at `max_cons_over_mblk`.
    pub cons_mblk_mass: f64,
    /// Number of block-species checks with `over_m > 1.0e-9`.
    pub block_cons_over_1e9: u64,
    /// Number of tries retried due to [`MixHeatError::RoundingLimit`].
    pub rounding_retries: u64,
}

static MIX_HEAT_SUMMARY: Mutex<MixHeatSummary> = Mutex::new(MixHeatSummary {
    active_steps: 0,
    max_abs_s_over_l_dt: 0.0,
    max_model: 0,
    max_block: (0, 0),
    sum_abs_s: 0.0,
    eos_calls: 0,
    start_h_hits: 0,
    cache_hits: 0,
    form2_steps: 0,
    form2_cells: 0,
    max_m: 0.0,
    max_sum_dx_diff: 0.0,
    max_sum_dx_m: 0.0,
    max_sum_dx_model: 0,
    max_sum_dx_zone: 0,
    form2_sum_dx_over_1e9: 0,
    max_sum_dx_over_ug: 0.0,
    max_sum_dx_over_ug_model: 0,
    max_sum_dx_over_ug_zone: 0,
    half_e_max_rel: 0.0,
    half_e_model: 0,
    half_e_zone: 0,
    half_e_e: 0.0,
    half_e_m: 0.0,
    half_e_samples: 0,
    max_cons_rel: 0.0,
    cons_rel_model: 0,
    cons_rel_block: (0, 0),
    cons_rel_sp: 0,
    cons_rel_sum_dm_dx: 0.0,
    cons_rel_sum_dm_abs_dx: 0.0,
    max_cons_over_mblk: 0.0,
    cons_mblk_model: 0,
    cons_mblk_block: (0, 0),
    cons_mblk_sp: 0,
    cons_mblk_sum_dm_dx: 0.0,
    cons_mblk_mass: 0.0,
    block_cons_over_1e9: 0,
    rounding_retries: 0,
});

/// Records one retryable [`MixHeatError::RoundingLimit`] try.
pub fn record_mix_heat_rounding_retry() {
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        g.rounding_retries += 1;
    }
}

/// Records one `try_mix_heat` cache hit in the run-level summary.
pub fn record_mix_heat_cache_hit() {
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        g.cache_hits += 1;
    }
}

/// Records one step's block mismatch diagnostics into the run-level summary.
pub fn record_mix_heat_summary(
    model: u64,
    dt: f64,
    l_scale: f64,
    stats: &MixHeatStats,
) {
    if stats.active_blocks == 0 {
        return;
    }
    if crate::diag::enabled() && stats.form2_cells > 0 {
        crate::diag::set("mix_heat_max_m", format!("{:.6e}", stats.max_m));
    }
    let denom = (l_scale * dt).max(f64::MIN_POSITIVE);
    let max_ratio = stats.max_block_abs_s / denom;
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        g.active_steps += 1;
        g.sum_abs_s += stats.sum_abs_s;
        g.eos_calls += stats.eos_calls;
        g.start_h_hits += stats.start_h_hits;
        if stats.form2_cells > 0 {
            g.form2_steps += 1;
            g.form2_cells += stats.form2_cells;
        }
        if stats.max_m > g.max_m {
            g.max_m = stats.max_m;
        }
        if stats.max_cons_rel > g.max_cons_rel {
            g.max_cons_rel = stats.max_cons_rel;
            g.cons_rel_model = model;
            g.cons_rel_block = stats.cons_rel_block;
            g.cons_rel_sp = stats.cons_rel_sp;
            g.cons_rel_sum_dm_dx = stats.cons_rel_sum_dm_dx;
            g.cons_rel_sum_dm_abs_dx = stats.cons_rel_sum_dm_abs_dx;
        }
        if stats.max_cons_over_mblk > g.max_cons_over_mblk {
            g.max_cons_over_mblk = stats.max_cons_over_mblk;
            g.cons_mblk_model = model;
            g.cons_mblk_block = stats.cons_mblk_block;
            g.cons_mblk_sp = stats.cons_mblk_sp;
            g.cons_mblk_sum_dm_dx = stats.cons_mblk_sum_dm_dx;
            g.cons_mblk_mass = stats.cons_mblk_mass;
        }
        if stats.max_sum_dx_diff > g.max_sum_dx_diff {
            g.max_sum_dx_diff = stats.max_sum_dx_diff;
            g.max_sum_dx_m = stats.max_sum_dx_m;
            g.max_sum_dx_model = model;
            g.max_sum_dx_zone = stats.max_sum_dx_zone;
        }
        if stats.max_sum_dx_over_ug > g.max_sum_dx_over_ug {
            g.max_sum_dx_over_ug = stats.max_sum_dx_over_ug;
            g.max_sum_dx_over_ug_model = model;
            g.max_sum_dx_over_ug_zone = stats.max_sum_dx_over_ug_zone;
        }
        g.form2_sum_dx_over_1e9 += stats.form2_sum_dx_over_1e9;
        g.block_cons_over_1e9 += stats.block_cons_over_1e9;
        if stats.half_e_samples > 0 {
            g.half_e_samples += stats.half_e_samples;
            if stats.half_e_max_rel > g.half_e_max_rel {
                g.half_e_max_rel = stats.half_e_max_rel;
                g.half_e_model = model;
                g.half_e_zone = stats.half_e_zone;
                g.half_e_e = stats.half_e_e;
                g.half_e_m = stats.half_e_m;
            }
        }
        if max_ratio > g.max_abs_s_over_l_dt {
            g.max_abs_s_over_l_dt = max_ratio;
            g.max_model = model;
            g.max_block = stats.max_block_range;
        }
    }
}

/// Returns and resets the run-level D2 block mismatch summary.
#[must_use]
pub fn take_mix_heat_summary() -> MixHeatSummary {
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        std::mem::take(&mut *g)
    } else {
        MixHeatSummary::default()
    }
}

/// Per-step diagnostic statistics returned by [`compute_mix_heat`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MixHeatStats {
    /// Sum of `S` across all active blocks (erg).
    pub sum_s: f64,
    /// Sum of `|S|` across all active blocks (erg).
    pub sum_abs_s: f64,
    /// Largest single-block `|S|` (erg).
    pub max_block_abs_s: f64,
    /// `[l..=r]` range of the block with `max_block_abs_s`.
    pub max_block_range: (usize, usize),
    /// Number of connected mixed blocks evaluated.
    pub active_blocks: usize,
    /// Number of cells with `max_i |x_after - x_before| > 1e-15`.
    pub active_cells: usize,
    /// Inner EOS evaluations (`eval_zone_pt_raw`) executed for this call.
    pub eos_calls: u64,
    /// Number of `s_before` evaluations skipped via `start_h` reuse.
    pub start_h_hits: u64,
    /// Number of active Form 2 cells evaluated in this call.
    pub form2_cells: u64,
    /// Largest `m = 0.5 * (sum_p + sum_m)` observed across coupled cells.
    pub max_m: f64,
    /// Largest `|sum_p - sum_m|` observed across active coupled cells.
    pub max_sum_dx_diff: f64,
    /// `m = 0.5 * (sum_p + sum_m)` at `max_sum_dx_diff`.
    pub max_sum_dx_m: f64,
    /// Zone index at `max_sum_dx_diff`.
    pub max_sum_dx_zone: usize,
    /// Number of Form 2 cell evaluations with `|sum_p - sum_m| > 1.0e-9`.
    pub form2_sum_dx_over_1e9: u64,
    /// Largest `|sum_p - sum_m| / (f64::EPSILON * gross_flow)` over Form 2
    /// cells with `gross_flow > 0.0`.
    pub max_sum_dx_over_ug: f64,
    /// Model number at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_model: u64,
    /// Zone index at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_zone: usize,
    /// Largest `|q(e) - q(e/2)|` relative diff when
    /// `STAR_MIX_HEAT_CHECK_HALF_E=1`.
    pub half_e_max_rel: f64,
    /// Zone index at `half_e_max_rel`.
    pub half_e_zone: usize,
    /// Step size `e` at `half_e_max_rel`.
    pub half_e_e: f64,
    /// Mixing amplitude `m` at `half_e_max_rel`.
    pub half_e_m: f64,
    /// Number of Form 2 cells sampled by `STAR_MIX_HEAT_CHECK_HALF_E=1`.
    pub half_e_samples: u64,
    /// Largest `|sum_j dm_j dx_j[i]| / sum_j dm_j |dx_j[i]|` across active
    /// blocks and species.
    pub max_cons_rel: f64,
    /// Block `[l..=r]` at `max_cons_rel`.
    pub cons_rel_block: (usize, usize),
    /// Species index at `max_cons_rel`.
    pub cons_rel_sp: usize,
    /// `sum_j dm_j dx_j[i]` (g) at `max_cons_rel`.
    pub cons_rel_sum_dm_dx: f64,
    /// `sum_j dm_j |dx_j[i]|` (g) at `max_cons_rel`.
    pub cons_rel_sum_dm_abs_dx: f64,
    /// Largest `|sum_j dm_j dx_j[i]| / sum_j dm_j` across active blocks and
    /// species.
    pub max_cons_over_mblk: f64,
    /// Block `[l..=r]` at `max_cons_over_mblk`.
    pub cons_mblk_block: (usize, usize),
    /// Species index at `max_cons_over_mblk`.
    pub cons_mblk_sp: usize,
    /// `sum_j dm_j dx_j[i]` (g) at `max_cons_over_mblk`.
    pub cons_mblk_sum_dm_dx: f64,
    /// Block mass `sum_j dm_j` (g) at `max_cons_over_mblk`.
    pub cons_mblk_mass: f64,
    /// Number of block-species checks with `over_m > 1.0e-9`.
    pub block_cons_over_1e9: u64,
    /// Number of tries retried due to [`MixHeatError::RoundingLimit`].
    pub rounding_retries: u64,
}

/// Normalizes a composition vector onto the simplex (`x >= 0, sum x == 1`).
fn normalize_simplex(x: &mut [f64]) {
    let mut s = 0.0;
    for v in x.iter_mut() {
        if *v < 0.0 {
            *v = 0.0;
        }
        s += *v;
    }
    if s > 0.0 {
        for v in x.iter_mut() {
            *v /= s;
        }
    }
}

/// Records connected mixed blocks from pure mixing (`mixing.rs::apply`).
#[must_use]
pub fn build_mix_blocks_pure(
    a: &[f64],
    nz: usize,
    x_before: &[Vec<f64>],
    x_after: &[Vec<f64>],
) -> MixBlocks {
    let n_sp = x_before.len();
    if nz < 2 || n_sp == 0 || a.len() < nz + 1 {
        return MixBlocks {
            nz,
            blocks: Vec::new(),
        };
    }
    let mut blocks = Vec::new();
    let mut k = 0;
    while k < nz {
        if k + 1 >= nz || a[k + 1] <= 0.0 {
            k += 1;
            continue;
        }
        let l = k;
        let mut r = k + 1;
        while r + 1 < nz && a[r + 1] > 0.0 {
            r += 1;
        }
        let len = r - l + 1;
        let mut xb = Vec::with_capacity(len);
        let mut xa = Vec::with_capacity(len);
        for cell in l..=r {
            xb.push((0..n_sp).map(|i| x_before[i][cell]).collect());
            xa.push((0..n_sp).map(|i| x_after[i][cell]).collect());
        }
        blocks.push(MixBlock {
            l,
            r,
            x_before: xb,
            x_after: xa,
            dx_mix: Vec::new(),
            dx_raw: Vec::new(),
            m_coupled: Vec::new(),
            gross_flow: Vec::new(),
        });
        k = r + 1;
    }
    MixBlocks { nz, blocks }
}

/// Records connected mixed blocks from a coupled burn+mix solve (`compose.rs`).
///
/// Matches the residual `y - y0a - dt_r * f_burn = mix`:
/// - For `alone[k]` cells (including `op_split` cells), `x_before = A * y0`,
///   `x_after = A * y`, `dx_mix = None` (the unchanged path).
/// - For coupled burning cells (`!alone[k]`), stores the unclipped, unrescaled
///   mixing increment `dx_mix = Some(A * (y - y0a - dt_r * f_burn))` alongside
///   `x_after = A * y` (normalized onto the simplex), leaving `x_before` empty
///   so nuclear burning never enters `q_k` and no negative mass fractions are
///   ever clipped/rescaled.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn build_mix_blocks_coupled(
    a: &[f64],
    nz: usize,
    n_sp: usize,
    y0: &[f64],
    y0a: &[f64],
    y: &[f64],
    dt_r: &[f64],
    f_burn: &[f64],
    alone: &[bool],
    mass_number: &[f64],
    gross_flow: &[f64],
) -> MixBlocks {
    if nz < 2 || n_sp == 0 || a.len() < nz + 1 {
        return MixBlocks {
            nz,
            blocks: Vec::new(),
        };
    }
    let mut blocks = Vec::new();
    let mut k = 0;
    while k < nz {
        if k + 1 >= nz || a[k + 1] <= 0.0 {
            k += 1;
            continue;
        }
        let l = k;
        let mut r = k + 1;
        while r + 1 < nz && a[r + 1] > 0.0 {
            r += 1;
        }
        let len = r - l + 1;
        let mut xb = Vec::with_capacity(len);
        let mut xa = Vec::with_capacity(len);
        let mut dxm = Vec::with_capacity(len);
        let mut dxr = Vec::with_capacity(len);
        let mut mc = Vec::with_capacity(len);
        let mut gf = Vec::with_capacity(len);
        for cell in l..=r {
            let off = cell * n_sp;
            let mut after = vec![0.0_f64; n_sp];
            if alone[cell] {
                let mut before = vec![0.0_f64; n_sp];
                let mut raw_dx = vec![0.0_f64; n_sp];
                for i in 0..n_sp {
                    let am = mass_number[i];
                    before[i] = am * y0[off + i];
                    after[i] = am * y[off + i];
                    raw_dx[i] = after[i] - before[i];
                }
                normalize_simplex(&mut before);
                normalize_simplex(&mut after);
                xb.push(before);
                xa.push(after);
                dxm.push(None);
                dxr.push(Some(raw_dx));
                mc.push(None);
                gf.push(0.0);
            } else {
                let mut before = vec![0.0_f64; n_sp];
                let mut dx = vec![0.0_f64; n_sp];
                let mut sum_p = 0.0_f64;
                let mut sum_m = 0.0_f64;
                for i in 0..n_sp {
                    let am = mass_number[i];
                    let x_a = am * y[off + i];
                    let dx_i = am
                        * (y[off + i]
                            - y0a[off + i]
                            - dt_r[cell] * f_burn[off + i]);
                    after[i] = x_a;
                    before[i] = x_a - dx_i;
                    dx[i] = dx_i;
                    if dx_i > 0.0 {
                        sum_p += dx_i;
                    } else if dx_i < 0.0 {
                        sum_m += -dx_i;
                    }
                }
                let m_val = 0.5 * (sum_p + sum_m);
                mc.push(Some(m_val));
                gf.push(gross_flow.get(cell).copied().unwrap_or(0.0));
                if neg_clipped_of(&before) <= FORM2_NEG_CLIP_THRESHOLD {
                    // Form 1: the unchanged path, bit-for-bit identical.
                    normalize_simplex(&mut before);
                    normalize_simplex(&mut after);
                    xb.push(before);
                    xa.push(after);
                    dxm.push(None);
                    dxr.push(Some(dx));
                } else {
                    // Form 2: unclipped, unrescaled dx_mix.
                    normalize_simplex(&mut after);
                    xb.push(Vec::new());
                    xa.push(after);
                    dxm.push(Some(dx));
                    dxr.push(None);
                }
            }
        }
        blocks.push(MixBlock {
            l,
            r,
            x_before: xb,
            x_after: xa,
            dx_mix: dxm,
            dx_raw: dxr,
            m_coupled: mc,
            gross_flow: gf,
        });
        k = r + 1;
    }
    MixBlocks { nz, blocks }
}

/// Half the L1 mass of `he4` moved by mixing across `blocks` (g), excluding
/// burning (print-only diagnostic).
#[must_use]
pub fn he_mix_moved_g(blocks: &MixBlocks, dm: &[f64], he4_idx: usize) -> f64 {
    let mut sum = 0.0_f64;
    for b in &blocks.blocks {
        for (i, cell) in (b.l..=b.r).enumerate() {
            let Some(&dm_k) = dm.get(cell) else {
                continue;
            };
            if let Some(Some(dx)) = b.dx_mix.get(i) {
                if let Some(&d) = dx.get(he4_idx) {
                    sum += dm_k * d.abs();
                }
            } else if let (Some(xa), Some(xb)) =
                (b.x_after.get(i), b.x_before.get(i))
            {
                if let (Some(&a), Some(&b0)) =
                    (xa.get(he4_idx), xb.get(he4_idx))
                {
                    sum += dm_k * (a - b0).abs();
                }
            }
        }
    }
    0.5 * sum
}

/// Returned thermodynamic state from [`eval_h_at_pt`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct PtState {
    /// Specific enthalpy `h = e + P / rho` (erg g^-1).
    pub h: f64,
    /// Converged `ln rho` (rho in g cm^-3).
    pub ln_rho: f64,
    /// Specific internal energy `e` (erg g^-1).
    pub e: f64,
    /// Specific heat at constant pressure `c_P` (erg g^-1 K^-1).
    pub cp: f64,
}

/// Evaluates `(ln_p, d_lnp_dlnrho, e, cp)` for one zone via `eos.fast()`, or
/// via `Provider::<Exact>::eval_batch` when `eos.fast()` is unavailable.
pub(crate) fn eval_zone_pt_raw(
    eos: &OracleEos,
    ln_rho: f64,
    ln_t: f64,
    xa: &[f64],
    zone: usize,
) -> Result<(f64, f64, f64, f64), MicroError> {
    if let Some(fast) = eos.fast() {
        let z = fast.eval_zone(ln_rho, ln_t, xa, zone)?;
        let (fields, _) = finish_zone(&z, ln_rho, ln_t, xa);
        return Ok((fields[0][0], fields[0][1], fields[1][0], fields[4][0]));
    }
    let mut x = SpeciesMajor::zeros(xa.len(), 1);
    for (s, &v) in xa.iter().enumerate() {
        x.set(s, 0, v);
    }
    let b = ThermoBatch {
        first_zone: zone,
        ln_rho: vec![ln_rho],
        ln_t: vec![ln_t],
        abar: Vec::new(),
        zbar: Vec::new(),
        x,
        eta: Vec::new(),
    };
    let mut out = EosOut::default();
    let mut work = CostCounters::default();
    Provider::<Exact>::eval_batch(
        eos,
        BatchKey::new(0, 0),
        &b,
        &mut out,
        &mut (),
        &mut work,
    )?;
    Ok((
        out.ln_p.val[0],
        out.ln_p.d_ln_rho[0],
        out.e.val[0],
        out.cp.val[0],
    ))
}

/// Evaluates specific enthalpy `h = e + P / rho` (erg g^-1) and the converged
/// `ln_rho` at fixed total pressure `ln_p_f`, temperature `ln_t_f`, and
/// composition `xa` using the run's own [`OracleEos`].
///
/// # Errors
///
/// Returns [`MicroError`] if the EOS cannot evaluate, fails to converge, or
/// produces non-finite values.
pub fn eval_h_at_pt(
    eos: &OracleEos,
    ln_p_f: f64,
    ln_t_f: f64,
    xa: &[f64],
    ln_rho_guess: f64,
    zone: usize,
) -> Result<PtState, MicroError> {
    let mut eos_calls = 0_u64;
    eval_h_at_pt_counted(
        eos,
        ln_p_f,
        ln_t_f,
        xa,
        ln_rho_guess,
        zone,
        &mut eos_calls,
    )
}

fn eval_h_at_pt_counted(
    eos: &OracleEos,
    ln_p_f: f64,
    ln_t_f: f64,
    xa: &[f64],
    ln_rho_guess: f64,
    zone: usize,
    eos_calls: &mut u64,
) -> Result<PtState, MicroError> {
    if !(ln_p_f.is_finite() && ln_t_f.is_finite() && ln_rho_guess.is_finite()) {
        return Err(MicroError::OutOfDomain {
            provider: "mix-heat",
            zone,
        });
    }
    let mut ln_rho = ln_rho_guess;
    let mut lo: Option<(f64, f64)> = None;
    let mut hi: Option<(f64, f64)> = None;
    let mut last_err = String::new();
    for iter in 0..PT_TOTAL_ITERS {
        *eos_calls += 1;
        let (ln_p, d_lnp_dlnrho, e, cp) =
            eval_zone_pt_raw(eos, ln_rho, ln_t_f, xa, zone)?;
        if !(ln_p.is_finite() && e.is_finite() && d_lnp_dlnrho.is_finite()) {
            return Err(MicroError::Oracle {
                provider: "mix-heat",
                message: format!("non-finite EOS state at zone {zone}"),
            });
        }
        let f = ln_p - ln_p_f;
        if f.abs() <= PT_TOL {
            let h = e + Exact::exp(ln_p - ln_rho);
            return Ok(PtState { h, ln_rho, e, cp });
        }
        if f < 0.0 {
            lo = Some((ln_rho, f));
        } else {
            hi = Some((ln_rho, f));
        }
        let denom = if iter < PT_MAX_ITERS {
            d_lnp_dlnrho.max(CHI_RHO_FLOOR)
        } else {
            if !(d_lnp_dlnrho > 0.0 && d_lnp_dlnrho.is_finite()) {
                return Err(MicroError::Oracle {
                    provider: "mix-heat",
                    message: format!(
                        "non-positive/non-finite d_lnp_dlnrho = {d_lnp_dlnrho:e} at zone {zone} (iter {iter}, ln_rho = {ln_rho:.8})"
                    ),
                });
            }
            d_lnp_dlnrho
        };
        let mut step = (-f / denom).clamp(-PT_MAX_STEP, PT_MAX_STEP);
        let mut next = ln_rho + step;
        if let (Some((rl, _)), Some((rh, _))) = (lo, hi) {
            if next <= rl || next >= rh {
                next = 0.5 * (rl + rh);
                step = next - ln_rho;
            }
        }
        if step.abs() <= 1.0e-14 * ln_rho.abs().max(1.0) {
            let h = e + Exact::exp(ln_p - ln_rho);
            return Ok(PtState { h, ln_rho, e, cp });
        }
        last_err = format!(
            "|ln_p - ln_p_f| = {:.3e} at ln_rho = {ln_rho:.8}",
            f.abs()
        );
        ln_rho = next;
    }
    Err(MicroError::Oracle {
        provider: "mix-heat",
        message: format!(
            "eval_h_at_pt did not converge at zone {zone} in {PT_TOTAL_ITERS} iters ({last_err})"
        ),
    })
}

/// Minimum per-cell composition change (`max_j |x_after - x_before|`) for
/// which D2 evaluates mixing enthalpy (drops pure floating-point dust).
pub const MIX_HEAT_MIN_DX: f64 = 1.0e-15;

/// Optional cached start-of-step `(h_before, cp_before)` for a cell `k`
/// when `!has_mass_map && !kept_eos_start[k] && x_before == x_start`
/// (skips the first `eval_h_at_pt` call cleanly).
pub type StartHSlice<'a> = &'a [Option<(f64, f64)>];

/// Computes per-cell D2 block-conserving mixing enthalpy rates (erg s^-1,
/// exact zero sum per block) from `blocks` at each cell's own start-of-step
/// `(ln_p_start[k], ln_t_start[k])`.
///
/// # Errors
///
/// Propagates EOS failures from [`eval_h_at_pt`].
#[allow(clippy::too_many_arguments)]
pub fn compute_mix_heat(
    eos: &OracleEos,
    dm: &[f64],
    dt: f64,
    ln_p_start: &[f64],
    ln_t_start: &[f64],
    ln_rho_start: &[f64],
    cp_start: &[f64],
    blocks: &MixBlocks,
) -> Result<(Vec<f64>, MixHeatStats), MixHeatError> {
    compute_mix_heat_with_start(
        eos,
        dm,
        dt,
        ln_p_start,
        ln_t_start,
        ln_rho_start,
        cp_start,
        None,
        blocks,
    )
}

/// Evaluates Form 2 mixing enthalpy change per unit mass `(m / e) * (h_p - h_m)`
/// using non-negative normalized positive/negative increments `Dp` and `Dm`:
/// `xp = (1 - e) * xa + e * Dp`, `xm = (1 - e) * xa + e * Dm`, with
/// `e = min(m, 0.01)` and exact 2 EOS calls per cell (plus 2 diagnostic calls
/// when `STAR_MIX_HEAT_CHECK_HALF_E=1`).
#[allow(clippy::too_many_arguments)]
fn eval_dh_dx_form2(
    eos: &OracleEos,
    ln_p_f: f64,
    ln_t_f: f64,
    xa: &[f64],
    dx_mix: &[f64],
    ln_rho_seed: f64,
    dm_k: f64,
    zone: usize,
    gross_flow: f64,
    check_half_e: bool,
    stats: &mut MixHeatStats,
) -> Result<(f64, f64), MixHeatError> {
    eval_dh_dx_form2_with(
        xa,
        dx_mix,
        dm_k,
        zone,
        gross_flow,
        check_half_e,
        stats,
        |x, calls| {
            let s = eval_h_at_pt_counted(
                eos,
                ln_p_f,
                ln_t_f,
                x,
                ln_rho_seed,
                zone,
                calls,
            )?;
            Ok((s.h, s.cp))
        },
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_dh_dx_form2_with<F>(
    xa: &[f64],
    dx_mix: &[f64],
    dm_k: f64,
    zone: usize,
    gross_flow: f64,
    check_half_e: bool,
    stats: &mut MixHeatStats,
    mut eval_h: F,
) -> Result<(f64, f64), MixHeatError>
where
    F: FnMut(&[f64], &mut u64) -> Result<(f64, f64), MicroError>,
{
    if xa.len() != dx_mix.len() {
        return Err(MixHeatError::Fatal(MicroError::Oracle {
            provider: "mix-heat",
            message: format!(
                "form2 dx_mix length {} != x_after length {} at zone {zone}",
                dx_mix.len(),
                xa.len()
            ),
        }));
    }
    if !gross_flow.is_finite() || dx_mix.iter().any(|d| !d.is_finite()) {
        return Err(MixHeatError::Fatal(MicroError::Oracle {
            provider: "mix-heat",
            message: format!(
                "form2 dx_mix non-finite input at zone {zone}: \
                 gross_flow={gross_flow:e}"
            ),
        }));
    }
    let n_sp = xa.len();
    let mut sum_p = 0.0_f64;
    let mut sum_m = 0.0_f64;
    for &d in dx_mix {
        if d > 0.0 {
            sum_p += d;
        } else if d < 0.0 {
            sum_m += -d;
        }
    }
    let m = 0.5 * (sum_p + sum_m);
    let diff = (sum_p - sum_m).abs();
    let u_g = f64::EPSILON * gross_flow.max(0.0);
    let raw_tol = (FORM2_SUM_DX_REL_TOL * m.max(1.0)).max(u_g);
    if !(sum_p.is_finite()
        && sum_m.is_finite()
        && m.is_finite()
        && u_g.is_finite()
        && raw_tol.is_finite())
    {
        return Err(MixHeatError::Fatal(MicroError::Oracle {
            provider: "mix-heat",
            message: format!(
                "form2 dx_mix non-finite sum at zone {zone}: \
                 sum_p={sum_p:e} sum_m={sum_m:e} m={m:e} tol={raw_tol:e}"
            ),
        }));
    }
    if raw_tol > FORM2_SUM_DX_HARD_CAP {
        let mut ranked: Vec<(usize, f64)> =
            dx_mix.iter().copied().enumerate().collect();
        ranked.sort_by(|a, b| {
            b.1.abs()
                .partial_cmp(&a.1.abs())
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(3);
        return Err(MixHeatError::RoundingLimit {
            zone,
            m,
            raw_tol,
            gross_flow,
            u_g,
            top_dx_mix: ranked,
        });
    }
    if !(sum_p > 0.0 && sum_m > 0.0 && diff <= raw_tol) {
        return Err(MixHeatError::Fatal(MicroError::Oracle {
            provider: "mix-heat",
            message: format!(
                "form2 dx_mix mass imbalance at zone {zone}: sum_p={sum_p:.6e} \
                 sum_m={sum_m:.6e} diff={diff:.3e} m={m:.6e} tol={raw_tol:.3e}"
            ),
        }));
    }
    if m > stats.max_m {
        stats.max_m = m;
    }
    if u_g > FORM2_UG_REPORT_FLOOR {
        let over_ug = diff / u_g;
        if over_ug > stats.max_sum_dx_over_ug {
            stats.max_sum_dx_over_ug = over_ug;
            stats.max_sum_dx_over_ug_zone = zone;
        }
    }
    if diff > FORM2_SUM_DX_WARN_TOL {
        stats.form2_sum_dx_over_1e9 += 1;
    }
    if diff > stats.max_sum_dx_diff {
        stats.max_sum_dx_diff = diff;
        stats.max_sum_dx_m = m;
        stats.max_sum_dx_zone = zone;
    }

    let e = m.min(FORM2_MAX_E);
    let mut xp = vec![0.0_f64; n_sp];
    let mut xm = vec![0.0_f64; n_sp];
    let eval_at = |step_e: f64,
                   x_p: &mut [f64],
                   x_m: &mut [f64],
                   calls: &mut u64,
                   ev: &mut F|
     -> Result<(f64, f64, f64), MicroError> {
        let one_minus_e = 1.0 - step_e;
        for i in 0..n_sp {
            let d = dx_mix[i];
            let dp = if d > 0.0 { d / sum_p } else { 0.0 };
            let dm_i = if d < 0.0 { (-d) / sum_m } else { 0.0 };
            x_p[i] = one_minus_e * xa[i] + step_e * dp;
            x_m[i] = one_minus_e * xa[i] + step_e * dm_i;
        }
        let (hp_h, hp_cp) = ev(x_p, calls)?;
        let (hm_h, hm_cp) = ev(x_m, calls)?;
        let dh = (m / step_e) * (hp_h - hm_h);
        let cp = 0.5 * (hp_cp + hm_cp);
        Ok((dh, cp, hp_h.abs().max(hm_h.abs())))
    };

    let (dh, cp_avg, h_max) =
        eval_at(e, &mut xp, &mut xm, &mut stats.eos_calls, &mut eval_h)?;
    if check_half_e {
        let (dh2, _, h_max2) = eval_at(
            0.5 * e,
            &mut xp,
            &mut xm,
            &mut stats.eos_calls,
            &mut eval_h,
        )?;
        let q1 = dm_k * dh;
        let q2 = dm_k * dh2;
        let denom = q1
            .abs()
            .max(q2.abs())
            .max(1.0e-30 * dm_k * h_max.max(h_max2));
        let rel = if denom > 0.0 {
            (q1 - q2).abs() / denom
        } else {
            0.0
        };
        stats.half_e_samples += 1;
        if rel > stats.half_e_max_rel {
            stats.half_e_max_rel = rel;
            stats.half_e_zone = zone;
            stats.half_e_e = e;
            stats.half_e_m = m;
        }
    }
    Ok((dh, cp_avg))
}

/// As [`compute_mix_heat`], optionally reusing pre-evaluated start-of-step
/// `(h_before, cp_before)` entries from `start_h` to skip the first
/// `eval_h_at_pt` call on cells whose start state already matches `x_before`.
///
/// # Errors
///
/// Propagates EOS failures from [`eval_h_at_pt`].
#[allow(clippy::too_many_arguments)]
pub fn compute_mix_heat_with_start(
    eos: &OracleEos,
    dm: &[f64],
    dt: f64,
    ln_p_start: &[f64],
    ln_t_start: &[f64],
    ln_rho_start: &[f64],
    cp_start: &[f64],
    start_h: Option<StartHSlice<'_>>,
    blocks: &MixBlocks,
) -> Result<(Vec<f64>, MixHeatStats), MixHeatError> {
    let nz = dm.len();
    let mut out = vec![0.0_f64; nz];
    let mut stats = MixHeatStats::default();
    if blocks.nz != nz
        || blocks.blocks.is_empty()
        || !(dt > 0.0 && dt.is_finite())
    {
        return Ok((out, stats));
    }
    for b in &blocks.blocks {
        if b.r <= b.l || b.r >= nz {
            continue;
        }
        let len = b.r - b.l + 1;
        let mut q = vec![0.0_f64; len];
        let mut wt = vec![0.0_f64; len];
        let mut any_active = false;
        for j in 0..len {
            let k = b.l + j;
            let xa = &b.x_after[j];
            let t_k = Exact::exp(ln_t_start[k]);
            let mut cp_k = cp_start.get(k).copied().unwrap_or(0.0);
            if let Some(Some(mv)) = b.m_coupled.get(j) {
                if *mv > stats.max_m {
                    stats.max_m = *mv;
                }
            }
            if let Some(Some(dx_mix)) = b.dx_mix.get(j) {
                let max_dx =
                    dx_mix.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if max_dx > MIX_HEAT_MIN_DX {
                    let gross_k = b.gross_flow.get(j).copied().unwrap_or(0.0);
                    let (dh, cp_c) = eval_dh_dx_form2(
                        eos,
                        ln_p_start[k],
                        ln_t_start[k],
                        xa,
                        dx_mix,
                        ln_rho_start[k],
                        dm[k],
                        k,
                        gross_k,
                        check_half_e_enabled(),
                        &mut stats,
                    )?;
                    q[j] = dm[k] * dh;
                    cp_k = cp_c;
                    any_active = true;
                    stats.active_cells += 1;
                    stats.form2_cells += 1;
                }
            } else {
                let xb = &b.x_before[j];
                let max_dx = xb
                    .iter()
                    .zip(xa)
                    .map(|(&u, &v)| (v - u).abs())
                    .fold(0.0_f64, f64::max);
                if max_dx > MIX_HEAT_MIN_DX {
                    let (h_before, cp_b, seed_ln_rho) = match start_h
                        .and_then(|sh| sh.get(k).copied().flatten())
                    {
                        Some((hb, cpb)) => {
                            stats.start_h_hits += 1;
                            (hb, cpb, ln_rho_start[k])
                        }
                        None => {
                            let s_before = eval_h_at_pt_counted(
                                eos,
                                ln_p_start[k],
                                ln_t_start[k],
                                xb,
                                ln_rho_start[k],
                                k,
                                &mut stats.eos_calls,
                            )?;
                            (s_before.h, s_before.cp, s_before.ln_rho)
                        }
                    };
                    let s_after = eval_h_at_pt_counted(
                        eos,
                        ln_p_start[k],
                        ln_t_start[k],
                        xa,
                        seed_ln_rho,
                        k,
                        &mut stats.eos_calls,
                    )?;
                    q[j] = dm[k] * (s_after.h - h_before);
                    cp_k = cp_b;
                    any_active = true;
                    stats.active_cells += 1;
                }
            }
            wt[j] = (dm[k] * cp_k.max(0.0) * t_k).max(0.0);
        }
        if !any_active {
            continue;
        }
        // Permanent block-and-species mass-conservation audit and hard check.
        let n_sp = b.x_after.first().map_or(0, Vec::len);
        if n_sp > 0 {
            let block_mass: f64 = (0..len).map(|j| dm[b.l + j]).sum();
            for i in 0..n_sp {
                let mut sum_dm_dx = 0.0_f64;
                let mut sum_dm_abs_dx = 0.0_f64;
                for j in 0..len {
                    let dm_k = dm[b.l + j];
                    let dx_i = match b.dx_mix.get(j).and_then(Option::as_deref)
                    {
                        Some(d) => d[i],
                        None => {
                            match b.dx_raw.get(j).and_then(Option::as_deref) {
                                Some(d) => d[i],
                                None => b.x_after[j][i] - b.x_before[j][i],
                            }
                        }
                    };
                    sum_dm_dx += dm_k * dx_i;
                    sum_dm_abs_dx += dm_k * dx_i.abs();
                }
                if block_mass > 0.0 {
                    let over_m = sum_dm_dx.abs() / block_mass;
                    if over_m > BLOCK_CONS_REL_TOL || !over_m.is_finite() {
                        return Err(MixHeatError::Fatal(MicroError::Oracle {
                            provider: "mix-heat",
                            message: format!(
                                "block matter-conservation violation in [{l}..={r}] species {i}: sum_dm_dx={sum_dm_dx:+.3e} block_mass={block_mass:.3e} rel={over_m:.3e} > {BLOCK_CONS_REL_TOL:.1e}",
                                l = b.l,
                                r = b.r,
                            ),
                        }));
                    }
                    if over_m > BLOCK_CONS_WARN_TOL {
                        stats.block_cons_over_1e9 += 1;
                    }
                    if sum_dm_abs_dx >= CONS_REL_DUST_FLOOR * block_mass
                        && sum_dm_abs_dx > 0.0
                    {
                        let rel = sum_dm_dx.abs() / sum_dm_abs_dx;
                        if rel > stats.max_cons_rel {
                            stats.max_cons_rel = rel;
                            stats.cons_rel_block = (b.l, b.r);
                            stats.cons_rel_sp = i;
                            stats.cons_rel_sum_dm_dx = sum_dm_dx;
                            stats.cons_rel_sum_dm_abs_dx = sum_dm_abs_dx;
                        }
                    }
                    if over_m > stats.max_cons_over_mblk {
                        stats.max_cons_over_mblk = over_m;
                        stats.cons_mblk_block = (b.l, b.r);
                        stats.cons_mblk_sp = i;
                        stats.cons_mblk_sum_dm_dx = sum_dm_dx;
                        stats.cons_mblk_mass = block_mass;
                    }
                }
            }
        }
        let s_blk: f64 = q.iter().sum();
        let w_tot: f64 = wt.iter().sum();
        let (mut k_max_j, mut w_max) = (0usize, -1.0_f64);
        for (j, &wj) in wt.iter().enumerate() {
            if wj > w_max {
                w_max = wj;
                k_max_j = j;
            }
        }
        let mut blk_sum = 0.0_f64;
        for j in 0..len {
            let k = b.l + j;
            let share = if w_tot > 0.0 {
                wt[j] / w_tot
            } else {
                1.0 / len as f64
            };
            let rate = (q[j] - share * s_blk) / dt;
            out[k] = rate;
            blk_sum += rate;
        }
        out[b.l + k_max_j] -= blk_sum;
        stats.sum_s += s_blk;
        stats.sum_abs_s += s_blk.abs();
        stats.active_blocks += 1;
        if s_blk.abs() > stats.max_block_abs_s {
            stats.max_block_abs_s = s_blk.abs();
            stats.max_block_range = (b.l, b.r);
        }
    }
    Ok((out, stats))
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_chem::NuclideCatalog;

    fn make_eos(names: &[&str]) -> OracleEos {
        let cat = NuclideCatalog::builtin_ref();
        let ids: Vec<usize> = names
            .iter()
            .map(|&n| cat.get_by_name(n).expect(n).chem_id)
            .collect();
        OracleEos::new(ids)
    }

    #[test]
    fn two_cell_pure_c_fe_exact_without_s() {
        let eos = make_eos(&["c12", "fe56"]);
        let ln_t0 = 20.203_223_054_368;
        let ln_rho0 = 20.172_572_101_862;
        let (ln_p0, _, _, cp0) =
            eval_zone_pt_raw(&eos, ln_rho0, ln_t0, &[1.0, 0.0], 0).unwrap();
        let s_fe =
            eval_h_at_pt(&eos, ln_p0, ln_t0, &[0.0, 1.0], ln_rho0, 1).unwrap();
        let s_c =
            eval_h_at_pt(&eos, ln_p0, ln_t0, &[1.0, 0.0], ln_rho0, 0).unwrap();
        let dm = [1.0e23, 1.0e21];
        let tot = dm[0] + dm[1];
        let c_bar = dm[0] / tot;
        let fe_bar = dm[1] / tot;
        let s_bar =
            eval_h_at_pt(&eos, ln_p0, ln_t0, &[c_bar, fe_bar], ln_rho0, 0)
                .unwrap();
        let dt = 0.05;
        let blocks = build_mix_blocks_pure(
            &[0.0, 1.0e32, 0.0],
            2,
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[vec![c_bar, c_bar], vec![fe_bar, fe_bar]],
        );
        let (mh, stats) = compute_mix_heat(
            &eos,
            &dm,
            dt,
            &[ln_p0, ln_p0],
            &[ln_t0, ln_t0],
            &[ln_rho0, s_fe.ln_rho],
            &[cp0, s_fe.cp],
            &blocks,
        )
        .unwrap();
        assert_eq!(stats.active_blocks, 1);
        assert_eq!(stats.active_cells, 2);
        // Without S, residual of dm * (h(X_after) - h(X_before)) / dt - q/dt == 0.
        let q0 = dm[0] * (s_bar.h - s_c.h);
        let q1 = dm[1] * (s_bar.h - s_fe.h);
        let wt0 = dm[0] * s_c.cp * Exact::exp(ln_t0);
        let wt1 = dm[1] * s_fe.cp * Exact::exp(ln_t0);
        let s_blk = q0 + q1;
        let res0 = (q0 - (wt0 / (wt0 + wt1)) * s_blk) / dt - mh[0];
        let res1 = (q1 - (wt1 / (wt0 + wt1)) * s_blk) / dt - mh[1];
        let scale = q0.abs().max(q1.abs()) / dt;
        assert!(res0.abs() <= 1.0e-10 * scale, "res0={res0}");
        assert!(res1.abs() <= 1.0e-10 * scale, "res1={res1}");
        // Exact conservation with S included.
        let sum_h = mh[0] + mh[1];
        assert!(
            sum_h.abs() <= 1.0e-15 * mh[0].abs().max(mh[1].abs()),
            "sum_h={sum_h}"
        );
        // Check pure C -> Fe heating sign: Fe cell receives positive heat.
        assert!(mh[1] > 0.0 && mh[0] < 0.0);
    }

    #[test]
    fn forty_cell_block_exact_on_every_cell_and_zero_sum() {
        let eos = make_eos(&["c12", "fe56"]);
        let n = 40usize;
        let mut dm = vec![0.0_f64; n];
        let mut ln_p = vec![0.0_f64; n];
        let mut ln_t = vec![0.0_f64; n];
        let mut ln_rho = vec![0.0_f64; n];
        let mut cp = vec![0.0_f64; n];
        let mut xc0 = vec![0.0_f64; n];
        let mut xfe0 = vec![0.0_f64; n];
        for k in 0..n {
            // Varying (T, P) across 40 cells with a flat-start Fe core and C cap.
            ln_t[k] = 20.15 + 0.002 * k as f64;
            ln_rho[k] = 20.10 + 0.004 * k as f64;
            dm[k] = if k < 20 { 5.0e22 } else { 5.0e21 };
            xc0[k] = if k < 20 { 0.85 } else { 0.05 };
            xfe0[k] = 1.0 - xc0[k];
            let (p, _, _, c) = eval_zone_pt_raw(
                &eos,
                ln_rho[k],
                ln_t[k],
                &[xc0[k], xfe0[k]],
                k,
            )
            .unwrap();
            ln_p[k] = p;
            cp[k] = c;
        }
        let tot_m: f64 = dm.iter().sum();
        let c_bar: f64 =
            dm.iter().zip(&xc0).map(|(m, x)| m * x).sum::<f64>() / tot_m;
        let fe_bar = 1.0 - c_bar;
        let xc1 = vec![c_bar; n];
        let xfe1 = vec![fe_bar; n];
        let mut a = vec![1.0e32_f64; n + 1];
        a[0] = 0.0;
        a[n] = 0.0;
        let dt = 1.0e-6;
        let blocks = build_mix_blocks_pure(
            &a,
            n,
            &[xc0.clone(), xfe0.clone()],
            &[xc1.clone(), xfe1.clone()],
        );
        assert_eq!(blocks.blocks.len(), 1);
        let (mh, stats) = compute_mix_heat(
            &eos, &dm, dt, &ln_p, &ln_t, &ln_rho, &cp, &blocks,
        )
        .unwrap();
        assert_eq!(stats.active_blocks, 1);
        assert_eq!(stats.active_cells, n);
        let mut max_q = 0.0_f64;
        let mut sum_q = 0.0_f64;
        let mut wt = vec![0.0_f64; n];
        let mut q = vec![0.0_f64; n];
        for k in 0..n {
            let sb = eval_h_at_pt(
                &eos,
                ln_p[k],
                ln_t[k],
                &[xc0[k], xfe0[k]],
                ln_rho[k],
                k,
            )
            .unwrap();
            let sa = eval_h_at_pt(
                &eos,
                ln_p[k],
                ln_t[k],
                &[c_bar, fe_bar],
                sb.ln_rho,
                k,
            )
            .unwrap();
            q[k] = dm[k] * (sa.h - sb.h);
            wt[k] = dm[k] * sb.cp * Exact::exp(ln_t[k]);
            max_q = max_q.max(q[k].abs());
            sum_q += q[k];
        }
        let w_tot: f64 = wt.iter().sum();
        for k in 0..n {
            // Check cell residual against exact D2 formula (without S term).
            let raw_res = q[k] / dt - (mh[k] + (wt[k] / w_tot) * sum_q / dt);
            assert!(
                raw_res.abs() <= 1.0e-10 * max_q / dt,
                "cell {k} residual {raw_res}"
            );
        }
        let max_mh = mh.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let sum_mh: f64 = mh.iter().sum();
        assert!(
            sum_mh.abs() <= 1.0e-14 * max_mh,
            "conservation violation: sum={sum_mh}, max={max_mh}"
        );
    }

    #[test]
    fn zero_mixing_and_unchanged_cells_do_zero_work() {
        let eos = make_eos(&["c12", "fe56"]);
        let dm = [1.0e21, 1.0e21];
        let blocks = build_mix_blocks_pure(
            &[0.0, 0.0, 0.0],
            2,
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
        );
        assert!(blocks.blocks.is_empty());
        let (mh, stats) = compute_mix_heat(
            &eos,
            &dm,
            1.0,
            &[50.0, 50.0],
            &[20.0, 20.0],
            &[20.0, 20.0],
            &[1.0e8, 1.0e8],
            &blocks,
        )
        .unwrap();
        assert_eq!(stats.active_blocks, 0);
        assert_eq!(mh, vec![0.0, 0.0]);
    }

    #[test]
    fn dust_below_1e15_skips_eos_and_start_h_reuse_matches_eval_h_at_pt() {
        let eos = make_eos(&["c12", "fe56"]);
        let dm = [1.0e21, 1.0e21];
        let ln_t = [20.19, 20.19];
        let ln_rho = [20.20, 20.20];
        let (p0, _, _, cp0) =
            eval_zone_pt_raw(&eos, ln_rho[0], ln_t[0], &[0.8, 0.2], 0).unwrap();
        let (p1, _, _, cp1) =
            eval_zone_pt_raw(&eos, ln_rho[1], ln_t[1], &[0.2, 0.8], 1).unwrap();
        let ln_p = [p0, p1];
        let cp = [cp0, cp1];

        // 1. max_dx = 0.5 * MIX_HEAT_MIN_DX must skip EOS work entirely
        //    under both 1e-15 and 1e-12 thresholds.
        let eps = 0.5 * MIX_HEAT_MIN_DX;
        let dust_blocks = MixBlocks {
            nz: 2,
            blocks: vec![MixBlock {
                l: 0,
                r: 1,
                x_before: vec![vec![0.8, 0.2], vec![0.2, 0.8]],
                x_after: vec![
                    vec![0.8 - eps, 0.2 + eps],
                    vec![0.2 + eps, 0.8 - eps],
                ],
                dx_mix: Vec::new(),
                dx_raw: Vec::new(),
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        };
        let (mh_dust, stats_dust) = compute_mix_heat(
            &eos,
            &dm,
            1.0,
            &ln_p,
            &ln_t,
            &ln_rho,
            &cp,
            &dust_blocks,
        )
        .unwrap();
        assert_eq!(stats_dust.active_cells, 0);
        assert_eq!(stats_dust.active_blocks, 0);
        assert_eq!(stats_dust.eos_calls, 0);
        assert_eq!(mh_dust, vec![0.0, 0.0]);

        // 2. Reused start_h must match full eval_h_at_pt path to <= 1e-15 rel.
        let real_blocks = MixBlocks {
            nz: 2,
            blocks: vec![MixBlock {
                l: 0,
                r: 1,
                x_before: vec![vec![0.8, 0.2], vec![0.2, 0.8]],
                x_after: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
                dx_mix: Vec::new(),
                dx_raw: Vec::new(),
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        };
        let (mh_ref, stats_ref) = compute_mix_heat(
            &eos,
            &dm,
            1.0,
            &ln_p,
            &ln_t,
            &ln_rho,
            &cp,
            &real_blocks,
        )
        .unwrap();
        let s0 =
            eval_h_at_pt(&eos, ln_p[0], ln_t[0], &[0.8, 0.2], ln_rho[0], 0)
                .unwrap();
        let s1 =
            eval_h_at_pt(&eos, ln_p[1], ln_t[1], &[0.2, 0.8], ln_rho[1], 1)
                .unwrap();
        let start_h = [Some((s0.h, s0.cp)), Some((s1.h, s1.cp))];
        let (mh_reused, stats_reused) = compute_mix_heat_with_start(
            &eos,
            &dm,
            1.0,
            &ln_p,
            &ln_t,
            &ln_rho,
            &cp,
            Some(&start_h),
            &real_blocks,
        )
        .unwrap();
        assert_eq!(stats_reused.active_cells, stats_ref.active_cells);
        assert_eq!(stats_reused.start_h_hits, 2);
        assert!(stats_reused.eos_calls < stats_ref.eos_calls);
        for k in 0..2 {
            let scale = mh_ref[k].abs().max(1.0);
            let rel = (mh_reused[k] - mh_ref[k]).abs() / scale;
            assert!(
                rel <= 1.0e-15,
                "cell {k} start_h reuse mismatch: rel={rel:e} ref={:e} got={:e}",
                mh_ref[k],
                mh_reused[k]
            );
        }
    }

    #[test]
    fn rad_dominated_true_slope_tail_converges_and_matches_bisection() {
        // Radiation constant a_rad = 4 sigma_SB / c (erg cm^-3 K^-4).
        const A_RAD: f64 = 7.565_723_25e-15;
        let eos = make_eos(&["he4", "c12", "o16"]);
        let ln_t = 12.06_f64;
        let t = Exact::exp(ln_t);
        let p_rad = (A_RAD / 3.0) * t * t * t * t;
        let x_start = [0.20, 0.30, 0.50];
        let x_after = [0.80, 0.10, 0.10];

        // Target gas-pressure fractions beta = P_gas / P_tot = 1%, 2%, 5%.
        for target_beta in [0.01_f64, 0.02, 0.05] {
            let target_ln_p = (p_rad / (1.0 - target_beta)).ln();
            // Bracket ln_rho for x_start via pure bisection to hit target_beta.
            let mut r_lo = -24.0_f64;
            let mut r_hi = -12.0_f64;
            for _ in 0..80 {
                let mid = 0.5 * (r_lo + r_hi);
                let (lp, _, _, _) =
                    eval_zone_pt_raw(&eos, mid, ln_t, &x_start, 0).unwrap();
                if lp < target_ln_p {
                    r_lo = mid;
                } else {
                    r_hi = mid;
                }
            }
            let ln_rho_start = 0.5 * (r_lo + r_hi);
            let (ln_p_f, chi_rho_s, _, _) =
                eval_zone_pt_raw(&eos, ln_rho_start, ln_t, &x_start, 0)
                    .unwrap();
            let beta_actual = 1.0 - p_rad / Exact::exp(ln_p_f);
            assert!(
                (beta_actual - target_beta).abs() <= 0.1 * target_beta,
                "beta mismatch: target={target_beta} actual={beta_actual} chi_rho={chi_rho_s}"
            );

            // Solve x_after at fixed (ln_p_f, ln_t) starting from ln_rho_start.
            let got =
                eval_h_at_pt(&eos, ln_p_f, ln_t, &x_after, ln_rho_start, 0)
                    .unwrap();
            let (ln_p_chk, _, _, _) =
                eval_zone_pt_raw(&eos, got.ln_rho, ln_t, &x_after, 0).unwrap();
            assert!(
                (ln_p_chk - ln_p_f).abs() <= PT_TOL,
                "beta={target_beta}: |ln_p - ln_p_f| = {:e} > {PT_TOL:e}",
                (ln_p_chk - ln_p_f).abs()
            );

            // Independent pure bisection oracle for x_after.
            let mut b_lo = got.ln_rho - 4.0;
            let mut b_hi = got.ln_rho + 4.0;
            let (lp_lo, _, _, _) =
                eval_zone_pt_raw(&eos, b_lo, ln_t, &x_after, 0).unwrap();
            let (lp_hi, _, _, _) =
                eval_zone_pt_raw(&eos, b_hi, ln_t, &x_after, 0).unwrap();
            assert!(lp_lo < ln_p_f && lp_hi > ln_p_f);
            for _ in 0..80 {
                let mid = 0.5 * (b_lo + b_hi);
                let (lp, _, _, _) =
                    eval_zone_pt_raw(&eos, mid, ln_t, &x_after, 0).unwrap();
                if lp < ln_p_f {
                    b_lo = mid;
                } else {
                    b_hi = mid;
                }
            }
            let r_bis = 0.5 * (b_lo + b_hi);
            let (lp_b, _, e_b, _) =
                eval_zone_pt_raw(&eos, r_bis, ln_t, &x_after, 0).unwrap();
            let h_bis = e_b + Exact::exp(lp_b - r_bis);
            let rel_h = (got.h - h_bis).abs() / h_bis.abs().max(1.0);
            assert!(
                rel_h <= 1.0e-11,
                "beta={target_beta}: h rel diff {rel_h:e} > 1e-11 (got={:e}, bis={:e})",
                got.h,
                h_bis
            );
        }
    }

    #[test]
    fn form2_m100_linear_exact_second_order_zero_sum_tiny_x_and_imbalance_err()
    {
        let eos = make_eos(&["c12", "o16", "fe56"]);
        let ln_t = 17.5_f64;
        let ln_rho = 1.0_f64;
        let xa0 = vec![0.50, 0.30, 0.20];
        let xa1 = vec![0.40, 0.35, 0.25];
        let (ln_p0, _, _, cp0) =
            eval_zone_pt_raw(&eos, ln_rho, ln_t, &xa0, 0).unwrap();
        let (ln_p1, _, _, cp1) =
            eval_zone_pt_raw(&eos, ln_rho, ln_t, &xa1, 1).unwrap();
        let dm = [2.0e29_f64, 1.5e29];
        let dt = 1.0_f64;

        // 1. Ideal-gas linear mixture exact to <= 1e-10 for m = 100.
        let dx_m100 = vec![-40.0_f64, 100.0, -60.0];
        let h_sp = [3.1e16_f64, 2.4e16, 1.3e16];
        let cp_sp = [2.5e9_f64, 2.1e9, 1.7e9];
        let mut st_lin = MixHeatStats::default();
        let (lin_dh, _) = eval_dh_dx_form2_with(
            &xa0,
            &dx_m100,
            dm[0],
            0,
            0.0,
            true,
            &mut st_lin,
            |x, calls| {
                *calls += 1;
                let h = x.iter().zip(&h_sp).map(|(a, b)| a * b).sum();
                let cp = x.iter().zip(&cp_sp).map(|(a, b)| a * b).sum();
                Ok((h, cp))
            },
        )
        .unwrap();
        let lin_exact: f64 =
            dx_m100.iter().zip(&h_sp).map(|(a, b)| a * b).sum();
        let rel_lin = (lin_dh - lin_exact).abs() / lin_exact.abs();
        assert!(
            rel_lin <= 1.0e-10,
            "m=100 linear mismatch: rel={rel_lin:e} got={lin_dh:e} exact={lin_exact:e}"
        );
        assert_eq!(st_lin.half_e_samples, 1);
        assert!(st_lin.half_e_max_rel <= 1.0e-10);

        // 2. Real OracleEos Form 2 block sum zero (<= 1e-14), mass-conserving.
        let scale = -(dm[0] / dm[1]);
        let dx_opp: Vec<f64> = dx_m100.iter().map(|&d| scale * d).collect();
        let m_opp = 0.5 * dx_opp.iter().map(|&d| d.abs()).sum::<f64>();
        let blk = MixBlocks {
            nz: 2,
            blocks: vec![MixBlock {
                l: 0,
                r: 1,
                x_before: vec![Vec::new(), Vec::new()],
                x_after: vec![xa0.clone(), xa1.clone()],
                dx_mix: vec![Some(dx_m100.clone()), Some(dx_opp)],
                dx_raw: vec![None, None],
                m_coupled: vec![Some(100.0), Some(m_opp)],
                gross_flow: vec![0.0, 0.0],
            }],
        };
        let (mh, st_blk) = compute_mix_heat(
            &eos,
            &dm,
            dt,
            &[ln_p0, ln_p1],
            &[ln_t, ln_t],
            &[ln_rho, ln_rho],
            &[cp0, cp1],
            &blk,
        )
        .unwrap();
        assert_eq!(st_blk.form2_cells, 2);
        let max_mh = mh[0].abs().max(mh[1].abs());
        assert!(
            (mh[0] + mh[1]).abs() <= 1.0e-14 * max_mh,
            "form2 block sum != 0: {}",
            mh[0] + mh[1]
        );

        // 3. Small m agrees with Form 1 to 2nd order (halving m shrinks ~4x).
        let base_dx = vec![0.008_f64, -0.005, -0.003];
        let mut errs = Vec::new();
        for fac in [1.0_f64, 0.5] {
            let d: Vec<f64> = base_dx.iter().map(|v| v * fac).collect();
            let xb: Vec<f64> =
                xa0.iter().zip(&d).map(|(x, dv)| x - dv).collect();
            let mut st_tmp = MixHeatStats::default();
            let (dh2, _) = eval_dh_dx_form2(
                &eos,
                ln_p0,
                ln_t,
                &xa0,
                &d,
                ln_rho,
                dm[0],
                0,
                0.0,
                false,
                &mut st_tmp,
            )
            .unwrap();
            let ha = eval_h_at_pt(&eos, ln_p0, ln_t, &xa0, ln_rho, 0).unwrap();
            let hb = eval_h_at_pt(&eos, ln_p0, ln_t, &xb, ln_rho, 0).unwrap();
            errs.push((dh2 - (ha.h - hb.h)).abs());
        }
        assert!(
            errs[1] <= 0.35 * errs[0] || errs[1] <= 1.0e-12 * 1.0e17,
            "form2 second-order check failed: errs={errs:?}"
        );

        // 4. X = 0 with dx = -1e-129 passes cleanly in both coupled dispatch
        //    (Form 1 dust skip) and Form 2 alongside a real mixing direction.
        let y0 = [0.5 / 12.0, 0.5 / 16.0, 0.0, 0.5 / 12.0, 0.5 / 16.0, 0.0];
        let y = y0;
        let f_burn = [0.0, 0.0, 1.238e-129 / 56.0, 0.0, 0.0, 0.0];
        let blk_tiny = build_mix_blocks_coupled(
            &[0.0, 1.0e32, 0.0],
            2,
            3,
            &y0,
            &y0,
            &y,
            &[1.0, 1.0],
            &f_burn,
            &[false, false],
            &[12.0, 16.0, 56.0],
            &[0.0, 0.0],
        );
        let (mh_tiny, st_tiny) = compute_mix_heat(
            &eos,
            &dm,
            dt,
            &[ln_p0, ln_p0],
            &[ln_t, ln_t],
            &[ln_rho, ln_rho],
            &[cp0, cp0],
            &blk_tiny,
        )
        .unwrap();
        assert_eq!(st_tiny.form2_cells, 0);
        assert_eq!(st_tiny.active_cells, 0);
        assert_eq!(mh_tiny, vec![0.0, 0.0]);

        let xa_zero = [0.6_f64, 0.4, 0.0];
        let dx_zero_sp = [5.0_f64, -5.0, -1.0e-129];
        let mut st_z = MixHeatStats::default();
        eval_dh_dx_form2_with(
            &xa_zero,
            &dx_zero_sp,
            dm[0],
            0,
            0.0,
            false,
            &mut st_z,
            |x, calls| {
                *calls += 1;
                assert!(x.iter().all(|&v| v >= 0.0 && v.is_finite()));
                Ok((x[0] * h_sp[0] + x[1] * h_sp[1], cp_sp[0]))
            },
        )
        .unwrap();

        // 5. diff = 5e-10 passes under 1e-9 * max(1, m) with counter 0.
        let warn_dx = vec![1.0_f64, -1.0 + 5.0e-10, 0.0];
        let mut st_warn = MixHeatStats::default();
        eval_dh_dx_form2(
            &eos,
            ln_p0,
            ln_t,
            &xa0,
            &warn_dx,
            ln_rho,
            dm[0],
            7,
            0.0,
            false,
            &mut st_warn,
        )
        .unwrap();
        assert_eq!(st_warn.form2_sum_dx_over_1e9, 0);

        // 6. Error guard trips when |sum_p - sum_m| > 1e-9 * max(1, m).
        let bad_dx = vec![1.0_f64, -1.0 + 2.0e-9, 0.0];
        let mut st_bad = MixHeatStats::default();
        let err = eval_dh_dx_form2(
            &eos,
            ln_p0,
            ln_t,
            &xa0,
            &bad_dx,
            ln_rho,
            dm[0],
            7,
            0.0,
            false,
            &mut st_bad,
        )
        .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("mass imbalance")
                && msg.contains("zone 7")
                && msg.contains("sum_p=")
                && msg.contains("sum_m="),
            "unexpected imbalance error: {msg}"
        );
    }

    #[test]
    fn coupled_alone_cell_matches_pure_block_bit_for_bit() {
        let eos = make_eos(&["c12", "fe56"]);
        // Mass-conserving 90/10 mixture of pure c12 and pure fe56.
        let dm = [9.0e22_f64, 1.0e22];
        let ln_t0 = 20.203_223_054_368;
        let ln_rho0 = 20.172_572_101_862;
        let (ln_p0, _, _, cp0) =
            eval_zone_pt_raw(&eos, ln_rho0, ln_t0, &[1.0, 0.0], 0).unwrap();
        let s_fe =
            eval_h_at_pt(&eos, ln_p0, ln_t0, &[0.0, 1.0], ln_rho0, 1).unwrap();
        let pure = build_mix_blocks_pure(
            &[0.0, 1.0e32, 0.0],
            2,
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[vec![0.9, 0.9], vec![0.1, 0.1]],
        );
        let y0 = [1.0 / 12.0, 0.0, 0.0, 1.0 / 56.0];
        let y = [0.9 / 12.0, 0.1 / 56.0, 0.9 / 12.0, 0.1 / 56.0];
        let zeros = [0.0; 4];
        let coupled_alone = build_mix_blocks_coupled(
            &[0.0, 1.0e32, 0.0],
            2,
            2,
            &y0,
            &y0,
            &y,
            &[1.0, 1.0],
            &zeros,
            &[true, true],
            &[12.0, 56.0],
            &[0.0, 0.0],
        );
        let (mh_p, st_p) = compute_mix_heat(
            &eos,
            &dm,
            0.05,
            &[ln_p0, ln_p0],
            &[ln_t0, ln_t0],
            &[ln_rho0, s_fe.ln_rho],
            &[cp0, s_fe.cp],
            &pure,
        )
        .unwrap();
        let (mh_c, st_c) = compute_mix_heat(
            &eos,
            &dm,
            0.05,
            &[ln_p0, ln_p0],
            &[ln_t0, ln_t0],
            &[ln_rho0, s_fe.ln_rho],
            &[cp0, s_fe.cp],
            &coupled_alone,
        )
        .unwrap();
        assert_eq!(st_p.form2_cells, 0);
        assert_eq!(st_c.form2_cells, 0);
        assert_eq!(mh_p[0].to_bits(), mh_c[0].to_bits());
        assert_eq!(mh_p[1].to_bits(), mh_c[1].to_bits());
    }

    #[test]
    fn block_cons_uses_dx_raw_for_form1_cells() {
        use spyres_chem::NuclideCatalog;
        let cat = NuclideCatalog::builtin_ref();
        let ids = vec![
            cat.get_by_name("c12").expect("c12").chem_id,
            cat.get_by_name("fe56").expect("fe56").chem_id,
        ];
        let eos = spyres_next_micro::OracleEos::new(ids);
        let ln_t = 20.203_223_054_368;
        let ln_rho = 20.172_572_101_862;
        let (ln_p, _, _, cp0) =
            eval_zone_pt_raw(&eos, ln_rho, ln_t, &[0.5, 0.5], 0).unwrap();
        let dm = [1.0e30_f64, 1.0e30];
        let dt = 1.0_f64;
        // Cell 0 starts with raw sum(X) = 1 + 3e-5 and receives an exact
        // mass-conserving Form 1 increment; separate normalization of before
        // and after creates O(1e-5) apparent mismatch that dx_raw avoids.
        let y0 = [0.6 / 12.0, (0.4 + 3.0e-5) / 56.0, 0.4 / 12.0, 0.6 / 56.0];
        let y = [
            0.59 / 12.0,
            (0.41 + 3.0e-5) / 56.0,
            0.41 / 12.0,
            0.59 / 56.0,
        ];
        let zeros = [0.0_f64; 4];
        let blk_ok = build_mix_blocks_coupled(
            &[0.0, 1.0e30, 0.0],
            2,
            2,
            &y0,
            &y0,
            &y,
            &[dt, dt],
            &zeros,
            &[false, false],
            &[12.0, 56.0],
            &[0.0, 0.0],
        );
        assert!(blk_ok.blocks[0].dx_mix[0].is_none());
        assert!(blk_ok.blocks[0].dx_raw[0].is_some());
        compute_mix_heat(
            &eos,
            &dm,
            dt,
            &[ln_p, ln_p],
            &[ln_t, ln_t],
            &[ln_rho, ln_rho],
            &[cp0, cp0],
            &blk_ok,
        )
        .expect("raw-conserving Form 1 block must pass 1e-9 via dx_raw");

        // Genuine 2e-9 raw conservation error must still fail loudly at 1e-9.
        let mut blk_bad = blk_ok;
        blk_bad.blocks[0].dx_raw[0].as_mut().unwrap()[0] += 4.0e-9;
        let err = compute_mix_heat(
            &eos,
            &dm,
            dt,
            &[ln_p, ln_p],
            &[ln_t, ln_t],
            &[ln_rho, ln_rho],
            &[cp0, cp0],
            &blk_bad,
        )
        .unwrap_err()
        .to_string();
        assert!(
            err.contains("block matter-conservation violation")
                && err.contains("> 1.0e-9"),
            "expected 1e-9 block conservation failure, got: {err}"
        );
    }

    #[test]
    fn form2_rounding_limit_scales_with_gross_flow_and_caps_at_1e6() {
        let xa = [0.5_f64, 0.5, 0.0];
        let ev =
            |x: &[f64], calls: &mut u64| -> Result<(f64, f64), MicroError> {
                *calls += 1;
                Ok((x[0] * 1.0e16 + x[1] * 2.0e16, 1.0e8))
            };
        // g_jac = 1.0e8 -> u_g = 2.22e-8: s = 1.0e-8 passes.
        let mut st1 = MixHeatStats::default();
        eval_dh_dx_form2_with(
            &xa,
            &[0.5, -0.5 + 1.0e-8, 0.0],
            1.0e30,
            3,
            1.0e8,
            false,
            &mut st1,
            ev,
        )
        .expect("s = 1e-8 must pass under g_jac = 1e8");
        assert!(st1.max_sum_dx_over_ug > 0.4 && st1.max_sum_dx_over_ug < 0.5);
        assert_eq!(st1.max_sum_dx_over_ug_zone, 3);

        // g_jac = 1.0e8 -> u_g = 2.22e-8: s = 1.0e-7 stops.
        let mut st2 = MixHeatStats::default();
        let err2 = eval_dh_dx_form2_with(
            &xa,
            &[0.5, -0.5 + 1.0e-7, 0.0],
            1.0e30,
            3,
            1.0e8,
            false,
            &mut st2,
            ev,
        )
        .unwrap_err()
        .to_string();
        assert!(err2.contains("mass imbalance"), "got: {err2}");

        // Small g_jac = 1.0e5 -> u_g = 2.22e-11 < 1e-9: s = 2.0e-9 stops.
        let mut st3 = MixHeatStats::default();
        let err3 = eval_dh_dx_form2_with(
            &xa,
            &[0.5, -0.5 + 2.0e-9, 0.0],
            1.0e30,
            3,
            1.0e5,
            false,
            &mut st3,
            ev,
        )
        .unwrap_err()
        .to_string();
        assert!(err3.contains("mass imbalance"), "got: {err3}");

        // g_jac = 1.0e10 -> u_g = 2.22e-6 > 1.0e-6: hard cap stops.
        let mut st4 = MixHeatStats::default();
        let err4 = eval_dh_dx_form2_with(
            &xa,
            &[0.5, -0.5, 0.0],
            1.0e30,
            3,
            1.0e10,
            false,
            &mut st4,
            ev,
        )
        .unwrap_err()
        .to_string();
        assert!(err4.contains("asks for more than 1.0e-6"), "got: {err4}");
    }

    #[test]
    fn form2_ug_report_floor_ignores_cool_cells_and_records_stiff_cells() {
        let xa = [0.5_f64, 0.5, 0.0];
        let ev =
            |x: &[f64], calls: &mut u64| -> Result<(f64, f64), MicroError> {
                *calls += 1;
                Ok((x[0] * 1.0e16 + x[1] * 2.0e16, 1.0e8))
            };
        // Cool cell: gross_flow = 1e-8 -> u_g ~ 2.22e-24 <= 1e-9 -> ignored.
        let mut st_cool = MixHeatStats::default();
        eval_dh_dx_form2_with(
            &xa,
            &[0.5, -0.5 + 1.0e-15, 0.0],
            1.0e30,
            1,
            1.0e-8,
            false,
            &mut st_cool,
            ev,
        )
        .expect("cool cell passes");
        assert_eq!(st_cool.max_sum_dx_over_ug, 0.0);

        // Stiff cell: gross_flow = 1e8 -> u_g ~ 2.22e-8 > 1e-9 -> recorded.
        let mut st_stiff = MixHeatStats::default();
        eval_dh_dx_form2_with(
            &xa,
            &[0.5, -0.5 + 1.0e-8, 0.0],
            1.0e30,
            4,
            1.0e8,
            false,
            &mut st_stiff,
            ev,
        )
        .expect("stiff cell passes");
        assert!(
            st_stiff.max_sum_dx_over_ug > 0.4
                && st_stiff.max_sum_dx_over_ug < 0.5
        );
        assert_eq!(st_stiff.max_sum_dx_over_ug_zone, 4);
    }

    #[test]
    fn form2_rounding_limit_returns_retryable_with_top3_species() {
        let xa = [0.25_f64, 0.25, 0.25, 0.25];
        let dx = [100.0_f64, -1500.0, 2000.0, -600.0];
        let ev = |_x: &[f64],
                  _calls: &mut u64|
         -> Result<(f64, f64), MicroError> { Ok((0.0, 1.0)) };
        let mut st = MixHeatStats::default();
        let err = eval_dh_dx_form2_with(
            &xa, &dx, 1.0e30, 1133, 1.0e6, false, &mut st, ev,
        )
        .unwrap_err();
        match &err {
            MixHeatError::RoundingLimit {
                zone,
                m,
                raw_tol,
                top_dx_mix,
                ..
            } => {
                assert_eq!(*zone, 1133);
                assert!(*m > 1000.0);
                assert!(*raw_tol > FORM2_SUM_DX_HARD_CAP);
                assert_eq!(
                    top_dx_mix,
                    &vec![(2, 2000.0), (1, -1500.0), (3, -600.0)]
                );
            }
            MixHeatError::Fatal(other) => {
                panic!("expected RoundingLimit, got Fatal({other})")
            }
        }
        let names = vec![
            "he4".to_owned(),
            "fe54".to_owned(),
            "si28".to_owned(),
            "s32".to_owned(),
        ];
        let msg = err.format_with_species(&names);
        assert!(msg.contains("si28[2]=+2.000e3"), "{msg}");
        assert!(msg.contains("fe54[1]=-1.500e3"), "{msg}");
        assert!(msg.contains("s32[3]=-6.000e2"), "{msg}");
        assert!(msg.contains("1.0e-6"), "{msg}");
    }

    #[test]
    fn form2_length_mismatch_is_fatal() {
        let ev = |_x: &[f64],
                  _calls: &mut u64|
         -> Result<(f64, f64), MicroError> { Ok((0.0, 1.0)) };
        let mut st = MixHeatStats::default();
        let err = eval_dh_dx_form2_with(
            &[0.5, 0.5],
            &[0.1],
            1.0e30,
            7,
            0.0,
            false,
            &mut st,
            ev,
        )
        .unwrap_err();
        assert!(matches!(err, MixHeatError::Fatal(_)), "got: {err:?}");
        assert!(err.to_string().contains("length"), "got: {err}");
    }

    #[test]
    fn form2_mass_imbalance_is_fatal() {
        let ev = |_x: &[f64],
                  _calls: &mut u64|
         -> Result<(f64, f64), MicroError> { Ok((0.0, 1.0)) };
        let mut st = MixHeatStats::default();
        let err = eval_dh_dx_form2_with(
            &[0.5, 0.5],
            &[0.5, -0.4],
            1.0e30,
            8,
            0.0,
            false,
            &mut st,
            ev,
        )
        .unwrap_err();
        assert!(matches!(err, MixHeatError::Fatal(_)), "got: {err:?}");
        assert!(err.to_string().contains("mass imbalance"), "got: {err}");
    }

    #[test]
    fn form2_non_finite_is_fatal() {
        let ev = |_x: &[f64],
                  _calls: &mut u64|
         -> Result<(f64, f64), MicroError> { Ok((0.0, 1.0)) };
        for (dx, g) in [
            ([f64::NAN, 0.0], 0.0),
            ([f64::INFINITY, -f64::INFINITY], 0.0),
            ([0.5, -0.5], f64::NAN),
            ([0.5, -0.5], f64::INFINITY),
        ] {
            let mut st = MixHeatStats::default();
            let err = eval_dh_dx_form2_with(
                &[0.5, 0.5],
                &dx,
                1.0e30,
                9,
                g,
                false,
                &mut st,
                ev,
            )
            .unwrap_err();
            assert!(
                matches!(err, MixHeatError::Fatal(_)),
                "dx={dx:?} g={g:?} got: {err:?}"
            );
            assert!(err.to_string().contains("non-finite"), "got: {err}");
        }
    }
}
