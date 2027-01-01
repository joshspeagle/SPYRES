// SPDX-License-Identifier: GPL-3.0-or-later
//! Face-placed enthalpy flux for convective/turbulent composition mixing
//! (`STAR_MIX_CARRIES_HEAT=1`, D2, `#2461`).
//!
//! Under Lie-split `compose` + held start energy (`e_start = e(X_start)`),
//! homogenization across a sharp composition cliff injects the composition
//! enthalpy change into the structure step independently of `dt`. Rather than
//! evaluating cell-local enthalpy differences and spreading a non-linearity
//! residual `S` across the block, this module accumulates the exact outward
//! species mass flow `J[face][i]` (`g s^-1`) across each connected mixed block
//! `[l..=r]`:
//!
//! - `J[l][i] = 0`, `J[k+1][i] = J[k][i] + dm[k] * dX[k][i] / dt`, `J[r+1][i] = 0`,
//! - zero net mass on every interior face: `J[k][i] -= X_f[i] * sum_j J[k][j]`,
//! - face enthalpy flux (positive outward, `erg s^-1`):
//!   `E_k = (m / e) * [h(T_f, P_f, (1-e) X_f + e c_+) - h(T_f, P_f, (1-e) X_f + e c_-)]`,
//!   with `e = 1e-4` (noise `~ 1e-16 * h / e` vs truncation `~ 7e-7`, staying
//!   at Skye's `1e-4` cutoff for a trace species),
//! - cell heating: `mix_heat[k] = E_{k+1} - E_k` (positive = heat brought in),
//!   so the block sum cancels identically in pairs with no weights or
//!   correction cell,
//! - exact face slopes `dE_k / d ln T_f` and `dE_k / d ln P_f` obtained from
//!   the same two `(P, T)` EOS evaluations, yielding a strictly tridiagonal
//!   addition to the structure Jacobian.

use std::fmt;
use std::sync::{Arc, Mutex};

use spyres_next_engine::error::MicroError;
use spyres_next_engine::micro::{BatchKey, EosOut, Provider, ThermoBatch};
use spyres_next_engine::state::SpeciesMajor;
use spyres_next_micro::{finish_zone, OracleEos};
use spyres_next_num::{CostCounters, Exact, MathPolicy};

/// Error returned by the mixing-enthalpy flow construction (`#2457`, `#2461`).
///
/// Only [`MixHeatError::RoundingLimit`] is retryable at a shorter step; every
/// other defect (length mismatch, mass imbalance, non-finite inputs, EOS
/// failure, block or per-cell matter-conservation violation) is wrapped in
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
    /// Face net mass flow exceeded `net_tol` (retryable refused try; stops
    /// only if the shortest step fails too).
    RoundingRetry {
        /// Interior face index where `net_rel > net_tol`.
        face: usize,
        /// Connected mixed block `[l..=r]`.
        block: (usize, usize),
        /// Observed `|sum_i J[face][i]| * dt / block_mass`.
        net_rel: f64,
        /// Active tolerance (`BLOCK_CONS_REL_TOL` or `FORM2_SUM_DX_HARD_CAP`).
        net_tol: f64,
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
            Self::RoundingRetry {
                face,
                block: (l, r),
                net_rel,
                net_tol,
            } => format!(
                "face net mass flow violation at face {face} in [{l}..={r}]: \
                 net_rel={net_rel:.3e} > {net_tol:.1e}"
            ),
            Self::Fatal(e) => e.to_string(),
        }
    }
}

impl fmt::Display for MixHeatError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::RoundingLimit { .. } | Self::RoundingRetry { .. } => {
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

/// Fixed perturbation fraction for the face partial-enthalpy difference.
///
/// Chosen at `1.0e-4` to balance `f64` cancellation noise
/// (`~ 1e-16 * h / e`, which stalled `ns_c` `m271` at `e = 1e-5` where
/// `h ~ 4e17 erg/g` and `e * dH ~ 1.3e6 erg/g`) against truncation error
/// (`~ 7e-7` between `5e-5` and `1e-4`, `0` at six digits between `1e-4` and
/// `2e-4`), while staying at Skye's `mass_fraction_limit_for_skye = 1e-4`
/// cutoff for a trace species (`X_f = 0`, `c_+ = 1` -> `x_+ = 1e-4`, which
/// `select()` excludes since it tests `x > limit`).
pub const FACE_HEAT_STEP_E: f64 = 1.0e-4;

/// Minimum face mass flow `m = sum_{J > 0} J_i` (`g s^-1`) kept as an active
/// face. Tiny physical flows (such as `1e-20 * dm / dt`) are intentionally
/// retained so they evaluate cleanly without dropping.
pub const FACE_MIN_FLOW: f64 = 1.0e-300;

/// Per-cell species-flow conservation tolerance for `k = l..=r-1` relative to
/// cell mass (scaled by flow magnitude when `|J| * dt > dm`).
pub const FACE_FLOW_CELL_CONS_TOL: f64 = 1.0e-12;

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
    /// Form 2) for `max_m` tracking. Empty for pure/alone blocks.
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
/// coupled cell switches from Form 1 to Form 2 (unclipped `dx_mix`).
pub const FORM2_NEG_CLIP_THRESHOLD: f64 = 1.0e-12;

/// Maximum positive/negative mixing mass imbalance allowed in Form 2
/// relative to `max(1.0, m)`, floored at `f64::EPSILON * gross_flow` and
/// capped at [`FORM2_SUM_DX_HARD_CAP`].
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
const BLOCK_CONS_REL_TOL: f64 = 1.0e-9;

/// Warning/counter threshold on block matter-conservation error relative to
/// `block_mass` (counted in `block_cons_over_1e9`).
const BLOCK_CONS_WARN_TOL: f64 = 1.0e-9;

/// Minimum `sum_dm_abs_dx / block_mass` for `max_cons_rel` reporting.
const CONS_REL_DUST_FLOOR: f64 = 1.0e-12;

/// Returns whether a cell triggers Form 2 (`neg_clipped > 1e-12`).
fn neg_clipped_of(before: &[f64]) -> f64 {
    before.iter().filter(|&&b| b < 0.0).map(|&b| -b).sum()
}

/// Run-level diagnostic summary of the face-based D2 mixing enthalpy flux.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MixHeatSummary {
    /// Number of accepted evaluations with at least one active block.
    pub active_steps: u64,
    /// Unused in face mode (`0.0`; there is no redistributed residual `S`).
    pub max_abs_s_over_l_dt: f64,
    /// Model number at `max_abs_s_over_l_dt`.
    pub max_model: u64,
    /// Block `[l..=r]` at `max_abs_s_over_l_dt`.
    pub max_block: (usize, usize),
    /// Unused in face mode (`0.0`; there is no redistributed residual `S`).
    pub sum_abs_s: f64,
    /// Accumulated inner EOS evaluations (`eval_zone_pt_raw`) over recorded
    /// accepted evaluations.
    pub eos_calls: u64,
    /// Unused in face mode (`0`).
    pub start_h_hits: u64,
    /// Number of `prepare_structure` passes that reused `FaceMixFlows`.
    pub cache_hits: u64,
    /// Number of accepted evaluations containing at least one active Form 2
    /// cell.
    pub form2_steps: u64,
    /// Total active Form 2 cells over recorded accepted evaluations.
    pub form2_cells: u64,
    /// Largest `m = 0.5 * (sum_p + sum_m)` observed across coupled cells.
    pub max_m: f64,
    /// Largest `|sum_p - sum_m|` observed across active Form 2 cells (or net
    /// face flow residual before zero-net-mass projection).
    pub max_sum_dx_diff: f64,
    /// `m = 0.5 * (sum_p + sum_m)` at `max_sum_dx_diff`.
    pub max_sum_dx_m: f64,
    /// Model number at `max_sum_dx_diff`.
    pub max_sum_dx_model: u64,
    /// Zone index at `max_sum_dx_diff`.
    pub max_sum_dx_zone: usize,
    /// Number of Form 2 cell checks with `|sum_p - sum_m| > 1.0e-9`.
    pub form2_sum_dx_over_1e9: u64,
    /// Largest `|sum_p - sum_m| / (f64::EPSILON * gross_flow)` over Form 2
    /// cells with `gross_flow > 0.0`.
    pub max_sum_dx_over_ug: f64,
    /// Model number at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_model: u64,
    /// Zone index at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_zone: usize,
    /// Unused in face mode (`0.0`).
    pub half_e_max_rel: f64,
    /// Unused in face mode (`0`).
    pub half_e_model: u64,
    /// Unused in face mode (`0`).
    pub half_e_zone: usize,
    /// Unused in face mode (`0.0`).
    pub half_e_e: f64,
    /// Unused in face mode (`0.0`).
    pub half_e_m: f64,
    /// Unused in face mode (`0`).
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
    /// Number of tries retried due to [`MixHeatError::RoundingLimit`] or
    /// [`MixHeatError::RoundingRetry`].
    pub rounding_retries: u64,
    /// Largest `|sum_i J[face][i]| * dt / block_mass` observed across active
    /// interior faces.
    pub max_net_rel: f64,
    /// Model number at `max_net_rel`.
    pub net_rel_model: u64,
    /// Block `[l..=r]` at `max_net_rel`.
    pub net_rel_block: (usize, usize),
    /// Interior face index at `max_net_rel`.
    pub net_rel_face: usize,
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
    max_net_rel: 0.0,
    net_rel_model: 0,
    net_rel_block: (0, 0),
    net_rel_face: 0,
});

/// Records one `FaceMixFlows` cache hit in the run-level summary.
pub fn record_mix_heat_cache_hit() {
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        g.cache_hits += 1;
    }
}

/// Records one retryable [`MixHeatError::RoundingLimit`] try.
pub fn record_mix_heat_rounding_retry() {
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        g.rounding_retries += 1;
    }
}

/// Records one accepted step's mixing-enthalpy diagnostics into the run-level
/// summary.
pub fn record_mix_heat_summary(
    model: u64,
    dt: f64,
    l_scale: f64,
    stats: &MixHeatStats,
) {
    if stats.active_blocks == 0 {
        return;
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
        if stats.max_net_rel > g.max_net_rel {
            g.max_net_rel = stats.max_net_rel;
            g.net_rel_model = model;
            g.net_rel_block = stats.net_rel_block;
            g.net_rel_face = stats.net_rel_face;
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
        if max_ratio > g.max_abs_s_over_l_dt {
            g.max_abs_s_over_l_dt = max_ratio;
            g.max_model = model;
            g.max_block = stats.max_block_range;
        }
    }
}

/// Returns and resets the run-level mixing-enthalpy summary.
#[must_use]
pub fn take_mix_heat_summary() -> MixHeatSummary {
    if let Ok(mut g) = MIX_HEAT_SUMMARY.lock() {
        std::mem::take(&mut *g)
    } else {
        MixHeatSummary::default()
    }
}

/// Per-step diagnostic statistics for face-based mixing enthalpy.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct MixHeatStats {
    /// Unused in face mode (`0.0`).
    pub sum_s: f64,
    /// Unused in face mode (`0.0`).
    pub sum_abs_s: f64,
    /// Unused in face mode (`0.0`).
    pub max_block_abs_s: f64,
    /// Unused in face mode (`(0, 0)`).
    pub max_block_range: (usize, usize),
    /// Number of connected mixed blocks with at least one active face.
    pub active_blocks: usize,
    /// Number of active interior faces evaluated.
    pub active_cells: usize,
    /// Inner EOS evaluations (`eval_zone_pt_raw`) executed for this call.
    pub eos_calls: u64,
    /// Unused in face mode (`0`).
    pub start_h_hits: u64,
    /// Number of Form 2 cells checked during flow construction.
    pub form2_cells: u64,
    /// Largest `m = 0.5 * (sum_p + sum_m)` observed across coupled cells.
    pub max_m: f64,
    /// Largest `|sum_p - sum_m|` observed across Form 2 cells.
    pub max_sum_dx_diff: f64,
    /// `m = 0.5 * (sum_p + sum_m)` at `max_sum_dx_diff`.
    pub max_sum_dx_m: f64,
    /// Zone index at `max_sum_dx_diff`.
    pub max_sum_dx_zone: usize,
    /// Number of Form 2 cells with `|sum_p - sum_m| > 1.0e-9`.
    pub form2_sum_dx_over_1e9: u64,
    /// Largest `|sum_p - sum_m| / (f64::EPSILON * gross_flow)` over Form 2
    /// cells with `gross_flow > 0.0`.
    pub max_sum_dx_over_ug: f64,
    /// Model number at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_model: u64,
    /// Zone index at `max_sum_dx_over_ug`.
    pub max_sum_dx_over_ug_zone: usize,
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
    /// Largest `|sum_i J[face][i]| * dt / block_mass` observed across active
    /// interior faces.
    pub max_net_rel: f64,
    /// Block `[l..=r]` at `max_net_rel`.
    pub net_rel_block: (usize, usize),
    /// Interior face index at `max_net_rel`.
    pub net_rel_face: usize,
}

/// One active interior face carrying nonzero net-zero species mass flow
/// `J[k][i]` (`g s^-1`, positive outward across face `k` between outer cell
/// `k - 1` and inner cell `k`).
#[derive(Debug, Clone, PartialEq)]
pub struct ActiveFaceFlow {
    /// Interior face index `k` (`l < k <= r`), between cell `k - 1` (outer)
    /// and cell `k` (inner).
    pub k: usize,
    /// Mass-linear interpolation weight `w = dm[k] / (dm[k] + dm[k - 1])`
    /// applied to outer cell `k - 1` (`1 - w` applies to inner cell `k`).
    pub w: f64,
    /// Outward positive mass flow magnitude `m = sum_{J > 0} J_i` (`g s^-1`).
    pub m: f64,
    /// Normalized outward species fractions `max(J_i, 0) / sum J_+` (sum 1).
    pub c_pos: Vec<f64>,
    /// Normalized inward species fractions `max(-J_i, 0) / sum J_-` (sum 1).
    pub c_neg: Vec<f64>,
    /// Mass-linear face composition `w * X[k-1] + (1 - w) * X[k]` on the
    /// simplex.
    pub x_f: Vec<f64>,
}

/// Cached per-try active face flows constructed once from mixing-only `dX`.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct FaceMixFlows {
    /// Number of zones `nz` the face indices refer to.
    pub nz: usize,
    /// Active interior faces with `m > FACE_MIN_FLOW`.
    pub faces: Vec<ActiveFaceFlow>,
    /// Block- and Form-2-level diagnostics collected while building `faces`.
    pub block_stats: MixHeatStats,
}

/// Exact face-level enthalpy-flux slopes (`erg s^-1`) for one active interior
/// face `k`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct FaceMixSlope {
    /// Interior face index `k` (`l < k <= r`).
    pub k: usize,
    /// Mass-linear weight `w = dm[k] / (dm[k] + dm[k - 1])` on cell `k - 1`.
    pub w: f64,
    /// `dE_k / d ln T_f` at fixed `P_f` (`erg s^-1`).
    pub de_dln_t: f64,
    /// `dE_k / d ln P_f` at fixed `T_f` (`erg s^-1`).
    pub de_dln_p: f64,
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
                    // Form 1: preserve normalized before/after and raw dx.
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
    /// `d ln P / d ln rho` at fixed `(T, X)`.
    pub chi_rho: f64,
    /// `d ln P / d ln T` at fixed `(rho, X)`.
    pub chi_t: f64,
}

/// Evaluates `(ln_p, chi_rho, chi_t, e, cp)` for one zone via `eos.fast()`, or
/// via `Provider::<Exact>::eval_batch` when `eos.fast()` is unavailable.
#[cfg(test)]
pub(crate) fn eval_zone_pt_raw(
    eos: &OracleEos,
    ln_rho: f64,
    ln_t: f64,
    xa: &[f64],
    zone: usize,
) -> Result<(f64, f64, f64, f64, f64), MicroError> {
    eval_zone_pt_raw_with_select(eos, ln_rho, ln_t, xa, None, zone)
}

fn eval_zone_pt_raw_with_select(
    eos: &OracleEos,
    ln_rho: f64,
    ln_t: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
    zone: usize,
) -> Result<(f64, f64, f64, f64, f64), MicroError> {
    if let Some(fast) = eos.fast() {
        let z = match xa_select {
            Some(sel) => {
                fast.eval_zone_with_skye_select(ln_rho, ln_t, xa, sel, zone)?
            }
            None => fast.eval_zone(ln_rho, ln_t, xa, zone)?,
        };
        let (fields, _) = finish_zone(&z, ln_rho, ln_t, xa);
        return Ok((
            fields[0][0],
            fields[0][1],
            fields[0][2],
            fields[1][0],
            fields[4][0],
        ));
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
        out.ln_p.d_ln_t[0],
        out.e.val[0],
        out.cp.val[0],
    ))
}

/// Evaluates specific enthalpy `h = e + P / rho` (erg g^-1), converged
/// `ln_rho`, `cp`, `chi_rho`, and `chi_t` at fixed total pressure `ln_p_f`,
/// temperature `ln_t_f`, and composition `xa` using the run's own
/// [`OracleEos`].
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
        None,
        ln_rho_guess,
        zone,
        &mut eos_calls,
    )
}

#[allow(clippy::too_many_arguments)]
fn eval_h_at_pt_counted(
    eos: &OracleEos,
    ln_p_f: f64,
    ln_t_f: f64,
    xa: &[f64],
    xa_select: Option<&[f64]>,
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
        let (ln_p, d_lnp_dlnrho, d_lnp_dlnt, e, cp) =
            eval_zone_pt_raw_with_select(
                eos, ln_rho, ln_t_f, xa, xa_select, zone,
            )?;
        if !(ln_p.is_finite()
            && e.is_finite()
            && d_lnp_dlnrho.is_finite()
            && d_lnp_dlnt.is_finite())
        {
            return Err(MicroError::Oracle {
                provider: "mix-heat",
                message: format!("non-finite EOS state at zone {zone}"),
            });
        }
        let f = ln_p - ln_p_f;
        if f.abs() <= PT_TOL {
            let h = e + Exact::exp(ln_p - ln_rho);
            return Ok(PtState {
                h,
                ln_rho,
                e,
                cp,
                chi_rho: d_lnp_dlnrho,
                chi_t: d_lnp_dlnt,
            });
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
            return Ok(PtState {
                h,
                ln_rho,
                e,
                cp,
                chi_rho: d_lnp_dlnrho,
                chi_t: d_lnp_dlnt,
            });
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

/// Validates Form 2's unclipped `dx_mix` increment against its rounding limit
/// and updates `stats`.
fn validate_form2_dx_mix(
    xa_len: usize,
    dx_mix: &[f64],
    zone: usize,
    gross_flow: f64,
    stats: &mut MixHeatStats,
) -> Result<(), MixHeatError> {
    if xa_len != dx_mix.len() {
        return Err(MixHeatError::Fatal(MicroError::Oracle {
            provider: "mix-heat",
            message: format!(
                "form2 dx_mix length {} != x_after length {xa_len} at zone {zone}",
                dx_mix.len()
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
    stats.form2_cells += 1;
    Ok(())
}

/// Builds cached active interior face mass flows `J[k][i]` (`g s^-1`, positive
/// outward) from mixing-only `dX` in `blocks`.
///
/// Enforces:
/// - Form 2 `|sum_p - sum_m| <= raw_tol <= FORM2_SUM_DX_HARD_CAP` (retryable
///   only when `raw_tol > FORM2_SUM_DX_HARD_CAP`),
/// - block matter conservation `|sum_k dm_k dX_k[i]| / block_mass <= 1e-9`,
/// - per-cell flow conservation `|(J[k+1][i] - J[k][i]) * dt - dm_k dX_k[i]|`
///   for `k = l..=r-1` (the residual left in cell `r` is the block error),
/// - zero net mass on every interior face via `J[k][i] -= X_f[i] * sum_j J[k][j]`.
///
/// # Errors
///
/// Returns [`MixHeatError`] if any guard fails.
pub fn build_face_mix_flows(
    dm: &[f64],
    dt: f64,
    blocks: &MixBlocks,
) -> Result<FaceMixFlows, MixHeatError> {
    let nz = dm.len();
    let mut stats = MixHeatStats::default();
    let mut faces = Vec::new();
    if blocks.nz != nz
        || blocks.blocks.is_empty()
        || !(dt > 0.0 && dt.is_finite())
    {
        return Ok(FaceMixFlows {
            nz,
            faces,
            block_stats: stats,
        });
    }
    for b in &blocks.blocks {
        if b.r <= b.l || b.r >= nz {
            continue;
        }
        let len = b.r - b.l + 1;
        let n_sp = b.x_after.first().map_or(0, Vec::len);
        if n_sp == 0 {
            continue;
        }
        // Extract mixing-only dX[j][i] and validate Form 2 cells.
        let mut dxs: Vec<Vec<f64>> = Vec::with_capacity(len);
        let mut has_form2 = false;
        for j in 0..len {
            let k = b.l + j;
            if let Some(Some(mv)) = b.m_coupled.get(j) {
                if *mv > stats.max_m {
                    stats.max_m = *mv;
                }
            }
            let dx_slice: Vec<f64> = if let Some(Some(d)) = b.dx_mix.get(j) {
                let max_dx = d.iter().map(|v| v.abs()).fold(0.0_f64, f64::max);
                if max_dx > 0.0 {
                    let gross_k = b.gross_flow.get(j).copied().unwrap_or(0.0);
                    validate_form2_dx_mix(
                        b.x_after[j].len(),
                        d,
                        k,
                        gross_k,
                        &mut stats,
                    )?;
                    has_form2 = true;
                }
                d.clone()
            } else if let Some(Some(d)) = b.dx_raw.get(j) {
                d.clone()
            } else {
                b.x_after[j]
                    .iter()
                    .zip(&b.x_before[j])
                    .map(|(&a, &b0)| a - b0)
                    .collect()
            };
            if dx_slice.len() != n_sp || dx_slice.iter().any(|v| !v.is_finite())
            {
                return Err(MixHeatError::Fatal(MicroError::Oracle {
                    provider: "mix-heat",
                    message: format!(
                        "invalid mixing dX at zone {k} (len {} != {n_sp} or non-finite)",
                        dx_slice.len()
                    ),
                }));
            }
            dxs.push(dx_slice);
        }

        // Permanent block-and-species matter-conservation audit and hard check.
        let block_mass: f64 = (0..len).map(|j| dm[b.l + j]).sum();
        if !(block_mass > 0.0 && block_mass.is_finite()) {
            continue;
        }
        for i in 0..n_sp {
            let mut sum_dm_dx = 0.0_f64;
            let mut sum_dm_abs_dx = 0.0_f64;
            for j in 0..len {
                let dm_k = dm[b.l + j];
                let dx_i = dxs[j][i];
                sum_dm_dx += dm_k * dx_i;
                sum_dm_abs_dx += dm_k * dx_i.abs();
            }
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

        // Accumulate outward species mass flow J[face][i] (g s^-1) from outer
        // face l (J = 0) to inner face r (J[r+1] = 0).
        let mut j_cur = vec![0.0_f64; n_sp];
        let mut j_next = vec![0.0_f64; n_sp];
        let mut blk_has_active_face = false;
        let net_tol = if has_form2 {
            FORM2_SUM_DX_HARD_CAP
        } else {
            BLOCK_CONS_REL_TOL
        };
        for j in 0..(len - 1) {
            let k = b.l + j;
            let face_k = k + 1;
            let dm_k = dm[k];
            let dm_in = dm[face_k];
            for i in 0..n_sp {
                let d_g = dm_k * dxs[j][i];
                let jn = j_cur[i] + d_g / dt;
                // Per-cell flow conservation check on k = l..=r-1.
                let err = (jn - j_cur[i]) * dt - d_g;
                let scale =
                    dm_k.max((j_cur[i].abs() + jn.abs()) * dt + d_g.abs());
                if !err.is_finite()
                    || err.abs() > FACE_FLOW_CELL_CONS_TOL * scale
                {
                    return Err(MixHeatError::Fatal(MicroError::Oracle {
                        provider: "mix-heat",
                        message: format!(
                            "per-cell flow conservation violation at zone {k} species {i}: err={err:+.3e} scale={scale:.3e}"
                        ),
                    }));
                }
                j_next[i] = jn;
            }

            // Mass-linear face composition (larger weight to smaller cell k).
            let w = dm_in / (dm_in + dm_k);
            let omw = 1.0 - w;
            let mut x_f = vec![0.0_f64; n_sp];
            for i in 0..n_sp {
                x_f[i] = w * b.x_after[j][i] + omw * b.x_after[j + 1][i];
            }
            normalize_simplex(&mut x_f);

            // Check net mass flow before projecting onto zero net mass.
            let net_j: f64 = j_next.iter().sum();
            let net_rel = net_j.abs() * dt / block_mass;
            if net_rel.is_finite() && net_rel > stats.max_net_rel {
                stats.max_net_rel = net_rel;
                stats.net_rel_block = (b.l, b.r);
                stats.net_rel_face = face_k;
            }
            if !net_rel.is_finite() || net_rel > net_tol {
                return Err(MixHeatError::RoundingRetry {
                    face: face_k,
                    block: (b.l, b.r),
                    net_rel,
                    net_tol,
                });
            }

            let mut m_pos = 0.0_f64;
            let mut m_neg = 0.0_f64;
            let mut c_pos = vec![0.0_f64; n_sp];
            let mut c_neg = vec![0.0_f64; n_sp];
            for i in 0..n_sp {
                let jp = j_next[i] - x_f[i] * net_j;
                if jp > 0.0 {
                    m_pos += jp;
                    c_pos[i] = jp;
                } else if jp < 0.0 {
                    let v = -jp;
                    m_neg += v;
                    c_neg[i] = v;
                }
            }
            if m_pos > FACE_MIN_FLOW && m_neg > FACE_MIN_FLOW {
                for v in &mut c_pos {
                    *v /= m_pos;
                }
                for v in &mut c_neg {
                    *v /= m_neg;
                }
                let m = 0.5 * (m_pos + m_neg);
                faces.push(ActiveFaceFlow {
                    k: face_k,
                    w,
                    m,
                    c_pos,
                    c_neg,
                    x_f,
                });
                blk_has_active_face = true;
            }
            std::mem::swap(&mut j_cur, &mut j_next);
        }
        if blk_has_active_face {
            stats.active_blocks += 1;
        }
    }
    Ok(FaceMixFlows {
        nz,
        faces,
        block_stats: stats,
    })
}

/// Evaluates per-cell face-flux heating rates `mix_heat[k] = E_{k+1} - E_k`
/// (`erg s^-1`, exact zero sum per block by telescoping) and exact face slopes
/// `(dE_k / d ln T_f, dE_k / d ln P_f)` at the current iterate
/// `(ln_p, ln_t, ln_rho)`.
///
/// # Errors
///
/// Returns [`MicroError`] if an EOS evaluation fails or produces non-finite or
/// non-positive `chi_rho`.
pub fn compute_face_mix_heat(
    eos: &OracleEos,
    flows: &FaceMixFlows,
    ln_p: &[f64],
    ln_t: &[f64],
    ln_rho: &[f64],
) -> Result<(Vec<f64>, Vec<FaceMixSlope>, MixHeatStats), MicroError> {
    let nz = flows.nz;
    let mut out = vec![0.0_f64; nz];
    let mut slopes = Vec::with_capacity(flows.faces.len());
    let mut stats = flows.block_stats.clone();
    stats.eos_calls = 0;
    stats.active_cells = 0;
    if flows.faces.is_empty() {
        return Ok((out, slopes, stats));
    }
    let e = FACE_HEAT_STEP_E;
    let one_minus_e = 1.0 - e;
    let mut x_p = Vec::new();
    let mut x_m = Vec::new();
    for f in &flows.faces {
        let k = f.k;
        if k == 0 || k >= nz {
            continue;
        }
        let n_sp = f.x_f.len();
        x_p.resize(n_sp, 0.0);
        x_m.resize(n_sp, 0.0);
        for i in 0..n_sp {
            let base = one_minus_e * f.x_f[i];
            x_p[i] = base + e * f.c_pos[i];
            x_m[i] = base + e * f.c_neg[i];
        }
        let w = f.w;
        let omw = 1.0 - w;
        let ln_t_f = w * ln_t[k - 1] + omw * ln_t[k];
        let ln_p_f = w * ln_p[k - 1] + omw * ln_p[k];
        let ln_rho_seed = w * ln_rho[k - 1] + omw * ln_rho[k];
        let s_p = eval_h_at_pt_counted(
            eos,
            ln_p_f,
            ln_t_f,
            &x_p,
            Some(&f.x_f),
            ln_rho_seed,
            k,
            &mut stats.eos_calls,
        )?;
        let s_m = eval_h_at_pt_counted(
            eos,
            ln_p_f,
            ln_t_f,
            &x_m,
            Some(&f.x_f),
            ln_rho_seed,
            k,
            &mut stats.eos_calls,
        )?;
        if !(s_p.chi_rho > 0.0
            && s_m.chi_rho > 0.0
            && s_p.chi_rho.is_finite()
            && s_m.chi_rho.is_finite()
            && s_p.chi_t.is_finite()
            && s_m.chi_t.is_finite())
        {
            return Err(MicroError::Oracle {
                provider: "mix-heat",
                message: format!(
                    "invalid face EOS slope at face {k}: chi_rho=({}, {}), chi_t=({}, {})",
                    s_p.chi_rho, s_m.chi_rho, s_p.chi_t, s_m.chi_t
                ),
            });
        }
        let scale = f.m / e;
        let e_k = scale * (s_p.h - s_m.h);
        let de_dln_t = scale * Exact::exp(ln_t_f) * (s_p.cp - s_m.cp);
        let pr_p = Exact::exp(ln_p_f - s_p.ln_rho);
        let pr_m = Exact::exp(ln_p_f - s_m.ln_rho);
        let de_dln_p = scale
            * (pr_p * (1.0 - s_p.chi_t / s_p.chi_rho)
                - pr_m * (1.0 - s_m.chi_t / s_m.chi_rho));
        if !(e_k.is_finite() && de_dln_t.is_finite() && de_dln_p.is_finite()) {
            return Err(MicroError::Oracle {
                provider: "mix-heat",
                message: format!(
                    "non-finite face flux/slope at face {k}: E={e_k:e} dT={de_dln_t:e} dP={de_dln_p:e}"
                ),
            });
        }
        // Cell k - 1 has inner face k (+E_k); cell k has outer face k (-E_k).
        out[k - 1] += e_k;
        out[k] -= e_k;
        slopes.push(FaceMixSlope {
            k,
            w,
            de_dln_t,
            de_dln_p,
        });
        stats.active_cells += 1;
    }
    Ok((out, slopes, stats))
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
    fn face_step_e_matches_half_and_double_and_measures_skye_cutoff_jump() {
        // Pure-Skye face matching ns_c m271 k=1065 (h ~ 4e17 erg/g, small dH/e).
        let eos = make_eos(&["c12", "o16", "fe56"]);
        let ln_t_f = 8.77756 * std::f64::consts::LN_10;
        let ln_p_f = 26.31779 * std::f64::consts::LN_10;
        let x_f = [0.40_f64, 0.0, 0.60];
        let s0 = eval_h_at_pt(
            &eos,
            ln_p_f,
            ln_t_f,
            &x_f,
            8.727 * std::f64::consts::LN_10,
            1065,
        )
        .expect("base eos");
        let eval_dh_per_m =
            |x_base: &[f64], cp_i: &[f64], cn_i: &[f64], step_e: f64| -> f64 {
                let xp: Vec<f64> = x_base
                    .iter()
                    .zip(cp_i)
                    .map(|(x, c)| (1.0 - step_e) * x + step_e * c)
                    .collect();
                let xm: Vec<f64> = x_base
                    .iter()
                    .zip(cn_i)
                    .map(|(x, c)| (1.0 - step_e) * x + step_e * c)
                    .collect();
                let sp =
                    eval_h_at_pt(&eos, ln_p_f, ln_t_f, &xp, s0.ln_rho, 1065)
                        .expect("sp");
                let sm =
                    eval_h_at_pt(&eos, ln_p_f, ln_t_f, &xm, s0.ln_rho, 1065)
                        .expect("sm");
                (sp.h - sm.h) / step_e
            };
        let cp_cf = [1.0_f64, 0.0, 0.0];
        let cn_cf = [0.0_f64, 0.0, 1.0];
        let d_1e4 = eval_dh_per_m(&x_f, &cp_cf, &cn_cf, FACE_HEAT_STEP_E);
        let d_5e5 = eval_dh_per_m(&x_f, &cp_cf, &cn_cf, 0.5 * FACE_HEAT_STEP_E);
        let d_2e4 = eval_dh_per_m(&x_f, &cp_cf, &cn_cf, 2.0 * FACE_HEAT_STEP_E);
        let d_1e5 = eval_dh_per_m(&x_f, &cp_cf, &cn_cf, 1.0e-5);
        // Check jitter across tiny P/T perturbations (like Newton iterates).
        let mut max_jit_1e4 = 0.0_f64;
        let mut max_jit_1e5 = 0.0_f64;
        let mut prev_1e4 = d_1e4;
        let mut prev_1e5 = d_1e5;
        for step in 1..=10 {
            let lpt = ln_p_f + (step as f64) * 1.0e-9;
            let ltt = ln_t_f + (step as f64) * 1.0e-9;
            let sp4 = eval_h_at_pt(
                &eos,
                lpt,
                ltt,
                &[0.4 * (1.0 - 1e-4) + 1e-4, 0.0, 0.6 * (1.0 - 1e-4)],
                s0.ln_rho,
                1065,
            )
            .unwrap();
            let sm4 = eval_h_at_pt(
                &eos,
                lpt,
                ltt,
                &[0.4 * (1.0 - 1e-4), 0.0, 0.6 * (1.0 - 1e-4) + 1e-4],
                s0.ln_rho,
                1065,
            )
            .unwrap();
            let v4 = (sp4.h - sm4.h) / 1e-4;
            let sp5 = eval_h_at_pt(
                &eos,
                lpt,
                ltt,
                &[0.4 * (1.0 - 1e-5) + 1e-5, 0.0, 0.6 * (1.0 - 1e-5)],
                s0.ln_rho,
                1065,
            )
            .unwrap();
            let sm5 = eval_h_at_pt(
                &eos,
                lpt,
                ltt,
                &[0.4 * (1.0 - 1e-5), 0.0, 0.6 * (1.0 - 1e-5) + 1e-5],
                s0.ln_rho,
                1065,
            )
            .unwrap();
            let v5 = (sp5.h - sm5.h) / 1e-5;
            max_jit_1e4 = max_jit_1e4.max((v4 - prev_1e4).abs() / d_1e4.abs());
            max_jit_1e5 = max_jit_1e5.max((v5 - prev_1e5).abs() / d_1e5.abs());
            prev_1e4 = v4;
            prev_1e5 = v5;
        }
        eprintln!(
            "E_SWEEP h0={:.6e} d_1e4={:.10e} d_5e5={:.10e} (rel={:+.3e}) d_2e4={:.10e} (rel={:+.3e}) d_1e5={:.10e} (rel={:+.3e}) max_jit_1e4={:.3e} max_jit_1e5={:.3e}",
            s0.h, d_1e4, d_5e5, (d_5e5 - d_1e4) / d_1e4.abs(), d_2e4, (d_2e4 - d_1e4) / d_1e4.abs(), d_1e5, (d_1e5 - d_1e4) / d_1e4.abs(), max_jit_1e4, max_jit_1e5
        );
        // Cutoff-crossing check with `xa_select = Some(x_base)`:
        // BOTH upward (9.9e-5 -> +e crosses 1e-4) and downward
        // (1.0001e-4 -> -e crosses 1e-4) crossings must have zero cutoff spike.
        let eval_dh_pinned =
            |x_base: &[f64], cp_i: &[f64], cn_i: &[f64], step_e: f64| -> f64 {
                let xp: Vec<f64> = x_base
                    .iter()
                    .zip(cp_i)
                    .map(|(x, c)| (1.0 - step_e) * x + step_e * c)
                    .collect();
                let xm: Vec<f64> = x_base
                    .iter()
                    .zip(cn_i)
                    .map(|(x, c)| (1.0 - step_e) * x + step_e * c)
                    .collect();
                let mut calls = 0_u64;
                let sp = eval_h_at_pt_counted(
                    &eos,
                    ln_p_f,
                    ln_t_f,
                    &xp,
                    Some(x_base),
                    s0.ln_rho,
                    1065,
                    &mut calls,
                )
                .expect("sp pinned");
                let sm = eval_h_at_pt_counted(
                    &eos,
                    ln_p_f,
                    ln_t_f,
                    &xm,
                    Some(x_base),
                    s0.ln_rho,
                    1065,
                    &mut calls,
                )
                .expect("sm pinned");
                (sp.h - sm.h) / step_e
            };
        let x_below = [0.40_f64, 9.9e-5, 0.60 - 9.9e-5];
        let x_just_above = [0.40_f64, 1.0001e-4, 0.60 - 1.0001e-4];
        let x_above = [0.40_f64, 2.5e-4, 0.60 - 2.5e-4];
        let cp_tr = [0.0_f64, 1.0, 0.0];
        let cn_tr = [0.0_f64, 0.0, 1.0];
        // Upward crossing (9.9e-5): unpinned jumps +22%, pinned matches 5e-5/2e-4.
        let d_up_unpin = eval_dh_per_m(&x_below, &cp_tr, &cn_tr, 1.0e-4);
        let d_up_1e4 = eval_dh_pinned(&x_below, &cp_tr, &cn_tr, 1.0e-4);
        let d_up_5e5 = eval_dh_pinned(&x_below, &cp_tr, &cn_tr, 5.0e-5);
        let d_up_2e4 = eval_dh_pinned(&x_below, &cp_tr, &cn_tr, 2.0e-4);
        // Downward crossing (1.0001e-4): unpinned spikes, pinned matches d_nocross.
        let d_dn_unpin = eval_dh_per_m(&x_just_above, &cp_tr, &cn_tr, 1.0e-4);
        let d_dn_1e4 = eval_dh_pinned(&x_just_above, &cp_tr, &cn_tr, 1.0e-4);
        let d_dn_5e5 = eval_dh_pinned(&x_just_above, &cp_tr, &cn_tr, 5.0e-5);
        let d_dn_2e4 = eval_dh_pinned(&x_just_above, &cp_tr, &cn_tr, 2.0e-4);
        let d_nocross_1e4 = eval_dh_pinned(&x_above, &cp_tr, &cn_tr, 1.0e-4);
        eprintln!(
            "SKYE_PINNED up_unpin={:+.6e} up_1e4={:+.6e} (5e5={:+.3e} 2e4={:+.3e}) dn_unpin={:+.6e} dn_1e4={:+.6e} (5e5={:+.3e} 2e4={:+.3e}) nocross={:+.6e} (dn_vs_nc={:+.3e})",
            d_up_unpin,
            d_up_1e4,
            (d_up_5e5 - d_up_1e4) / d_up_1e4.abs(),
            (d_up_2e4 - d_up_1e4) / d_up_1e4.abs(),
            d_dn_unpin,
            d_dn_1e4,
            (d_dn_5e5 - d_dn_1e4) / d_dn_1e4.abs(),
            (d_dn_2e4 - d_dn_1e4) / d_dn_1e4.abs(),
            d_nocross_1e4,
            (d_dn_1e4 - d_nocross_1e4) / d_nocross_1e4.abs()
        );
        // Both upward and downward pinned crossings agree with e/2 and 2e to < 1e-6.
        assert!(
            (d_up_5e5 - d_up_1e4).abs() / d_up_1e4.abs() < 1.0e-6,
            "pinned upward e/2 mismatch"
        );
        assert!(
            (d_up_2e4 - d_up_1e4).abs() / d_up_1e4.abs() < 1.0e-6,
            "pinned upward 2e mismatch"
        );
        assert!(
            (d_dn_5e5 - d_dn_1e4).abs() / d_dn_1e4.abs() < 1.0e-6,
            "pinned downward e/2 mismatch"
        );
        assert!(
            (d_dn_2e4 - d_dn_1e4).abs() / d_dn_1e4.abs() < 1.0e-6,
            "pinned downward 2e mismatch"
        );
        // Downward crossing (X_o16 = 1.0001e-4) keeps o16 in both states -> matches d_nocross.
        assert!(
            (d_dn_1e4 - d_nocross_1e4).abs() / d_nocross_1e4.abs() < 1.0e-4,
            "pinned downward mismatch vs nocross: dn={d_dn_1e4:e} nc={d_nocross_1e4:e}"
        );
        // e, e/2, 2e agree within stated error.
        let rel_half = (d_5e5 - d_1e4).abs() / d_1e4.abs();
        let rel_dbl = (d_2e4 - d_1e4).abs() / d_1e4.abs();
        assert!(rel_half <= 5.0e-6, "e/2 mismatch: {rel_half:e}");
        assert!(rel_dbl <= 5.0e-6, "2e mismatch: {rel_dbl:e}");
        assert!(
            max_jit_1e4 < max_jit_1e5,
            "expected 1e-4 jitter < 1e-5 jitter"
        );
    }

    #[test]
    fn three_cell_box_leaves_tiny_flow_cell_unchanged() {
        // Test (a): 3 cells (c12+o16 | o16 | si28), top cell tied only by a
        // flow of 1e-20 of its mass. Its mix_heat must be <= 1e-15 of the
        // others and |dT/T| <= 1e-10.
        let eos = make_eos(&["c12", "o16", "si28"]);
        let dm = [1.0e31_f64, 1.0e30, 1.0e30];
        let ln_p = [5e22_f64.ln(), 1e23_f64.ln(), 1e24_f64.ln()];
        let ln_t = [1.2e9_f64.ln(), 1.5e9_f64.ln(), 2.5e9_f64.ln()];
        let xb = [
            vec![0.3_f64, 0.7, 0.0],
            vec![0.0, 1.0, 0.0],
            vec![0.0, 0.0, 1.0],
        ];
        // Solve consistent start ln_rho at each cell's (P, T).
        let mut ln_rho = [0.0_f64; 3];
        let mut cp = [0.0_f64; 3];
        for k in 0..3 {
            let s = eval_h_at_pt(&eos, ln_p[k], ln_t[k], &xb[k], 14.0, k)
                .expect("start eos");
            ln_rho[k] = s.ln_rho;
            cp[k] = s.cp;
        }
        // Tiny mass exchange across face 1 (1e11 g = 1e-20 * dm[0]) and full
        // exchange across face 2 (1e30 g).
        let dt = 1.0_f64;
        let eps = 1.0e-20_f64;
        let m_tiny = eps * dm[0];
        let dx0 = [-0.3 * eps, 0.3 * eps, 0.0];
        let dx2 = [0.0, 0.5, -0.5];
        let mut dx1 = [0.0_f64; 3];
        for i in 0..3 {
            dx1[i] = -(dm[0] * dx0[i] + dm[2] * dx2[i]) / dm[1];
        }
        let xa: Vec<Vec<f64>> = (0..3)
            .map(|k| {
                let d = match k {
                    0 => dx0,
                    1 => dx1,
                    _ => dx2,
                };
                xb[k].iter().zip(d).map(|(x, dv)| x + dv).collect()
            })
            .collect();
        let blocks = MixBlocks {
            nz: 3,
            blocks: vec![MixBlock {
                l: 0,
                r: 2,
                x_before: xb.to_vec(),
                x_after: xa,
                dx_mix: Vec::new(),
                dx_raw: vec![
                    Some(dx0.to_vec()),
                    Some(dx1.to_vec()),
                    Some(dx2.to_vec()),
                ],
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        };
        let flows = build_face_mix_flows(&dm, dt, &blocks).expect("flows");
        assert!(
            flows
                .faces
                .iter()
                .any(|f| f.k == 1 && f.m > 0.0 && f.m <= m_tiny),
            "tiny flow face must be retained: {:?}",
            flows.faces.iter().map(|f| (f.k, f.m)).collect::<Vec<_>>()
        );
        let (mh, _, _) =
            compute_face_mix_heat(&eos, &flows, &ln_p, &ln_t, &ln_rho)
                .expect("face heat");
        let max_other = mh[1].abs().max(mh[2].abs());
        assert!(max_other > 0.0);
        let ratio = mh[0].abs() / max_other;
        assert!(
            ratio <= 1.0e-15,
            "tiny-flow cell ratio={ratio:e} > 1e-15 (mh={mh:?})"
        );
        let dt_over_t =
            (mh[0] * dt / (dm[0] * cp[0] * Exact::exp(ln_t[0]))).abs();
        assert!(
            dt_over_t <= 1.0e-10,
            "tiny-flow cell |dT/T|={dt_over_t:e} > 1e-10"
        );
        // Test (b): exact block sum == 0 with no correction cell.
        let sum_mh: f64 = mh.iter().sum();
        assert!(
            sum_mh.abs() <= 1.0e-14 * max_other,
            "block sum={sum_mh:e} max={max_other:e}"
        );
    }

    #[test]
    fn forty_cell_block_zero_sum_and_exact_telescoping() {
        let eos = make_eos(&["c12", "fe56"]);
        let n = 40usize;
        let mut dm = vec![0.0_f64; n];
        let mut ln_p = vec![0.0_f64; n];
        let mut ln_t = vec![0.0_f64; n];
        let mut ln_rho = vec![0.0_f64; n];
        let mut xc0 = vec![0.0_f64; n];
        let mut xfe0 = vec![0.0_f64; n];
        for k in 0..n {
            ln_t[k] = 20.15 + 0.002 * k as f64;
            ln_rho[k] = 20.10 + 0.004 * k as f64;
            dm[k] = if k < 20 { 5.0e22 } else { 5.0e21 };
            xc0[k] = if k < 20 { 0.85 } else { 0.05 };
            xfe0[k] = 1.0 - xc0[k];
            let (p, _, _, _, _) = eval_zone_pt_raw(
                &eos,
                ln_rho[k],
                ln_t[k],
                &[xc0[k], xfe0[k]],
                k,
            )
            .unwrap();
            ln_p[k] = p;
        }
        let tot_m: f64 = dm.iter().sum();
        let c_bar: f64 =
            dm.iter().zip(&xc0).map(|(m, x)| m * x).sum::<f64>() / tot_m;
        let fe_bar = 1.0 - c_bar;
        let mut a = vec![1.0e32_f64; n + 1];
        a[0] = 0.0;
        a[n] = 0.0;
        let blocks = build_mix_blocks_pure(
            &a,
            n,
            &[xc0, xfe0],
            &[vec![c_bar; n], vec![fe_bar; n]],
        );
        let flows = build_face_mix_flows(&dm, 1.0e-6, &blocks).unwrap();
        assert_eq!(flows.faces.len(), n - 1);
        let (mh, slopes, stats) =
            compute_face_mix_heat(&eos, &flows, &ln_p, &ln_t, &ln_rho).unwrap();
        assert_eq!(stats.active_blocks, 1);
        assert_eq!(stats.active_cells, n - 1);
        assert_eq!(slopes.len(), n - 1);
        let max_mh = mh.iter().fold(0.0_f64, |acc, v| acc.max(v.abs()));
        let sum_mh: f64 = mh.iter().sum();
        assert!(
            sum_mh.abs() <= 1.0e-14 * max_mh,
            "block sum={sum_mh:e} max={max_mh:e}"
        );
    }

    #[test]
    fn two_cell_o16_fe56_enthalpy_conserved_and_slopes_match_fd() {
        // Test (c): two cells o16 | fe56 at 2e9 K, P = 1e24 dyn cm^-2, plus
        // Test (d): face slopes dE/dlnTf and dE/dlnPf vs central FD <= 1e-3.
        let eos = make_eos(&["o16", "fe56"]);
        let ln_p0 = 1.0e24_f64.ln();
        let ln_t0 = 2.0e9_f64.ln();
        let dm = [1.0e30_f64, 1.0e30];
        let x0 = [vec![1.0, 0.0], vec![0.0, 1.0]];
        let s0 = eval_h_at_pt(&eos, ln_p0, ln_t0, &x0[0], 14.0, 0).unwrap();
        let s1 = eval_h_at_pt(&eos, ln_p0, ln_t0, &x0[1], 14.0, 1).unwrap();
        let h_tot_start = dm[0] * s0.h + dm[1] * s1.h;

        // Solve exact equilibrium T_eq for the uniform 50/50 mix at P = 1e24.
        let h_target = 0.5 * (s0.h + s1.h);
        let x_eq = [0.5_f64, 0.5];
        let mut ln_t_eq = ln_t0;
        let mut ln_r_eq = 0.5 * (s0.ln_rho + s1.ln_rho);
        for _ in 0..40 {
            let st =
                eval_h_at_pt(&eos, ln_p0, ln_t_eq, &x_eq, ln_r_eq, 0).unwrap();
            ln_r_eq = st.ln_rho;
            let d = (st.h - h_target) / (st.cp * Exact::exp(ln_t_eq));
            ln_t_eq -= d;
            if d.abs() < 1.0e-13 {
                break;
            }
        }
        let s_eq =
            eval_h_at_pt(&eos, ln_p0, ln_t_eq, &x_eq, ln_r_eq, 0).unwrap();
        let rel_h_eq =
            ((dm[0] + dm[1]) * s_eq.h - h_tot_start).abs() / h_tot_start.abs();
        assert!(rel_h_eq <= 1.0e-12, "eq enthalpy rel={rel_h_eq:e}");

        // One-step exact conservation: sum_k (h_end_k - h_start_k) dm_k = sum_k mh_k dt = 0.
        let blocks = build_mix_blocks_pure(
            &[0.0, 1.0e36, 0.0],
            2,
            &[vec![1.0, 0.0], vec![0.0, 1.0]],
            &[vec![0.5, 0.5], vec![0.5, 0.5]],
        );
        let dt = 1.0_f64;
        let flows = build_face_mix_flows(&dm, dt, &blocks).unwrap();
        let (mh, slopes, _) = compute_face_mix_heat(
            &eos,
            &flows,
            &[ln_p0, ln_p0],
            &[ln_t0, ln_t0],
            &[s0.ln_rho, s1.ln_rho],
        )
        .unwrap();
        let rel_sum = (mh[0] + mh[1]).abs() * dt / h_tot_start.abs();
        assert!(
            rel_sum <= 1.0e-10,
            "two-cell enthalpy conservation rel={rel_sum:e} > 1e-10"
        );
        assert_eq!(slopes.len(), 1);
        let sl = slopes[0];
        let q = 1.0e-4_f64;
        let e_tp = compute_face_mix_heat(
            &eos,
            &flows,
            &[ln_p0, ln_p0],
            &[ln_t0 + q, ln_t0 + q],
            &[s0.ln_rho, s1.ln_rho],
        )
        .unwrap()
        .0[0];
        let e_tm = compute_face_mix_heat(
            &eos,
            &flows,
            &[ln_p0, ln_p0],
            &[ln_t0 - q, ln_t0 - q],
            &[s0.ln_rho, s1.ln_rho],
        )
        .unwrap()
        .0[0];
        let fd_t = (e_tp - e_tm) / (2.0 * q);
        let rel_dt = (sl.de_dln_t - fd_t).abs() / fd_t.abs().max(1.0);
        assert!(
            rel_dt <= 1.0e-3,
            "dE/dlnT_f mismatch: an={:e} fd={fd_t:e} rel={rel_dt:e}",
            sl.de_dln_t
        );

        let e_pp = compute_face_mix_heat(
            &eos,
            &flows,
            &[ln_p0 + q, ln_p0 + q],
            &[ln_t0, ln_t0],
            &[s0.ln_rho, s1.ln_rho],
        )
        .unwrap()
        .0[0];
        let e_pm = compute_face_mix_heat(
            &eos,
            &flows,
            &[ln_p0 - q, ln_p0 - q],
            &[ln_t0, ln_t0],
            &[s0.ln_rho, s1.ln_rho],
        )
        .unwrap()
        .0[0];
        let fd_p = (e_pp - e_pm) / (2.0 * q);
        let rel_dp = (sl.de_dln_p - fd_p).abs() / fd_p.abs().max(1.0);
        assert!(
            rel_dp <= 1.0e-3,
            "dE/dlnP_f mismatch: an={:e} fd={fd_p:e} rel={rel_dp:e}",
            sl.de_dln_p
        );
    }

    #[test]
    fn uneven_1_to_3_cells_converge_second_order() {
        // Test (e): alternating 1:3 cell masses across smooth o16/si28/s32/fe54
        // profiles matching `mixh/face.py`. Error of E(face) shrinks by ~4x
        // per halving (2nd order).
        let eos = make_eos(&["o16", "si28", "s32", "fe54"]);
        let lt_fn = |m: f64| 2.0e9_f64.ln() + 0.5 * m + 0.1 * (2.0 * m).sin();
        let lp_fn = |m: f64| 3.0e24_f64.ln() + 1.6 * m;
        let x_fn = |m: f64| {
            let o = 0.6 * (1.0 - m) * (1.0 - m) + 0.02;
            let f = 0.5 * m * m;
            let s = 0.3 + 0.1 * (3.0 * m).sin();
            [o, 1.0 - o - f - s, s, f]
        };
        let j_fn = |m: f64| {
            let s = (crate::consts::PI * m).sin() * 1.0e30;
            [s, -0.45 * s, -0.35 * s, -0.20 * s]
        };
        let eval_e = |j: [f64; 4], lt: f64, lp: f64, x: [f64; 4]| -> f64 {
            let mut m_pos = 0.0_f64;
            let mut cp = [0.0_f64; 4];
            let mut cn = [0.0_f64; 4];
            for i in 0..4 {
                if j[i] > 0.0 {
                    m_pos += j[i];
                    cp[i] = j[i];
                } else {
                    cn[i] = -j[i];
                }
            }
            let e = FACE_HEAT_STEP_E;
            let xp: [f64; 4] =
                std::array::from_fn(|i| (1.0 - e) * x[i] + e * cp[i] / m_pos);
            let xm: [f64; 4] =
                std::array::from_fn(|i| (1.0 - e) * x[i] + e * cn[i] / m_pos);
            let sp = eval_h_at_pt(&eos, lp, lt, &xp, 14.0, 0).unwrap();
            let sm = eval_h_at_pt(&eos, lp, lt, &xm, 14.0, 0).unwrap();
            (m_pos / e) * (sp.h - sm.h)
        };
        let e_ref = eval_e(j_fn(0.5), lt_fn(0.5), lp_fn(0.5), x_fn(0.5)).abs();
        let mut errs = Vec::new();
        for n in [16usize, 32, 64, 128] {
            let mut d = vec![0.0_f64; n];
            let mut dsum = 0.0_f64;
            for k in 0..n {
                d[k] = if k % 2 == 0 { 1.0 } else { 3.0 };
                dsum += d[k];
            }
            for v in &mut d {
                *v /= dsum;
            }
            let mut b = vec![0.0_f64; n + 1];
            for k in 0..n {
                b[k + 1] = b[k] + d[k];
            }
            let c: Vec<f64> = (0..n).map(|k| 0.5 * (b[k] + b[k + 1])).collect();
            let mut sq = 0.0_f64;
            for k in 1..n {
                let w = d[k] / (d[k] + d[k - 1]);
                let omw = 1.0 - w;
                let lt = w * lt_fn(c[k - 1]) + omw * lt_fn(c[k]);
                let lp = w * lp_fn(c[k - 1]) + omw * lp_fn(c[k]);
                let xl = x_fn(c[k - 1]);
                let xr = x_fn(c[k]);
                let xf: [f64; 4] =
                    std::array::from_fn(|i| w * xl[i] + omw * xr[i]);
                let err = eval_e(j_fn(b[k]), lt, lp, xf)
                    - eval_e(j_fn(b[k]), lt_fn(b[k]), lp_fn(b[k]), x_fn(b[k]));
                sq += err * err;
            }
            errs.push((sq / (n - 1) as f64).sqrt() / e_ref);
        }
        for i in 0..3 {
            let ratio = errs[i] / errs[i + 1];
            assert!(
                ratio > 3.5 && ratio < 4.5,
                "expected 2nd-order factor ~4.0 between steps {i} and {}: ratio={ratio:.2} errs={errs:?}",
                i + 1
            );
        }
    }

    #[test]
    fn form2_validation_rounding_limit_and_fatal_guards() {
        let mut st1 = MixHeatStats::default();
        validate_form2_dx_mix(
            3,
            &[0.5, -0.5 + 1.0e-8, 0.0],
            3,
            1.0e8,
            &mut st1,
        )
        .expect("s = 1e-8 passes under g_jac = 1e8");
        assert!(st1.max_sum_dx_over_ug > 0.4 && st1.max_sum_dx_over_ug < 0.5);

        let mut st2 = MixHeatStats::default();
        let err2 = validate_form2_dx_mix(
            3,
            &[0.5, -0.5 + 1.0e-7, 0.0],
            3,
            1.0e8,
            &mut st2,
        )
        .unwrap_err();
        assert!(matches!(err2, MixHeatError::Fatal(_)));
        assert!(err2.to_string().contains("mass imbalance"));

        let mut st3 = MixHeatStats::default();
        let err3 =
            validate_form2_dx_mix(3, &[0.5, -0.5, 0.0], 1133, 1.0e10, &mut st3)
                .unwrap_err();
        assert!(matches!(
            err3,
            MixHeatError::RoundingLimit { zone: 1133, .. }
        ));
        assert!(err3.to_string().contains("1.0e-6"));

        let mut st4 = MixHeatStats::default();
        let err4 =
            validate_form2_dx_mix(2, &[0.1], 7, 0.0, &mut st4).unwrap_err();
        assert!(matches!(err4, MixHeatError::Fatal(_)));
        assert!(err4.to_string().contains("length"));

        let mut st5 = MixHeatStats::default();
        let err5 = validate_form2_dx_mix(2, &[f64::NAN, 0.0], 9, 0.0, &mut st5)
            .unwrap_err();
        assert!(matches!(err5, MixHeatError::Fatal(_)));
        assert!(err5.to_string().contains("non-finite"));
    }

    #[test]
    fn block_cons_uses_dx_raw_and_rejects_violation() {
        let dm = [1.0e30_f64, 1.0e30];
        let dt = 1.0_f64;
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
        build_face_mix_flows(&dm, dt, &blk_ok)
            .expect("raw-conserving Form 1 block passes via dx_raw");

        let mut blk_bad = blk_ok;
        blk_bad.blocks[0].dx_raw[0].as_mut().unwrap()[0] += 4.0e-9;
        let err = build_face_mix_flows(&dm, dt, &blk_bad)
            .unwrap_err()
            .to_string();
        assert!(
            err.contains("block matter-conservation violation")
                && err.contains("> 1.0e-9"),
            "unexpected error: {err}"
        );
    }

    #[test]
    fn engine_box_o16_fe56_total_heat_and_o16_s32_burning_first_order() {
        // `#6186` Item 1.(1): run the face-flux engine on both `mixh/box.py`
        // boxes with real `OracleEos`:
        // 1) `o16 | fe56` at 2e9 K, P=1e24 for n = 1, 2, 4 steps:
        //    total enthalpy kept <= 5e-11 (mark <= 1e-10).
        // 2) Burning box `o16 | s32` (rate = 0.3*(T/2e9)^8, Q=5e17, a=2e30,
        //    t=1 s) for n = 1..64 vs Richardson 2*T(256)-T(128): 1st order
        //    or better under step halving.
        let solve_t = |eos: &OracleEos,
                       lp: f64,
                       h_target: f64,
                       x: &[f64],
                       lt_guess: f64,
                       lr_guess: f64|
         -> (f64, f64) {
            let mut lt = lt_guess;
            let mut lr = lr_guess;
            for _ in 0..50 {
                let st =
                    eval_h_at_pt(eos, lp, lt, x, lr, 0).expect("solve_t eos");
                lr = st.ln_rho;
                let d = (st.h - h_target) / (st.cp * Exact::exp(lt));
                lt -= d;
                if d.abs() < 1.0e-13 {
                    break;
                }
            }
            (lt, lr)
        };
        let run_box = |eos: &OracleEos,
                       lp: f64,
                       dm: [f64; 2],
                       a_face: f64,
                       t_end: f64,
                       n_steps: usize,
                       x_init: [Vec<f64>; 2],
                       lt_init: [f64; 2],
                       burn_q: f64|
         -> ([f64; 2], f64, f64) {
            let dt = t_end / n_steps as f64;
            let n_sp = x_init[0].len();
            let mut x = x_init;
            let mut lt = lt_init;
            let mut lr = [14.0_f64, 14.0];
            for k in 0..2 {
                lr[k] = eval_h_at_pt(eos, lp, lt[k], &x[k], 14.0, k)
                    .unwrap()
                    .ln_rho;
            }
            let h_start: f64 = (0..2)
                .map(|k| {
                    dm[k]
                        * eval_h_at_pt(eos, lp, lt[k], &x[k], lr[k], k)
                            .unwrap()
                            .h
                })
                .sum();
            let mut max_h_rel = 0.0_f64;
            for _ in 0..n_steps {
                let h0: [f64; 2] = std::array::from_fn(|k| {
                    eval_h_at_pt(eos, lp, lt[k], &x[k], lr[k], k).unwrap().h
                });
                let c0 = a_face * dt / dm[0];
                let c1 = a_face * dt / dm[1];
                let mut x1 = [vec![0.0_f64; n_sp], vec![0.0_f64; n_sp]];
                let mut dx_mix = [vec![0.0_f64; n_sp], vec![0.0_f64; n_sp]];
                let mut b_burn = [0.0_f64; 2];
                for s in 0..n_sp {
                    if burn_q > 0.0 && s == 0 {
                        let l0 = 0.3 * (Exact::exp(lt[0]) / 2.0e9).powi(8);
                        let l1 = 0.3 * (Exact::exp(lt[1]) / 2.0e9).powi(8);
                        let a00 = 1.0 + c0 + l0 * dt;
                        let a11 = 1.0 + c1 + l1 * dt;
                        let det = a00 * a11 - c0 * c1;
                        x1[0][0] = (a11 * x[0][0] + c0 * x[1][0]) / det;
                        x1[1][0] = (c1 * x[0][0] + a00 * x[1][0]) / det;
                        b_burn[0] = l0 * dt * x1[0][0];
                        b_burn[1] = l1 * dt * x1[1][0];
                        dx_mix[0][0] = x1[0][0] - x[0][0] + b_burn[0];
                        dx_mix[1][0] = x1[1][0] - x[1][0] + b_burn[1];
                    } else if burn_q > 0.0 && s == 1 {
                        let r0 = x[0][1] + b_burn[0];
                        let r1 = x[1][1] + b_burn[1];
                        let a00 = 1.0 + c0;
                        let a11 = 1.0 + c1;
                        let det = a00 * a11 - c0 * c1;
                        x1[0][1] = (a11 * r0 + c0 * r1) / det;
                        x1[1][1] = (c1 * r0 + a00 * r1) / det;
                        dx_mix[0][1] = x1[0][1] - x[0][1] - b_burn[0];
                        dx_mix[1][1] = x1[1][1] - x[1][1] - b_burn[1];
                    } else {
                        let a00 = 1.0 + c0;
                        let a11 = 1.0 + c1;
                        let det = a00 * a11 - c0 * c1;
                        x1[0][s] = (a11 * x[0][s] + c0 * x[1][s]) / det;
                        x1[1][s] = (c1 * x[0][s] + a00 * x[1][s]) / det;
                        dx_mix[0][s] = x1[0][s] - x[0][s];
                        dx_mix[1][s] = x1[1][s] - x[1][s];
                    }
                }
                let blk = MixBlocks {
                    nz: 2,
                    blocks: vec![MixBlock {
                        l: 0,
                        r: 1,
                        x_before: x.to_vec(),
                        x_after: x1.to_vec(),
                        dx_mix: Vec::new(),
                        dx_raw: vec![
                            Some(dx_mix[0].clone()),
                            Some(dx_mix[1].clone()),
                        ],
                        m_coupled: Vec::new(),
                        gross_flow: Vec::new(),
                    }],
                };
                let flows = build_face_mix_flows(&dm, dt, &blk).unwrap();
                let (mh, _, _) =
                    compute_face_mix_heat(eos, &flows, &[lp, lp], &lt, &lr)
                        .unwrap();
                for k in 0..2 {
                    let h_new = h0[k] + mh[k] * dt / dm[k] + burn_q * b_burn[k];
                    let (lt_n, lr_n) =
                        solve_t(eos, lp, h_new, &x1[k], lt[k], lr[k]);
                    lt[k] = lt_n;
                    lr[k] = lr_n;
                }
                x = x1;
                if burn_q == 0.0 {
                    let h_now: f64 = (0..2)
                        .map(|k| {
                            dm[k]
                                * eval_h_at_pt(eos, lp, lt[k], &x[k], lr[k], k)
                                    .unwrap()
                                    .h
                        })
                        .sum();
                    max_h_rel =
                        max_h_rel.max((h_now - h_start).abs() / h_start.abs());
                }
            }
            ([Exact::exp(lt[0]), Exact::exp(lt[1])], max_h_rel, h_start)
        };

        let eos_of = make_eos(&["o16", "fe56"]);
        let lp = 1.0e24_f64.ln();
        let lt0 = [2.0e9_f64.ln(), 2.0e9_f64.ln()];
        let dm = [1.0e30_f64, 1.0e30];
        let s0 =
            eval_h_at_pt(&eos_of, lp, lt0[0], &[1.0, 0.0], 14.0, 0).unwrap();
        let s1 =
            eval_h_at_pt(&eos_of, lp, lt0[1], &[0.0, 1.0], 14.0, 1).unwrap();
        let (lt_eq, _) = solve_t(
            &eos_of,
            lp,
            0.5 * (s0.h + s1.h),
            &[0.5, 0.5],
            lt0[0],
            0.5 * (s0.ln_rho + s1.ln_rho),
        );
        let t_eq = Exact::exp(lt_eq);
        for n in [1usize, 2, 4] {
            let (ts, h_rel, _) = run_box(
                &eos_of,
                lp,
                dm,
                1.0e36,
                1.0,
                n,
                [vec![1.0, 0.0], vec![0.0, 1.0]],
                lt0,
                0.0,
            );
            eprintln!(
                "BOX_O16_FE56 n={n} T/Teq-1=[{:+.3e}, {:+.3e}] total_h_rel={h_rel:.3e}",
                ts[0] / t_eq - 1.0,
                ts[1] / t_eq - 1.0
            );
            assert!(
                h_rel <= 5.0e-11,
                "n={n}: total enthalpy drift {h_rel:e} > 5e-11"
            );
        }

        let eos_os = make_eos(&["o16", "s32"]);
        let t256 = run_box(
            &eos_os,
            lp,
            dm,
            2.0e30,
            1.0,
            256,
            [vec![1.0, 0.0], vec![0.0, 1.0]],
            lt0,
            5.0e17,
        )
        .0;
        let t512 = run_box(
            &eos_os,
            lp,
            dm,
            2.0e30,
            1.0,
            512,
            [vec![1.0, 0.0], vec![0.0, 1.0]],
            lt0,
            5.0e17,
        )
        .0;
        let t_lim = [2.0 * t512[0] - t256[0], 2.0 * t512[1] - t256[1]];
        let mut prev_e = None::<[f64; 2]>;
        for n in [1usize, 2, 4, 8, 16, 32, 64, 128] {
            let ts = run_box(
                &eos_os,
                lp,
                dm,
                2.0e30,
                1.0,
                n,
                [vec![1.0, 0.0], vec![0.0, 1.0]],
                lt0,
                5.0e17,
            )
            .0;
            let err = [
                (ts[0] / t_lim[0] - 1.0).abs(),
                (ts[1] / t_lim[1] - 1.0).abs(),
            ];
            if let Some(pe) = prev_e {
                let r0 = pe[0] / err[0];
                let r1 = pe[1] / err[1];
                eprintln!(
                    "BOX_BURN n={n:3} err=[{:.3e}, {:.3e}] ratio=[{r0:.2}, {r1:.2}]",
                    err[0], err[1]
                );
                if n == 128 {
                    assert!(
                        r0 >= 1.8 && r1 >= 1.8,
                        "burning box < 1st order at n={n}: ratio=[{r0:.2}, {r1:.2}]"
                    );
                }
            } else {
                eprintln!(
                    "BOX_BURN n={n:3} err=[{:.3e}, {:.3e}]",
                    err[0], err[1]
                );
            }
            prev_e = Some(err);
        }
    }

    #[test]
    fn net_mass_flow_over_1e9_returns_rounding_retry_and_tracks_max_net_rel() {
        // Two-cell block where cell 0 has abundance summing to 1 + 3e-9 and
        // cell 1 balances per-species mass conservation to zero.
        let dm = [1.0e30_f64, 1.0e30];
        let dt = 1.0_f64;
        let blocks = MixBlocks {
            nz: 2,
            blocks: vec![MixBlock {
                l: 0,
                r: 1,
                x_before: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
                x_after: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
                dx_mix: Vec::new(),
                dx_raw: vec![Some(vec![3.0e-9, 0.0]), Some(vec![-3.0e-9, 0.0])],
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        };
        let err = build_face_mix_flows(&dm, dt, &blocks)
            .expect_err("net_rel = 1.5e-9 > 1.0e-9 must return RoundingRetry");
        assert!(
            matches!(
                err,
                MixHeatError::RoundingRetry {
                    face: 1,
                    block: (0, 1),
                    ..
                }
            ),
            "expected RoundingRetry, got {err:?}"
        );
        // After scaling cell 0's sum to 1 (zero net excess), passes with
        // max_net_rel at rounding.
        let clean = MixBlocks {
            nz: 2,
            blocks: vec![MixBlock {
                l: 0,
                r: 1,
                x_before: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
                x_after: vec![vec![0.5, 0.5], vec![0.5, 0.5]],
                dx_mix: Vec::new(),
                dx_raw: vec![
                    Some(vec![1.5e-9, -1.5e-9]),
                    Some(vec![-1.5e-9, 1.5e-9]),
                ],
                m_coupled: Vec::new(),
                gross_flow: Vec::new(),
            }],
        };
        let flows = build_face_mix_flows(&dm, dt, &clean)
            .expect("balanced block passes old 1e-9 limit");
        assert!(
            flows.block_stats.max_net_rel <= 1.0e-15,
            "max_net_rel={:e}",
            flows.block_stats.max_net_rel
        );
    }
}
