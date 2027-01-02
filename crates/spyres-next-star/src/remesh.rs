// SPDX-License-Identifier: GPL-3.0-or-later
//! A remeshing mesh for the star (`#2222`): cell sizes from MESA's mesh
//! functions, split and merge with hysteresis, and a remap that conserves
//! mass, species and internal energy.
//!
//! **Cell size.** As MESA `26.4.1` does for this recipe's controls
//! (`star/private/mesh_functions.f90:94`, `adjust_mesh.f90`,
//! `mesh_plan.f90`), the mesh function of a cell is
//! `g = 40 log10 P + 110 log10 T + 30 log10(X(he4) + 0.01)` (the default
//! `P_function_weight`, `T_function1_weight` and `xa_function` controls;
//! a case's own `xa_function` entries replace the last term, one term per
//! entry, [`XaFunction`]), and a cell may change `g` by at most
//! `delta = mesh_delta_coeff`. The
//! target cell mass is `delta / |dg/dm|`, with `|dg/dm|` the centred
//! difference between the neighbouring cell centres, capped at
//! `max_dq` of the star and limited so that neighbouring targets differ
//! by at most `mesh_max_allowed_ratio`. This reproduces the meaning of
//! MESA's controls, not its algorithm: MESA walks the mesh from the
//! surface choosing each new cell from interpolated `g`
//! (`mesh_plan.f90:pick_new_points`).
//!
//! **Not yet in this mesh** (listed in [`crate::MISSING`]): MESA's
//! reduction of `delta` to 0.25 in steep burning gradients
//! (`adjust_mesh_support.f90:217`) and the smoothing of `delta`; the
//! block on merging across a convective boundary (`mesh_plan.f90:790`),
//! replaced here by a block on merging cells whose composition differs by
//! more than `max_dx_merge`; MESA's limits on the centre and surface
//! cells, replaced by leaving the outer and inner cells alone.
//!
//! **When.** Every step, before the step's preparation: a cell is split
//! into equal parts when its mass exceeds `split_above` times its target,
//! and two neighbours merge when both are below `merge_below` times their
//! targets and their sum is within both targets. Every other cell is
//! copied bit for bit, and a step without splits or merges plans no
//! remesh.
//!
//! **Remap.** Children of a split copy the parent's composition, take
//! `r^3` and `L` linear in mass between the parent's faces and `ln rho`
//! linear in mass between cell centres; a merged cell takes the
//! mass-weighted composition, the density that keeps the volume, and its
//! first cell's outer face. The temperature of every new cell is then
//! solved (Newton in a shift of `ln T` common to the cells of a group) so
//! that the group's internal energy equals the old cells', as MESA's
//! `mesh_adjust.f90:do1_lnT` does: mass, species and internal energy are
//! conserved to round-off and the solver tolerance. The returned estimate
//! is the relative change of the gravitational energy, the part a cell
//! remap cannot conserve.

use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, Mutex};

use spyres_next_engine::assembly::RowContributor;
use spyres_next_engine::budget::{ErrorBudget, ErrorSource, EstimatorTerm};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::mesh::{MassMap, MassRate, Mesh, MeshPlan};
use spyres_next_engine::micro::{
    BatchKey, EosOut, Field, NetOut, Provider, ThermoBatch, NUM_EPS_CATEGORIES,
};
use spyres_next_engine::state::{
    Layout, RemapPolicy, SpeciesMajor, State, ZoneField,
};
use spyres_next_engine::Component;
use spyres_next_micro::OracleEos;
use spyres_next_net::provider::{CompiledNetwork, NetHints};
use spyres_next_num::{CostCounters, Exact, MathPolicy};

use crate::consts::G;
use crate::physics::{
    abar_zbar, cell_specific_pe_cgrav, face_masses, fill_thermo_batch,
};
use crate::species::{Species, StarNetwork};
use crate::wind_mesh::WindMesh;

pub(crate) const NAME: &str = "star-remesh";

/// Batch chunk ids of the mesh's own EOS calls (its EOS has its own side
/// table, so they only need to differ from each other).
const PLAN_CHUNK: u32 = 1 << 20;

/// MESA's degeneracy limit of the remap's energy rule, `eta_limit`
/// (`mesh_adjust.f90:38`).
pub const REMAP_ETA_LIMIT: f64 = -1e-6;

/// The remap of a split or merged cell whose old cell is degenerate,
/// `eta >= `[`REMAP_ETA_LIMIT`] with `eta` of MESA's `comes_from` cell (the
/// old cell holding the new cell's outer face: a split's parent, a merge's
/// outermost cell). In degenerate gas nearly all of `e` is Fermi energy, so
/// a small change of the energy target is a large change of `T`
/// (`#2225`, `#2383`).
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub enum DegenerateRemap {
    /// As every other cell: `T` solved from the energy target, with the
    /// potential-energy term.
    Off,
    /// The default. `T` solved from the energy target, without the
    /// potential-energy term ([`MeshControls::max_rel_delta_ie`]).
    /// Departure from MESA (#2383): MESA keeps the old cells' `ln T`
    /// for such a cell ([`DegenerateRemap::Mesa`]); here `T` is still
    /// solved from the energy, so the remap conserves it. For a
    /// degenerate split (`eta >= REMAP_ETA_LIMIT`, `n >= 2`), all three
    /// parts apply: no potential-energy term, one pooled energy-solve
    /// group per parent (all children start at the parent's `ln T` and
    /// shift together), and the parent's composition `x` in every child
    /// (no `split_linear_x`; specific volume `v` keeps its slope).
    #[default]
    Pe,
    /// MESA's rule (`do1_lnT`, `mesh_adjust.f90:1403-1413`): `ln T` is the
    /// old cells' mass average over the new cell (`avg_lnT`, `:1371-1381`:
    /// a split cell takes its parent's), with no energy solve and no
    /// potential-energy term. The energy this does not conserve shows in
    /// the remap's balance ([`RemapRecord`]'s `d_e_int` in the run's
    /// books) and is counted in [`RemapRecord::degenerate_cells`].
    Mesa,
}

/// Controls of [`StarMesh`], with MESA's names where they have one.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::struct_excessive_bools)]
pub struct MeshControls {
    /// Largest change of the mesh function per cell (`mesh_delta_coeff`).
    pub delta_coeff: f64,
    /// Largest cell mass as a fraction of the star before `delta_coeff`
    /// (`max_dq`): the cap is `max_dq * delta_coeff`, as MESA passes
    /// `s% max_dq*s% mesh_delta_coeff` to the plan
    /// (`star/private/adjust_mesh.f90:280`).
    pub max_dq: f64,
    /// Largest ratio of neighbouring targets (`mesh_max_allowed_ratio`).
    pub max_ratio: f64,
    /// Lab (`#2222`), not in MESA: target cell mass, as a fraction of the
    /// star, within `boundary_width` such cells of a mixing boundary (a
    /// face where the last step's mixed flag changes); 0, the default,
    /// turns it off. Cells there settle at up to `split_above` times this
    /// target, since a cell splits only above that multiple. Beyond that
    /// zone the targets grade up by `max_ratio`.
    /// MESA resolves the same edges through its own mesh functions; ours
    /// left the cells just outside a core edge 3 to 7 times larger than
    /// MESA's, so a layer that joined the core brought a whole coarse cell
    /// with it (1.3 Msun main sequence, `#2222`). `1.15e-4` matches MESA's
    /// cells there.
    pub boundary_dq: f64,
    /// Half-width of the refined zone, in cells of `boundary_dq`.
    pub boundary_width: f64,
    /// Split a cell whose mass exceeds this multiple of its target.
    pub split_above: f64,
    /// Most cells one cell is split into per remesh (`max_num_subcells`,
    /// MESA default 2: a cell at most halves per step, so a composition
    /// step the mesh cannot resolve refines one level per step and not at
    /// once, `mesh_plan.f90:round_off_xq`).
    pub max_subcells: usize,
    /// Lab (`#2225`), off by default: after the plan, split the planned
    /// cells until no new cell exceeds `max_ratio` times a neighbour, as
    /// MESA's `smooth_new_points` does (`mesh_plan.f90:526-600`). Ours
    /// otherwise applies the ratio to the targets only, so cells settle at
    /// up to `split_above` times their target and neighbours can differ by
    /// more. A cell splits into equal parts (the fewest that meet the
    /// ratio), not by repeated halving; a merge that would break the
    /// ratio is cancelled; protected cells, and all cells when splits are
    /// off, keep their size. Like MESA's (which does not call
    /// `round_off_xq` there), these splits are not limited by
    /// `max_subcells`, so a sudden jump is refined at once and not one
    /// level per step. Of MESA's refusals (`okay_to_split1`,
    /// `mesh_plan.f90:465-522`) only the lower bound on the cell,
    /// `max(min_dq_for_split, 2 min_dq)`, is applied
    /// ([`MeshControls::min_dq_for_split`], [`MeshControls::min_dq`]);
    /// the sound-crossing (`mesh_min_dr_div_cs`), `dRstar`
    /// (`mesh_min_dr_div_dRstar`) and `mesh_min_dlnR` limits are not, nor
    /// is MESA's other split test there, a new cell above `max_dq`.
    /// Refused splits are counted ([`RemeshStats::ratio_refused`]). Needs
    /// `max_ratio >= sqrt(2)`, an error otherwise (see
    /// [`StarMesh::smooth_ratio`]).
    pub ratio_splits: bool,
    /// MESA's `min_dq_for_split` (`controls.defaults:5888`, default
    /// `1e-14`): with [`MeshControls::ratio_splits`], no cell below
    /// `max(min_dq_for_split, 2 min_dq)` of the star is split.
    pub min_dq_for_split: f64,
    /// MESA's `min_dq` (`controls.defaults:5879`, default `1e-14`); see
    /// [`MeshControls::min_dq_for_split`].
    pub min_dq: f64,
    /// Lab probe: splits allowed.
    pub allow_split: bool,
    /// Lab probe: merges allowed.
    pub allow_merge: bool,
    /// Split cells take the parent's density and temperature (default,
    /// lab choice, `#2222`); the group energy solve then sets `ln T`.
    /// This differs from MESA, whose `mesh_adjust.f90:do_lnR_and_lnd`
    /// interpolates the enclosed volume in mass with a monotone cubic
    /// (`interp_pm`), so a child next to a composition step takes up part
    /// of the neighbour's density, and whose `do1_lnT` then solves `T` for
    /// the averaged energy. The reason: interpolating `ln rho` and `ln T`
    /// between neighbouring centres (the switch off) blends the H-poor
    /// density into an H-rich child at the step, lowers its opacity, makes
    /// the face at the step radiative at the start of the next step, and
    /// pinned a growing convective core's edge in a 1.5 Msun main-sequence
    /// run.
    pub split_parent_state: bool,
    /// Split cells take MESA's linear reconstruction of the parent's
    /// composition (`mesh_adjust.f90:255-287` with `get1_lpp`,
    /// `:1720-1807`, linear branch) instead of the parent's mass
    /// fractions: in a composition gradient the children differ, so the
    /// face between them keeps its composition term (lab, `#2225`).
    pub split_linear_x: bool,
    /// Split cells take limited linear slopes in mass of the parent's
    /// specific volume `1/rho` and specific internal energy, with the
    /// limiter of [`linear_composition`] (mean of the slopes to the
    /// neighbouring centres, zero at an extremum and in the first and last
    /// cell, the smaller one where the mean would leave the neighbours'
    /// range at a face). The children's volumes sum to the parent's and
    /// set the internal faces' radii; each child's `T` is then solved for
    /// its own energy, the energies summing to the parent's (lab,
    /// `#2225`). Without it the children copy the parent's density, so
    /// the pressure step between two of them is only that of their
    /// composition and the Brunt `B` there reads `-1/chi_T`. MESA
    /// interpolates the enclosed volume with a monotone cubic over all old
    /// faces instead (`mesh_adjust.f90:1022-1100`) and keeps each child at
    /// the averaged energy (`do1_lnT`).
    pub split_slopes: bool,
    /// The remap of a split or merged cell whose old cell (MESA's
    /// `comes_from`) is degenerate, `eta >= -1e-6`
    /// ([`DegenerateRemap`]); `Pe` by default.
    pub degenerate: DegenerateRemap,
    /// Merge two cells that are both below this multiple of their targets.
    pub merge_below: f64,
    /// Largest difference of any mass fraction between cells that merge.
    pub max_dx_merge: f64,
    /// Outer cells the remesher leaves alone. Default 1, the cell holding
    /// the photosphere (`#2225`). It was 20, which kept the outer band of
    /// a 16 Msun pre-main-sequence model from splitting while the hydrogen
    /// ionization front crossed it, and the structure solve failed there at
    /// every step size; the wind (`wind_mesh`) does not need the
    /// protection: `timing` with Reimers 0.5 and `1.3M_ms_high_Z` give the
    /// same retries, surface composition and energy errors with 1 and 20.
    /// MESA protects no cells; it limits the first cell by
    /// `max_surface_cell_dq` instead ([`MeshControls::max_surface_cell_dq`],
    /// off by default).
    pub protect_outer: usize,
    /// Inner cells left alone.
    pub protect_inner: usize,
    /// Largest change of a split or merged cell's specific internal
    /// energy, as a fraction of it, that the remap makes so that the cell's
    /// internal plus potential energy is the old material's
    /// (`max_rel_delta_IE_for_mesh_total_energy_balance`, MESA
    /// `mesh_adjust.f90:1430-1480`, `do1_lnT`; `0` keeps the internal
    /// energy alone). MESA's default is `0.05`; here `0` unless the recipe
    /// sets it (the total-energy form, `#2225`).
    pub max_rel_delta_ie: f64,
    /// Most cells a plan may make (`max_allowed_nz`, MESA's default
    /// `8000`, `controls.defaults:5757`; `0`: no limit). As in MESA's
    /// planner (`mesh_plan.f90:405, 917`), a plan that would make more
    /// stops with an error while it is planned, and MESA then ends the run
    /// (`adjust_mesh.f90:288-298`).
    pub max_allowed_nz: usize,
    /// Weight of `log10 P` (`P_function_weight`).
    pub p_weight: f64,
    /// Weight of `log10 T` (`T_function1_weight`).
    pub t_weight: f64,
    /// MESA's mesh functions of composition, in slot order
    /// (`xa_function_species`, `xa_function_weight` and
    /// `xa_function_param`, at most [`NUM_XA_FUNCTION`]; MESA's default is
    /// one, `he4` with weight 30 and parameter `1e-2`,
    /// `controls.defaults:6270-6277`). See [`xa_functions`] for which
    /// entries make a function and with what weight.
    pub xa: Vec<XaFunction>,
    /// MESA's `min_dq_for_xa_convective` (default `1e-6`): smallest target
    /// from the composition function inside convective cells (`gradr > grada`,
    /// `mesh_plan.f90:643-649`), and also the uniform default floor in
    /// [`StarMesh::targets`] when `min_dq_for_xa` is at MESA's default
    /// (`1e-14`, even if named in the inlist: `mesa_min_dq_for_xa_active ==
    /// false` and `min_dq_for_xa > 0`).
    pub min_dq_for_xa: f64,
    /// MESA's `min_dq_for_xa` (default `1e-14`), the composition floor
    /// outside `gradr > grada` (and in all cells when
    /// `min_dq_for_xa_convective <= 0`, `mesh_plan.f90:643-649`).
    pub mesa_min_dq_for_xa: f64,
    /// Whether `min_dq_for_xa` differs from MESA's default (`1e-14`) (or was
    /// enabled by the caller) so [`StarMesh::targets`] applies
    /// `mesa_min_dq_for_xa` outside `gradr > grada` even when smaller than
    /// `min_dq_for_xa` (naming `1e-14` still leaves this `false` and keeps
    /// `min_dq_for_xa`, default `1e-6`).
    pub mesa_min_dq_for_xa_active: bool,
    /// `max_delta_x_for_merge` of MESA's planner (default `0.1`,
    /// `mesh_plan.f90:790`).
    pub max_delta_x_for_merge: f64,
    /// `mesh_min_dlnR` of MESA's planner (default `1e-9`): no split that
    /// leaves a cell thinner than twice it in `ln r` (`adjust_mesh.f90:232`,
    /// `mesh_plan.f90:470`).
    pub min_dlnr: f64,
    /// `merge_if_dlnR_too_small` of MESA's planner (default `false`): a
    /// cell thinner than `min_dlnr` in `ln r`, or an innermost cell that
    /// far from the centre, merges with the cell below
    /// (`mesh_plan.f90:831-837`).
    pub merge_if_dlnr_too_small: bool,
    /// MESA's guard against splitting a cell thinner than `2 min_dlnr` in
    /// `ln r` (`adjust_mesh.f90:231-234`, on in every MESA run) in the
    /// targets planner (default `false`: not applied, a departure kept
    /// until its error against converged runs is measured).
    pub no_split_thin: bool,
    /// Relative tolerance of the energy-conserving temperature solve.
    pub energy_tol: f64,
    /// `mesh_dlog_eps_min_for_extra`: burning below `10^this` erg g^-1 s^-1
    /// does not refine.
    pub eps_min_log10: f64,
    /// `mesh_dlog_eps_dlogP_full_off`.
    pub burn_full_off: f64,
    /// `mesh_dlog_eps_dlogP_full_on`.
    pub burn_full_on: f64,
    /// `mesh_dlog_pp_dlogP_extra` and `mesh_dlog_cno_dlogP_extra`.
    pub burn_extra: f64,
    /// MESA's burning-gradient factors by reaction category and its
    /// smoothing of the factors ([`BurnFactors`]); `None` (default): the
    /// rule on the total `eps_nuc` above, with `burn_extra`, `burn_full_on`,
    /// `burn_full_off` and `eps_min_log10`.
    pub burn: Option<BurnFactors>,
    /// MESA's composition-gradient factors of `delta`
    /// (`mesh_logX_species`, `mesh_dlogX_dlogP_extra`,
    /// `adjust_mesh_support.f90:120-123, 179-211`).
    pub logx: Vec<LogXFactor>,
    /// MESA's `max_surface_cell_dq` (fraction of the star; default
    /// `1e-12`), times `delta_coeff` as `adjust_mesh.f90:283` passes it:
    /// the outermost cell's target is at most this (`mesh_plan.f90:633,
    /// 698-700`). `None` (default): no limit.
    pub max_surface_cell_dq: Option<f64>,
    /// MESA's `min_surface_cell_dq` (fraction of the star; default
    /// `1e-99`), times `delta_coeff` (`mesh_plan.f90:633`).
    pub min_surface_cell_dq: Option<f64>,
    /// MESA's `max_num_merge_surface_cells` (default `2`).
    pub max_num_merge_surface_cells: usize,
    /// MESA's `max_center_cell_dq` (fraction of the star; default
    /// `1e-7`), times `delta_coeff`: the innermost cell's target is at most
    /// `max(1e-20, this, 0.75 dq_old(nz))` (`max_dq_cntr`,
    /// `mesh_plan.f90:151`). `None` (default): no limit.
    pub max_center_cell_dq: Option<f64>,
    /// MESA's coefficient at high central temperature
    /// ([`HighTCoeff`], [`MeshControls::gval_delta_coeff`]); `None`
    /// (default): `delta_coeff` at every temperature.
    pub high_t: Option<HighTCoeff>,
    /// MESA's `convective_bdy` mesh function ([`ConvBdyFunction`],
    /// [`conv_bdy_values`]); `None` (default): off, as at MESA's
    /// `convective_bdy_weight = 0` (`mesh_functions.f90:71`). Needs
    /// [`StarMesh::conv_bdys`].
    pub conv_bdy: Option<ConvBdyFunction>,
}

/// MESA's `convective_bdy` mesh function (`do_conv_bdy`,
/// `star/private/mesh_functions.f90:277-305`): a step of `weight` in the
/// mesh function at each convective boundary, so that the plan resolves
/// the boundary (`#2225`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ConvBdyFunction {
    /// `convective_bdy_weight` (> 0).
    pub weight: f64,
    /// `convective_bdy_dq_limit`: a boundary in a cell of smaller `dq`
    /// adds nothing (MESA default `3d-5`, `controls.defaults:6447`).
    pub dq_limit: f64,
    /// `convective_bdy_min_dt_yrs`: the function is zero after a step
    /// shorter than this (yr; MESA default `1d-3`, `:6448`).
    pub min_dt_yrs: f64,
}

/// Which neighbour of a boundary's cell takes the boundary's weight in
/// [`conv_bdy_values`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum NeighbourFlag<'a> {
    /// The cell below a top boundary, above a bottom one: the boundary's
    /// own `top_conv_bdy(j)`. The engine's rule, a departure from MESA
    /// `26.4.1` (`#241`).
    Own,
    /// MESA `26.4.1`'s reading, `top_conv_bdy(i)` with `i` the mesh
    /// function's own 1-based place in its list of functions
    /// (`mesh_functions.f90:294, 296`, `#241`): `top_conv_bdy` is MESA's
    /// whole array (slots past the boundaries hold `false`,
    /// `mix_info.f90:574`; its length is the array's size). For the
    /// exact comparison with the frozen engine only.
    MesaSlot {
        /// `s% top_conv_bdy(:)`.
        top_conv_bdy: &'a [bool],
        /// `i`, 1-based.
        slot: usize,
    },
}

/// The convective boundaries of a step's mixing (`#2225`): the step's
/// length (s), the cell count of the mesh they belong to, and MESA's
/// `conv_bdy_loc` (0-based faces) and `top_conv_bdy` of each boundary,
/// innermost first (located after predictive mixing and before
/// overshooting, `mix_info.f90:163-170`). MESA's remesh at the start of
/// the next step reads them with that step's `s% dt` (`evolve.f90:1883-
/// 1886`, `s% dt` set to the new step's only at `:1915`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct StepBoundaries {
    /// The step's length (s).
    pub dt: f64,
    /// Cells of the mesh.
    pub nz: usize,
    /// `conv_bdy_loc`, 0-based.
    pub loc: Vec<usize>,
    /// `top_conv_bdy`.
    pub top: Vec<bool>,
}

/// The slot a step's mixing writes its [`StepBoundaries`] to and the
/// remesher reads them from.
pub type SharedBoundaries = Arc<Mutex<Option<StepBoundaries>>>;

/// MESA's `convective_bdy` mesh function per cell, surface first
/// (`do_conv_bdy`, `star/private/mesh_functions.f90:277-305`): zero after
/// a step `dt` (s) shorter than `min_dt_yrs`; otherwise, for each boundary
/// `j` at face `loc[j]` (0-based, MESA's `conv_bdy_loc(j) - 1`) whose cell
/// has `dq >= dq_limit`, the cell and one neighbour (chosen by `flag`)
/// take `weight`, and the column is summed from the surface inwards.
/// `dq` is each cell's mass over the star's mass above the centre (MESA's
/// `dq`).
///
/// # Errors
/// With [`NeighbourFlag::MesaSlot`], when `slot` is past the array, where
/// MESA reads past its end (`#241`). Never with [`NeighbourFlag::Own`].
pub fn conv_bdy_values(
    f: &ConvBdyFunction,
    dt: f64,
    dq: &[f64],
    loc: &[usize],
    top: &[bool],
    flag: NeighbourFlag<'_>,
) -> Result<Vec<f64>, String> {
    let nz = dq.len();
    let mut vals = vec![0.0; nz];
    if dt < f.min_dt_yrs * crate::consts::YEAR {
        return Ok(vals);
    }
    for (j, &k) in loc.iter().enumerate() {
        if dq[k] < f.dq_limit {
            continue;
        }
        vals[k] = f.weight;
        let top_k = match flag {
            NeighbourFlag::Own => top[j],
            NeighbourFlag::MesaSlot { top_conv_bdy, slot } => {
                *top_conv_bdy.get(slot.wrapping_sub(1)).ok_or_else(|| {
                    format!(
                        "do_conv_bdy reads top_conv_bdy({slot}) past the array's size {} (mesh_functions.f90:294, #241)",
                        top_conv_bdy.len()
                    )
                })?
            }
        };
        if k + 1 < nz && top_k {
            vals[k + 1] = f.weight;
        } else if k > 0 && !top_k {
            vals[k - 1] = f.weight;
        }
    }
    for k in 1..nz {
        vals[k] += vals[k - 1];
    }
    Ok(vals)
}

/// MESA's mesh coefficient at high central temperature
/// (`star/private/adjust_mesh.f90:143-152`): `mesh_delta_coeff` up to
/// central log T `log_t_max_standard`, `coeff` from `log_t_min_high` on,
/// and linear in central log T between. It scales the largest change of
/// the mesh functions per cell only (`adjust_mesh.f90:274`); the cell-size
/// caps keep `mesh_delta_coeff` (`:280-284`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HighTCoeff {
    /// `mesh_delta_coeff_for_highT` (MESA default 3).
    pub coeff: f64,
    /// `logT_max_for_standard_mesh_delta_coeff` (MESA default 9).
    pub log_t_max_standard: f64,
    /// `logT_min_for_highT_mesh_delta_coeff` (MESA default 9.5).
    pub log_t_min_high: f64,
}

impl MeshControls {
    /// The coefficient of the mesh functions' largest change per cell at
    /// central `ln T` `center_ln_t`, in MESA's order of operations
    /// (`star/private/adjust_mesh.f90:143-152`): `delta_coeff` without
    /// [`MeshControls::high_t`].
    #[must_use]
    pub fn gval_delta_coeff(&self, center_ln_t: f64) -> f64 {
        let Some(h) = self.high_t else {
            return self.delta_coeff;
        };
        let center_logt = center_ln_t / crate::consts::LN10;
        if center_logt <= h.log_t_max_standard {
            self.delta_coeff
        } else if center_logt >= h.log_t_min_high {
            h.coeff
        } else {
            let alfa = (center_logt - h.log_t_max_standard)
                / (h.log_t_min_high - h.log_t_max_standard);
            let beta = 1.0 - alfa;
            alfa * h.coeff + beta * self.delta_coeff
        }
    }

    /// Whether the smooth/targets planner must apply MESA's `min_dq_for_xa`
    /// (`mesa_min_dq_for_xa`) outside `gradr > grada` (and in all cells when
    /// `min_dq_for_xa_convective <= 0`, `mesh_plan.f90:643-649`), rather than
    /// keeping the uniform default `min_dq_for_xa` (`1e-6`) floor.
    #[must_use]
    pub fn uses_non_convective_xa_floor(&self) -> bool {
        self.mesa_min_dq_for_xa_active
            || self.min_dq_for_xa <= 0.0
            || self.mesa_min_dq_for_xa > self.min_dq_for_xa
    }
}

/// MESA's `num_xa_function` (`star_data/public/star_data_def.inc:371`).
pub const NUM_XA_FUNCTION: usize = 9;

/// One slot of MESA's mesh functions of composition: the function
/// `weight * log10(X(species) + param)` of each cell
/// (`star/private/mesh_functions.f90:307-323`).
#[derive(Debug, Clone, PartialEq)]
pub struct XaFunction {
    /// `xa_function_species(j)`, the nuclide name (empty: no function).
    pub species: String,
    /// `xa_function_weight(j)` (no function when `<= 0`).
    pub weight: f64,
    /// `xa_function_param(j)`.
    pub param: f64,
}

/// The mesh functions of composition that MESA forms from the slots
/// `xa`, as `(species index, weight, param)` in its order, with `index`
/// giving a name's position in the network.
///
/// As `mesh_functions.f90` does: a slot makes a function when its weight
/// is positive and its species is in the network (`do_mass_function`,
/// `:54-62`; `get_net_iso`, `:37-51`, skips an empty name, an unknown
/// one and one outside the net); the function is named by its species,
/// and every slot of that name, whatever its weight, then writes it in
/// slot order (`do1_xa_function`, `:307-323`, called for each slot at
/// `:266-268`), so the last slot of a name sets the weight and parameter
/// of every function of that name.
#[must_use]
pub fn xa_functions(
    xa: &[XaFunction],
    index: impl Fn(&str) -> Option<usize>,
) -> Vec<(usize, f64, f64)> {
    let name = |f: &XaFunction| f.species.trim().to_owned();
    xa.iter()
        .filter(|f| f.weight > 0.0 && !name(f).is_empty())
        .filter_map(|f| {
            let n = name(f);
            let j = index(&n)?;
            let last = xa.iter().rev().find(|g| name(g) == n)?;
            Some((j, last.weight, last.param))
        })
        .collect()
}

/// The values of each mesh function of composition of `state` (per
/// cell, surface first), in MESA's order ([`xa_functions`] over the
/// network `species`), as `set_mesh_function_data` forms them
/// (`mesh_functions.f90:318-320`), with the logarithm of `P` (the
/// remesher uses [`Exact`], correctly rounded to nearest; MESA's
/// `log10` rounds toward zero, `crmath`).
#[must_use]
pub fn xa_function_values<P: MathPolicy>(
    xa: &[XaFunction],
    species: &Species,
    state: &State,
) -> Vec<Vec<f64>> {
    xa_functions(xa, |n| species.index(n))
        .into_iter()
        .map(|(j, w, p)| {
            (0..state.n_zones())
                .map(|k| w * P::log10(state.x.get(j, k) + p))
                .collect()
        })
        .collect()
}

/// MESA's reductions of the mesh's `delta` where one reaction category's
/// burning is steep in pressure (`do1_dlog_eps_dlogP_coef`,
/// `adjust_mesh_support.f90:216-275`), and the smoothing of the reduced
/// factors (`adjust_mesh_support.f90:151-170`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BurnFactors {
    /// `mesh_dlog_<category>_dlogP_extra` by category, MESA's order
    /// (`pp` first, [`NUM_EPS_CATEGORIES`]); a value outside `(0, 1)`
    /// turns the category off. MESA has no control for `ni56_co56` and
    /// `co56_fe56`; they hold `0`.
    pub extra: [f64; NUM_EPS_CATEGORIES],
    /// `mesh_dlog_eps_min_for_extra` (default `-2`).
    pub eps_min_log10: f64,
    /// `mesh_dlog_eps_dlogP_full_on` (default `4`).
    pub full_on: f64,
    /// `mesh_dlog_eps_dlogP_full_off` (default `1`).
    pub full_off: f64,
    /// `mesh_delta_coeff_factor_smooth_iters` (default `3`).
    pub smooth_iters: usize,
}

impl Default for BurnFactors {
    /// MESA's defaults (`controls.defaults`): `0.25` for every category
    /// with a control, `1` (off) for `photo`.
    fn default() -> Self {
        let mut extra = [0.25; NUM_EPS_CATEGORIES];
        extra[IPHOTO] = 1.0;
        extra[INI56_CO56] = 0.0;
        extra[ICO56_FE56] = 0.0;
        Self {
            extra,
            eps_min_log10: -2.0,
            full_on: 4.0,
            full_off: 1.0,
            smooth_iters: 3,
        }
    }
}

/// 0-based indices of MESA's categories without a mesh control
/// (`chem_def.f90:439-442`) and of `photo`.
const IPHOTO: usize = 20;
const INI56_CO56: usize = 21;
const ICO56_FE56: usize = 22;

/// One entry of MESA's `mesh_logX_*` gradient factors
/// (`do_mesh_dlogX_dlogP_coef`, `adjust_mesh_support.f90:179-211`).
#[derive(Debug, Clone, PartialEq)]
pub struct LogXFactor {
    /// `mesh_logX_species(j)` (nuclide name; empty disables).
    pub species: String,
    /// `mesh_logX_min_for_extra(j)` (`log10(X)` floor; clamped at `-50`).
    pub logx_min_for_extra: f64,
    /// `mesh_dlogX_dlogP_extra(j)` (active only in `(0, 1)`).
    pub extra: f64,
    /// `mesh_dlogX_dlogP_full_on(j)`.
    pub full_on: f64,
    /// `mesh_dlogX_dlogP_full_off(j)`.
    pub full_off: f64,
}

/// Applies MESA's `do_mesh_dlogX_dlogP_coef` entries to `delta`
/// (`adjust_mesh_support.f90:120-123, 179-211`).
///
/// Matches line 199 verbatim (`dlogP = max(1e-10, |lnP(k) - lnP(k-1)| * ln10)`).
fn apply_logx_factors(
    logx: &[LogXFactor],
    species: &Species,
    xa: &spyres_next_engine::state::SpeciesMajor,
    ln_p: &[f64],
    d: &mut [f64],
) {
    let nz = ln_p.len();
    let ln10 = crate::consts::LN10;
    for entry in logx {
        if entry.extra <= 0.0 || entry.extra >= 1.0 || entry.species.is_empty()
        {
            continue;
        }
        let Some(j) = species.index(&entry.species) else {
            continue;
        };
        let x_min = Exact::pow(10.0, entry.logx_min_for_extra.max(-50.0));
        for k in 1..nz {
            let xk = xa.get(j, k);
            let xkm1 = xa.get(j, k - 1);
            if xk < x_min || xkm1 < x_min {
                continue;
            }
            let dlogx = Exact::log10(xk / xkm1).abs();
            let dlogp = (1.0e-10_f64).max((ln_p[k] - ln_p[k - 1]).abs() * ln10);
            let ratio = dlogx / dlogp;
            if ratio <= entry.full_off {
                continue;
            }
            let coef =
                if ratio >= entry.full_on || entry.full_on <= entry.full_off {
                    entry.extra
                } else {
                    1.0 - (1.0 - entry.extra) * (ratio - entry.full_off)
                        / (entry.full_on - entry.full_off)
                };
            for m in [k - 1, k, k + 1] {
                if m < nz && coef < d[m] {
                    d[m] = coef;
                }
            }
        }
    }
}

/// Factors of `delta` by MESA's rule from optional `mesh_logX_*` entries
/// (`adjust_mesh_support.f90:120-123`) and optional burning categories `cats`
/// ([`NUM_EPS_CATEGORIES`] per cell, zone-major, erg g^-1 s^-1) and `ln P`.
fn burn_and_logx_factors(
    b: Option<&BurnFactors>,
    logx: &[LogXFactor],
    species: &Species,
    xa: &spyres_next_engine::state::SpeciesMajor,
    ln_p: &[f64],
    cats: &[f64],
) -> Vec<f64> {
    let nz = ln_p.len();
    let mut d = vec![1.0_f64; nz];
    if !logx.is_empty() {
        apply_logx_factors(logx, species, xa, ln_p, &mut d);
    }
    if let Some(b) = b {
        apply_burn_factors(b, ln_p, cats, &mut d);
    }
    let smooth_iters = b.map_or(3, |bf| bf.smooth_iters);
    // MESA's loop: each iteration smooths into delta and, below the
    // third, back into src, so 1, 2 and 3 iterations give 1, 3 and 5
    // passes (`adjust_mesh_support.f90:151-170`).
    if smooth_iters > 0 && nz >= 2 {
        let mut src = d.clone();
        for j in 1..=smooth_iters {
            smooth3(&src, &mut d);
            if j == 3 {
                break;
            }
            smooth3(&d, &mut src);
        }
    }
    d
}

/// Factors of `delta` by MESA's rule from the categories `cats`
/// ([`NUM_EPS_CATEGORIES`] per cell, zone-major, erg g^-1 s^-1) and `ln P`.
#[cfg(test)]
fn burn_factors(b: &BurnFactors, ln_p: &[f64], cats: &[f64]) -> Vec<f64> {
    let nz = ln_p.len();
    let mut d = vec![1.0_f64; nz];
    apply_burn_factors(b, ln_p, cats, &mut d);
    if b.smooth_iters > 0 && nz >= 2 {
        let mut src = d.clone();
        for j in 1..=b.smooth_iters {
            smooth3(&src, &mut d);
            if j == 3 {
                break;
            }
            smooth3(&d, &mut src);
        }
    }
    d
}

fn apply_burn_factors(
    b: &BurnFactors,
    ln_p: &[f64],
    cats: &[f64],
    d: &mut [f64],
) {
    const W: usize = NUM_EPS_CATEGORIES;
    let nz = ln_p.len();
    let ln10 = crate::consts::LN10;
    let eps_min = Exact::pow(10.0, b.eps_min_log10);
    let at = |cat: usize, k: usize| cats[k * W + cat];
    for (cat, &extra) in b.extra.iter().enumerate() {
        if extra <= 0.0 || extra >= 1.0 {
            continue;
        }
        let maxv = (0..nz)
            .map(|k| at(cat, k))
            .fold(f64::NEG_INFINITY, f64::max);
        if maxv < eps_min {
            continue;
        }
        for k in 1..nz {
            let (eps, epsm1) = (at(cat, k), at(cat, k - 1));
            if eps < eps_min || epsm1 < eps_min {
                continue;
            }
            // Only where this category is the cell's largest.
            let top = cats[k * W..(k + 1) * W]
                .iter()
                .copied()
                .fold(f64::NEG_INFINITY, f64::max);
            #[allow(clippy::float_cmp)] // MESA's own test, maxv /= eps
            if top != eps {
                continue;
            }
            let dlogp = (ln_p[k] - ln_p[k - 1]) / ln10;
            if dlogp.abs() < 1e-50 {
                continue;
            }
            let ratio = Exact::log10(eps / epsm1).abs() / dlogp;
            if ratio <= b.full_off {
                continue;
            }
            let f = if ratio >= b.full_on {
                extra
            } else {
                1.0 - (1.0 - extra) * (ratio - b.full_off)
                    / (b.full_on - b.full_off)
            };
            for j in [k - 1, k, k + 1] {
                if j < nz && f < d[j] {
                    d[j] = f;
                }
            }
        }
    }
}

/// One pass of MESA's three-point smoothing, ends weighted 2:1.
fn smooth3(src: &[f64], dst: &mut [f64]) {
    let nz = src.len();
    dst[0] = (2.0 * src[0] + src[1]) / 3.0;
    for k in 1..nz - 1 {
        dst[k] = (src[k - 1] + src[k] + src[k + 1]) / 3.0;
    }
    dst[nz - 1] = (2.0 * src[nz - 1] + src[nz - 2]) / 3.0;
}

impl Default for MeshControls {
    fn default() -> Self {
        Self {
            delta_coeff: 1.0,
            max_dq: 1e-2,
            max_ratio: 2.5,
            split_above: 1.5,
            max_subcells: 2,
            boundary_dq: 0.0,
            boundary_width: 3.0,
            ratio_splits: false,
            min_dq_for_split: 1e-14,
            min_dq: 1e-14,
            allow_split: true,
            allow_merge: true,
            split_parent_state: true,
            split_linear_x: false,
            split_slopes: false,
            degenerate: DegenerateRemap::Pe,
            merge_below: 0.5,
            max_dx_merge: 0.01,
            protect_outer: 1,
            protect_inner: 2,
            max_rel_delta_ie: 0.0,
            max_allowed_nz: 8000,
            p_weight: 40.0,
            t_weight: 110.0,
            xa: vec![XaFunction {
                species: "he4".to_owned(),
                weight: 30.0,
                param: 1e-2,
            }],
            min_dq_for_xa: 1e-6,
            mesa_min_dq_for_xa: 1e-14,
            mesa_min_dq_for_xa_active: false,
            max_delta_x_for_merge: 0.1,
            min_dlnr: 1e-9,
            merge_if_dlnr_too_small: false,
            no_split_thin: false,
            energy_tol: 1e-13,
            eps_min_log10: -2.0,
            burn_full_off: 1.0,
            burn_full_on: 4.0,
            burn_extra: 0.25,
            burn: None,
            logx: Vec::new(),
            max_surface_cell_dq: None,
            min_surface_cell_dq: None,
            max_num_merge_surface_cells: 2,
            max_center_cell_dq: None,
            high_t: None,
            conv_bdy: None,
        }
    }
}

/// What happens to old cells in a remesh, surface first.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum CellOp {
    /// Old cell `k` copied unchanged.
    Keep(usize),
    /// Old cell `k` split into `n` equal cells.
    Split(usize, usize),
    /// Old cells `k..k + n` merged into one.
    Merge(usize, usize),
    /// Old cells `k..k + m` re-cut by exact mass overlap onto `n` new cells
    /// whose masses are stored in `StarMesh::rezone_dm` in order.
    Rezone(usize, usize, usize),
}

/// Counts of the last plan, for diagnostics.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct RemeshStats {
    /// Remeshes made.
    pub remeshes: u64,
    /// Cells split, in total.
    pub splits: u64,
    /// Merges made, in total.
    pub merges: u64,
    /// Splits (or cancelled merges) the ratio rule wanted and refused, in
    /// total ([`MeshControls::ratio_splits`]): the cell below MESA's lower
    /// bound.
    pub ratio_refused: u64,
    /// Plans of MESA's planner that cut a cell into unequal parts, made
    /// equal ([`StarMesh::mesa_planner`]).
    pub mesa_unequal_splits: u64,
}

/// The faces MESA's planner reads, `[convective, gradr > grada]` per face,
/// held by the star between runs as MESA holds `s% mixing_type` across
/// its relaxes (`#2225`): a run given one reads the faces the last run
/// wrote at its first plan, where a fresh run has none. Two handles are
/// equal when they share the same table.
#[derive(Debug, Clone, Default)]
pub struct MesaFaces(pub Arc<Mutex<Vec<[bool; 2]>>>);

impl PartialEq for MesaFaces {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

/// The mixed faces of the last step, held across mid-run engine rebuilds
/// alongside [`MesaFaces`] (`adjust_xyz.f90:73-243`). Two handles are equal
/// when they share the same table.
#[derive(Debug, Clone, Default)]
pub struct MixedFaces(pub Arc<Mutex<Vec<bool>>>);

impl PartialEq for MixedFaces {
    fn eq(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}

impl std::fmt::Debug for StarMesh {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("StarMesh")
            .field("enabled", &self.enabled)
            .field("other_mesh_functions", &self.other_mesh_functions.is_some())
            .finish_non_exhaustive()
    }
}

/// The star's mesh: remeshing by MESA's mesh functions, and winds through
/// [`WindMesh`].
#[derive(Clone)]
#[allow(clippy::struct_excessive_bools)] // lab probe switches
pub struct StarMesh {
    /// Mass change (winds).
    pub wind: WindMesh,
    /// Controls.
    pub controls: MeshControls,
    /// Remeshing on (`false`: a fixed mesh, exactly [`WindMesh`]).
    pub enabled: bool,
    /// The case's `other_alpha_mlt` slot, formed again after each mass
    /// change ([`crate::alpha_mlt`], `#2225`); `None` without a rule.
    pub alpha_slot: Option<crate::alpha_mlt::AlphaSlot>,
    /// Optional `other_mesh_delta_coeff_factor` callback applied to
    /// `delta_max` during remesh planning.
    pub other_mesh_factor: Option<crate::hooks::OtherMeshDeltaFactorSlot>,
    /// Optional `other_mesh_functions` callback and its `[gradr, grada]` slot.
    pub other_mesh_functions: Option<crate::hooks::OtherMeshRule>,
    /// Per-face `[gradr, grada]` written by mixing for `other_mesh_functions`.
    pub mesh_grads: Option<Arc<Mutex<Vec<[f64; 2]>>>>,
    /// The case's `other_cgrav` ([`crate::cgrav`]): the potential-energy
    /// balance of a remesh reads its held profile by cell index, as MESA
    /// reads `cgrav(k)` before and after the remesh (`adjust_mesh.f90:129`,
    /// `mesh_adjust.f90:1465`); `None`: [`crate::consts::G`].
    pub cgrav: Option<crate::cgrav::Cgrav>,
    /// Rotation: `j_rot` through each try's mass change and the mixing's
    /// factors recorded before it ([`crate::rotation::MeshRotation`],
    /// `#2225`); `None`: off, and a state that carries `j_rot` is refused.
    pub rotation: Option<crate::rotation::MeshRotation>,
    eos: Option<Arc<OracleEos>>,
    net: Arc<StarNetwork>,
    net_out: NetOut,
    hints: WarmStart,
    ops: Vec<CellOp>,
    /// New cell masses (g) for each `CellOp::Rezone` in `ops`, in order.
    rezone_dm: Vec<Vec<f64>>,
    old_dm: Vec<f64>,
    old_e: Vec<f64>,
    old_state: Option<State>,
    /// The energy solve's change of `ln T` per new cell in the last remap
    /// (solved minus reconstructed; zero outside the solved groups),
    /// applied to carried vectors so that they agree with the remapped
    /// state ([`Mesh::remap_vector`], `#2222`).
    last_ln_t_shift: Vec<f64>,
    last_degen_splits: Option<Vec<bool>>,
    /// Totals since the start.
    pub stats: RemeshStats,
    /// Count of remeshes, shared with the components that keep per-cell
    /// memory between steps ([`crate::compose::Composer::mesh_generation`]).
    pub generation: Arc<AtomicU64>,
    /// Counts of energy-solve groups accepted at the resolution limit.
    pub safeguards: crate::safeguards::Safeguards,
    /// Which faces mixed in the last step, shared by the mixing (lab).
    pub mixed_faces: Option<Arc<Mutex<Vec<bool>>>>,
    /// The convective boundaries of the last step's mixing, shared by the
    /// mixing, for [`MeshControls::conv_bdy`] (`#2225`).
    pub conv_bdys: Option<SharedBoundaries>,
    /// MESA's merge decision on this plan's targets and splits (lab,
    /// `#2225`; [`crate::mesa_plan::Merges`]): whether a kept cell merges
    /// with the cells below it is decided as MESA's planner decides it
    /// (`pick1_dq` on the smoothed mesh functions, the cut to whole cells
    /// within `max_dq`, the 0.9 cut above 1.5 cells, `max_num_merge_cells`
    /// and the merge block of `mesh_plan.f90:785-797`), instead of the
    /// targets' `merge_below` rule. MESA's step reads the centres of the
    /// cells below, so a small pair followed by a large cell does not
    /// merge. Needs [`StarMesh::mesa_faces`].
    pub mesa_merge: bool,
    /// Remesh at the first plan only, then keep that mesh (lab: fixed
    /// meshes that are not nested in each other).
    pub once: bool,
    /// Plan nothing at the next plan, then plan as usual: the first step
    /// of a run from a saved or new model, which MESA does not remesh
    /// (`star/private/evolve.f90:1883`, `doing_first_model_of_run`).
    pub skip_first_plan: bool,
    /// Shared upper bound (exclusive) of `model_number` for holding the mesh
    /// after a retry (`restore_mesh_on_retry` +
    /// `num_steps_to_hold_mesh_after_retry`, `evolve.f90:1971-1972`).
    pub hold_until_model: Option<Arc<AtomicU64>>,
    /// When set, skip planning without consuming `skip_first_plan` (used
    /// on retries inside `step_with_adjust_try`, matching MESA
    /// `evolve.f90:376, 2176-2260`, which calls `do_mesh` on `first_try`
    /// only).
    pub hold_plan: Arc<std::sync::atomic::AtomicBool>,
    /// When `Some`, relax-only rule deferring a remesh while
    /// `|dE_grav| > |L_surf * dt|` and incrementing the shared counter.
    pub defer_large_grav_during_relax: Option<Arc<AtomicU64>>,
    /// Overrides `defer_large_grav_during_relax` for the single end-of-relax
    /// remesh pass.
    pub force_final_remesh: Arc<std::sync::atomic::AtomicBool>,
    /// True iff the most recent `remap` deferred instead of remeshing.
    last_remap_deferred: bool,
    /// Microphysics of the state the next plan sees, if a driver already
    /// has them (the history row's, [`crate::rowmicro`], `#2225`). Taken
    /// by the plan; a cell whose `ln rho`, `ln T` or composition differ in
    /// any bit from the state's is evaluated as without them.
    pub plan_inputs: Arc<Mutex<Option<PlanInputs>>>,
    /// What the last remap did, for a driver's balance of the remap
    /// ([`RemapRecord`]); written by each remap, taken by the driver.
    pub remap_record: Arc<Mutex<Option<RemapRecord>>>,
    /// `tau_factor * tau_base`, the optical depth of the surface face
    /// (`star_utils.f90:882`), for `split_merge_amr_logtau_zoning`.
    pub amr_tau_surf: f64,
    /// Count of remesh plans that ran without an attached `mixed_faces` or
    /// `mesa_faces` map (`Ok(None)`), e.g. right after a state edit cleared
    /// the caches and before the next solve repopulated them.
    pub plans_without_face_maps: Arc<AtomicU64>,
    /// The split and merge temperature solves accepted at their rounding
    /// floor since the driver last took them ([`AmrStalls`]).
    pub amr_stalls: Arc<Mutex<AmrStalls>>,
    /// The cell masses and specific energies of the state the last remap
    /// started from ([`OldEnergy`]), for the structure's BDF2 history
    /// ([`crate::physics::TimeScheme::Bdf2`]); written by each remap and
    /// read, not taken.
    pub old_energy: Arc<Mutex<Option<OldEnergy>>>,
    /// Lab fault injection: added to `ln T` of the first cell of the
    /// heaviest split or merged group after the energy solve (`0`,
    /// none, by default), so tests can show that the balance of the remap
    /// catches it.
    pub merged_ln_t_fault: f64,
    /// Plan by MESA's planner ([`crate::mesa_plan`], lab, `#2225`):
    /// `pick_new_points` on the mesh functions smoothed in cell index, in
    /// place of the per-cell targets; `false` by default. Needs
    /// [`StarMesh::mesa_faces`].
    pub mesa_planner: bool,
    /// Plan by smooth segment re-cutting (`STAR_MESH_PLANNER=smooth`):
    /// contiguous unpinned dirty clusters are re-cut via cumulative target
    /// integral `I(s) = ∫ dm / t(s)` into `n = round(I(M))` cells with exact
    /// overlap conservation; `false` by default.
    ///
    /// Note on `delta` scaling: MESA's `mesh_delta_coeff` bounds the *max*
    /// change across a cell, whereas `n = round(I(M))` creates cells of that
    /// size on *average*; scaling `delta` by `0.72` (measured on a single
    /// main-sequence calibration model, not a per-case adjustment) matches
    /// MESA's realized cell counts. This field leaves `targets()` unscaled;
    /// callers pass any scaling explicitly (e.g. via `STAR_MESH_DELTA`).
    pub smooth_planner: bool,
    /// Multiplicative target-size scale applied by `smooth_planner`
    /// (`STAR_MESH_SMOOTH_SCALE`); `1.0` by default (unscaled).
    ///
    /// Derived on a single main-sequence calibration model (not a per-case
    /// adjustment): MESA's `mesh_delta_coeff` bounds the *max* change across a
    /// cell, whereas `n = round(I(M))` creates cells of that size on *average*.
    /// Passing `0.72` matches MESA's realized cell counts across stars.
    pub smooth_delta_scale: f64,
    /// Optional upward target-ratio cap inside unpinned smooth-planner
    /// segments (`STAR_MESH_SMOOTH_CAP`); `None` (default) uses `targets()`
    /// verbatim.
    pub smooth_target_ratio_cap: Option<f64>,
    /// The last step's faces as MESA's planner reads them, written by the
    /// mixing: `[convective, gradr > grada]` per face (`nz`, face `k` the
    /// top of cell `k`).
    pub mesa_faces: Option<Arc<Mutex<Vec<[bool; 2]>>>>,
    /// Lab fault injection: every cell's `e` in the plan (the energy target
    /// of split and merged cells) times `1 + plan_e_fault` (`0`, none, by
    /// default), so tests can show that the balance of the remap catches
    /// a wrong target.
    pub plan_e_fault: f64,
    /// Cells of the plans' inputs taken from [`StarMesh::plan_inputs`],
    /// and cells evaluated.
    pub plan_cells: (u64, u64),
    /// `ln P` and `eps_nuc` of the last structure iterate, with their
    /// partials and the inputs they belong to, written by the structure
    /// after every network evaluation
    /// ([`crate::physics::StarStructure::plan_iterate`], `#2225`) and
    /// taken when a step is accepted ([`StarMesh::held`]).
    pub iterate: Arc<Mutex<Option<IterateRaw>>>,
    /// The mesh functions of the accepted state: the last iterate's `ln P`
    /// and `eps_nuc`, carried to the accepted `ln rho` and `ln T` to first
    /// order with their own partials (`#2225`). When it fits the state the
    /// plan takes them, and evaluates the EOS only for the energy of the
    /// cells it splits or merges; otherwise it evaluates every cell
    /// ([`StarMesh::plan_inputs`]). Part of the mesh's snapshot, so a
    /// restored run plans the same.
    held: Option<IterateValues>,
    /// The convective boundaries of the accepted step's mixing, taken from
    /// [`StarMesh::conv_bdys`] when the step is accepted, for the next
    /// plan's `convective_bdy` function. Part of the mesh's snapshot when
    /// that function is on, so a restored run plans the same.
    accepted_bdys: Option<StepBoundaries>,
    /// The accepted step's [`StarMesh::mesa_faces`], copied in
    /// [`StarMesh::on_accept`] and restored in place on `on_reject` and
    /// `snapshot`/`restore` (matching MESA `26.04.1`
    /// `star/private/evolve.f90`: `prepare_to_redo:2148-2173`,
    /// `prepare_to_retry:2176-2211`, `do_step_part1:401-414`, which set
    /// `need_to_setvars = .true.`, call `set_current_to_old`, and never
    /// carry a refused try's faces forward).
    accepted_mesa_faces: Option<Vec<[bool; 2]>>,
    /// The accepted step's [`StarMesh::mixed_faces`], copied in
    /// [`StarMesh::on_accept`] and restored in place on `on_reject` and
    /// `snapshot`/`restore` (same MESA `evolve.f90` invariant).
    accepted_mixed: Option<Vec<bool>>,
    /// Hydrodynamic split-merge AMR controls (`use_split_merge_amr`, off by
    /// default).
    pub amr: crate::amr::AmrControls,
    /// Staged AMR state produced by [`StarMesh::amr_plan`] for the matching
    /// [`Mesh::remap`] call.
    amr_pending: Option<(crate::amr::AmrState, crate::amr::AmrStats)>,
}

/// The structure's last iterate as it evaluated it (`#2225`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IterateRaw {
    /// `ln P` per cell (P in dyn cm^-2) with its partials in `ln rho` and
    /// `ln T`, as the structure's microphysics held it.
    pub ln_p: Field,
    /// `ln rho` and `ln T` each cell's `ln P` belongs to (a cell kept by
    /// the microphysics cache holds values of earlier inputs).
    pub ln_p_at: Vec<[f64; 2]>,
    /// Nuclear heating per cell (erg g^-1 s^-1) with its partials.
    pub eps_nuc: Field,
    /// `ln rho` and `ln T` of the iterate (the network's inputs).
    pub eps_at: Vec<[f64; 2]>,
    /// MESA's burning categories of the iterate (erg g^-1 s^-1,
    /// [`NUM_EPS_CATEGORIES`] per cell, cell-major), without partials;
    /// empty unless the plan uses MESA's burning factors
    /// ([`MeshControls::burn`]).
    pub eps_cats: Vec<f64>,
}

/// The mesh functions the plan reads (`#2225`), per cell.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct IterateValues {
    /// `ln P` (P in dyn cm^-2).
    pub ln_p: Vec<f64>,
    /// Nuclear heating (erg g^-1 s^-1).
    pub eps_nuc: Vec<f64>,
    /// MESA's burning categories (erg g^-1 s^-1,
    /// [`NUM_EPS_CATEGORIES`] per cell), each cell's scaled by its carried
    /// over its iterate `eps_nuc`; empty without [`MeshControls::burn`].
    pub cats: Vec<f64>,
}

impl IterateRaw {
    /// The values carried to `state`'s `ln rho` and `ln T` to first order;
    /// `None` when the cell count differs.
    fn at(&self, state: &State) -> Option<IterateValues> {
        let nz = state.n_zones();
        let fits = |f: &Field, at: &[[f64; 2]]| {
            f.val.len() == nz
                && f.d_ln_rho.len() == nz
                && f.d_ln_t.len() == nz
                && at.len() == nz
        };
        if !fits(&self.ln_p, &self.ln_p_at)
            || !fits(&self.eps_nuc, &self.eps_at)
        {
            return None;
        }
        let carry = |f: &Field, at: &[[f64; 2]]| -> Vec<f64> {
            (0..nz)
                .map(|k| {
                    f.val[k]
                        + f.d_ln_rho[k] * (state.ln_rho[k] - at[k][0])
                        + f.d_ln_t[k] * (state.ln_t[k] - at[k][1])
                })
                .collect()
        };
        let eps_nuc = carry(&self.eps_nuc, &self.eps_at);
        // The categories have no partials: each cell's are scaled by the
        // ratio of its carried to its iterate eps_nuc, which keeps their
        // order within the cell (the largest-category test) and follows
        // the carried total across cells.
        let w = NUM_EPS_CATEGORIES;
        let cats = if self.eps_cats.len() == w * nz {
            let mut c = self.eps_cats.clone();
            for (k, row) in c.chunks_exact_mut(w).enumerate() {
                let raw = self.eps_nuc.val[k];
                let f = eps_nuc[k] / raw;
                if raw != 0.0 && f.is_finite() {
                    for x in row.iter_mut() {
                        *x *= f;
                    }
                }
            }
            c
        } else {
            Vec::new()
        };
        Some(IterateValues {
            ln_p: carry(&self.ln_p, &self.ln_p_at),
            eps_nuc,
            cats,
        })
    }
}

/// The state a remap started from, as the structure's BDF2 history needs
/// it (`#2225`).
#[derive(Debug, Clone, Default)]
pub struct OldEnergy {
    /// Cell masses (g), surface first.
    pub dm: Vec<f64>,
    /// Specific energy per cell (erg g^-1) of the cells the remap split
    /// or merged (the plan's `old_e`); `NaN` in kept cells.
    pub e: Vec<f64>,
    /// For each new cell, the old cell it keeps bit for bit (`None` for
    /// split and merged cells): a kept cell's energy is the new state's.
    pub moved: Vec<Option<usize>>,
}

/// What a remap did (`#2225`): enough, with the old and the remapped
/// state, to balance energy, mass and species over the cells it changed.
#[derive(Debug, Clone, Default)]
pub struct RemapRecord {
    /// Specific internal energy of each old cell as the plan took it
    /// (erg g^-1).
    pub old_e: Vec<f64>,
    /// For each new cell, the old cell it copies bit for bit (`None` for
    /// split and merged cells).
    pub moved: Vec<Option<usize>>,
    /// The potential-energy correction added to the energy targets,
    /// `sum dm delta_e` (erg, [`MeshControls::max_rel_delta_ie`]).
    pub pe_shift: f64,
    /// New cells whose correction the cap limited.
    pub pe_clamped: usize,
    /// New cells the degenerate rule ([`MeshControls::degenerate`]) took
    /// out of the potential-energy term (`Pe`) or the energy solve
    /// (`Mesa`).
    pub degenerate_cells: usize,
    /// Per-face `cgrav` of the pre-remap state (empty without `other_cgrav`).
    pub cgrav_old: Vec<f64>,
    /// Per-face `cgrav` mapped onto the remapped state (empty without
    /// `other_cgrav`).
    pub cgrav_new: Vec<f64>,
}

/// The plan's microphysics of a state, per cell (surface first).
#[derive(Debug, Clone, Default)]
pub struct PlanInputs {
    /// The inputs they belong to: `ln rho`, `ln T` and composition.
    pub ln_rho: Vec<f64>,
    /// See [`PlanInputs::ln_rho`].
    pub ln_t: Vec<f64>,
    /// See [`PlanInputs::ln_rho`].
    pub x: SpeciesMajor,
    /// `ln P` (P in dyn cm^-2).
    pub ln_p: Vec<f64>,
    /// Specific internal energy (erg g^-1).
    pub e: Vec<f64>,
    /// Nuclear heating (erg g^-1 s^-1).
    pub eps_nuc: Vec<f64>,
    /// Nuclear heating by reaction category (erg g^-1 s^-1),
    /// [`NUM_EPS_CATEGORIES`] per cell, zone-major; read only with
    /// [`MeshControls::burn`] (empty: evaluated by the plan).
    pub eps_cats: Vec<f64>,
    /// Opacity (cm^2 g^-1), for the optical depth of
    /// `split_merge_amr_logtau_zoning`.
    pub kap: Vec<f64>,
    /// Per cell, whether the values are an exact evaluation at the inputs
    /// (`false`: shifted or otherwise approximate, so the plan evaluates
    /// the cell itself, `#2225`).
    pub exact: Vec<bool>,
}

impl StarMesh {
    /// A remeshing mesh with its own EOS (a new side table for the same
    /// species as `eos`), built only when `enabled`.
    #[must_use]
    pub fn new(
        wind: WindMesh,
        eos: &OracleEos,
        net: Arc<StarNetwork>,
        enabled: bool,
    ) -> Self {
        Self {
            wind,
            controls: MeshControls::default(),
            enabled,
            alpha_slot: None,
            other_mesh_factor: None,
            other_mesh_functions: None,
            mesh_grads: None,
            cgrav: None,
            rotation: None,
            eos: enabled.then(|| {
                Arc::new(
                    OracleEos::new(eos.chem_id().to_vec())
                        .with_eos_config(*eos.eos_config()),
                )
            }),
            net,
            net_out: NetOut::default(),
            hints: WarmStart::default(),
            ops: Vec::new(),
            rezone_dm: Vec::new(),
            old_dm: Vec::new(),
            old_e: Vec::new(),
            old_state: None,
            last_ln_t_shift: Vec::new(),
            last_degen_splits: None,
            stats: RemeshStats::default(),
            generation: Arc::new(AtomicU64::new(0)),
            safeguards: crate::safeguards::Safeguards::default(),
            mixed_faces: None,
            conv_bdys: None,
            mesa_merge: false,
            once: false,
            skip_first_plan: false,
            hold_until_model: None,
            hold_plan: Arc::new(std::sync::atomic::AtomicBool::new(false)),
            defer_large_grav_during_relax: None,
            force_final_remesh: Arc::new(std::sync::atomic::AtomicBool::new(
                false,
            )),
            last_remap_deferred: false,
            plans_without_face_maps: Arc::new(AtomicU64::new(0)),
            plan_inputs: Arc::new(Mutex::new(None)),
            remap_record: Arc::new(Mutex::new(None)),
            amr_stalls: Arc::default(),
            amr_tau_surf: 2.0 / 3.0,
            old_energy: Arc::new(Mutex::new(None)),
            merged_ln_t_fault: 0.0,
            mesa_planner: false,
            smooth_planner: false,
            smooth_delta_scale: 1.0,
            smooth_target_ratio_cap: None,
            mesa_faces: None,
            plan_e_fault: 0.0,
            plan_cells: (0, 0),
            iterate: Arc::new(Mutex::new(None)),
            held: None,
            accepted_bdys: None,
            accepted_mesa_faces: None,
            accepted_mixed: None,
            amr: crate::amr::AmrControls::default(),
            amr_pending: None,
        }
    }

    fn eos_batch(
        &self,
        key: BatchKey,
        b: &ThermoBatch,
    ) -> Result<EosOut, EngineError> {
        let eos = self
            .eos
            .as_deref()
            .ok_or_else(|| err("remeshing is off".into()))?;
        let mut out = EosOut::default();
        let mut w = CostCounters::default();
        Provider::<Exact>::eval_batch(eos, key, b, &mut out, &mut (), &mut w)
            .map_err(|e| err(format!("EOS: {e}")))?;
        Ok(out)
    }

    /// Largest change of the mesh functions per cell, before
    /// `delta_coeff`: one, reduced towards `burn_extra` where the burning
    /// rate is steep in pressure, then smoothed three times, after
    /// `adjust_mesh_support.f90:86-216` (`set_delta_gval_max`) with the pp
    /// and CNO categories. Here the total `eps_nuc` stands for the cell's
    /// dominant category, only the cell itself is lowered (MESA lowers its
    /// neighbours too) and MESA's default of three smoothing iterations is
    /// five passes, not three (approximations, listed by
    /// [`crate::missing`]). With [`MeshControls::burn`], MESA's rule
    /// ([`BurnFactors`]).
    fn apply_other_mesh_factor(
        &self,
        state: &State,
        ln_p: &[f64],
        eps: &[f64],
        cats: &[f64],
        mut delta: Vec<f64>,
    ) -> Result<Vec<f64>, EngineError> {
        let Some(slot) = &self.other_mesh_factor else {
            return Ok(delta);
        };
        delta =
            slot.apply(state, ln_p, eps, cats, &delta)
                .map_err(|message| EngineError::Component {
                    component: "star-mesh",
                    message,
                })?;
        Ok(delta)
    }

    fn eval_other_mesh_function(
        &self,
        state: &State,
    ) -> Result<Option<Vec<f64>>, EngineError> {
        let Some(rule) = &self.other_mesh_functions else {
            return Ok(None);
        };
        let nz = state.n_zones();
        let (gradr, grada) = if let Some(slot) = &self.mesh_grads {
            let g = slot
                .lock()
                .map_err(|_| err("mesh_grads lock poisoned".to_owned()))?;
            if g.is_empty() {
                // Before the first mixing pass (step 0 remesh), `gradr`/`grada`
                // have not been snapshotted yet.
                return Ok(None);
            }
            if g.len() != nz {
                return Err(err(format!(
                    "other_mesh_functions: mesh_grads has {} entries for {nz} zones",
                    g.len()
                )));
            }
            let gr: Vec<f64> = g.iter().map(|p| p[0]).collect();
            let ga: Vec<f64> = g.iter().map(|p| p[1]).collect();
            (gr, ga)
        } else {
            return Err(err(
                "other_mesh_functions: mesh_grads slot unset".to_owned()
            ));
        };
        let mut buf = vec![0.0; nz];
        let view = crate::hooks::OtherMeshView {
            state,
            species: &self.net.species,
            gradr: &gradr,
            grada: &grada,
        };
        rule(&view, &mut buf).map_err(|m| EngineError::Component {
            component: "star-mesh",
            message: m,
        })?;
        Ok(Some(buf))
    }

    fn delta_max(
        &self,
        state: &State,
        ln_p: &[f64],
        eps: &[f64],
        cats: &[f64],
    ) -> Vec<f64> {
        let c = &self.controls;
        if c.burn.is_some() || !c.logx.is_empty() {
            return burn_and_logx_factors(
                c.burn.as_ref(),
                &c.logx,
                &self.net.species,
                &state.x,
                ln_p,
                cats,
            );
        }
        let nz = ln_p.len();
        let ln10 = crate::consts::LN10;
        let mut d = vec![1.0_f64; nz];
        let eps_min = Exact::pow(10.0, c.eps_min_log10);
        if eps.iter().copied().fold(0.0, f64::max) >= eps_min {
            for k in 1..nz {
                let (e, em1) = (eps[k], eps[k - 1]);
                if e < eps_min || em1 < eps_min {
                    continue;
                }
                let dlogp = (ln_p[k] - ln_p[k - 1]) / ln10;
                if dlogp.abs() < 1e-50 {
                    continue;
                }
                let ratio = (Exact::log10(e / em1)).abs() / dlogp;
                if ratio <= c.burn_full_off {
                    continue;
                }
                let extra = if ratio >= c.burn_full_on {
                    c.burn_extra
                } else {
                    1.0 - (1.0 - c.burn_extra) * (ratio - c.burn_full_off)
                        / (c.burn_full_on - c.burn_full_off)
                };
                d[k] = d[k].min(extra);
            }
        }
        if nz >= 3 {
            let smooth = |src: &[f64], dst: &mut [f64]| {
                dst[0] = (2.0 * src[0] + src[1]) / 3.0;
                for k in 1..nz - 1 {
                    dst[k] = (src[k - 1] + src[k] + src[k + 1]) / 3.0;
                }
                dst[nz - 1] = (2.0 * src[nz - 1] + src[nz - 2]) / 3.0;
            };
            let mut src = d.clone();
            smooth(&src, &mut d);
            smooth(&d, &mut src);
            smooth(&src, &mut d);
        }
        d
    }

    /// The `convective_bdy` mesh function of `state` ([`conv_bdy_values`]
    /// with the boundaries' own flags), from the boundaries of the last
    /// accepted step's mixing ([`StarMesh::accepted_bdys`]); `None` when
    /// the function is off, and before the engine's first accepted step
    /// (no mixing has located boundaries yet; a restore carries them).
    ///
    /// # Errors
    /// When the function is on without the mixing's slot, or the recorded
    /// boundaries belong to a mesh of another cell count.
    fn conv_bdy_function(
        &self,
        state: &State,
    ) -> Result<Option<Vec<f64>>, EngineError> {
        let Some(f) = self.controls.conv_bdy else {
            return Ok(None);
        };
        let err = |message: String| EngineError::Component {
            component: NAME,
            message,
        };
        if self.conv_bdys.is_none() {
            return Err(err(
                "the convective_bdy mesh function needs the mixing's boundaries (conv_bdys unset)".into(),
            ));
        }
        let Some(b) = &self.accepted_bdys else {
            return Ok(None);
        };
        let nz = state.n_zones();
        if b.nz != nz {
            return Err(err(format!(
                "convective boundaries recorded for {} cells, the state has {nz}",
                b.nz
            )));
        }
        let xm = face_masses(&state.dm)[0];
        let dq: Vec<f64> = state.dm.iter().map(|m| m / xm).collect();
        conv_bdy_values(&f, b.dt, &dq, &b.loc, &b.top, NeighbourFlag::Own)
            .map(Some)
            .map_err(err)
    }

    /// Target cell masses (g) of `state` from its pressure `ln_p` and
    /// burning rate `eps` (erg g^-1 s^-1). Each mesh function is limited
    /// separately, as MESA picks each cell as the smallest over the
    /// functions (`mesh_plan.f90:pick_next_dq`).
    /// Initializes [`Self::accepted_mesa_faces`] from a pre-populated shared
    /// [`Self::mesa_faces`] buffer when an engine is rebuilt mid-run
    /// (`run.rs:5461, 6759, 6821`).
    pub fn init_accepted_mesa_faces(&mut self) {
        if let Some(mf) = &self.mesa_faces {
            self.accepted_mesa_faces =
                mf.lock().ok().filter(|g| !g.is_empty()).map(|g| g.clone());
        }
    }

    /// Initializes [`Self::accepted_mixed`] from a pre-populated shared
    /// [`Self::mixed_faces`] buffer when an engine is rebuilt mid-run
    /// (`run.rs:5461, 6759, 6821`).
    pub fn init_accepted_mixed_faces(&mut self) {
        if let Some(mx) = &self.mixed_faces {
            self.accepted_mixed =
                mx.lock().ok().filter(|g| !g.is_empty()).map(|g| g.clone());
        }
    }

    fn targets(
        &self,
        state: &State,
        ln_p: &[f64],
        eps: &[f64],
        cats: &[f64],
    ) -> Result<Vec<f64>, EngineError> {
        let c = &self.controls;
        let nz = state.n_zones();
        let ln10 = crate::consts::LN10;
        let mut funcs: Vec<Vec<f64>> = vec![
            (0..nz).map(|k| c.p_weight * ln_p[k] / ln10).collect(),
            (0..nz).map(|k| c.t_weight * state.ln_t[k] / ln10).collect(),
        ];
        if let Some(v) =
            crate::rotation_mesh::omega_function(state, self.rotation.as_ref())
                .map_err(err)?
        {
            funcs.push(v);
        }
        // The composition functions follow; MESA floors their targets
        // (`is_xa_function`, `mesh_plan.f90:643-649`).
        if let Some(v) = self.conv_bdy_function(state)? {
            funcs.push(v);
        }
        if let Some(v) = self.eval_other_mesh_function(state)? {
            funcs.push(v);
        }
        let first_xa = funcs.len();
        funcs.extend(xa_function_values::<Exact>(
            &c.xa,
            &self.net.species,
            state,
        ));
        let delta = self.apply_other_mesh_factor(
            state,
            ln_p,
            eps,
            cats,
            self.delta_max(state, ln_p, eps, cats),
        )?;
        // Compute exact cell-centre mass separations directly from `state.dm`
        // rather than subtracting cumulative `mf` values counted from the
        // centre, which cancels to zero when a cell drops below `f64::EPSILON`
        // of the star (turning `slope` into `+inf` and `t[k]` into `0.0`).
        let mf = face_masses(&state.dm);
        let mass = mf[0];
        // MESA's cap scales with mesh_delta_coeff (adjust_mesh.f90:280);
        // the steps of the mesh functions with the coefficient blended at
        // high central temperature (adjust_mesh.f90:143-152, 274).
        let cap = c.max_dq * c.delta_coeff * mass;
        let floor = c.min_dq * mass;
        let gval_coeff = c.gval_delta_coeff(state.ln_t[nz - 1]);
        enum XaFloor {
            Uniform(f64),
            ByGrad(Vec<bool>),
        }
        let use_non_conv_xa = c.uses_non_convective_xa_floor();
        let xa_floor = if !use_non_conv_xa {
            XaFloor::Uniform(c.min_dq_for_xa)
        } else if c.min_dq_for_xa <= 0.0 {
            // `min_dq_for_xa_convective <= 0`: all cells use `min_dq_for_xa`
            // (`mesh_plan.f90:644-649`).
            XaFloor::Uniform(c.mesa_min_dq_for_xa)
        } else {
            XaFloor::ByGrad(self.mesa_gradr_above_grada(nz)?)
        };
        let mut t: Vec<f64> = (0..nz)
            .map(|k| {
                let (a, b) = (k.saturating_sub(1), (k + 1).min(nz - 1));
                let dmc = if a == b {
                    0.0
                } else {
                    0.5 * state.dm[a]
                        + state.dm[a + 1..b].iter().sum::<f64>()
                        + 0.5 * state.dm[b]
                };
                let dk = delta[k] * gval_coeff;
                let xa_floor_dq = match &xa_floor {
                    XaFloor::Uniform(dq) => *dq,
                    XaFloor::ByGrad(g) if g[k] => c.min_dq_for_xa,
                    XaFloor::ByGrad(_) => c.mesa_min_dq_for_xa,
                };
                let mut tk = cap;
                if dmc > 0.0 {
                    for (i, g) in funcs.iter().enumerate() {
                        let slope = ((g[a] - g[b]) / dmc).abs();
                        if slope > 0.0 {
                            let mut ti = dk / slope;
                            if i >= first_xa {
                                ti = ti.max(xa_floor_dq * mass);
                            }
                            tk = tk.min(ti.max(floor));
                        }
                    }
                }
                tk.max(floor)
            })
            .collect();
        if c.boundary_dq > 0.0 {
            if let Some(f) = self.mixed(nz)? {
                let cap = c.boundary_dq * mass;
                let w = c.boundary_width * cap;
                // Face k is the top of cell k, at mf[k] from the centre;
                // the flag changes across cell k when faces k and k + 1
                // differ.
                let zones: Vec<(f64, f64)> = (1..nz - 1)
                    .filter(|&k| f[k] != f[k + 1])
                    .map(|k| (mf[k] - w, mf[k] + w))
                    .collect();
                for k in 0..nz {
                    let (lo, hi) = (mf[k] - state.dm[k], mf[k]);
                    if zones.iter().any(|&(a, b)| lo < b && hi > a) {
                        t[k] = t[k].min(cap);
                    }
                }
            }
        }
        // MESA's limits on the outermost and innermost cells, before the
        // ratio limit spreads them inwards and outwards.
        if let Some(q) = c.max_surface_cell_dq {
            t[0] = t[0].min(q * c.delta_coeff * mass);
        }
        if let Some(q) = c.max_center_cell_dq {
            let cntr = (q * c.delta_coeff * mass)
                .max(1e-20 * mass)
                .max(0.75 * state.dm[nz - 1]);
            t[nz - 1] = t[nz - 1].min(cntr);
        }
        // Floor before the ratio sweep so no single tiny/zero limit can
        // propagate `0.0` across the whole star.
        for tk in &mut t {
            *tk = tk.max(floor);
        }
        for k in 1..nz {
            t[k] = t[k].min(c.max_ratio * t[k - 1]);
        }
        for k in (0..nz - 1).rev() {
            t[k] = t[k].min(c.max_ratio * t[k + 1]);
        }
        // Unlike MESA's planner, which lays a new grid along the old profile
        // (`pick_new_points`), this plan splits cells in place, and a split
        // gives both children the parent's values. Until a solve moves them,
        // the profile is a staircase, and a cell next to a step keeps a
        // target proportional to its own mass: repeated remeshes without a
        // solve halve it without end (the toy star of the settling test in
        // `tests/remesh.rs`, down to the floor below). In runs every remesh
        // is followed by a solve: over a whole `7M_prems_to_AGB` and
        // `hot_cool_wind` run, cells split again within five remeshes of
        // their split were 0.28 % and 0.40 % of the zones per remesh, and
        // none of them still held a copied value (`#2225`).
        // MESA picks no new cell below `min_dq` of the star, whatever the
        // mesh functions ask (`pick_next_dq`, `mesh_plan.f90:1052, 1075`;
        // `min_dq` is not scaled by `mesh_delta_coeff`,
        // `adjust_mesh.f90:279`). Without the floor a target that shrinks
        // with its cell (the outermost one, whose function step stays as
        // the cell halves) would keep splitting it (`#2225`).
        for tk in &mut t {
            *tk = tk.max(floor);
        }
        Ok(t)
    }

    /// The cell operations of MESA's planner ([`crate::mesa_plan`]) on
    /// `state`: the mesh functions of [`StarMesh::targets`], smoothed in
    /// cell index as MESA smooths them, `delta_gval_max` from
    /// [`StarMesh::delta_max`] times the effective coefficient, and MESA's
    /// limits scaled by `mesh_delta_coeff` (`adjust_mesh.f90:277-285`),
    /// with the last step's faces of [`StarMesh::mesa_faces`]. A split
    /// into unequal parts is made equal and counted
    /// ([`RemeshStats::mesa_unequal_splits`]).
    ///
    /// # Errors
    ///
    /// No faces from the last step for this mesh, the planner failing
    /// where MESA's returns an error, or a plan that is not whole-cell
    /// merges and splits.
    fn mesa_ops(
        &mut self,
        state: &State,
        ln_p: &[f64],
        eps: &[f64],
        cats: &[f64],
    ) -> Result<Vec<CellOp>, EngineError> {
        use crate::mesa_plan::{fates, plan};
        let inp = self.mesa_input(state, ln_p, eps, cats)?;
        let p = plan(&inp).map_err(err)?;
        let (groups, equal) = fates(&inp.dq, &p).ok_or_else(|| {
            err("mesa_plan: a new cell straddles an old face".to_owned())
        })?;
        if !equal {
            self.stats.mesa_unequal_splits += 1;
        }
        Ok(groups
            .into_iter()
            .map(|(k, n, m)| match (n, m) {
                (1, 1) => CellOp::Keep(k),
                (n, 1) => CellOp::Split(k, n),
                (_, m) => CellOp::Merge(k, m),
            })
            .collect())
    }

    /// The input of MESA's planner on `state` ([`StarMesh::mesa_ops`]).
    ///
    /// # Errors
    ///
    /// No faces from the last step for this mesh.
    #[allow(clippy::too_many_lines)] // one field per MESA control
    fn mesa_input(
        &self,
        state: &State,
        ln_p: &[f64],
        eps: &[f64],
        cats: &[f64],
    ) -> Result<crate::mesa_plan::PlanInput, EngineError> {
        use crate::mesa_plan::{smooth_gvals, PlanInput};
        let c = &self.controls;
        let nz = state.n_zones();
        let ns = state.x.n_species();
        let ln10 = crate::consts::LN10;
        let faces = self
            .mesa_faces
            .as_ref()
            .and_then(|f| f.lock().ok().map(|g| g.clone()))
            .filter(|f| f.len() == nz)
            .ok_or_else(|| {
                err("mesa_plan: no faces of the last step for this mesh"
                    .to_owned())
            })?;
        let mut funcs: Vec<Vec<f64>> = vec![
            (0..nz).map(|k| c.p_weight * ln_p[k] / ln10).collect(),
            (0..nz).map(|k| c.t_weight * state.ln_t[k] / ln10).collect(),
        ];
        let mut is_log_t = vec![false, true];
        if let Some(v) =
            crate::rotation_mesh::omega_function(state, self.rotation.as_ref())
                .map_err(err)?
        {
            funcs.push(v);
            is_log_t.push(false);
        }
        if let Some(v) = self.conv_bdy_function(state)? {
            funcs.push(v);
            is_log_t.push(false);
        }
        if let Some(v) = self.eval_other_mesh_function(state)? {
            funcs.push(v);
            is_log_t.push(false);
        }
        let first_xa = funcs.len();
        funcs.extend(xa_function_values::<Exact>(
            &c.xa,
            &self.net.species,
            state,
        ));
        is_log_t.resize(funcs.len(), false);
        let coeff = c.gval_delta_coeff(state.ln_t[nz - 1]);
        let mass: f64 = state.dm.iter().sum();
        let dq: Vec<f64> = state.dm.iter().map(|d| d / mass).collect();
        let r: Vec<f64> = state.ln_r.iter().map(|l| Exact::exp(*l)).collect();
        let r_center = state.inner.r;
        // adjust_mesh.f90:231-236, mesh_plan.f90:511-516 (including the
        // innermost cell above `R_center > 0`).
        let do_not_split = (0..nz)
            .map(|k| cell_dlnr(state, k) < 2.0 * c.min_dlnr)
            .collect();
        let mut xa = Vec::with_capacity(nz * ns);
        for k in 0..nz {
            xa.extend((0..ns).map(|j| state.x.get(j, k)));
        }
        let inp = PlanInput {
            dq,
            is_xa: (0..funcs.len()).map(|i| i >= first_xa).collect(),
            gvals: funcs.iter().map(|g| smooth_gvals(g)).collect(),
            is_log_t,
            delta_gval_max: self
                .apply_other_mesh_factor(
                    state,
                    ln_p,
                    eps,
                    cats,
                    self.delta_max(state, ln_p, eps, cats),
                )?
                .iter()
                .map(|d| d * coeff)
                .collect(),
            do_not_split,
            xa,
            ns,
            convective: faces.iter().map(|f| f[0]).collect(),
            gradr_above_grada: faces.iter().map(|f| f[1]).collect(),
            min_dq_for_xa: c.mesa_min_dq_for_xa,
            min_dq_for_xa_convective: c.min_dq_for_xa,
            max_delta_x_for_merge: c.max_delta_x_for_merge,
            r,
            ln_r: state.ln_r.clone(),
            r_center,
            csound: vec![0.0; nz],
            min_dlnr: c.min_dlnr,
            min_dr_div_cs: -1.0,
            min_dr_div_drstar: -1.0,
            merge_if_dlnr_too_small: c.merge_if_dlnr_too_small,
            merge_if_dr_div_cs_too_small: true,
            merge_if_dr_div_drstar_too_small: true,
            min_dq: c.min_dq,
            min_dq_for_split: c.min_dq_for_split,
            min_dq_for_log_t: 1e-14,
            max_dq: c.max_dq * c.delta_coeff,
            max_ratio: c.max_ratio,
            max_center_cell_dq: c.max_center_cell_dq.unwrap_or(1e-7)
                * c.delta_coeff,
            max_surface_cell_dq: c.max_surface_cell_dq.unwrap_or(1e-12)
                * c.delta_coeff,
            min_surface_cell_dq: c.min_surface_cell_dq.unwrap_or(1e-99)
                * c.delta_coeff,
            max_num_subcells: c.max_subcells,
            max_num_merge_cells: 2,
            max_num_merge_surface_cells: c.max_num_merge_surface_cells.max(1),
            max_allowed_nz: c.max_allowed_nz,
        };
        Ok(inp)
    }

    /// The last step's mixed faces when they belong to the current mesh
    /// (`nz + 1` entries). Before any step is accepted an empty buffer
    /// yields `Ok(None)`; once a step has been accepted, a missing,
    /// poisoned, or wrong-length buffer returns an error.
    fn mixed(&self, nz: usize) -> Result<Option<Vec<bool>>, EngineError> {
        let Some(slot) = &self.mixed_faces else {
            if self.accepted_mixed.is_some() {
                return Err(err(
                    "mixed_faces unset after a step was accepted".to_owned()
                ));
            }
            return Ok(None);
        };
        let f = slot
            .lock()
            .map_err(|_| err("mixed_faces lock poisoned".to_owned()))?;
        if f.len() == nz + 1 {
            Ok(Some(f.clone()))
        } else if f.is_empty() && self.accepted_mixed.is_none() {
            Ok(None)
        } else {
            Err(err(format!(
                "mixed_faces has {} entries for {nz} zones (expected {})",
                f.len(),
                nz + 1
            )))
        }
    }

    /// The last step's convective face flags (`mesa_faces`, `nz` entries,
    /// column 0 = convective). Mirrors [`Self::mixed`]: before any step is
    /// accepted an empty buffer yields `Ok(None)`; once a step has been
    /// accepted, a missing, poisoned, or wrong-length buffer returns an error.
    fn mesa_conv(&self, nz: usize) -> Result<Option<Vec<bool>>, EngineError> {
        let Some(slot) = &self.mesa_faces else {
            if self.accepted_mesa_faces.is_some() {
                return Err(err(
                    "mesa_faces unset after a step was accepted".to_owned()
                ));
            }
            return Ok(None);
        };
        let f = slot
            .lock()
            .map_err(|_| err("mesa_faces lock poisoned".to_owned()))?;
        if f.len() == nz {
            Ok(Some(f.iter().map(|p| p[0]).collect()))
        } else if f.is_empty() && self.accepted_mesa_faces.is_none() {
            Ok(None)
        } else {
            Err(err(format!(
                "mesa_faces has {} entries for {nz} zones (expected {nz})",
                f.len()
            )))
        }
    }

    /// The `gradr > grada` face flags (`mesa_faces`, `nz` entries, column 1 =
    /// `gradr > grada`), matching MESA's `mesh_plan.f90:643-649`
    /// convective/non-convective selector for `min_dq_for_xa`.
    ///
    /// A missing, empty, poisoned, or wrong-length `mesa_faces` buffer is
    /// always an error — never silently treated as radiative (`false`).
    fn mesa_gradr_above_grada(
        &self,
        nz: usize,
    ) -> Result<Vec<bool>, EngineError> {
        let Some(slot) = &self.mesa_faces else {
            return Err(err(
                "mesa_faces unset when min_dq_for_xa requires gradr > grada"
                    .to_owned(),
            ));
        };
        let f = slot
            .lock()
            .map_err(|_| err("mesa_faces lock poisoned".to_owned()))?;
        if f.len() == nz {
            Ok(f.iter().map(|p| p[1]).collect())
        } else {
            Err(err(format!(
                "mesa_faces has {} entries for {nz} zones (expected {nz})",
                f.len()
            )))
        }
    }

    /// The cell operations of the target plan: splits by `split_above`,
    /// merges by `merge_below` or, with `merges`, by MESA's merge decision
    /// ([`StarMesh::mesa_merge`]).
    ///
    /// # Errors
    ///
    /// MESA's merge decision fails (`pick1_dq`), or the plan has more
    /// cells than [`MeshControls::max_allowed_nz`].
    fn plan_ops(
        &self,
        state: &State,
        t: &[f64],
        merges: Option<&crate::mesa_plan::Merges>,
    ) -> Result<Vec<CellOp>, EngineError> {
        let c = &self.controls;
        let nz = state.n_zones();
        // Cells planned so far, held to `max_allowed_nz` as each split is
        // planned (`mesh_plan.f90:405`).
        let mut planned = 0usize;
        let ns = state.x.n_species();
        let free = |k: usize| k >= c.protect_outer && k + c.protect_inner < nz;
        let may_merge = |k: usize, j: usize| {
            (0..ns).all(|s| {
                (state.x.get(s, k) - state.x.get(s, j)).abs() <= c.max_dx_merge
            })
        };
        // MESA's limits on the outermost and innermost cells act on those
        // cells themselves; MESA protects no cell. Its planner picks the
        // first new cell at most `max_surface_cell_dq` (`pick_next_dq`,
        // `mesh_plan.f90:633, 698-700`) and ends at the centre once what is
        // left is below `max_dq_cntr = max(1d-20, max_center_cell_dq,
        // 0.75 dq_old(nz))` (`:151, 891`), both limits times
        // `mesh_delta_coeff` (`adjust_mesh.f90:283`), as `t` has them. With
        // the split rule's margin (`split_above`) a centre target of `0.75
        // dq_old(nz)` could never split the cell, so an end cell with its
        // limit on splits in two whenever it is above its target at all
        // (`#2225`). The centre cell so halves per remesh where MESA's
        // shrinks to at most 0.75 of the old cell; both stop at the limit.
        // MESA splits the surface cell only while it is above
        // `max(max_surface_cell_dq, 2 min_dq, min_dq_for_split)`
        // (`mesh_plan.f90:160`), and splits no cell below
        // `max(min_dq_for_split, 2 min_dq)` (`okay_to_split1`, `:476`): no
        // end cell below that floor splits, so neither halves without end
        // (`#2225`).
        let mass: f64 = state.dm.iter().sum();
        let smallest = c.min_dq_for_split.max(2.0 * c.min_dq) * mass;
        // `adjust_mesh.f90:231-234`, `mesh_plan.f90:511-516` (including the
        // innermost cell above `R_center > 0`).
        let thin = |k: usize| {
            c.no_split_thin && cell_dlnr(state, k) < 2.0 * c.min_dlnr
        };
        let thin_end = |k: usize| {
            (c.no_split_thin || c.merge_if_dlnr_too_small)
                && cell_dlnr(state, k) < 2.0 * c.min_dlnr
        };
        let end_cell = |k: usize| {
            ((k == 0 && c.max_surface_cell_dq.is_some())
                || (k + 1 == nz && c.max_center_cell_dq.is_some()))
                && state.dm[k] > smallest
                && !thin_end(k)
        };
        let mut ops = Vec::with_capacity(nz);
        // MESA's merge decision reads the new cell above (its fraction of
        // the star) and the new cell's index.
        let (mut prev_dq, mut k_new) = (0.0, 1);
        let mut k = 0;
        while k < nz {
            if let Some(m) = ops.last() {
                (prev_dq, k_new) = match *m {
                    CellOp::Keep(i) => (state.dm[i], k_new + 1),
                    #[allow(clippy::cast_precision_loss)]
                    CellOp::Split(i, n) => (state.dm[i] / n as f64, k_new + n),
                    CellOp::Merge(i, n) => {
                        (state.dm[i..i + n].iter().sum::<f64>(), k_new + 1)
                    }
                    CellOp::Rezone(..) => {
                        unreachable!("smooth_ops does not call plan_ops")
                    }
                };
                prev_dq /= mass;
            }
            planned += 1;
            if c.allow_split && end_cell(k) && state.dm[k] > t[k] {
                planned += 1;
                check_nz(c, planned)?;
                ops.push(CellOp::Split(k, 2));
                k += 1;
                continue;
            }
            if c.allow_merge && too_thin(c, state, k) && k + 1 < nz {
                // `mesh_plan.f90:831-837`: merge below `mesh_min_dlnR` even if
                // `protect_inner` covers `k` or `k + 1`.
                ops.push(CellOp::Merge(k, 2));
                k += 2;
                continue;
            }
            if !free(k) {
                ops.push(CellOp::Keep(k));
                k += 1;
                continue;
            }
            if c.allow_split && state.dm[k] > c.split_above * t[k] && !thin(k) {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let n = (state.dm[k] / t[k]).ceil() as usize;
                let n = n.clamp(2, c.max_subcells);
                planned += n - 1;
                check_nz(c, planned)?;
                ops.push(CellOp::Split(k, n));
                k += 1;
                continue;
            }
            if let Some(m) = merges {
                let n = m.count(k, prev_dq, k_new).map_err(err)?;
                if n >= 2 && c.allow_merge && (k + 1..k + n).all(free) {
                    ops.push(CellOp::Merge(k, n));
                    k += n;
                    continue;
                }
                ops.push(CellOp::Keep(k));
                k += 1;
                continue;
            }
            let j = k + 1;
            if j < nz
                && c.allow_merge
                && free(j)
                && state.dm[k] < c.merge_below * t[k]
                && state.dm[j] < c.merge_below * t[j]
                && state.dm[k] + state.dm[j] <= t[k].min(t[j])
                && may_merge(k, j)
            {
                ops.push(CellOp::Merge(k, 2));
                k += 2;
                continue;
            }
            ops.push(CellOp::Keep(k));
            k += 1;
        }
        Ok(ops)
    }
}

/// `merge_if_dlnR_too_small` (`mesh_plan.f90:831-837`): cell `k` of `state`
/// is thinner than `mesh_min_dlnR` in `ln r`, or the cell below it is the
/// innermost and that close to the centre, so the two merge.
/// Radial log thickness `dlnR` of cell `k` (including the innermost cell
/// above `R_center > 0`, matching `mesh_plan.f90:511-516, 831-837`).
fn cell_dlnr(state: &State, k: usize) -> f64 {
    let nz = state.n_zones();
    if k + 1 < nz {
        state.ln_r[k] - state.ln_r[k + 1]
    } else if state.inner.r > 0.0 {
        state.ln_r[k] - Exact::ln(state.inner.r)
    } else {
        f64::INFINITY
    }
}

fn too_thin(c: &MeshControls, state: &State, k: usize) -> bool {
    let (nz, j) = (state.n_zones(), k + 1);
    c.merge_if_dlnr_too_small
        && j < nz
        && (cell_dlnr(state, k) < c.min_dlnr
            || (j + 1 == nz
                && state.inner.r > 0.0
                && cell_dlnr(state, j) < c.min_dlnr))
}

/// The error of a plan with `n` cells above
/// [`MeshControls::max_allowed_nz`] (`mesh_plan.f90:405-409, 917-920`).
fn check_nz(c: &MeshControls, n: usize) -> Result<(), EngineError> {
    if c.max_allowed_nz > 0 && n > c.max_allowed_nz {
        return Err(err(format!(
            "the plan has {n} cells, above max_allowed_nz {}",
            c.max_allowed_nz
        )));
    }
    Ok(())
}

impl StarMesh {
    /// Splits planned cells until no new cell exceeds
    /// [`MeshControls::max_ratio`] times a neighbour
    /// ([`MeshControls::ratio_splits`], after MESA's `smooth_new_points`,
    /// `mesh_plan.f90:526-600`), cancelling merges that break the ratio.
    /// Sweeps outward-in until nothing changes.
    ///
    /// A cell is split into the fewest equal parts at most `max_ratio`
    /// times its smaller neighbour `nb`; a part is then above
    /// `max_ratio / 2` times `nb`, so `nb` is at most `2 / max_ratio`
    /// times the part and needs no split for it when `max_ratio >=
    /// sqrt(2)`. Below that a split can call for another next to it, so
    /// the rule refuses such ratios, and it stops with an error after
    /// [`RATIO_SWEEPS`] sweeps rather than leave the ratio broken.
    ///
    /// # Errors
    ///
    /// `max_ratio` below `sqrt(2)`, or the sweeps not settling.
    fn smooth_ratio(
        &mut self,
        state: &State,
        ops: &mut Vec<CellOp>,
    ) -> Result<(), EngineError> {
        let c = &self.controls;
        if c.max_ratio * c.max_ratio < 2.0 {
            return Err(err(format!(
                "ratio_splits needs max_ratio >= sqrt(2), not {}",
                c.max_ratio
            )));
        }
        let nz = state.n_zones();
        let mass: f64 = state.dm.iter().sum();
        let smallest = c.min_dq_for_split.max(2.0 * c.min_dq) * mass;
        let free = |k: usize| k >= c.protect_outer && k + c.protect_inner < nz;
        let size = |op: &CellOp| -> f64 {
            match *op {
                CellOp::Keep(k) => state.dm[k],
                #[allow(clippy::cast_precision_loss)]
                CellOp::Split(k, n) => state.dm[k] / n as f64,
                CellOp::Merge(k, n) => state.dm[k..k + n].iter().sum(),
                CellOp::Rezone(..) => {
                    unreachable!("smooth_ops does not call smooth_ratio")
                }
            }
        };
        let mut refused = 0;
        for _ in 0..RATIO_SWEEPS {
            let mut changed = false;
            let mut i = 0;
            while i < ops.len() {
                let below = (i + 1 < ops.len()).then(|| size(&ops[i + 1]));
                let above = (i > 0).then(|| size(&ops[i - 1]));
                let nb = match (above, below) {
                    (Some(a), Some(b)) => a.min(b),
                    (Some(a), None) => a,
                    (None, Some(b)) => b,
                    (None, None) => break,
                };
                let limit = c.max_ratio * nb;
                let s = size(&ops[i]);
                if s > limit {
                    match ops[i] {
                        _ if s < smallest => {
                            refused += 1;
                        }
                        CellOp::Keep(k) | CellOp::Split(k, _)
                            if c.allow_split && free(k) =>
                        {
                            let n_now = match ops[i] {
                                CellOp::Split(_, n) => n,
                                _ => 1,
                            };
                            #[allow(
                                clippy::cast_possible_truncation,
                                clippy::cast_sign_loss
                            )]
                            let n = (state.dm[k] / limit).ceil() as usize;
                            ops[i] = CellOp::Split(k, n.max(n_now + 1));
                            changed = true;
                        }
                        CellOp::Merge(k, n) => {
                            ops.splice(i..=i, (k..k + n).map(CellOp::Keep));
                            changed = true;
                        }
                        _ => {}
                    }
                }
                i += 1;
            }
            if !changed {
                self.stats.ratio_refused += refused;
                return Ok(());
            }
            refused = 0;
        }
        Err(err(format!(
            "ratio_splits: the sweeps did not settle in {RATIO_SWEEPS}"
        )))
    }
}

/// Most sweeps of [`StarMesh::smooth_ratio`] before it reports an error.
const RATIO_SWEEPS: usize = 64;

/// Size deadband bounds (`dm / t`) and adjacent-ratio deadband for
/// [`StarMesh::smooth_ops`].
const SMOOTH_SIZE_HI: f64 = 1.20;
const SMOOTH_SIZE_LO: f64 = 0.80;
const SMOOTH_SMALL_HI: f64 = 1.50;
const SMOOTH_SMALL_LO: f64 = 0.50;
const SMOOTH_RATIO_DEADBAND: f64 = 1.25;
const SMOOTH_COLLAR: usize = 2;
const SMOOTH_MIN_SHIFT: f64 = 0.05;
const SMOOTH_RATIO_MARGIN: f64 = 1.15;

/// Linear species reconstruction `(c0, c1)` for an old cell inside a
/// `Rezone` cluster, reusing [`linear_composition`] for smooth interior cells,
/// monotone one-sided slopes at smooth boundaries (so linear gradients do not
/// flatten inward over repeated re-cuts), and zero slopes across any
/// composition jump (`max_dx > max_dx_merge`) or dominant-species change so
/// species never leak across pinned boundaries.
fn rezone_species_slopes(
    dm: &[f64],
    x: &SpeciesMajor,
    cell: usize,
    max_dx_merge: f64,
) -> (Vec<f64>, Vec<f64>) {
    let nz = dm.len();
    let ns = x.n_species();
    let dom = dominant_species(x, cell);
    let smooth_pair = |a: usize, b: usize| -> bool {
        max_dx_between(x, a, b) <= max_dx_merge && dominant_species(x, a) == dom
    };
    let ok_out = cell > 0 && smooth_pair(cell - 1, cell);
    let ok_in = cell + 1 < nz && smooth_pair(cell, cell + 1);
    if ok_out && ok_in {
        return linear_composition(dm, x, cell);
    }
    let sum_x: f64 = (0..ns).map(|j| x.get(j, cell)).sum();
    let c0: Vec<f64> = (0..ns).map(|j| x.get(j, cell) / sum_x).collect();
    let mut c1 = vec![0.0; ns];
    if !ok_out && !ok_in {
        return (c0, c1);
    }
    for (j, c) in c1.iter_mut().enumerate() {
        if ok_in {
            let s1 = (x.get(j, cell) - x.get(j, cell + 1))
                / (0.5 * (dm[cell] + dm[cell + 1]));
            let mono = if cell + 2 < nz && smooth_pair(cell + 1, cell + 2) {
                let s2 = (x.get(j, cell + 1) - x.get(j, cell + 2))
                    / (0.5 * (dm[cell + 1] + dm[cell + 2]));
                s1 * s2 > 0.0
            } else {
                false
            };
            *c = if mono { s1 } else { 0.0 };
        } else {
            let s1 = (x.get(j, cell - 1) - x.get(j, cell))
                / (0.5 * (dm[cell - 1] + dm[cell]));
            let mono = if cell >= 2 && smooth_pair(cell - 2, cell - 1) {
                let s2 = (x.get(j, cell - 2) - x.get(j, cell - 1))
                    / (0.5 * (dm[cell - 2] + dm[cell - 1]));
                s1 * s2 > 0.0
            } else {
                false
            };
            *c = if mono { s1 } else { 0.0 };
        }
    }
    let sum: f64 = c1.iter().sum();
    if sum != 0.0 {
        let pick = if sum > 0.0 {
            c1.iter()
                .enumerate()
                .fold(0, |a, (i, v)| if *v > c1[a] { i } else { a })
        } else {
            c1.iter()
                .enumerate()
                .fold(0, |a, (i, v)| if *v < c1[a] { i } else { a })
        };
        c1[pick] = 0.0;
        c1[pick] = -c1.iter().sum::<f64>();
    }
    for j in 0..ns {
        let d = c1[j].abs() * dm[cell] / 2.0;
        if c0[j] + d > 1.0 || c0[j] - d < 0.0 {
            c1.fill(0.0);
            break;
        }
    }
    (c0, c1)
}

/// Dominant species index of cell `k`.
fn dominant_species(x: &SpeciesMajor, k: usize) -> usize {
    let mut best = 0;
    let mut best_v = x.get(0, k);
    for s in 1..x.n_species() {
        let v = x.get(s, k);
        if v > best_v {
            best_v = v;
            best = s;
        }
    }
    best
}

/// Largest mass-fraction difference between cells `a` and `b`.
fn max_dx_between(x: &SpeciesMajor, a: usize, b: usize) -> f64 {
    (0..x.n_species())
        .map(|s| (x.get(s, a) - x.get(s, b)).abs())
        .fold(0.0_f64, f64::max)
}

/// Largest adjacent cell-mass ratio `max(a/b, b/a)` in `dm` (`1.0` for `len < 2`).
fn max_adj_ratio(dm: &[f64]) -> f64 {
    dm.windows(2)
        .map(|w| {
            let (a, b) = (w[0], w[1]);
            if a <= 0.0 || b <= 0.0 {
                f64::INFINITY
            } else {
                (a / b).max(b / a)
            }
        })
        .fold(1.0_f64, f64::max)
}

/// For each energy group emitted by a `Rezone(k, m, n)` cluster, returns
/// `(local_start, len, degen_old_cell)`: non-degenerate new cells emit one
/// single-cell group `(j, 1, None)`; each contiguous run of new cells
/// overlapping any degenerate old cell (`degen_mask[k + idx] == true`) is
/// pooled into one group `(start, len, Some(old_cell))` so `solve_energy`
/// applies a single common `d ln T` shift while preserving the carried
/// `ln_t` profile (`#2462`).
fn rezone_group_spans(
    old_dm: &[f64],
    k: usize,
    m: usize,
    new_dm: &[f64],
    degen_mask: Option<&[bool]>,
) -> Vec<(usize, usize, Option<usize>)> {
    let n = new_dm.len();
    let mut fo = Vec::with_capacity(m + 1);
    fo.push(0.0);
    for i in 0..m {
        fo.push(fo[i] + old_dm[k + i]);
    }
    let mut spans: Vec<(usize, usize, Option<usize>)> = Vec::with_capacity(n);
    let mut run: Option<(usize, usize, usize)> = None;
    let mut top = 0.0;
    let mut oi = 0;
    for (j, &w_dm) in new_dm.iter().enumerate() {
        let bot = if j + 1 == n { fo[m] } else { top + w_dm };
        while oi + 1 < m && fo[oi + 1] <= top {
            oi += 1;
        }
        let mut degen_src: Option<usize> = None;
        if let Some(ds) = degen_mask {
            let mut idx = oi;
            while idx < m && fo[idx] < bot {
                let lo = fo[idx].max(top);
                let hi = fo[idx + 1].min(bot);
                if hi > lo && ds[k + idx] {
                    degen_src = Some(k + idx);
                    break;
                }
                idx += 1;
            }
        }
        if let Some(src) = degen_src {
            match &mut run {
                Some((_, len, _)) => *len += 1,
                None => run = Some((j, 1, src)),
            }
        } else {
            if let Some((start, len, src)) = run.take() {
                spans.push((start, len, Some(src)));
            }
            spans.push((j, 1, None));
        }
        top = bot;
    }
    if let Some((start, len, src)) = run.take() {
        spans.push((start, len, Some(src)));
    }
    spans
}

/// Old cell (0-based) containing the outer face of each new cell in a
/// `Rezone(k, m, n)` cluster.
fn rezone_comes_from(
    old_dm: &[f64],
    k: usize,
    m: usize,
    new_dm: &[f64],
) -> Vec<usize> {
    let mut fo = Vec::with_capacity(m + 1);
    fo.push(0.0);
    for i in 0..m {
        fo.push(fo[i] + old_dm[k + i]);
    }
    let mut out = Vec::with_capacity(new_dm.len());
    let mut top = 0.0;
    let mut oi = 0;
    for &d in new_dm {
        while oi + 1 < m && fo[oi + 1] <= top {
            oi += 1;
        }
        out.push(k + oi);
        top += d;
    }
    out
}

/// Exact resolution integral `∫_0^dm ds / t(s)` and its inverse for linear
/// target size `t(s) = t_lo + (t_hi - t_lo) * (s / dm)`.
fn lin_inv_integral(dm: f64, t_lo: f64, t_hi: f64) -> f64 {
    let dt = t_hi - t_lo;
    if dt.abs() <= 1e-6 * t_lo.max(t_hi) {
        dm / (0.5 * (t_lo + t_hi))
    } else {
        dm * Exact::ln(t_hi / t_lo) / dt
    }
}

fn lin_inv_cut(dm: f64, t_lo: f64, t_hi: f64, target_i: f64) -> f64 {
    let dt = t_hi - t_lo;
    if dt.abs() <= 1e-6 * t_lo.max(t_hi) {
        (target_i * (0.5 * (t_lo + t_hi))).clamp(0.0, dm)
    } else {
        let slope = dt / dm;
        let u = target_i * slope;
        let em1 = if u.abs() < 1e-5 {
            u * (1.0 + u * (0.5 + u * (1.0 / 6.0 + u / 24.0)))
        } else {
            Exact::exp(u) - 1.0
        };
        let s = t_lo * em1 / slope;
        s.clamp(0.0, dm)
    }
}

/// Cuts contiguous segment `old_dm[0..m]` against target masses `targets[0..m]`
/// by uniform spacing in the running integral `I(s) = ∫ dm / t_s(s)`.
/// Uses piecewise-linear `t(s)` between face targets (geometric mean at
/// interior faces) and mass-coordinate Lipschitz limiting (`dt/ds <= r - 1`)
/// when `target_ratio_cap` is `Some(cap)`, so the integral is independent of
/// old cell count and geometric tails never oscillate.
/// Returns `None` when the segment should be kept bit-for-bit.
#[allow(clippy::too_many_arguments)]
fn cut_smooth_segment(
    old_dm: &[f64],
    targets: &[f64],
    edge_targets: (Option<f64>, Option<f64>),
    max_ratio: f64,
    target_ratio_cap: Option<f64>,
    min_dm: f64,
    max_subcells: usize,
    allow_split: bool,
    allow_merge: bool,
) -> Option<Vec<f64>> {
    let m = old_dm.len();
    if m == 0 || targets.len() != m {
        return None;
    }
    let mut t_s = targets.to_vec();
    if let Some(cap) = target_ratio_cap {
        let r_loc = max_ratio.min(cap);
        if r_loc > 1.0 && m >= 2 {
            let slope = r_loc - 1.0;
            for i in 1..m {
                let d_m = 0.5 * (old_dm[i - 1] + old_dm[i]);
                t_s[i] = t_s[i].min(t_s[i - 1] + slope * d_m);
            }
            for i in (0..m - 1).rev() {
                let d_m = 0.5 * (old_dm[i] + old_dm[i + 1]);
                t_s[i] = t_s[i].min(t_s[i + 1] + slope * d_m);
            }
        }
    }
    if allow_split && max_subcells > 0 {
        #[allow(clippy::cast_precision_loss)]
        let max_parts = max_subcells as f64;
        for i in 0..m {
            t_s[i] = t_s[i].max(old_dm[i] / max_parts);
        }
    }
    if min_dm > 0.0 {
        for v in &mut t_s {
            *v = v.max(min_dm);
        }
    }
    // Face targets `t_face[0..=m]` for continuous piecewise-linear `t(s)`.
    let mut t_face = Vec::with_capacity(m + 1);
    t_face.push(edge_targets.0.map_or(t_s[0], |e| t_s[0].min(e)));
    for i in 1..m {
        t_face.push((t_s[i - 1] * t_s[i]).sqrt());
    }
    t_face.push(edge_targets.1.map_or(t_s[m - 1], |e| t_s[m - 1].min(e)));
    // Enforce mass-coordinate Lipschitz continuity on `t_face` across every
    // cell using `edge_slope = max_ratio - 1` (or `cap - 1` when set), so
    // even a single coarse cell touching a tiny pinned center face gets an
    // exact geometric ladder in ONE step.
    let edge_r = target_ratio_cap.map_or(max_ratio, |cap| max_ratio.min(cap));
    if edge_r > 1.0 {
        let slope = edge_r - 1.0;
        for i in 0..m {
            t_face[i + 1] = t_face[i + 1].min(t_face[i] + slope * old_dm[i]);
        }
        for i in (0..m).rev() {
            t_face[i] = t_face[i].min(t_face[i + 1] + slope * old_dm[i]);
        }
    }
    if min_dm > 0.0 {
        for v in &mut t_face {
            *v = v.max(min_dm);
        }
    }
    let mut fo = Vec::with_capacity(m + 1);
    let mut intg = Vec::with_capacity(m + 1);
    fo.push(0.0);
    intg.push(0.0);
    for i in 0..m {
        if !(old_dm[i] > 0.0
            && t_face[i] > 0.0
            && t_face[i + 1] > 0.0
            && t_face[i].is_finite()
            && t_face[i + 1].is_finite())
        {
            return None;
        }
        fo.push(fo[i] + old_dm[i]);
        intg.push(
            intg[i] + lin_inv_integral(old_dm[i], t_face[i], t_face[i + 1]),
        );
    }
    let total = fo[m];
    let total_i = intg[m];
    if !total.is_finite()
        || !total_i.is_finite()
        || total <= 0.0
        || total_i <= 0.0
    {
        return None;
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let mut n = (total_i.round() as usize).max(1);
    if !allow_split && n > m {
        n = m;
    }
    if !allow_merge && n < m {
        n = m;
    }
    if allow_split && max_subcells > 0 {
        // Allow enough cells for exact geometric ladders next to pinned
        // tiny boundaries while still preventing single-step explosions.
        let cap_n = m.saturating_mul(max_subcells);
        n = n.min(cap_n);
    }
    if min_dm > 0.0 {
        if total < min_dm {
            return None;
        }
        let n_max = (total / min_dm).floor();
        if n_max.is_finite() && n_max >= 1.0 {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let cap = n_max as usize;
            n = n.min(cap);
        }
        if t_face.iter().any(|&v| v <= min_dm * (1.0 + 1e-12)) {
            #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
            let i_floor = (total_i.floor() as usize).max(1);
            n = n.min(i_floor);
        }
    }
    if n == 0 {
        return None;
    }
    let di = total_i / n as f64;
    #[allow(clippy::cast_precision_loss)]
    let snap = 1e-12 * (total / n as f64);
    let mut cuts = Vec::with_capacity(n + 1);
    cuts.push(0.0);
    let mut oi = 0;
    for j in 1..n {
        #[allow(clippy::cast_precision_loss)]
        let target_i = j as f64 * di;
        while oi + 1 < m && intg[oi + 1] < target_i {
            oi += 1;
        }
        let local_i = (target_i - intg[oi]).max(0.0);
        let ds = lin_inv_cut(old_dm[oi], t_face[oi], t_face[oi + 1], local_i);
        let mut s = fo[oi] + ds;
        if (s - fo[oi]).abs() <= snap {
            s = fo[oi];
        } else if (s - fo[oi + 1]).abs() <= snap {
            s = fo[oi + 1];
        }
        cuts.push(s);
    }
    cuts.push(total);
    let mut new_dm = Vec::with_capacity(n);
    for j in 0..n {
        let d = cuts[j + 1] - cuts[j];
        if !(d > 0.0 && d.is_finite()) {
            return None;
        }
        new_dm.push(d);
    }
    let sum_prev: f64 = new_dm[..n - 1].iter().sum();
    let last = total - sum_prev;
    if !(last > 0.0 && last.is_finite()) {
        return None;
    }
    new_dm[n - 1] = last;
    if min_dm > 0.0 && new_dm.iter().any(|&d| d < min_dm) {
        return None;
    }
    if n == m {
        if m == 1 {
            return None;
        }
        let max_shift = (1..m)
            .map(|j| (cuts[j] - fo[j]).abs() / old_dm[j - 1].min(old_dm[j]))
            .fold(0.0_f64, f64::max);
        if max_shift < SMOOTH_MIN_SHIFT {
            return None;
        }
        let old_r = max_adj_ratio(old_dm);
        let new_r = max_adj_ratio(&new_dm);
        if new_r >= old_r * 0.99 {
            return None;
        }
    }
    Some(new_dm)
}

impl StarMesh {
    /// Plans smooth segment re-cutting (`STAR_MESH_PLANNER=smooth`): pins
    /// protected bands, mixing edges, composition jumps, dominant-species
    /// changes, convective boundaries, and thin/floor cells, then re-cuts
    /// dilated dirty clusters by running target integral.
    #[allow(clippy::too_many_lines)]
    fn smooth_ops(
        &self,
        state: &State,
        t: &[f64],
    ) -> Result<(Vec<CellOp>, Vec<Vec<f64>>), EngineError> {
        let c = &self.controls;
        let nz = state.n_zones();
        let mass: f64 = state.dm.iter().sum();
        let smallest = c.min_dq_for_split.max(2.0 * c.min_dq) * mass;
        let min_dm = c.min_dq * mass;
        let thin = |k: usize| {
            c.no_split_thin && cell_dlnr(state, k) < 2.0 * c.min_dlnr
        };
        let thin_end = |k: usize| {
            (c.no_split_thin || c.merge_if_dlnr_too_small)
                && cell_dlnr(state, k) < 2.0 * c.min_dlnr
        };
        let end_cell = |k: usize| {
            ((k == 0 && c.max_surface_cell_dq.is_some())
                || (k + 1 == nz && c.max_center_cell_dq.is_some()))
                && state.dm[k] > smallest
                && !thin_end(k)
        };
        let mixed = self.mixed(nz)?;
        let mesa_conv = self.mesa_conv(nz)?;
        if (self.mixed_faces.is_some() && mixed.is_none())
            || (self.mesa_faces.is_some() && mesa_conv.is_none())
        {
            self.plans_without_face_maps.fetch_add(1, Ordering::Relaxed);
        }

        // `pinned[k]` is the interior face between cell `k - 1` and `k`.
        let mut pinned = vec![false; nz + 1];
        pinned[0] = true;
        pinned[nz] = true;
        for k in 1..nz {
            if k <= c.protect_outer || k + c.protect_inner >= nz {
                pinned[k] = true;
                continue;
            }
            let is_mix = mixed
                .as_ref()
                .is_some_and(|mx| !mx[k] && (mx[k - 1] || mx[k + 1]))
                || mesa_conv.as_ref().is_some_and(|mc| {
                    !mc[k] && (mc[k - 1] || (k + 1 < nz && mc[k + 1]))
                });
            if is_mix {
                pinned[k] = true;
            }
            if max_dx_between(&state.x, k - 1, k) > c.max_dx_merge {
                pinned[k] = true;
            }
            if dominant_species(&state.x, k - 1)
                != dominant_species(&state.x, k)
            {
                pinned[k] = true;
            }
        }
        if let Some(b) = &self.accepted_bdys {
            if b.nz == nz {
                for &loc in &b.loc {
                    if loc >= 1 && loc < nz {
                        pinned[loc] = true;
                    }
                    if loc + 1 >= 1 && loc + 1 < nz {
                        pinned[loc + 1] = true;
                    }
                }
            }
        }
        for k in 0..nz {
            if thin(k) || state.dm[k] < smallest {
                pinned[k] = true;
                pinned[k + 1] = true;
            }
        }

        // Propagate `max_ratio` in MASS coordinate (Lipschitz in `s`, independent
        // of cell count!) from protected/floor/thin boundary cells so smooth
        // re-cutting never merges tiny center/surface tails into coarse cells
        // AND never oscillates when cell count changes.
        let p_out = c.protect_outer.min(nz);
        let body_end = nz.saturating_sub(c.protect_inner.min(nz)).max(p_out);
        let mut t_eff = t.to_vec();
        #[allow(clippy::float_cmp)]
        if self.smooth_delta_scale != 1.0 {
            for v in &mut t_eff {
                *v *= self.smooth_delta_scale;
            }
        }
        if min_dm > 0.0 {
            for v in &mut t_eff {
                *v = v.max(min_dm);
            }
        }
        for k in 0..nz {
            if k < p_out || k >= body_end || thin(k) || state.dm[k] < smallest {
                t_eff[k] = t_eff[k].min(state.dm[k]);
            }
        }
        let r_pin = self
            .smooth_target_ratio_cap
            .map_or(c.max_ratio, |cap| c.max_ratio.min(cap));
        if r_pin > 1.0 && nz >= 2 {
            let slope = r_pin - 1.0;
            for k in 1..nz {
                let d_m = 0.5 * (state.dm[k - 1] + state.dm[k]);
                t_eff[k] = t_eff[k].min(t_eff[k - 1] + slope * d_m);
            }
            for k in (0..nz - 1).rev() {
                let d_m = 0.5 * (state.dm[k] + state.dm[k + 1]);
                t_eff[k] = t_eff[k].min(t_eff[k + 1] + slope * d_m);
            }
        }
        let t = &t_eff[..];

        let mut ops = Vec::with_capacity(nz);
        let mut rezone_dm = Vec::new();
        let mut planned = 0usize;

        // Handle protected outer band.
        for k in 0..p_out {
            if k == 0 && c.allow_split && end_cell(0) && state.dm[0] > t[0] {
                planned += 2;
                check_nz(c, planned)?;
                ops.push(CellOp::Split(0, 2));
            } else {
                planned += 1;
                ops.push(CellOp::Keep(k));
            }
        }

        let mut a = p_out;
        while a < body_end {
            let mut b = a + 1;
            while b < body_end && !pinned[b] {
                b += 1;
            }
            // Maximal unpinned segment `[a..b)`.
            // Small groups (`seg_len <= 2`) between two pins use the legacy
            // `[0.50, 1.50]` deadband so `I = 1.5` cannot oscillate forever.
            let seg_len = b - a;
            let (sz_lo, sz_hi, r_dead) = if seg_len <= 2 {
                (SMOOTH_SMALL_LO, SMOOTH_SMALL_HI, SMOOTH_SMALL_HI)
            } else {
                (SMOOTH_SIZE_LO, SMOOTH_SIZE_HI, SMOOTH_RATIO_DEADBAND)
            };
            let mut dirty = vec![false; seg_len];
            for i in 0..seg_len {
                let k = a + i;
                let ratio_t = state.dm[k] / t[k];
                if ratio_t > sz_hi || ratio_t < sz_lo || too_thin(c, state, k) {
                    dirty[i] = true;
                }
                if i > 0 {
                    let r_old = (state.dm[k] / state.dm[k - 1])
                        .max(state.dm[k - 1] / state.dm[k]);
                    let mut r_tgt = (t[k] / t[k - 1]).max(t[k - 1] / t[k]);
                    if let Some(cap) = self.smooth_target_ratio_cap {
                        r_tgt = r_tgt.min(c.max_ratio.min(cap));
                    }
                    // Only trigger ratio re-cut if the target profile actually
                    // permits a lower adjacent ratio.
                    if r_old > r_dead && r_old > r_tgt * SMOOTH_RATIO_MARGIN {
                        dirty[i] = true;
                        dirty[i - 1] = true;
                    }
                }
            }
            // Dilate dirty flags by SMOOTH_COLLAR inside `[a..b)`.
            let mut mark = vec![false; seg_len];
            for (i, &is_dirty) in dirty.iter().enumerate().take(seg_len) {
                if is_dirty {
                    let lo = i.saturating_sub(SMOOTH_COLLAR);
                    let hi = (i + SMOOTH_COLLAR + 1).min(seg_len);
                    mark[lo..hi].fill(true);
                }
            }
            let mut i = 0;
            while i < seg_len {
                if !mark[i] {
                    planned += 1;
                    ops.push(CellOp::Keep(a + i));
                    i += 1;
                    continue;
                }
                let start_i = i;
                while i < seg_len && mark[i] {
                    i += 1;
                }
                let l = a + start_i;
                let m = i - start_i;
                let edge_l = (l > 0).then(|| r_pin * state.dm[l - 1]);
                let edge_r = (l + m < nz).then(|| r_pin * state.dm[l + m]);
                if let Some(new_dm) = cut_smooth_segment(
                    &state.dm[l..l + m],
                    &t[l..l + m],
                    (edge_l, edge_r),
                    c.max_ratio,
                    self.smooth_target_ratio_cap,
                    min_dm,
                    c.max_subcells,
                    c.allow_split,
                    c.allow_merge,
                ) {
                    let n = new_dm.len();
                    planned += n;
                    check_nz(c, planned)?;
                    if m == 1 && n == 2 {
                        let half = state.dm[l] * 0.5;
                        if (new_dm[0] - half).abs() <= 1e-12 * half {
                            ops.push(CellOp::Split(l, 2));
                            continue;
                        }
                    }
                    if m == 2 && n == 1 {
                        ops.push(CellOp::Merge(l, 2));
                        continue;
                    }
                    ops.push(CellOp::Rezone(l, m, n));
                    rezone_dm.push(new_dm);
                } else {
                    planned += m;
                    ops.extend((l..l + m).map(CellOp::Keep));
                }
            }
            a = b;
        }

        // Handle protected inner band; do not let `protect_inner` pin a cell
        // thinner than `min_dlnr` (`mesh_plan.f90:831-837`).
        let mut k = body_end;
        while k < nz {
            if c.allow_merge && too_thin(c, state, k) && k + 1 < nz {
                planned += 1;
                check_nz(c, planned)?;
                ops.push(CellOp::Merge(k, 2));
                k += 2;
                continue;
            }
            if k + 1 == nz
                && c.allow_split
                && end_cell(nz - 1)
                && state.dm[nz - 1] > t[nz - 1]
            {
                planned += 2;
                check_nz(c, planned)?;
                ops.push(CellOp::Split(nz - 1, 2));
            } else {
                planned += 1;
                ops.push(CellOp::Keep(k));
            }
            k += 1;
        }
        check_nz(c, planned)?;
        Ok((ops, rezone_dm))
    }
}

/// Network warm starts of the plan's evaluation; a clone starts cold.
#[derive(Debug, Default)]
struct WarmStart(Vec<NetHints>);

impl Clone for WarmStart {
    fn clone(&self) -> Self {
        Self::default()
    }
}

/// Groups of new cells whose temperatures the energy solve sets:
/// `(first new cell, count, internal energy of the old cells in erg)`.
type Groups = Vec<(usize, usize, f64)>;

fn err(message: String) -> EngineError {
    EngineError::Component {
        component: NAME,
        message,
    }
}

/// Gravitational energy `-sum G m dm / r` (erg), with `m` and `r` at the
/// cell's mass midpoint (`r^3` linear in mass across the cell), using the
/// per-face gravitational constant `cgrav` (empty: [`G`]; [`crate::cgrav`]).
fn grav_energy(state: &State, cgrav: &[f64]) -> f64 {
    let nz = state.n_zones();
    let mf = face_masses(&state.dm);
    let mut e = 0.0;
    for k in 0..nz {
        let r_out = Exact::exp(state.ln_r[k]);
        let r_in = if k + 1 < nz {
            Exact::exp(state.ln_r[k + 1])
        } else {
            state.inner.r
        };
        let r3 = 0.5 * (r_out * r_out * r_out + r_in * r_in * r_in);
        let r = Exact::pow(r3, 1.0 / 3.0);
        let g = crate::cgrav::at(cgrav, k);
        e -=
            g * (state.inner.m + (mf[k] - 0.5 * state.dm[k])) * state.dm[k] / r;
    }
    e
}

impl Component for StarMesh {
    fn name(&self) -> &'static str {
        NAME
    }

    /// Takes the structure's last iterate, carried to the accepted state,
    /// as the next plan's mesh functions ([`StarMesh::held`]).
    fn on_accept(&mut self, accepted: &State) {
        let raw = self.iterate.lock().ok().and_then(|mut g| g.take());
        self.held = raw.and_then(|r| r.at(accepted));
        if let Some(slot) = &self.conv_bdys {
            self.accepted_bdys = slot.lock().ok().and_then(|g| g.clone());
        }
        if let Some(mf) = &self.mesa_faces {
            self.accepted_mesa_faces =
                mf.lock().ok().filter(|g| !g.is_empty()).map(|g| g.clone());
        }
        if let Some(mx) = &self.mixed_faces {
            self.accepted_mixed =
                mx.lock().ok().filter(|g| !g.is_empty()).map(|g| g.clone());
        }
        if let Some(r) = &self.rotation {
            r.record.clear();
            r.adjust_j_q.clear();
            r.ledger.end_try(true);
        }
    }

    /// Drops what the rejected try left behind: the wind's mass change,
    /// the mixing's rotation record
    /// ([`crate::rotation::MixingRotationRecord`]), and any try-level
    /// overwrites of the shared [`StarMesh::mesa_faces`] and
    /// [`StarMesh::mixed_faces`] buffers (restored in place from the last
    /// accepted step).
    fn on_reject(&mut self) {
        self.wind.on_reject();
        if let Some(mf) = &self.mesa_faces {
            if let Ok(mut g) = mf.lock() {
                match &self.accepted_mesa_faces {
                    Some(v) => g.clone_from(v),
                    None => g.clear(),
                }
            }
        }
        if let Some(mx) = &self.mixed_faces {
            if let Ok(mut g) = mx.lock() {
                match &self.accepted_mixed {
                    Some(v) => g.clone_from(v),
                    None => g.clear(),
                }
            }
        }
        if let Some(r) = &self.rotation {
            r.record.clear();
            r.adjust_j_q.clear();
            r.ledger.end_try(false);
        }
    }

    /// The mesh functions held for the next plan ([`StarMesh::held`]):
    /// empty when there are none, otherwise the cell count, then `ln P`
    /// and `eps_nuc` per cell, then the burning categories when held.
    /// With the `convective_bdy` function on, the accepted step's
    /// boundaries follow ([`StarMesh::accepted_bdys`]: none, or `dt`, the
    /// cell count, the boundary count, the faces and the flags as 0 or 1),
    /// then the length of that part.
    /// With [`StarMesh::mesa_faces`] present, the accepted step's
    /// convective face flags follow (each `[bool; 2]` encoded as `0..=3`,
    /// then the length of that part).
    /// With [`StarMesh::mixed_faces`] present, the accepted step's mixed
    /// face flags follow (each `bool` encoded as `0` or `1`, then the
    /// length of that part).
    /// Both shared buffers are restored in place so `mesa_plan`,
    /// `check_dlog_eps_nuc_change`, and `StarMesh::mixed` stay aligned
    /// with the restored mesh (matching MESA `26.04.1` `evolve.f90:401-414,
    /// 2148-2211`).
    fn snapshot(&self) -> Vec<f64> {
        let mut out = Vec::with_capacity(SNAP_COUNTERS);
        #[allow(clippy::cast_precision_loss)]
        out.extend([
            self.generation.load(Ordering::Relaxed) as f64,
            self.stats.remeshes as f64,
            self.stats.splits as f64,
            self.stats.merges as f64,
            self.stats.ratio_refused as f64,
            self.stats.mesa_unequal_splits as f64,
            self.plans_without_face_maps.load(Ordering::Relaxed) as f64,
        ]);
        if let Some(v) = &self.held {
            #[allow(clippy::cast_precision_loss)]
            out.push(v.ln_p.len() as f64);
            out.extend_from_slice(&v.ln_p);
            out.extend_from_slice(&v.eps_nuc);
            out.extend_from_slice(&v.cats);
        }
        if self.controls.conv_bdy.is_some() {
            let mut part = Vec::new();
            if let Some(b) = &self.accepted_bdys {
                #[allow(clippy::cast_precision_loss)]
                {
                    part.extend([b.dt, b.nz as f64, b.loc.len() as f64]);
                    part.extend(b.loc.iter().map(|k| *k as f64));
                }
                part.extend(b.top.iter().map(|t| f64::from(u8::from(*t))));
            }
            out.extend_from_slice(&part);
            #[allow(clippy::cast_precision_loss)]
            out.push(part.len() as f64);
        }
        if self.mesa_faces.is_some() {
            let faces = self.accepted_mesa_faces.as_deref().unwrap_or(&[]);
            out.reserve(faces.len() + 1);
            for f in faces {
                let bits = u8::from(f[0]) | (u8::from(f[1]) << 1);
                out.push(f64::from(bits));
            }
            #[allow(clippy::cast_precision_loss)]
            out.push(faces.len() as f64);
        }
        if self.mixed_faces.is_some() {
            let mixed = self.accepted_mixed.as_deref().unwrap_or(&[]);
            out.reserve(mixed.len() + 1);
            for &m in mixed {
                out.push(f64::from(u8::from(m)));
            }
            #[allow(clippy::cast_precision_loss)]
            out.push(mixed.len() as f64);
        }
        out
    }

    fn restore(&mut self, data: &[f64]) -> Result<(), String> {
        let data = if let Some(mx) = &self.mixed_faces {
            let (data, mixed) = split_mixed_faces(data)?;
            let mut g = mx
                .lock()
                .map_err(|_| "mixed_faces lock poisoned".to_owned())?;
            g.clone_from(&mixed);
            self.accepted_mixed = (!mixed.is_empty()).then_some(mixed);
            data
        } else {
            data
        };
        let data = if let Some(mf) = &self.mesa_faces {
            let (data, faces) = split_mesa_faces(data)?;
            let mut g = mf
                .lock()
                .map_err(|_| "mesa_faces lock poisoned".to_owned())?;
            g.clone_from(&faces);
            self.accepted_mesa_faces = (!faces.is_empty()).then_some(faces);
            data
        } else {
            data
        };
        let data = if self.controls.conv_bdy.is_some() {
            let (data, bdys) = split_boundaries(data)?;
            self.accepted_bdys = bdys;
            data
        } else {
            data
        };
        let (counters, data) = split_counters(data)?;
        // Restoring `self.generation` here relies on `Engine::component_list`
        // restoring `mesh` before `transport`, whose restore reads this shared
        // counter to tag restored start states.
        self.generation.store(counters[0], Ordering::Release);
        self.stats = RemeshStats {
            remeshes: counters[1],
            splits: counters[2],
            merges: counters[3],
            ratio_refused: counters[4],
            mesa_unequal_splits: counters[5],
        };
        self.plans_without_face_maps
            .store(counters[6], Ordering::Release);
        let values = match data.split_first() {
            None => None,
            Some((&n, rest)) => {
                #[allow(
                    clippy::cast_possible_truncation,
                    clippy::cast_sign_loss
                )]
                let nz = n as usize;
                let with_cats = (2 + NUM_EPS_CATEGORIES) * nz;
                if n.fract() != 0.0
                    || n < 0.0
                    || (rest.len() != 2 * nz && rest.len() != with_cats)
                {
                    return Err(format!(
                        "iterate snapshot of {} numbers for {n} cells",
                        data.len()
                    ));
                }
                Some(IterateValues {
                    ln_p: rest[..nz].to_vec(),
                    eps_nuc: rest[nz..2 * nz].to_vec(),
                    cats: rest[2 * nz..].to_vec(),
                })
            }
        };
        self.held = values;
        Ok(())
    }
}

/// Number of `u64` counter fields stored at the start of [`StarMesh`]'s
/// snapshot (`generation`, 5 `RemeshStats` fields, `plans_without_face_maps`).
const SNAP_COUNTERS: usize = 7;

/// Splits the fixed [`SNAP_COUNTERS`] header off the front of a mesh snapshot.
fn split_counters(
    data: &[f64],
) -> Result<([u64; SNAP_COUNTERS], &[f64]), String> {
    let bad = || {
        format!(
            "mesh snapshot of {} numbers: bad counters header",
            data.len()
        )
    };
    if data.len() < SNAP_COUNTERS {
        return Err(bad());
    }
    let mut vals = [0_u64; SNAP_COUNTERS];
    for (dst, &x) in vals.iter_mut().zip(&data[..SNAP_COUNTERS]) {
        if !x.is_finite() || x.fract() != 0.0 || x < 0.0 {
            return Err(bad());
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        {
            *dst = x as u64;
        }
    }
    Ok((vals, &data[SNAP_COUNTERS..]))
}

/// Clears `mixed_faces` and `accepted_bdys` inside a `"star-remesh"` snapshot
/// produced by [`StarMesh::snapshot`] and replaces `mesa_faces` with
/// `mesa_faces` (empty slice to clear, non-empty slice to seed freshly
/// computed start faces, `None` when `mesa_faces` is unattached), leaving any
/// held iterate values intact.
pub(crate) fn replace_face_caches_in_snapshot(
    data: &mut Vec<f64>,
    has_mixed: bool,
    mesa_faces: Option<&[[bool; 2]]>,
    has_conv_bdy: bool,
) -> Result<(), String> {
    let has_mesa = mesa_faces.is_some();
    let slice: &[f64] = data;
    let slice = if has_mixed {
        let (rest, _) = split_mixed_faces(slice)?;
        rest
    } else {
        slice
    };
    let slice = if has_mesa {
        let (rest, _) = split_mesa_faces(slice)?;
        rest
    } else {
        slice
    };
    let slice = if has_conv_bdy {
        let (rest, _) = split_boundaries(slice)?;
        rest
    } else {
        slice
    };
    let held_len = slice.len();
    data.truncate(held_len);
    if has_conv_bdy {
        data.push(0.0);
    }
    if let Some(faces) = mesa_faces {
        data.reserve(faces.len() + 1);
        for f in faces {
            let bits = u8::from(f[0]) | (u8::from(f[1]) << 1);
            data.push(f64::from(bits));
        }
        #[allow(clippy::cast_precision_loss)]
        data.push(faces.len() as f64);
    }
    if has_mixed {
        data.push(0.0);
    }
    Ok(())
}

/// Clears the serialized face and convective-boundary caches
/// (`mixed_faces`, `mesa_faces`, and `accepted_bdys`) inside a `"star-remesh"`
/// component snapshot produced by [`StarMesh::snapshot`], leaving any held
/// iterate values intact. Applying the modified snapshot via
/// `Engine::restore` atomically clears both the live mutexes and the
/// `accepted_*` fields instead of overwriting a prior in-place `g.clear()`.
#[cfg(test)]
pub(crate) fn clear_face_caches_in_snapshot(
    data: &mut Vec<f64>,
    has_mixed: bool,
    has_mesa: bool,
    has_conv_bdy: bool,
) -> Result<(), String> {
    replace_face_caches_in_snapshot(
        data,
        has_mixed,
        has_mesa.then_some(&[][..]),
        has_conv_bdy,
    )
}

/// Splits the boundary part off the end of a mesh snapshot (see
/// [`StarMesh`]'s `snapshot`): the rest and the boundaries.
fn split_boundaries(
    data: &[f64],
) -> Result<(&[f64], Option<StepBoundaries>), String> {
    let bad =
        || format!("mesh snapshot of {} numbers: no boundary part", data.len());
    let (&len, rest) = data.split_last().ok_or_else(bad)?;
    let count = |x: f64| -> Result<usize, String> {
        if x.fract() != 0.0 || x < 0.0 {
            return Err(bad());
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(x as usize)
    };
    let n = count(len)?;
    if n > rest.len() {
        return Err(bad());
    }
    let (rest, part) = rest.split_at(rest.len() - n);
    if part.is_empty() {
        return Ok((rest, None));
    }
    if part.len() < 3 {
        return Err(bad());
    }
    let (nz, nb) = (count(part[1])?, count(part[2])?);
    if part.len() != 3 + 2 * nb {
        return Err(bad());
    }
    let loc = part[3..3 + nb]
        .iter()
        .map(|x| count(*x))
        .collect::<Result<Vec<_>, _>>()?;
    let top = part[3 + nb..].iter().map(|x| *x != 0.0).collect();
    Ok((
        rest,
        Some(StepBoundaries {
            dt: part[0],
            nz,
            loc,
            top,
        }),
    ))
}

/// Splits the encoded [`StarMesh::mesa_faces`] part off the end of a mesh
/// snapshot: the remaining slice and the decoded `[bool; 2]` flags.
fn split_mesa_faces(data: &[f64]) -> Result<(&[f64], Vec<[bool; 2]>), String> {
    let bad = || {
        format!(
            "mesh snapshot of {} numbers: bad mesa_faces part",
            data.len()
        )
    };
    let (&len, rest) = data.split_last().ok_or_else(bad)?;
    if len.fract() != 0.0 || len < 0.0 {
        return Err(bad());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = len as usize;
    if n > rest.len() {
        return Err(bad());
    }
    let (rest, part) = rest.split_at(rest.len() - n);
    let mut faces = Vec::with_capacity(n);
    for &x in part {
        if x.fract() != 0.0 || !(0.0..=3.0).contains(&x) {
            return Err(bad());
        }
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        let bits = x as u8;
        faces.push([bits & 1 != 0, bits & 2 != 0]);
    }
    Ok((rest, faces))
}

/// Splits the encoded [`StarMesh::mixed_faces`] part off the end of a mesh
/// snapshot: the remaining slice and the decoded `bool` flags.
fn split_mixed_faces(data: &[f64]) -> Result<(&[f64], Vec<bool>), String> {
    let bad = || {
        format!(
            "mesh snapshot of {} numbers: bad mixed_faces part",
            data.len()
        )
    };
    let (&len, rest) = data.split_last().ok_or_else(bad)?;
    if len.fract() != 0.0 || len < 0.0 {
        return Err(bad());
    }
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let n = len as usize;
    if n > rest.len() {
        return Err(bad());
    }
    let (rest, part) = rest.split_at(rest.len() - n);
    let mut mixed = Vec::with_capacity(n);
    for &x in part {
        if x != 0.0 && x != 1.0 {
            return Err(bad());
        }
        mixed.push(x != 0.0);
    }
    Ok((rest, mixed))
}

/// `j_rot` and cell masses of the state entering a mass change.
/// A try's entering `j_rot` (cm^2 s^-1), cell masses (g), and `ln_r`
/// (before `update_radius`, matching `adjust_mass.f90:432, 513, 1242`).
type EnteringRotation = (Vec<f64>, Vec<f64>, Vec<f64>);

impl StarMesh {
    /// Before a try's mass change: with rotation, the mixing's factors of
    /// the entering state recorded ([`crate::rotation::MixingRotationRecord`])
    /// and its `j_rot` and cell masses returned for
    /// [`StarMesh::carry_j_rot`].
    fn rotation_before<P: MathPolicy>(
        &self,
        state: &State,
    ) -> Result<Option<EnteringRotation>, EngineError> {
        let fail = |message: String| EngineError::Component {
            component: "star-mesh",
            message,
        };
        match (&self.rotation, state.j_rot.as_deref()) {
            (None, None) => Ok(None),
            (None, Some(_)) => Err(fail(
                "the state carries j_rot but the mesh has no rotation".into(),
            )),
            (Some(_), None) => Err(fail(
                "rotation is on but the state carries no j_rot".into(),
            )),
            (Some(r), Some(j)) => {
                if self.wind.rule
                    != crate::wind_mesh::WindMassRule::MesaThreeRegion
                {
                    return Err(fail(
                        "rotation: j_rot crosses a mass change only by MESA's \
                         three-region rule (adjust_mass.f90)"
                            .into(),
                    ));
                }
                r.record.record::<P>(&r.structure, state).map_err(fail)?;
                Ok(Some((j.to_vec(), state.dm.clone(), state.ln_r.clone())))
            }
        }
    }

    /// `j_rot` through the mass change just made, as MESA's
    /// `do_adjust_mass` sets it ([`crate::rotation_mass::carry_j_rot`]),
    /// from the entering `old_j` and cell masses `old_dm`, the signed
    /// change `dm` (g) and the revised mesh of the change.
    fn carry_j_rot(
        &mut self,
        state: &mut State,
        mut old_j: Vec<f64>,
        old_dm: &[f64],
        old_ln_r: &[f64],
        dm: f64,
        accreted_j: f64,
    ) -> Result<(), EngineError> {
        let fail = |message: String| EngineError::Component {
            component: "star-mesh",
            message,
        };
        let Some(r) = self.rotation.as_mut() else {
            return Ok(());
        };
        let Some(rev) = self.wind.last_revised() else {
            // No change made (`dm = 0`): `j_rot` stays.
            state.j_rot = Some(old_j);
            return Ok(());
        };
        let kb = rev.k_b;
        let new_dm: Vec<f64> = (0..old_dm.len())
            .map(|k| if k < kb { rev.dm_target[k] } else { old_dm[k] })
            .collect();
        // `old_xmstar`, then `new_xmstar = old_xmstar/frac` with
        // `frac = old_xmstar/new_xmstar` (`adjust_mass.f90:260-265`).
        let old_x: f64 = old_dm.iter().sum();
        let new_x = old_x / (old_x / (old_x + dm));
        let mc = state.inner.m;
        let change = crate::rotation_mass::MassChange {
            old_dm,
            new_dm: &new_dm,
            dm: &rev.dm_target,
            q: &rev.q,
            k_const_mass: kb,
            delta_m: dm,
            old_mstar: old_x + mc,
            new_mstar: new_x + mc,
            m_center: mc,
        };
        let mut j_controls = r.j_lost;
        if j_controls.use_accreted_material_j {
            j_controls.accreted_material_j = Some(accreted_j);
        } else if accreted_j != 0.0 {
            return Err(fail(format!(
                "non-zero accreted_j ({accreted_j:e}) passed while \
                 use_accreted_material_j is false"
            )));
        }
        let r_face: Vec<f64> = old_ln_r
            .iter()
            .map(|&l| spyres_next_num::Exact::exp(l))
            .collect();
        let m_face = crate::rotation::enclosed_masses(state);
        let out = crate::rotation_mass::carry_j_rot_with_omega(
            &mut old_j,
            &change,
            &j_controls,
            &r_face,
            &m_face,
            &r.structure.controls,
            crate::consts::G,
        )
        .map_err(fail)?;
        if out.used_omega_fallback {
            r.ledger.record_omega_fallback();
        }
        r.adjust_j_q.set(state, dm, out.adjust_j_q);
        r.ledger.add_try(out.j_lost);
        state.j_rot = Some(old_j);
        Ok(())
    }
}

impl<P: MathPolicy> RowContributor<P> for StarMesh {
    type Scratch = ();
}

impl StarMesh {
    /// [`Mesh::plan`] without the timing.
    fn plan_inner(
        &mut self,
        state: &State,
    ) -> Result<Option<MeshPlan>, EngineError> {
        if !self.enabled {
            return Ok(None);
        }
        if self.hold_plan.load(Ordering::Relaxed) {
            return Ok(None);
        }
        if self.skip_first_plan {
            self.skip_first_plan = false;
            // Values held for this state are not for a later one.
            self.held = None;
            drop(self.plan_inputs.lock().ok().and_then(|mut g| g.take()));
            return Ok(None);
        }
        let nz = state.n_zones();
        let n_cats = if self.controls.burn.is_some() {
            NUM_EPS_CATEGORIES * nz
        } else {
            0
        };
        let held = self
            .held
            .as_ref()
            .filter(|v| {
                v.ln_p.len() == nz
                    && v.eps_nuc.len() == nz
                    && v.cats.len() == n_cats
            })
            .map(|v| (v.ln_p.clone(), v.eps_nuc.clone(), v.cats.clone()));
        let (ln_p, e, eps, cats) = if let Some((ln_p, eps, cats)) = held {
            // The row's values are not needed: drop them, so that they
            // cannot be taken for a later state.
            drop(self.plan_inputs.lock().ok().and_then(|mut g| g.take()));
            (ln_p, None, eps, cats)
        } else {
            let (ln_p, e, eps, cats) = self.plan_micro(state)?;
            (ln_p, Some(e), eps, cats)
        };
        let (mut ops, rezone_dm) = if self.mesa_planner && self.smooth_planner {
            return Err(err(
                "mesa_planner and smooth_planner are mutually exclusive"
                    .to_owned(),
            ));
        } else if self.mesa_planner {
            (self.mesa_ops(state, &ln_p, &eps, &cats)?, Vec::new())
        } else if self.smooth_planner {
            if state.u.is_some() && !self.amr.use_split_merge_amr {
                return Err(err(
                    "smooth_planner does not remap Riemann velocity u"
                        .to_owned(),
                ));
            }
            let t = self.targets(state, &ln_p, &eps, &cats)?;
            self.smooth_ops(state, &t)?
        } else {
            let t = self.targets(state, &ln_p, &eps, &cats)?;
            let inp = if self.mesa_merge {
                Some(self.mesa_input(state, &ln_p, &eps, &cats)?)
            } else {
                None
            };
            let merges = inp
                .as_ref()
                .map(crate::mesa_plan::Merges::new)
                .transpose()
                .map_err(err)?;
            (self.plan_ops(state, &t, merges.as_ref())?, Vec::new())
        };
        if self.controls.ratio_splits
            && !self.mesa_planner
            && !self.smooth_planner
        {
            self.smooth_ratio(state, &mut ops)?;
            let n = ops
                .iter()
                .map(|op| match *op {
                    CellOp::Keep(_) | CellOp::Merge(..) => 1,
                    CellOp::Split(_, n) | CellOp::Rezone(_, _, n) => n,
                })
                .sum();
            check_nz(&self.controls, n)?;
        }
        if ops.iter().all(|o| matches!(o, CellOp::Keep(_))) {
            return Ok(None);
        }
        let e = match e {
            Some(e) => e,
            None => self.replaced_e(state, &ops)?,
        };
        let mut dm = Vec::with_capacity(ops.len() + 8);
        let mut rz = 0usize;
        for op in &ops {
            match *op {
                CellOp::Keep(k) => dm.push(state.dm[k]),
                CellOp::Split(k, n) => {
                    #[allow(clippy::cast_precision_loss)]
                    let d = state.dm[k] / n as f64;
                    dm.extend(std::iter::repeat_n(d, n));
                }
                CellOp::Merge(k, n) => {
                    dm.push(state.dm[k..k + n].iter().sum());
                }
                CellOp::Rezone(..) => {
                    dm.extend_from_slice(&rezone_dm[rz]);
                    rz += 1;
                }
            }
        }
        self.ops = ops;
        self.rezone_dm = rezone_dm;
        self.old_dm.clone_from(&state.dm);
        self.old_e = e;
        if self.plan_e_fault != 0.0 {
            for v in &mut self.old_e {
                *v *= 1.0 + self.plan_e_fault;
            }
        }
        Ok(Some(MeshPlan { dm }))
    }

    /// Specific internal energy (erg g^-1) of the cells of `state` that
    /// `ops` split or merge, evaluated exactly (the remap's energy target);
    /// `NaN` in every other kept cell, which the remap does not read
    /// (with `split_slopes`, a split's neighbours are evaluated too).
    fn replaced_e(
        &mut self,
        state: &State,
        ops: &[CellOp],
    ) -> Result<Vec<f64>, EngineError> {
        let nz = state.n_zones();
        let ns = state.x.n_species();
        // `split_slopes` widens splits to their neighbours; `Rezone` always
        // reads its neighbours' energies for `limited_slope`.
        let wide = usize::from(self.controls.split_slopes);
        let mut cells: Vec<usize> = ops
            .iter()
            .flat_map(|op| match *op {
                CellOp::Keep(_) => 0..0,
                CellOp::Split(k, _) => {
                    k.saturating_sub(wide)..(k + 1 + wide).min(nz)
                }
                CellOp::Merge(k, n) => k..k + n,
                CellOp::Rezone(k, n, _) => {
                    k.saturating_sub(1)..(k + n + 1).min(nz)
                }
            })
            .collect();
        if !cells.is_empty() {
            cells.sort_unstable();
            cells.dedup();
        }
        let mut e = vec![f64::NAN; nz];
        self.plan_cells.1 += cells.len() as u64;
        if cells.is_empty() {
            return Ok(e);
        }
        let mut b = ThermoBatch {
            ln_rho: cells.iter().map(|&k| state.ln_rho[k]).collect(),
            ln_t: cells.iter().map(|&k| state.ln_t[k]).collect(),
            x: SpeciesMajor::zeros(ns, cells.len()),
            ..ThermoBatch::default()
        };
        for (j, &k) in cells.iter().enumerate() {
            for s in 0..ns {
                b.x.set(s, j, state.x.get(s, k));
            }
            let (a, z) = abar_zbar(&self.net.species, &state.x, k);
            b.abar.push(a);
            b.zbar.push(z);
        }
        let eos =
            self.eos_batch(BatchKey::new(state.model_number, PLAN_CHUNK), &b)?;
        for (j, &k) in cells.iter().enumerate() {
            e[k] = eos.e.val[j];
        }
        Ok(e)
    }

    /// For each new cell of the last plan, the old cell it keeps.
    fn moved_map(&self) -> Vec<Option<usize>> {
        let mut map = Vec::new();
        for op in &self.ops {
            match *op {
                CellOp::Keep(k) => map.push(Some(k)),
                CellOp::Split(_, n) | CellOp::Rezone(_, _, n) => {
                    map.extend(std::iter::repeat_n(None, n));
                }
                CellOp::Merge(..) => map.push(None),
            }
        }
        map
    }

    /// `ln P`, `e`, `eps_nuc` and (with [`MeshControls::burn`]) the
    /// categories of every cell of `state`: from
    /// [`StarMesh::plan_inputs`] where they belong to the cell's inputs
    /// bit for bit, evaluated elsewhere.
    #[allow(clippy::type_complexity)]
    fn plan_micro(
        &mut self,
        state: &State,
    ) -> Result<(Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>), EngineError> {
        const W: usize = NUM_EPS_CATEGORIES;
        let nz = state.n_zones();
        let ns = state.x.n_species();
        let want_cats = self.controls.burn.is_some();
        let given = self.plan_inputs.lock().ok().and_then(|mut g| g.take());
        let same = |a: f64, b: f64| a.to_bits() == b.to_bits();
        let (mut ln_p, mut e, mut eps, mut cats, cells): (
            _,
            _,
            _,
            _,
            Vec<usize>,
        ) = match given {
            Some(g)
                if g.ln_rho.len() == nz
                    && g.exact.len() == nz
                    && g.x.n_species() == ns
                    && (!want_cats || g.eps_cats.len() == W * nz) =>
            {
                let cells = (0..nz)
                    .filter(|&k| {
                        !(g.exact[k]
                            && same(g.ln_rho[k], state.ln_rho[k])
                            && same(g.ln_t[k], state.ln_t[k])
                            && (0..ns).all(|s| {
                                same(g.x.get(s, k), state.x.get(s, k))
                            }))
                    })
                    .collect();
                (g.ln_p, g.e, g.eps_nuc, g.eps_cats, cells)
            }
            _ => (
                vec![0.0; nz],
                vec![0.0; nz],
                vec![0.0; nz],
                vec![0.0; if want_cats { W * nz } else { 0 }],
                (0..nz).collect(),
            ),
        };
        self.plan_cells.0 += (nz - cells.len()) as u64;
        self.plan_cells.1 += cells.len() as u64;
        if cells.is_empty() {
            return Ok((ln_p, e, eps, cats));
        }
        let mut b = ThermoBatch::default();
        if cells.len() == nz {
            fill_thermo_batch(&self.net.species, state, &mut b);
        } else {
            b.ln_rho = cells.iter().map(|&k| state.ln_rho[k]).collect();
            b.ln_t = cells.iter().map(|&k| state.ln_t[k]).collect();
            b.x = SpeciesMajor::zeros(ns, cells.len());
            for (j, &k) in cells.iter().enumerate() {
                for s in 0..ns {
                    b.x.set(s, j, state.x.get(s, k));
                }
                let (a, z) = abar_zbar(&self.net.species, &state.x, k);
                b.abar.push(a);
                b.zbar.push(z);
            }
        }
        let key = BatchKey::new(state.model_number, PLAN_CHUNK);
        let eos = self.eos_batch(key, &b)?;
        if self.net.network().reads_eta() {
            // The degeneracy this EOS batch just left in the side table,
            // for the weak rates (#2205).
            if let Some(o) = self.eos.as_deref() {
                o.fill_eta(&mut b).map_err(|e| err(format!("EOS: {e}")))?;
            }
        }
        let mut w = CostCounters::default();
        spyres_next_micro::chunked::eval_chunked::<Exact, CompiledNetwork>(
            self.net.network(),
            key,
            &b,
            &mut self.net_out,
            &mut self.hints.0,
            &mut w,
            spyres_next_micro::chunked::DEFAULT_CHUNK,
        )
        .map_err(|e| err(format!("network: {e}")))?;
        for (j, &k) in cells.iter().enumerate() {
            ln_p[k] = eos.ln_p.val[j];
            e[k] = eos.e.val[j];
            eps[k] = self.net_out.eps_nuc.val[j];
            if want_cats {
                cats[k * W..(k + 1) * W].copy_from_slice(
                    &self.net_out.eps_cats[j * W..(j + 1) * W],
                );
            }
        }
        Ok((ln_p, e, eps, cats))
    }
}

impl StarMesh {
    fn amr_plan(
        &mut self,
        state: &State,
    ) -> Result<Option<MeshPlan>, EngineError> {
        let nz = state.n_zones();
        let opacity = if self.amr.split_merge_amr_logtau_zoning {
            // Left in place: a retry plans again from the same state.
            let held = self
                .plan_inputs
                .lock()
                .ok()
                .and_then(|g| g.as_ref().map(|p| p.kap.clone()));
            held.filter(|k| k.len() == nz).ok_or_else(|| {
                err("split_merge_amr_logtau_zoning: no opacities of the \
                     state to remesh"
                    .to_owned())
            })?
        } else {
            vec![0.0; nz]
        };
        let ns = state.x.n_species();
        let eos_ref = self
            .eos
            .as_deref()
            .ok_or_else(|| err("remeshing is off".to_owned()))?;
        let mut b = ThermoBatch::default();
        fill_thermo_batch(&self.net.species, state, &mut b);
        let mut eos_out = EosOut::default();
        let mut w = CostCounters::default();
        Provider::<Exact>::eval_batch(
            eos_ref,
            BatchKey::new(state.model_number, PLAN_CHUNK),
            &b,
            &mut eos_out,
            &mut (),
            &mut w,
        )
        .map_err(|e| err(format!("EOS: {e}")))?;

        let xmstar: f64 = state.dm.iter().sum();
        let mut m = vec![0.0; nz];
        let mut dq = vec![0.0; nz];
        let mut q = vec![0.0; nz];
        let mut acc = state.inner.m;
        for k in (0..nz).rev() {
            acc += state.dm[k];
            m[k] = acc;
            dq[k] = state.dm[k] / xmstar;
            q[k] = (acc - state.inner.m) / xmstar;
        }
        let r: Vec<f64> = state.ln_r.iter().map(|&v| Exact::exp(v)).collect();
        let rmid: Vec<f64> = (0..nz)
            .map(|k| {
                let r_in = if k + 1 == nz { state.inner.r } else { r[k + 1] };
                spyres_next_num::roots::cbrt_near(
                    0.5 * (r_in * r_in * r_in + r[k] * r[k] * r[k]),
                )
            })
            .collect();
        let rho: Vec<f64> =
            state.ln_rho.iter().map(|&v| Exact::exp(v)).collect();
        let t: Vec<f64> = state.ln_t.iter().map(|&v| Exact::exp(v)).collect();
        let cgrav_held = self.cgrav.as_ref().map(|c| c.held());
        let cgrav: Vec<f64> = (0..nz)
            .map(|k| {
                cgrav_held.as_ref().map_or_else(
                    || crate::cgrav::at(&[], k),
                    |cg| crate::cgrav::at(cg, k),
                )
            })
            .collect();
        let csound: Vec<f64> = (0..nz)
            .map(|k| {
                let cs2 = eos_out.gamma1.val[k]
                    * Exact::exp(eos_out.ln_p.val[k] - state.ln_rho[k]);
                if cs2 > 0.0 && cs2.is_finite() {
                    cs2.sqrt()
                } else {
                    0.0
                }
            })
            .collect();
        let xa: Vec<Vec<f64>> = (0..nz)
            .map(|k| (0..ns).map(|s| state.x.get(s, k)).collect())
            .collect();
        let old_e = eos_out.e.val.clone();
        // MESA's `tau(k)` at the outer face of cell `k` (`get_tau`,
        // `star_utils.f90:871-901`).
        let mut tau = vec![self.amr_tau_surf; nz];
        for k in 1..nz {
            tau[k] = tau[k - 1]
                + state.dm[k - 1] * opacity[k - 1]
                    / (4.0 * std::f64::consts::PI * rmid[k - 1] * rmid[k - 1]);
        }

        let mut amr_state = crate::amr::AmrState {
            dm: state.dm.clone(),
            m,
            dq,
            q,
            r,
            rmid,
            ln_r: state.ln_r.clone(),
            ln_t: state.ln_t.clone(),
            t,
            rho,
            lnd: state.ln_rho.clone(),
            energy: eos_out.e.val,
            lum: state.lum.clone(),
            xa,
            u: state.u.clone(),
            v: state.vel.clone(),
            v_center: 0.0,
            j_rot: state.j_rot.clone(),
            alpha_rti: state
                .fields
                .iter()
                .find(|f| f.name == crate::rti::ALPHA_FIELD)
                .map(|f| f.values.clone()),
            cgrav,
            alpha_mlt: vec![0.0; nz],
            d_mix: vec![0.0; nz],
            mlt_vc: vec![0.0; nz],
            csound,
            tau,
            opacity,
            has_undergone_remesh: vec![false; nz],
            r_center: state.inner.r,
            m_center: state.inner.m,
            l_center: state.inner.l,
            xmstar,
            num_hydro_merges: 0,
            num_hydro_splits: 0,
        };

        struct StarMeshAmrEos<'a> {
            eos: &'a OracleEos,
            species: &'a crate::species::Species,
            model_number: u64,
            next_key: u32,
            stalls: AmrStalls,
        }

        impl crate::amr::AmrEos for StarMeshAmrEos<'_> {
            fn solve_ln_t_for_energy(
                &mut self,
                cell: usize,
                xa: &[f64],
                rho: f64,
                target_e: f64,
                ln_t_guess: f64,
            ) -> Result<f64, String> {
                let ns = xa.len();
                let mut x_sm = SpeciesMajor::zeros(ns, 1);
                for (s, &xv) in xa.iter().enumerate() {
                    x_sm.set(s, 0, xv);
                }
                let (abar, zbar) = abar_zbar(self.species, &x_sm, 0);
                let ln_rho = Exact::ln(rho);
                let (ln_t, stalled) = amr_ln_t(target_e, ln_t_guess, |ln_t| {
                    let b = ThermoBatch {
                        first_zone: cell,
                        ln_rho: vec![ln_rho],
                        ln_t: vec![ln_t],
                        abar: vec![abar],
                        zbar: vec![zbar],
                        x: x_sm.clone(),
                        eta: Vec::new(),
                    };
                    let mut out = EosOut::default();
                    let mut w = CostCounters::default();
                    let key = BatchKey::new(
                        self.model_number,
                        PLAN_CHUNK + 700 + self.next_key,
                    );
                    self.next_key = self.next_key.wrapping_add(1);
                    Provider::<Exact>::eval_batch(
                        self.eos,
                        key,
                        &b,
                        &mut out,
                        &mut (),
                        &mut w,
                    )
                    .map_err(|e| e.to_string())?;
                    Ok((out.e.val[0], out.e.d_ln_t[0]))
                })
                .map_err(|e| format!("AMR EOS: {e} at cell {cell}"))?;
                if let Some(rel) = stalled {
                    self.stalls.add(rel);
                }
                Ok(ln_t)
            }
        }

        let mut adapter = StarMeshAmrEos {
            eos: eos_ref,
            species: &self.net.species,
            model_number: state.model_number,
            next_key: 0,
            stalls: AmrStalls::default(),
        };
        let stats = crate::amr::remesh_split_merge(
            &mut amr_state,
            &self.amr,
            &mut adapter,
        )
        .map_err(err)?;
        if let Ok(mut held) = self.amr_stalls.lock() {
            held.merge(adapter.stalls);
        }
        if stats.num_split == 0
            && stats.num_merge == 0
            && stats.emergency_splits == 0
            && stats.emergency_merges == 0
        {
            return Ok(None);
        }
        let dm = amr_state.dm.clone();
        self.old_dm = state.dm.clone();
        self.old_e = old_e;
        self.amr_pending = Some((amr_state, stats));
        Ok(Some(MeshPlan { dm }))
    }

    fn amr_remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        amr_state: crate::amr::AmrState,
        stats: crate::amr::AmrStats,
    ) -> Result<EstimatorTerm, EngineError> {
        if self.old_dm != from.dm || amr_state.dm != plan.dm {
            return Err(err("AMR remap without a matching plan".to_owned()));
        }
        if from.fields.iter().any(|f| {
            !(f.policy == RemapPolicy::FacePoint
                || (f.name == crate::rti::ALPHA_FIELD
                    && f.policy == RemapPolicy::Conserved))
        }) {
            return Err(err(
                "AMR remap only supports FacePoint ZoneFields (and alpha_RTI)"
                    .to_owned(),
            ));
        }
        let nz = amr_state.nz();
        let mut fields = Vec::with_capacity(from.fields.len());
        if !from.fields.is_empty() {
            let mut same = vec![None; nz];
            let mut old_m = 0.0;
            let mut new_m = 0.0;
            let mut j = 0;
            for (k, &dm_new) in amr_state.dm.iter().enumerate() {
                while j + 1 < from.dm.len() && old_m < new_m {
                    old_m += from.dm[j];
                    j += 1;
                }
                if (old_m - new_m).abs() == 0.0 {
                    same[k] = Some(j);
                }
                new_m += dm_new;
            }
            for f in &from.fields {
                let values = if f.name == crate::rti::ALPHA_FIELD {
                    amr_state.alpha_rti.clone().unwrap_or_else(|| vec![0.0; nz])
                } else {
                    crate::conv_speed::remap_faces(
                        &from.dm,
                        &f.values,
                        &amr_state.dm,
                        &same,
                    )
                    .map_err(err)?
                };
                fields.push(ZoneField {
                    name: f.name,
                    owner: f.owner,
                    policy: f.policy,
                    values,
                });
            }
        }
        let ns = from.x.n_species();
        let mut x = SpeciesMajor::zeros(ns, nz);
        for (k, row) in amr_state.xa.iter().enumerate().take(nz) {
            for (s, &val) in row.iter().enumerate().take(ns) {
                x.set(s, k, val);
            }
        }
        let c_from = self.cgrav.as_ref().map(|c| c.held()).unwrap_or_default();
        let out = State {
            dm: amr_state.dm,
            ln_rho: amr_state.lnd,
            ln_t: amr_state.ln_t,
            ln_r: amr_state.ln_r,
            lum: amr_state.lum,
            vel: amr_state.v,
            u: amr_state.u,
            j_rot: amr_state.j_rot,
            x,
            age: from.age,
            dt: from.dt,
            model_number: from.model_number,
            inner: spyres_next_engine::state::InnerBoundary {
                m: amr_state.m_center,
                r: amr_state.r_center,
                l: amr_state.l_center,
            },
            fields,
        };
        let eg0 = grav_energy(from, &c_from);
        let eg1 = grav_energy(&out, &amr_state.cgrav);
        let value = if eg0 == 0.0 {
            0.0
        } else {
            ((eg1 - eg0) / eg0).abs()
        };
        *to = out;
        if let Ok(mut r) = self.old_energy.lock() {
            *r = Some(OldEnergy {
                dm: self.old_dm.clone(),
                e: self.old_e.clone(),
                moved: vec![None; nz],
            });
        }
        if let Ok(mut r) = self.remap_record.lock() {
            *r = Some(RemapRecord {
                old_e: self.old_e.clone(),
                moved: vec![None; nz],
                pe_shift: 0.0,
                pe_clamped: 0,
                degenerate_cells: 0,
                cgrav_old: c_from,
                cgrav_new: amr_state.cgrav,
            });
        }
        self.old_state = None;
        self.last_ln_t_shift.clear();
        self.generation.fetch_add(1, Ordering::AcqRel);
        if self.once {
            self.enabled = false;
        }
        self.stats.remeshes += 1;
        self.stats.splits += (stats.num_split + stats.emergency_splits) as u64;
        self.stats.merges += (stats.num_merge + stats.emergency_merges) as u64;
        Ok(EstimatorTerm {
            source: ErrorSource::Remap,
            value,
        })
    }
}

/// Relax-only deferral gate: returns `true` when not forcing the final
/// end-of-relax remesh and finite `|dE_grav| > |L_surf * dt|`.
#[inline]
fn should_defer_relax_remesh(
    d_e_grav: f64,
    l_surf: f64,
    dt: f64,
    force_final: bool,
) -> bool {
    if force_final {
        return false;
    }
    let l_dt = l_surf.abs() * dt.abs();
    d_e_grav.is_finite() && l_dt.is_finite() && d_e_grav.abs() > l_dt
}

impl<P: MathPolicy> Mesh<P> for StarMesh {
    fn carries_cell_velocity(&self) -> bool {
        self.amr.use_split_merge_amr
    }

    fn plan(
        &mut self,
        state: &State,
        _budget: &ErrorBudget,
    ) -> Result<Option<MeshPlan>, EngineError> {
        self.last_remap_deferred = false;
        self.ops.clear();
        self.rezone_dm.clear();
        self.amr_pending = None;
        if let Some(slot) = &self.hold_until_model {
            let until = slot.load(Ordering::Relaxed);
            if state.model_number < until {
                self.held = None;
                drop(self.plan_inputs.lock().ok().and_then(|mut g| g.take()));
                return Ok(None);
            }
        }
        if self.amr.use_split_merge_amr && self.enabled {
            if self.hold_plan.load(Ordering::Relaxed) {
                return Ok(None);
            }
            if self.skip_first_plan {
                self.skip_first_plan = false;
                return Ok(None);
            }
            return self.amr_plan(state);
        }
        let debug = std::env::var("STAR_REMESH_DEBUG").is_ok();
        let t0 = std::time::Instant::now();
        let out = self.plan_inner(state);
        if debug && self.enabled {
            eprintln!(
                "remesh-plan: model {} {:.3} ms, ratio splits refused {}",
                state.model_number,
                t0.elapsed().as_secs_f64() * 1e3,
                self.stats.ratio_refused
            );
        }
        out
    }

    fn remap(
        &mut self,
        plan: &MeshPlan,
        from: &State,
        to: &mut State,
        _work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        self.last_remap_deferred = false;
        if let Some((amr_state, stats)) = self.amr_pending.take() {
            return self.amr_remap(plan, from, to, amr_state, stats);
        }
        if self.old_dm != from.dm || self.ops.is_empty() {
            return Err(err("remap without a matching plan".into()));
        }
        let degen_splits = self.degenerate_split_mask(from)?;
        let (mut out, mut groups) =
            self.reconstruct(from, plan.dm.len(), degen_splits.as_deref())?;
        self.last_degen_splits = degen_splits;
        let degenerate = self.degenerate_groups(
            from,
            groups.len(),
            self.last_degen_splits.as_deref(),
        )?;
        let (cgrav_from, cgrav_out) =
            self.cgrav_profiles(from.n_zones(), out.n_zones())?;
        let (pe_shift, pe_clamped) = self.balance_potential_energy(
            from,
            &out,
            &mut groups,
            degenerate.as_deref(),
            self.last_degen_splits.as_deref(),
            (&cgrav_from, &cgrav_out),
        );
        let degenerate_cells = degenerate.as_ref().map_or(0, |d| {
            groups
                .iter()
                .zip(d)
                .filter(|(_, &on)| on)
                .map(|(g, _)| g.1)
                .sum()
        });
        if let (DegenerateRemap::Mesa, Some(d)) =
            (self.controls.degenerate, degenerate.as_deref())
        {
            self.keep_degenerate_ln_t(
                from,
                &mut out,
                &groups,
                d,
                self.last_degen_splits.as_deref(),
            );
            let mut on = d.iter();
            groups.retain(|_| !on.next().copied().unwrap_or(false));
        }
        let reconstructed = out.ln_t.clone();
        {
            let _t = spyres_next_micro::timers::guard(
                spyres_next_micro::timers::Slot::RemeshEnergy,
            );
            self.solve_energy(&mut out, &groups)?;
        }
        if self.merged_ln_t_fault != 0.0 {
            // The first cell of the heaviest group (split or merged)
            // takes the fault, so that it does not land in an outer cell
            // too light to show in the balance (`#2225`).
            if let Some(&(f, _, _)) = groups
                .iter()
                .max_by(|a, b| out.dm[a.0].total_cmp(&out.dm[b.0]))
            {
                out.ln_t[f] += self.merged_ln_t_fault;
            }
        }
        if std::env::var("STAR_REMESH_DEBUG").is_ok() {
            if let Some(ds) = self.last_degen_splits.as_deref() {
                let mut gidx = 0_usize;
                let mut rz = 0_usize;
                for op in &self.ops {
                    match *op {
                        CellOp::Keep(_) => {}
                        CellOp::Split(k, n) if ds[k] && n >= 2 => {
                            let (first, gn, target) = groups[gidx];
                            let dln_t =
                                (out.ln_t[first] - reconstructed[first]).abs();
                            let ns = out.x.n_species();
                            let mut b_tp = ThermoBatch {
                                first_zone: first,
                                ln_rho: out.ln_rho[first..first + gn].to_vec(),
                                ln_t: reconstructed[first..first + gn].to_vec(),
                                abar: Vec::with_capacity(gn),
                                zbar: Vec::with_capacity(gn),
                                x: SpeciesMajor::zeros(ns, gn),
                                eta: Vec::new(),
                            };
                            for c in 0..gn {
                                for s in 0..ns {
                                    b_tp.x.set(s, c, out.x.get(s, first + c));
                                }
                                let (a, z) = abar_zbar(
                                    &self.net.species,
                                    &out.x,
                                    first + c,
                                );
                                b_tp.abar.push(a);
                                b_tp.zbar.push(z);
                            }
                            let mut b_tp10 = b_tp.clone();
                            for t in &mut b_tp10.ln_t {
                                *t -= crate::consts::LN10;
                            }
                            let e_tp: f64 = self
                                .eos_batch(
                                    BatchKey::new(
                                        out.model_number,
                                        PLAN_CHUNK + 650,
                                    ),
                                    &b_tp,
                                )?
                                .e
                                .val
                                .iter()
                                .enumerate()
                                .map(|(c, &v)| out.dm[first + c] * v)
                                .sum();
                            let e_tp10: f64 = self
                                .eos_batch(
                                    BatchKey::new(
                                        out.model_number,
                                        PLAN_CHUNK + 651,
                                    ),
                                    &b_tp10,
                                )?
                                .e
                                .val
                                .iter()
                                .enumerate()
                                .map(|(c, &v)| out.dm[first + c] * v)
                                .sum();
                            let diff = e_tp - target;
                            let heat = e_tp - e_tp10;
                            let ratio = diff / heat;
                            eprintln!(
                                "DEGEN_SPLIT model={} parent={k} first={first} n={gn} dlnT={dln_t:.3e} diff={diff:.3e} heat={heat:.3e} diff_over_heat={ratio:.3e}",
                                from.model_number,
                            );
                            gidx += 1;
                        }
                        CellOp::Split(_, n) if self.controls.split_slopes => {
                            gidx += n;
                        }
                        CellOp::Rezone(k, m, _) => {
                            gidx += rezone_group_spans(
                                &self.old_dm,
                                k,
                                m,
                                &self.rezone_dm[rz],
                                Some(ds),
                            )
                            .len();
                            rz += 1;
                        }
                        CellOp::Split(_, _) | CellOp::Merge(_, _) => {
                            gidx += 1;
                        }
                    }
                }
            }
        }
        self.last_ln_t_shift = out
            .ln_t
            .iter()
            .zip(&reconstructed)
            .map(|(a, b)| a - b)
            .collect();
        let (eg0, eg1) = (
            grav_energy(from, &cgrav_from),
            grav_energy(&out, &cgrav_out),
        );
        let d_e_grav = eg1 - eg0;
        if let Some(counter) = &self.defer_large_grav_during_relax {
            let l_surf = from.lum.first().copied().unwrap_or(0.0);
            if should_defer_relax_remesh(
                d_e_grav,
                l_surf,
                from.dt,
                self.force_final_remesh.load(Ordering::Relaxed),
            ) {
                counter.fetch_add(1, Ordering::Relaxed);
                self.last_remap_deferred = true;
                self.last_ln_t_shift.clear();
                self.last_degen_splits = None;
                self.old_state = None;
                *to = from.clone();
                return Ok(EstimatorTerm::zero(ErrorSource::Remap));
            }
        }
        let value = (d_e_grav / eg0).abs();
        if std::env::var("STAR_REMESH_DEBUG").is_ok() {
            let mut fresh = vec![false; out.n_zones()];
            for &(f, n, _) in &groups {
                fresh[f..f + n].iter_mut().for_each(|v| *v = true);
            }
            let (new_max, _) = self.hydro_residual(&out, &fresh)?;
            let (_, old_med) =
                self.hydro_residual(from, &vec![false; from.n_zones()])?;
            eprintln!(
                "remesh: model {} {} -> {} cells dE_grav {:.3e} erg = {:.3e} L dt hydro new-cell max {:.3e} old median {:.3e} degenerate cells {}",
                from.model_number,
                from.n_zones(),
                out.n_zones(),
                eg1 - eg0,
                (eg1 - eg0) / (from.lum[0] * from.dt),
                new_max,
                old_med,
                degenerate_cells
            );
        }
        *to = out;
        if let Ok(mut r) = self.old_energy.lock() {
            *r = Some(OldEnergy {
                dm: self.old_dm.clone(),
                e: self.old_e.clone(),
                moved: self.moved_map(),
            });
        }
        if let Ok(mut r) = self.remap_record.lock() {
            *r = Some(RemapRecord {
                old_e: self.old_e.clone(),
                moved: self.moved_map(),
                pe_shift,
                pe_clamped,
                degenerate_cells,
                cgrav_old: cgrav_from,
                cgrav_new: cgrav_out,
            });
        }
        self.old_state = Some(from.clone());
        self.generation.fetch_add(1, Ordering::AcqRel);
        if self.once {
            self.enabled = false;
        }
        self.stats.remeshes += 1;
        for op in &self.ops {
            match op {
                CellOp::Split(..) => self.stats.splits += 1,
                CellOp::Merge(..) => self.stats.merges += 1,
                CellOp::Rezone(_, m, n) => {
                    if n >= m {
                        self.stats.splits += 1;
                    }
                    if n <= m {
                        self.stats.merges += 1;
                    }
                }
                CellOp::Keep(_) => {}
            }
        }
        Ok(EstimatorTerm {
            source: ErrorSource::Remap,
            value,
        })
    }

    fn estimate(&self) -> EstimatorTerm {
        EstimatorTerm::zero(ErrorSource::Mesh)
    }

    fn last_remap_deferred(&self) -> bool {
        self.last_remap_deferred
    }

    fn change_mass(
        &mut self,
        state: &mut State,
        dm: f64,
        rate: &MassRate,
        work: &mut CostCounters,
    ) -> Result<EstimatorTerm, EngineError> {
        let before = self.rotation_before::<P>(state)?;
        let term = <WindMesh as Mesh<P>>::change_mass(
            &mut self.wind,
            state,
            dm,
            rate,
            work,
        )?;
        if let Some((old_j, old_dm, old_ln_r)) = before {
            self.carry_j_rot(
                state,
                old_j,
                &old_dm,
                &old_ln_r,
                dm,
                rate.accreted_j,
            )?;
        }
        // MESA sets the mixing information, `alpha_mlt` with it, on the
        // try's state after its mass change (`evolve.f90:569-632`,
        // `hydro_vars.f90:571-573`); a retry loses a different mass.
        if let Some(slot) = &self.alpha_slot {
            slot.form(state).map_err(|message| EngineError::Component {
                component: "star-mesh",
                message,
            })?;
        }
        Ok(term)
    }

    fn take_mass_map(&mut self) -> Option<MassMap> {
        <WindMesh as Mesh<P>>::take_mass_map(&mut self.wind)
    }

    /// The carried vector (a past Newton solution) on the new mesh by the
    /// same reconstruction as the state, with the last remap's energy-solve
    /// change of `ln T` added in the solved cells. The engine starts each
    /// Newton solve from the integrator's prediction out of these vectors,
    /// also after a remesh when it does not trust that prediction for the
    /// error estimate, so the shift changes trajectories (1.3M, mesh 1.0:
    /// fewer Newton iterations, measures in the seventh digit; `#2222`).
    /// `Ok(None)` before any remap.
    ///
    /// # Errors
    /// A vector that does not fit the layout, or a plan whose cell count
    /// is not the last remap's (the plan and the shift would belong to
    /// different remeshes).
    fn remap_vector(
        &self,
        plan: &MeshPlan,
        layout: &Layout,
        from: &[f64],
    ) -> Result<Option<Vec<f64>>, EngineError> {
        let Some(mut old) = self.old_state.clone() else {
            return Ok(None);
        };
        let fail = |message: String| EngineError::Component {
            component: "star-mesh",
            message,
        };
        if self.last_ln_t_shift.len() != plan.dm.len() {
            return Err(fail(format!(
                "carried vector: plan of {} cells, last remap made {}",
                plan.dm.len(),
                self.last_ln_t_shift.len()
            )));
        }
        layout.scatter(from, &mut old)?;
        let (mut new, _) = self.reconstruct(
            &old,
            plan.dm.len(),
            self.last_degen_splits.as_deref(),
        )?;
        // The remapped state's cells in solved groups had their `ln T`
        // moved by the energy solve; move the carried vector's by the same
        // amount, so that past and present agree in those cells to first
        // order (an energy solve per carried vector would be exact, at an
        // EOS batch each).
        for (t, d) in new.ln_t.iter_mut().zip(&self.last_ln_t_shift) {
            *t += d;
        }
        let mut out = vec![0.0; plan.dm.len() * layout.block_size()];
        layout.gather(&new, &mut out)?;
        Ok(Some(out))
    }

    /// The composition goes through [`StarMesh::reconstruct`] as the
    /// state's does (`#2226`).
    fn remap_composition(
        &self,
        plan: &MeshPlan,
        x: &SpeciesMajor,
    ) -> Result<Option<SpeciesMajor>, EngineError> {
        let Some(mut old) = self.old_state.clone() else {
            return Ok(None);
        };
        if x.n_zones() != old.n_zones() || x.n_species() != old.x.n_species() {
            return Ok(None);
        }
        old.x = x.clone();
        let (new, _) = self.reconstruct(
            &old,
            plan.dm.len(),
            self.last_degen_splits.as_deref(),
        )?;
        // The largest relative change of a carried species mass
        // (`#2226`): what the map does not keep enters BDF2 with weight `b`.
        let mut worst: f64 = 0.0;
        for sp in 0..x.n_species() {
            let m0: f64 =
                (0..old.n_zones()).map(|k| old.dm[k] * x.get(sp, k)).sum();
            let m1: f64 = (0..new.n_zones())
                .map(|k| new.dm[k] * new.x.get(sp, k))
                .sum();
            if m0 > 0.0 {
                worst = worst.max(((m1 - m0) / m0).abs());
            }
        }
        crate::diag::set("carry_x", format!("{worst:.3e}"));
        Ok(Some(new.x))
    }

    /// Kept cells are copied bit for bit and the energy solve sets only
    /// split and merged cells, so each kept cell names its old index.
    fn moved_cells(&self) -> Option<Vec<Option<usize>>> {
        Some(self.moved_map())
    }
}

impl StarMesh {
    /// Per-old-cell mask of degenerate cells (`eta >= REMAP_ETA_LIMIT`)
    /// inside multi-child splits (with [`MeshControls::split_slopes`]) and
    /// `Rezone` stretches under [`DegenerateRemap::Pe`]. Returns `Ok(None)`
    /// when inactive or when the plan has none (zero extra EOS calls).
    fn degenerate_split_mask(
        &self,
        from: &State,
    ) -> Result<Option<Vec<bool>>, EngineError> {
        if self.controls.degenerate != DegenerateRemap::Pe {
            return Ok(None);
        }
        let mut parents: Vec<usize> = self
            .ops
            .iter()
            .flat_map(|op| match *op {
                CellOp::Split(k, n) if self.controls.split_slopes && n >= 2 => {
                    k..k + 1
                }
                CellOp::Rezone(k, m, _) => k..k + m,
                _ => 0..0,
            })
            .collect();
        if parents.is_empty() {
            return Ok(None);
        }
        parents.sort_unstable();
        parents.dedup();
        let ns = from.x.n_species();
        let sub = State {
            dm: parents.iter().map(|&k| from.dm[k]).collect(),
            ln_rho: parents.iter().map(|&k| from.ln_rho[k]).collect(),
            ln_t: parents.iter().map(|&k| from.ln_t[k]).collect(),
            ln_r: parents.iter().map(|&k| from.ln_r[k]).collect(),
            lum: parents.iter().map(|&k| from.lum[k]).collect(),
            vel: None,
            u: None,
            j_rot: None,
            x: {
                let mut x = SpeciesMajor::zeros(ns, parents.len());
                for (j, &k) in parents.iter().enumerate() {
                    for s in 0..ns {
                        x.set(s, j, from.x.get(s, k));
                    }
                }
                x
            },
            age: from.age,
            dt: from.dt,
            model_number: from.model_number,
            inner: from.inner,
            fields: Vec::new(),
        };
        let mut b = ThermoBatch::default();
        fill_thermo_batch(&self.net.species, &sub, &mut b);
        self.eos_batch(BatchKey::new(from.model_number, PLAN_CHUNK + 599), &b)?;
        let eos = self
            .eos
            .as_deref()
            .ok_or_else(|| err("remeshing is off".into()))?;
        eos.fill_eta(&mut b).map_err(|e| err(format!("EOS: {e}")))?;
        if b.eta.len() != parents.len() {
            return Err(err("EOS returned no degeneracy".into()));
        }
        let mut mask = vec![false; from.n_zones()];
        for (j, &k) in parents.iter().enumerate() {
            if b.eta[j][0] >= REMAP_ETA_LIMIT {
                mask[k] = true;
            }
        }
        Ok(Some(mask))
    }

    /// For each energy group of this plan (in [`StarMesh::reconstruct`]'s
    /// order), whether its old cell (MESA's `comes_from`) is degenerate,
    /// `eta >= `[`REMAP_ETA_LIMIT`] (`mesh_adjust.f90:1403`), with `eta`
    /// from the EOS at the old cell; `None` with
    /// [`MeshControls::degenerate`] off.
    fn degenerate_groups(
        &self,
        from: &State,
        n_groups: usize,
        degen_splits: Option<&[bool]>,
    ) -> Result<Option<Vec<bool>>, EngineError> {
        if self.controls.degenerate == DegenerateRemap::Off {
            return Ok(None);
        }
        let mut old = Vec::with_capacity(n_groups);
        let mut rz = 0usize;
        for op in &self.ops {
            match *op {
                CellOp::Keep(_) => {}
                CellOp::Split(k, n)
                    if self.controls.split_slopes
                        && !degen_splits.is_some_and(|ds| ds[k]) =>
                {
                    old.extend(std::iter::repeat_n(k, n));
                }
                CellOp::Split(k, _) | CellOp::Merge(k, _) => old.push(k),
                CellOp::Rezone(k, m, _) => {
                    let rdm = &self.rezone_dm[rz];
                    let cf = rezone_comes_from(&from.dm, k, m, rdm);
                    let spans =
                        rezone_group_spans(&from.dm, k, m, rdm, degen_splits);
                    for (start, _, degen_src) in spans {
                        old.push(degen_src.unwrap_or(cf[start]));
                    }
                    rz += 1;
                }
            }
        }
        if old.len() != n_groups {
            return Err(err("energy groups and operations disagree".into()));
        }
        if old.is_empty() {
            return Ok(Some(Vec::new()));
        }
        let mut cells = old.clone();
        cells.dedup();
        let eos = self
            .eos
            .as_deref()
            .ok_or_else(|| err("remeshing is off".into()))?;
        let (etas, stale) = eos
            .eta_at_zones(&from.ln_rho, &from.ln_t, &from.x, &cells)
            .map_err(|e| err(format!("EOS: {e}")))?;
        if std::env::var("STAR_REMESH_DEBUG").is_ok() {
            eprintln!(
                "remesh degenerate_groups model={} cells={} stale={stale}",
                from.model_number,
                cells.len()
            );
        }
        Ok(Some(
            old.iter()
                .map(|k| {
                    let j = cells.partition_point(|c| c < k);
                    etas[j] >= REMAP_ETA_LIMIT
                })
                .collect(),
        ))
    }

    /// MESA's `ln T` of a degenerate new cell (`do1_lnT`,
    /// `mesh_adjust.f90:1371-1381, 1403-1405`): the old cells' mass average
    /// of `ln T` over the new cell. A split cell lies inside its parent and
    /// takes the parent's `ln T`; a merged cell already holds the average
    /// ([`StarMesh::reconstruct`]), as do the children of a sloped split.
    fn keep_degenerate_ln_t(
        &self,
        from: &State,
        out: &mut State,
        groups: &[(usize, usize, f64)],
        degenerate: &[bool],
        degen_splits: Option<&[bool]>,
    ) {
        let mut at = 0;
        let mut rz = 0_usize;
        for op in &self.ops {
            match *op {
                CellOp::Keep(_) => {}
                CellOp::Split(_, n) if self.controls.split_slopes => at += n,
                CellOp::Rezone(k, m, _) => {
                    at += rezone_group_spans(
                        &self.old_dm,
                        k,
                        m,
                        &self.rezone_dm[rz],
                        degen_splits,
                    )
                    .len();
                    rz += 1;
                }
                CellOp::Merge(..) => at += 1,
                CellOp::Split(k, _) => {
                    if degenerate[at] {
                        let (first, n, _) = groups[at];
                        out.ln_t[first..first + n].fill(from.ln_t[k]);
                    }
                    at += 1;
                }
            }
        }
    }

    /// Returns pre-remesh and post-remesh per-face `cgrav` profiles aligned
    /// with `from` (`from_n` zones) and `out` (`out_n` zones) via `self.ops`:
    /// `Keep(k)` copies `k`, `Split(k, n)` copies parent `k` to all `n`
    /// children, and `Merge(start, _)` copies outer face `start`. Empty when
    /// `self.cgrav` is `None`. Fails closed if the held profile does not match
    /// `from_n` or if `self.ops` does not produce `out_n` entries.
    fn cgrav_profiles(
        &self,
        from_n: usize,
        out_n: usize,
    ) -> Result<(Vec<f64>, Vec<f64>), EngineError> {
        let Some(c) = &self.cgrav else {
            return Ok((Vec::new(), Vec::new()));
        };
        let c_from = c.held();
        if c_from.len() != from_n {
            return Err(err(format!(
                "other_cgrav: {} values for {from_n} pre-remesh faces",
                c_from.len()
            )));
        }
        let mut c_out = Vec::with_capacity(out_n);
        let mut rz = 0usize;
        for op in &self.ops {
            match *op {
                CellOp::Keep(k) => c_out.push(c_from[k]),
                CellOp::Split(k, n) => {
                    c_out.extend(std::iter::repeat_n(c_from[k], n));
                }
                CellOp::Merge(start, _) => c_out.push(c_from[start]),
                CellOp::Rezone(k, m, _) => {
                    for cf in rezone_comes_from(
                        &self.old_dm,
                        k,
                        m,
                        &self.rezone_dm[rz],
                    ) {
                        c_out.push(c_from[cf]);
                    }
                    rz += 1;
                }
            }
        }
        if c_out.len() != out_n {
            return Err(err(format!(
                "other_cgrav: mapped {} values for {out_n} post-remesh faces",
                c_out.len()
            )));
        }
        Ok((c_from, c_out))
    }

    /// MESA's total-energy balance of a remap (`do1_lnT`,
    /// `mesh_adjust.f90:1430-1480`): each split or merged new cell's energy
    /// target becomes `e_avg + delta`, with `delta = pe_avg - pe_new`
    /// limited to `max_rel_delta_ie * e_avg` in size, where `e_avg` and
    /// `pe_avg` are the old material's specific internal and potential
    /// energies averaged over the new cell's mass and `pe_new` the new
    /// cell's (`-G (m_k/r_k + m_{k+1}/r_{k+1}) / 2`, the form of the
    /// structure rows, kinetic energy zero). Adds `dm delta` of every new
    /// cell to its group's target; returns the total added (erg) and the
    /// number of cells (or sloped splits) the cap limited. Nothing with the
    /// control at `0`.
    ///
    /// Without `split_slopes` the children of a split form one group, so
    /// the energy solve gives them one temperature and only the sum of
    /// their (each capped) deltas acts: in effect the correction is
    /// already pooled over the split, with MESA's cap per child.
    ///
    /// With `split_slopes` each child is its own group, and MESA's delta
    /// per child would add a second, false slope to the children's
    /// energies: `pe_parent - pe_child` changes across the parent by about
    /// the gradient of `-G m / r`, so one child is heated and the other
    /// cooled by up to three times the energy slope, a heat flow nothing
    /// in the star causes. Towards the centre the outer child is the
    /// heated one, which reverses the temperature slope inside the split
    /// (measured on a 16 Msun model). The correction conserves
    /// the total energy when the mesh moves mass in the potential, a
    /// property of the split as a whole, so here it is pooled (`#2225`,
    /// a departure from `mesh_adjust.f90:1474-1478`): the uncapped deltas
    /// are summed over the children, the sum per unit mass is capped at
    /// `max_rel_delta_ie` times the children's mean energy target, and
    /// every child gets that same delta, or none if it would make any
    /// child's energy non-positive.
    fn balance_potential_energy(
        &self,
        from: &State,
        out: &State,
        groups: &mut [(usize, usize, f64)],
        degenerate: Option<&[bool]>,
        degen_splits: Option<&[bool]>,
        (cgrav_from, cgrav_out): (&[f64], &[f64]),
    ) -> (f64, usize) {
        let cap = self.controls.max_rel_delta_ie;
        if cap == 0.0 {
            return (0.0, 0);
        }
        // Departure from MESA (#2383): a degenerate group takes no
        // potential-energy term ([`DegenerateRemap`]).
        let skip = |g: usize| degenerate.is_some_and(|d| d[g]);
        let pe_old = cell_specific_pe_cgrav(
            &from.dm,
            &from.ln_r,
            (from.inner.m, from.inner.r),
            cgrav_from,
        );
        let pe_new = cell_specific_pe_cgrav(
            &out.dm,
            &out.ln_r,
            (out.inner.m, out.inner.r),
            cgrav_out,
        );
        let (mut shift, mut clamped) = (0.0, 0);
        let mut at = 0;
        let mut rz = 0usize;
        for op in &self.ops {
            match *op {
                CellOp::Keep(_) => {}
                CellOp::Rezone(k, m, n) => {
                    let rdm = &self.rezone_dm[rz];
                    rz += 1;
                    let spans =
                        rezone_group_spans(&from.dm, k, m, rdm, degen_splits);
                    let mut fo = Vec::with_capacity(m + 1);
                    fo.push(0.0);
                    for i in 0..m {
                        fo.push(fo[i] + from.dm[k + i]);
                    }
                    // Pool the potential-energy shift across the non-degenerate
                    // cells of the stretch, with the same cap and positivity
                    // guard as sloped splits (`#2225`, `#2383`, `#2462`).
                    let first = at;
                    let (mut d_all, mut e_all, mut w_all) = (0.0, 0.0, 0.0);
                    let mut cell_top = vec![0.0; n + 1];
                    for j in 0..n {
                        cell_top[j + 1] = if j + 1 == n {
                            fo[m]
                        } else {
                            cell_top[j] + rdm[j]
                        };
                    }
                    for (start, len, _) in spans {
                        if !skip(at) && len == 1 {
                            let top = cell_top[start];
                            let bot = cell_top[start + 1];
                            let mut oi = 0;
                            while oi + 1 < m && fo[oi + 1] <= top {
                                oi += 1;
                            }
                            let (mut pe_sum, mut w_sum) = (0.0, 0.0);
                            let mut idx = oi;
                            while idx < m && fo[idx] < bot {
                                let lo = fo[idx].max(top);
                                let hi = fo[idx + 1].min(bot);
                                let w = hi - lo;
                                if w > 0.0 {
                                    pe_sum += w * pe_old[k + idx];
                                    w_sum += w;
                                }
                                idx += 1;
                            }
                            let g = &groups[at];
                            let i_new = g.0;
                            let pe_avg = pe_sum / w_sum;
                            d_all += out.dm[i_new] * (pe_avg - pe_new[i_new]);
                            e_all += g.2;
                            w_all += out.dm[i_new];
                        }
                        at += 1;
                    }
                    if w_all > 0.0 {
                        let max = e_all / w_all * cap;
                        let mut delta = d_all / w_all;
                        if delta.abs() > max {
                            delta = max.copysign(delta);
                            clamped += 1;
                        }
                        if (first..at).any(|q| {
                            !skip(q)
                                && groups[q].2 / out.dm[groups[q].0] + delta
                                    <= 0.0
                        }) {
                            delta = 0.0;
                        }
                        for q in first..at {
                            if !skip(q) {
                                let g = &mut groups[q];
                                g.2 += out.dm[g.0] * delta;
                                shift += out.dm[g.0] * delta;
                            }
                        }
                    }
                }
                CellOp::Split(k, n)
                    if self.controls.split_slopes
                        && !degen_splits.is_some_and(|ds| ds[k]) =>
                {
                    // One group per child, in order.
                    let kids = &mut groups[at..at + n];
                    let skipped = skip(at);
                    at += n;
                    if skipped {
                        continue;
                    }
                    let (mut dm, mut e_sum, mut d_sum) = (0.0, 0.0, 0.0);
                    for g in kids.iter() {
                        let i = g.0;
                        dm += out.dm[i];
                        e_sum += g.2;
                        d_sum += out.dm[i] * (pe_old[k] - pe_new[i]);
                    }
                    let max = e_sum / dm * cap;
                    let mut delta = d_sum / dm;
                    if delta.abs() > max {
                        delta = max.copysign(delta);
                        clamped += 1;
                    }
                    if kids.iter().any(|g| g.2 / out.dm[g.0] + delta <= 0.0) {
                        delta = 0.0;
                    }
                    for g in kids.iter_mut() {
                        g.2 += out.dm[g.0] * delta;
                        shift += out.dm[g.0] * delta;
                    }
                }
                CellOp::Split(k, _) | CellOp::Merge(k, _) => {
                    if skip(at) {
                        at += 1;
                        continue;
                    }
                    let g = &mut groups[at];
                    at += 1;
                    let (first, n, _) = *g;
                    // The old material of new cell `i`: one old cell for a
                    // split, all of them for a merge.
                    let (e_avg, pe_avg) = match *op {
                        CellOp::Merge(_, m) => {
                            let dm: f64 = from.dm[k..k + m].iter().sum();
                            let w = |v: &[f64]| -> f64 {
                                (k..k + m)
                                    .map(|j| from.dm[j] * v[j])
                                    .sum::<f64>()
                                    / dm
                            };
                            (w(&self.old_e), w(&pe_old))
                        }
                        _ => (self.old_e[k], pe_old[k]),
                    };
                    for i in first..first + n {
                        let max = e_avg * cap;
                        let mut delta = pe_avg - pe_new[i];
                        if delta.abs() > max {
                            delta = max.copysign(delta);
                            clamped += 1;
                        }
                        // MESA keeps `e_avg` when the corrected energy is
                        // not positive (`mesh_adjust.f90:1483`).
                        if e_avg + delta <= 0.0 {
                            delta = 0.0;
                        }
                        g.2 += out.dm[i] * delta;
                        shift += out.dm[i] * delta;
                    }
                }
            }
        }
        (shift, clamped)
    }

    /// The face velocities `v` of `from` on the new cells `new_dm` of this
    /// plan ([`crate::velocity::remap`]): a face keeps its velocity when
    /// its cell and the cell above are kept, as MESA's `unchanged_type`
    /// test (`mesh_adjust.f90:2207-2216`); a new cell comes from its
    /// operation's first old cell (a split cell's parent).
    fn remap_velocities(
        &self,
        from: &State,
        v: &[f64],
        new_dm: &[f64],
    ) -> Result<Vec<f64>, String> {
        let mut kept: Vec<Option<usize>> = Vec::with_capacity(new_dm.len());
        let mut comes_from = Vec::with_capacity(new_dm.len());
        let mut rz = 0usize;
        for op in &self.ops {
            match *op {
                CellOp::Keep(k) => {
                    kept.push(Some(k));
                    comes_from.push(k);
                }
                CellOp::Merge(k, _) => {
                    kept.push(None);
                    comes_from.push(k);
                }
                CellOp::Split(k, n) => {
                    kept.extend(std::iter::repeat_n(None, n));
                    comes_from.extend(std::iter::repeat_n(k, n));
                }
                CellOp::Rezone(k, m, n) => {
                    kept.extend(std::iter::repeat_n(None, n));
                    comes_from.extend(rezone_comes_from(
                        &from.dm,
                        k,
                        m,
                        &self.rezone_dm[rz],
                    ));
                    rz += 1;
                }
            }
        }
        let copy: Vec<Option<usize>> = (0..kept.len())
            .map(|k| match (kept[k], k.checked_sub(1).map(|j| kept[j])) {
                (Some(o), None | Some(Some(_))) => Some(o),
                _ => None,
            })
            .collect();
        crate::velocity::remap(&from.dm, v, new_dm, &copy, &comes_from)
    }

    /// The old cell each new cell of this plan comes from (MESA's
    /// `comes_from`): a kept or merged cell's first old cell, a split
    /// cell's parent.
    fn comes_from(&self) -> Vec<usize> {
        let mut out = Vec::new();
        let mut rz = 0usize;
        for op in &self.ops {
            match *op {
                CellOp::Keep(k) | CellOp::Merge(k, _) => out.push(k),
                CellOp::Split(k, n) => out.extend(std::iter::repeat_n(k, n)),
                CellOp::Rezone(k, m, _) => {
                    out.extend(rezone_comes_from(
                        &self.old_dm,
                        k,
                        m,
                        &self.rezone_dm[rz],
                    ));
                    rz += 1;
                }
            }
        }
        out
    }

    /// The state on the new mesh before the energy solve, and the groups
    /// of new cells whose temperatures the solve sets. Kept cells are
    /// copied bit for bit.
    #[allow(clippy::too_many_lines)]
    fn reconstruct(
        &self,
        from: &State,
        nn: usize,
        degen_splits: Option<&[bool]>,
    ) -> Result<(State, Groups), EngineError> {
        if from
            .fields
            .iter()
            .any(|f| f.policy != RemapPolicy::FacePoint)
        {
            return Err(err(
                "fields other than face points are not remapped".into()
            ));
        }
        let nz = from.n_zones();
        if self.old_e.len() != nz {
            return Err(err("reconstruction without a matching plan".into()));
        }
        let ns = from.x.n_species();
        let mf = face_masses(&from.dm);
        let mc: Vec<f64> = (0..nz).map(|k| mf[k] - 0.5 * from.dm[k]).collect();
        let centre = |v: &[f64], m: f64| -> f64 {
            if m >= mc[0] {
                return v[0];
            }
            if m <= mc[nz - 1] {
                return v[nz - 1];
            }
            let k = mc.partition_point(|&x| x > m);
            let f = (m - mc[k]) / (mc[k - 1] - mc[k]);
            v[k] + f * (v[k - 1] - v[k])
        };
        let cube = |r: f64| r * r * r;
        let mut out = State {
            dm: Vec::with_capacity(nn),
            ln_rho: Vec::with_capacity(nn),
            ln_t: Vec::with_capacity(nn),
            ln_r: Vec::with_capacity(nn),
            lum: Vec::with_capacity(nn),
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(ns, nn),
            age: from.age,
            dt: from.dt,
            model_number: from.model_number,
            inner: from.inner,
            fields: Vec::new(),
        };
        let mut groups: Groups = Vec::new();
        let mut rz = 0usize;
        for op in &self.ops {
            let first = out.dm.len();
            match *op {
                CellOp::Keep(k) => {
                    out.dm.push(from.dm[k]);
                    out.ln_rho.push(from.ln_rho[k]);
                    out.ln_t.push(from.ln_t[k]);
                    out.ln_r.push(from.ln_r[k]);
                    out.lum.push(from.lum[k]);
                    for s in 0..ns {
                        out.x.set(s, first, from.x.get(s, k));
                    }
                }
                CellOp::Split(k, n) => {
                    let linear = self
                        .controls
                        .split_linear_x
                        .then(|| linear_composition(&from.dm, &from.x, k));
                    let (r_out, l_out) =
                        (Exact::exp(from.ln_r[k]), from.lum[k]);
                    let (r_in, l_in) = if k + 1 < nz {
                        (Exact::exp(from.ln_r[k + 1]), from.lum[k + 1])
                    } else {
                        (from.inner.r, from.inner.l)
                    };
                    #[allow(clippy::cast_precision_loss)]
                    let sub = from.dm[k] / n as f64;
                    if self.controls.split_slopes {
                        let is_degen =
                            n >= 2 && degen_splits.is_some_and(|ds| ds[k]);
                        self.split_with_slopes(
                            from,
                            k,
                            n,
                            if is_degen { None } else { linear.as_ref() },
                            is_degen,
                            &mut out,
                            &mut groups,
                        )?;
                        continue;
                    }
                    for j in 0..n {
                        #[allow(clippy::cast_precision_loss)]
                        let f = j as f64 / n as f64;
                        let r3 = cube(r_out) + f * (cube(r_in) - cube(r_out));
                        #[allow(clippy::cast_precision_loss)]
                        let m = mf[k] - (j as f64 + 0.5) * sub;
                        out.dm.push(sub);
                        out.ln_r.push(if j == 0 {
                            from.ln_r[k]
                        } else {
                            Exact::ln(r3) / 3.0
                        });
                        out.lum.push(l_out + f * (l_in - l_out));
                        if self.controls.split_parent_state {
                            out.ln_rho.push(from.ln_rho[k]);
                            out.ln_t.push(from.ln_t[k]);
                        } else {
                            out.ln_rho.push(centre(&from.ln_rho, m));
                            out.ln_t.push(centre(&from.ln_t, m));
                        }
                        for s in 0..ns {
                            let v = linear.as_ref().map_or_else(
                                || from.x.get(s, k),
                                |(c0, c1)| c0[s] + c1[s] * (m - mc[k]),
                            );
                            out.x.set(s, first + j, v);
                        }
                    }
                    groups.push((first, n, from.dm[k] * self.old_e[k]));
                }
                CellOp::Merge(k, n) => {
                    let cells = k..k + n;
                    let dm: f64 = from.dm[cells.clone()].iter().sum();
                    let vol: f64 = cells
                        .clone()
                        .map(|i| from.dm[i] / Exact::exp(from.ln_rho[i]))
                        .sum();
                    let ln_t: f64 = cells
                        .clone()
                        .map(|i| from.dm[i] * from.ln_t[i])
                        .sum::<f64>()
                        / dm;
                    let e: f64 =
                        cells.clone().map(|i| from.dm[i] * self.old_e[i]).sum();
                    out.dm.push(dm);
                    out.ln_rho.push(Exact::ln(dm / vol));
                    out.ln_t.push(ln_t);
                    out.ln_r.push(from.ln_r[k]);
                    out.lum.push(from.lum[k]);
                    for s in 0..ns {
                        let v: f64 = cells
                            .clone()
                            .map(|i| from.dm[i] * from.x.get(s, i))
                            .sum::<f64>()
                            / dm;
                        out.x.set(s, first, v);
                    }
                    groups.push((first, 1, e));
                }
                CellOp::Rezone(k, m, n) => {
                    let rdm = &self.rezone_dm[rz];
                    rz += 1;
                    let mut fo = Vec::with_capacity(m + 1);
                    fo.push(0.0);
                    for i in 0..m {
                        fo.push(fo[i] + from.dm[k + i]);
                    }
                    let r_at = |i: usize, q: f64| -> f64 {
                        let ro = Exact::exp(from.ln_r[k + i]);
                        let ri = if k + i + 1 < nz {
                            Exact::exp(from.ln_r[k + i + 1])
                        } else {
                            from.inner.r
                        };
                        let (a, c) = (cube(ro), cube(ri));
                        a + q * (c - a)
                    };
                    let l_at = |i: usize, q: f64| -> f64 {
                        let li = if k + i + 1 < nz {
                            from.lum[k + i + 1]
                        } else {
                            from.inner.l
                        };
                        from.lum[k + i] + q * (li - from.lum[k + i])
                    };
                    // Limited linear slopes of specific volume, internal energy,
                    // and `ln T` per old cell (`#2462`), matching
                    // `split_with_slopes`.
                    let mut th: Vec<(f64, f64, f64)> = Vec::with_capacity(m);
                    for i in 0..m {
                        let c = k + i;
                        if c == 0 || c + 1 >= nz {
                            th.push((0.0, 0.0, 0.0));
                            continue;
                        }
                        let dm = [from.dm[c - 1], from.dm[c], from.dm[c + 1]];
                        let v = |q: usize| Exact::exp(-from.ln_rho[q]);
                        let three = |a: &[f64]| [a[c - 1], a[c], a[c + 1]];
                        let v0 = v(c);
                        let mut sv =
                            limited_slope([v(c - 1), v0, v(c + 1)], dm);
                        let se = limited_slope(three(&self.old_e), dm);
                        if !se.is_finite() {
                            return Err(err(format!(
                                "rezone of cell {c}: no energy of its neighbours for the slope"
                            )));
                        }
                        let st = limited_slope(three(&from.ln_t), dm);
                        // Monotonicity guard for `vol_q` on `[0, 1]`: requires
                        // `v0 +/- sv * dm[1] / 2 > 0`.
                        if !sv.is_finite()
                            || (sv * 0.5 * from.dm[c]).abs() >= v0
                        {
                            sv = 0.0;
                        }
                        th.push((
                            sv,
                            se,
                            if st.is_finite() { st } else { 0.0 },
                        ));
                    }
                    // Volume fraction of old cell `i` above depth fraction `q`.
                    let vol_q = |i: usize, q: f64| -> f64 {
                        let d = from.dm[k + i];
                        let frac = q
                            * (1.0
                                + th[i].0
                                    * 0.5
                                    * d
                                    * (1.0 - q)
                                    * Exact::exp(from.ln_rho[k + i]));
                        frac.clamp(0.0, 1.0)
                    };
                    let slopes: Vec<(Vec<f64>, Vec<f64>)> = (0..m)
                        .map(|i| {
                            rezone_species_slopes(
                                &from.dm,
                                &from.x,
                                k + i,
                                self.controls.max_dx_merge,
                            )
                        })
                        .collect();
                    let mut xs = vec![0.0; ns];
                    let mut cell_e = Vec::with_capacity(n);
                    let (mut top, mut oi) = (0.0, 0usize);
                    for (j, &w_dm) in rdm.iter().enumerate() {
                        let bot = if j + 1 == n { fo[m] } else { top + w_dm };
                        while oi + 1 < m && fo[oi + 1] <= top {
                            oi += 1;
                        }
                        out.dm.push(w_dm);
                        #[allow(clippy::float_cmp)]
                        if j == 0 {
                            out.ln_r.push(from.ln_r[k]);
                            out.lum.push(from.lum[k]);
                        } else if fo[oi] == top {
                            out.ln_r.push(from.ln_r[k + oi]);
                            out.lum.push(from.lum[k + oi]);
                        } else {
                            let q = (top - fo[oi]) / from.dm[k + oi];
                            out.ln_r
                                .push(Exact::ln(r_at(oi, vol_q(oi, q))) / 3.0);
                            out.lum.push(l_at(oi, q));
                        }
                        let (mut vol, mut e, mut lt, mut w_sum) =
                            (0.0, 0.0, 0.0, 0.0);
                        xs.fill(0.0);
                        let mut idx = oi;
                        while idx < m && fo[idx] < bot {
                            let lo = fo[idx].max(top);
                            let hi = fo[idx + 1].min(bot);
                            let w = hi - lo;
                            if w > 0.0 {
                                // Offset of sub-interval midpoint from old cell
                                // centre (positive towards the surface).
                                let d_mid = fo[idx] + 0.5 * from.dm[k + idx]
                                    - 0.5 * (lo + hi);
                                let (sv, se, st) = th[idx];
                                vol += w
                                    * (Exact::exp(-from.ln_rho[k + idx])
                                        + sv * d_mid);
                                e += w * (self.old_e[k + idx] + se * d_mid);
                                lt += w * (from.ln_t[k + idx] + st * d_mid);
                                let (c0, c1) = &slopes[idx];
                                for (s, xv) in xs.iter_mut().enumerate() {
                                    *xv += w * (c0[s] + c1[s] * d_mid);
                                }
                                w_sum += w;
                            }
                            idx += 1;
                        }
                        out.ln_rho.push(Exact::ln(w_sum / vol));
                        out.ln_t.push(lt / w_sum);
                        for (s, &xv) in xs.iter().enumerate() {
                            out.x.set(s, first + j, xv / w_sum);
                        }
                        cell_e.push(e);
                        top = bot;
                    }
                    // Non-degenerate new cells keep one group per cell (part B);
                    // each contiguous run overlapping any degenerate old cell
                    // is pooled into one group solving a single common `d ln T`
                    // shift (`#2462`).
                    for (start, len, _) in
                        rezone_group_spans(&from.dm, k, m, rdm, degen_splits)
                    {
                        let e_sum: f64 =
                            cell_e[start..start + len].iter().sum();
                        groups.push((first + start, len, e_sum));
                    }
                }
            }
        }
        if out.dm.len() != nn {
            return Err(err("plan and operations disagree".into()));
        }
        // Face-point fields (the convective speed, `crate::conv_speed`):
        // the outer face of each operation's first new cell is the old
        // face of its first old cell.
        let mut same = Vec::with_capacity(nn);
        for op in &self.ops {
            let (k, n) = match *op {
                CellOp::Keep(k) | CellOp::Merge(k, _) => (k, 1),
                CellOp::Split(k, n) | CellOp::Rezone(k, _, n) => (k, n),
            };
            same.push(Some(k));
            same.extend(std::iter::repeat_n(None, n - 1));
        }
        // Specific angular momentum: `adjust_omega` supplies the baseline
        // (and remains untouched for `adjust_mass`); `carry_spin` then carries
        // `w = j / r^2` across changed stretches while preserving
        // `sum j dm_bar` (`#2462`, departure from `mesh_adjust.f90:2097`).
        if let Some(j) = &from.j_rot {
            let totals = (from.dm.iter().sum(), out.dm.iter().sum());
            let mut j_new = crate::rotation_mass::adjust_omega(
                &from.dm,
                &out.dm,
                totals,
                &self.comes_from(),
                j,
            )
            .map_err(err)?;
            carry_spin(from, j, &out.dm, &out.ln_r, &mut j_new);
            out.j_rot = Some(j_new);
        }
        // Face velocities: MESA's kinetic-energy remap
        // ([`crate::velocity::remap`]).
        if let Some(v) = &from.vel {
            out.vel =
                Some(self.remap_velocities(from, v, &out.dm).map_err(err)?);
        }
        for f in &from.fields {
            let values = crate::conv_speed::remap_faces(
                &from.dm, &f.values, &out.dm, &same,
            )
            .map_err(err)?;
            out.fields.push(ZoneField {
                name: f.name,
                owner: f.owner,
                policy: f.policy,
                values,
            });
        }
        Ok((out, groups))
    }

    /// Children of old cell `k` with [`MeshControls::split_slopes`]:
    /// specific volume `v` and specific internal energy `e` linear in mass
    /// within the parent with limited slopes ([`limited_slope`]), the
    /// internal faces' `r^3` set by the children's volumes as fractions of
    /// the parent's (so the radii and densities agree, and the parent's
    /// faces stay), `ln T` the parent's until the energy solve, and each
    /// child its own energy group with target `dm e`. The children's `v`
    /// and `e` sum to the parent's up to rounding.
    #[allow(clippy::too_many_arguments)]
    fn split_with_slopes(
        &self,
        from: &State,
        k: usize,
        n: usize,
        linear: Option<&(Vec<f64>, Vec<f64>)>,
        degen_split: bool,
        out: &mut State,
        groups: &mut Groups,
    ) -> Result<(), EngineError> {
        let nz = from.n_zones();
        let ns = from.x.n_species();
        let first = out.dm.len();
        let v = |i: usize| Exact::exp(-from.ln_rho[i]);
        // The slope of `ln T` only starts the energy solve near each
        // child's answer.
        let (s_v, s_e, s_t) = if k == 0 || k + 1 >= nz {
            (0.0, 0.0, 0.0)
        } else {
            let dm = [from.dm[k - 1], from.dm[k], from.dm[k + 1]];
            let three = |a: &[f64]| [a[k - 1], a[k], a[k + 1]];
            (
                limited_slope([v(k - 1), v(k), v(k + 1)], dm),
                limited_slope(three(&self.old_e), dm),
                limited_slope(three(&from.ln_t), dm),
            )
        };
        if !s_e.is_finite() {
            return Err(err(format!(
                "split of cell {k}: no energy of its neighbours for the slope"
            )));
        }
        let r3_out = Exact::exp(3.0 * from.ln_r[k]);
        let r3_in = if k + 1 < nz {
            Exact::exp(3.0 * from.ln_r[k + 1])
        } else {
            let r = from.inner.r;
            r * r * r
        };
        #[allow(clippy::cast_precision_loss)]
        let sub = from.dm[k] / n as f64;
        // Offset of child `j`'s centre from the parent's, from the cell's
        // own mass: `m - m_c` from face masses near the surface loses
        // most of its digits (face masses ~1e33 g, cells there ~1e20 g).
        #[allow(clippy::cast_precision_loss)]
        let centre = |j: usize| {
            from.dm[k] * (n as f64 - 2.0 * j as f64 - 1.0) / (2.0 * n as f64)
        };
        let vj: Vec<f64> = (0..n).map(|j| v(k) + s_v * centre(j)).collect();
        let total: f64 = vj.iter().sum();
        let mut above = 0.0;
        for (j, &vc) in vj.iter().enumerate() {
            out.dm.push(sub);
            out.ln_r.push(if j == 0 {
                from.ln_r[k]
            } else {
                Exact::ln(r3_out + (r3_in - r3_out) * (above / total)) / 3.0
            });
            above += vc;
            #[allow(clippy::cast_precision_loss)]
            let f = j as f64 / n as f64;
            let l_in = if k + 1 < nz {
                from.lum[k + 1]
            } else {
                from.inner.l
            };
            out.lum.push(from.lum[k] + f * (l_in - from.lum[k]));
            out.ln_rho.push(-Exact::ln(vc));
            // For a degenerate split under `DegenerateRemap::Pe`, all children
            // start at the parent's `ln T` and share one pooled energy group
            // with the parent's mass fractions (`#2383`).
            out.ln_t.push(if degen_split {
                from.ln_t[k]
            } else {
                from.ln_t[k] + s_t * centre(j)
            });
            for s in 0..ns {
                let x = linear.map_or_else(
                    || from.x.get(s, k),
                    |(c0, c1)| c0[s] + c1[s] * centre(j),
                );
                out.x.set(s, first + j, x);
            }
            if !degen_split {
                groups.push((
                    first + j,
                    1,
                    sub * (self.old_e[k] + s_e * centre(j)),
                ));
            }
        }
        if degen_split {
            groups.push((first, n, from.dm[k] * self.old_e[k]));
        }
        Ok(())
    }

    /// Lab (`#2222`), for the shifted-face test: `from` remapped onto
    /// cells of masses `new_dm` (surface first, same
    /// total): composition mass-weighted over the overlapped material,
    /// density from the overlapped volume, `r^3` and `L` linear in mass
    /// within each old cell, and `ln T` solved per new cell so that its
    /// internal energy equals that of the material it holds. Cells whose
    /// faces coincide with old faces are copied bit for bit.
    ///
    /// # Errors
    /// On an EOS failure, a total mass mismatch, or no convergence.
    #[allow(clippy::too_many_lines)]
    pub fn remap_to_masses(
        &mut self,
        from: &State,
        new_dm: &[f64],
    ) -> Result<State, EngineError> {
        let nz = from.n_zones();
        let ns = from.x.n_species();
        let nn = new_dm.len();
        let total: f64 = from.dm.iter().sum();
        let total_new: f64 = new_dm.iter().sum();
        if ((total - total_new) / total).abs() > 1e-14 {
            return Err(err("new cell masses do not add up".into()));
        }
        // Old specific energies.
        let mut b = ThermoBatch::default();
        fill_thermo_batch(&self.net.species, from, &mut b);
        let e_old = self
            .eos_batch(BatchKey::new(from.model_number, PLAN_CHUNK + 100), &b)?
            .e
            .val;
        // Old faces measured from the surface (outer face of cell k).
        let mut fo = vec![0.0; nz + 1];
        for k in 0..nz {
            fo[k + 1] = fo[k] + from.dm[k];
        }
        let r_at = |k: usize, q: f64| -> f64 {
            // r^3 linear in mass across old cell k, q in [0, 1] from its
            // outer face.
            let ro = Exact::exp(from.ln_r[k]);
            let ri = if k + 1 < nz {
                Exact::exp(from.ln_r[k + 1])
            } else {
                from.inner.r
            };
            let (a, c) = (ro * ro * ro, ri * ri * ri);
            a + q * (c - a)
        };
        let l_at = |k: usize, q: f64| -> f64 {
            let li = if k + 1 < nz {
                from.lum[k + 1]
            } else {
                from.inner.l
            };
            from.lum[k] + q * (li - from.lum[k])
        };
        let mut out = from.clone();
        out.dm = new_dm.to_vec();
        out.ln_rho = vec![0.0; nn];
        out.ln_t = vec![0.0; nn];
        out.ln_r = vec![0.0; nn];
        out.lum = vec![0.0; nn];
        out.x = SpeciesMajor::zeros(ns, nn);
        let mut groups: Groups = Vec::new();
        let (mut top, mut j) = (0.0, 0usize);
        for k in 0..nn {
            let mut bot = if k + 1 == nn { fo[nz] } else { top + new_dm[k] };
            // A new face within round-off of an old face is that face, so
            // unmoved cells below moved ones are still copied bit for bit.
            let near = fo.partition_point(|&x| x < bot).min(nz);
            for c in [near.saturating_sub(1), near] {
                if (fo[c] - bot).abs() <= 1e-12 * new_dm[k] {
                    bot = fo[c];
                }
            }
            while j + 1 < nz && fo[j + 1] <= top {
                j += 1;
            }
            // Outer face of the new cell.
            #[allow(clippy::float_cmp)]
            if fo[j] == top {
                out.ln_r[k] = from.ln_r[j];
                out.lum[k] = from.lum[j];
            } else {
                let q = (top - fo[j]) / from.dm[j];
                out.ln_r[k] = Exact::ln(r_at(j, q)) / 3.0;
                out.lum[k] = l_at(j, q);
            }
            // Overlaps.
            let (mut vol, mut e, mut lt) = (0.0, 0.0, 0.0);
            let mut xs = vec![0.0; ns];
            let mut i = j;
            let mut exact = None;
            while i < nz && fo[i] < bot {
                let lo = fo[i].max(top);
                let hi = fo[i + 1].min(bot);
                let w = hi - lo;
                #[allow(clippy::float_cmp)]
                if lo == fo[i] && hi == fo[i + 1] && lo == top && hi == bot {
                    exact = Some(i);
                }
                vol += w / Exact::exp(from.ln_rho[i]);
                e += w * e_old[i];
                lt += w * from.ln_t[i];
                for (s, x) in xs.iter_mut().enumerate() {
                    *x += w * from.x.get(s, i);
                }
                i += 1;
            }
            if let Some(i) = exact {
                out.dm[k] = from.dm[i];
                out.ln_rho[k] = from.ln_rho[i];
                out.ln_t[k] = from.ln_t[i];
                for s in 0..ns {
                    out.x.set(s, k, from.x.get(s, i));
                }
            } else {
                let m = bot - top;
                out.ln_rho[k] = Exact::ln(m / vol);
                out.ln_t[k] = lt / m;
                for (s, x) in xs.iter().enumerate() {
                    out.x.set(s, k, x / m);
                }
                groups.push((k, 1, e));
            }
            top = bot;
        }
        self.solve_energy(&mut out, &groups)?;
        Ok(out)
    }

    /// Shifts `ln T` of each group's cells by a common amount so that the
    /// group's internal energy equals its target.
    /// Lab diagnostic (`#2222`): the relative hydrostatic residual
    /// `(P_k - P_{k-1}) 4 pi r_k^4 / (G m_k dm_bar_k) - 1` at interior
    /// faces; returns its largest magnitude over faces touching a flagged
    /// cell and its median magnitude over all interior faces.
    fn hydro_residual(
        &self,
        s: &State,
        flagged: &[bool],
    ) -> Result<(f64, f64), EngineError> {
        let mut b = ThermoBatch::default();
        fill_thermo_batch(&self.net.species, s, &mut b);
        let lnp = self
            .eos_batch(BatchKey::new(s.model_number, PLAN_CHUNK + 500), &b)?
            .ln_p
            .val;
        let m = face_masses(&s.dm);
        let nz = s.n_zones();
        let mut all = Vec::with_capacity(nz);
        let mut worst = 0.0_f64;
        for k in 1..nz {
            let r = Exact::exp(s.ln_r[k]);
            let dm_bar = 0.5 * (s.dm[k - 1] + s.dm[k]);
            let want = G * (m[k] + s.inner.m) * dm_bar
                / (4.0 * crate::consts::PI * r * r * r * r);
            let res = ((Exact::exp(lnp[k]) - Exact::exp(lnp[k - 1])) / want
                - 1.0)
                .abs();
            all.push(res);
            if flagged[k - 1] || flagged[k] {
                worst = worst.max(res);
            }
        }
        all.sort_by(f64::total_cmp);
        Ok((worst, all.get(all.len() / 2).copied().unwrap_or(f64::NAN)))
    }

    /// Bisects a bracket of the energy solve of one group (`group = (first
    /// cell, cells, target energy)`, batch index `j` in `b`) between the
    /// iterates `lo` (below the target) and `hi` (above), cell by cell in
    /// `ln T`, until the two ends are adjacent doubles in every cell, where
    /// the equation of state can come no closer. Newton alternates in such
    /// a bracket where the EOS energy and its derivative disagree at the
    /// scale of its rounding (a kink at an interpolation seam). Returns the
    /// closer end, its residual and the step `r_hi - r_lo` across the final
    /// bracket (erg), or `None` when that residual exceeds
    /// [`BRACKET_MAX_REL`] of the target.
    #[allow(clippy::too_many_arguments)]
    fn bisect_energy_with(
        &self,
        out: &State,
        b: &ThermoBatch,
        j: usize,
        (first, n, target): (usize, usize, f64),
        lo: &Iterate,
        hi: &Iterate,
        eval_eos: &mut dyn FnMut(
            BatchKey,
            &ThermoBatch,
        ) -> Result<EosOut, EngineError>,
    ) -> Result<Option<(Vec<f64>, f64, f64)>, EngineError> {
        let ns = out.x.n_species();
        let (mut lo, mut hi) = (lo.clone(), hi.clone());
        let mut p = ThermoBatch {
            first_zone: 0,
            ln_rho: b.ln_rho[j..j + n].to_vec(),
            ln_t: vec![0.0; n],
            abar: b.abar[j..j + n].to_vec(),
            zbar: b.zbar[j..j + n].to_vec(),
            x: SpeciesMajor::zeros(ns, n),
            eta: Vec::new(),
        };
        for c in 0..n {
            for s in 0..ns {
                p.x.set(s, c, b.x.get(s, j + c));
            }
        }
        for step in 0..128_u32 {
            let mid: Vec<f64> =
                lo.1.iter()
                    .zip(&hi.1)
                    .map(|(a, c)| a + 0.5 * (c - a))
                    .collect();
            let adjacent =
                mid.iter().zip(lo.1.iter().zip(&hi.1)).all(|(m, (a, c))| {
                    m.to_bits() == a.to_bits() || m.to_bits() == c.to_bits()
                });
            if adjacent {
                break;
            }
            p.ln_t.copy_from_slice(&mid);
            let eos = eval_eos(
                BatchKey::new(out.model_number, PLAN_CHUNK + 400 + step),
                &p,
            )?;
            let r = (0..n)
                .map(|c| out.dm[first + c] * eos.e.val[c])
                .sum::<f64>()
                - target;
            if r < 0.0 {
                lo = (r, mid);
            } else {
                hi = (r, mid);
            }
        }
        let jump = hi.0 - lo.0;
        let best = if hi.0.abs() < lo.0.abs() { hi } else { lo };
        Ok((best.0.abs() <= BRACKET_MAX_REL * target.abs())
            .then_some((best.1, best.0, jump)))
    }

    /// The smallest energy residual (erg) the solve can reach for the
    /// group of `n` cells starting at cell `first` (batch index `j` in
    /// `b`), with `de = sum dm de/dlnT` (erg).
    ///
    /// Two floors add up. (i) `ln T` is a double: the group's `ln T`
    /// moves in steps of one unit in the last place, `u = ulp(ln T)`, so
    /// the group energy moves in steps of `de u` and Newton can land no
    /// closer than half a step. (ii) The equation of state returns `e`
    /// with its own rounding, larger than one ulp of `e` because the
    /// tables are interpolated through many operations; it is measured
    /// here, at this cell, as the largest departure of the group energy
    /// from a least-squares straight line through evaluations at
    /// `ln T + i u`, where the true energy is linear to far below
    /// rounding. The limit is twice the sum, the factor two because a
    /// finite sample underestimates the largest rounding error.
    ///
    /// The iterate's own energy `e_curr` (`i = 0`) is reused, and rings
    /// `half = 2, 4, 8, 16` are evaluated progressively (`0, 4, 8, 16, 32`
    /// cumulative extra samples; `1, 5, 9, 17, 33` total points), stopping
    /// as soon as `within_resolution(r, limit)` holds. Stopping early is
    /// not looser: a group is accepted early only when `r` is already
    /// inside the bound from the current subset (starting with
    /// `2 * ulp_floor`), and any group outside that bound continues
    /// widening all the way to the full 33-point window before failing
    /// (so an early ring cannot falsely reject a point that the full
    /// window would accept).
    #[allow(clippy::too_many_arguments)]
    fn energy_resolution(
        &self,
        out: &State,
        b: &ThermoBatch,
        j: usize,
        first: usize,
        n: usize,
        de: f64,
        e_curr: f64,
        r: f64,
        target: f64,
        eval_eos: &mut dyn FnMut(
            BatchKey,
            &ThermoBatch,
        ) -> Result<EosOut, EngineError>,
    ) -> Result<f64, EngineError> {
        let ulp = |x: f64| f64::from_bits(x.abs().to_bits() + 1) - x.abs();
        let u_max = (0..n).map(|c| ulp(b.ln_t[j + c])).fold(0.0_f64, f64::max);
        let ulp_floor = 0.5 * de.abs() * u_max;
        let ns = out.x.n_species();
        let eval_offsets =
            |offsets: &[i32]| -> Result<Vec<(i32, f64)>, EngineError> {
                let pts = offsets.len();
                if pts == 0 {
                    return Ok(Vec::new());
                }
                let mut p = ThermoBatch {
                    first_zone: first,
                    ln_rho: Vec::with_capacity(pts * n),
                    ln_t: Vec::with_capacity(pts * n),
                    abar: Vec::with_capacity(pts * n),
                    zbar: Vec::with_capacity(pts * n),
                    x: SpeciesMajor::zeros(ns, pts * n),
                    eta: Vec::new(),
                };
                for &i in offsets {
                    for c in 0..n {
                        let lt = b.ln_t[j + c];
                        let u = ulp(lt);
                        let q = p.ln_t.len();
                        p.ln_rho.push(b.ln_rho[j + c]);
                        p.ln_t.push(lt + f64::from(i) * u);
                        p.abar.push(b.abar[j + c]);
                        p.zbar.push(b.zbar[j + c]);
                        for sp in 0..ns {
                            p.x.set(sp, q, b.x.get(sp, j + c));
                        }
                    }
                }
                let eos = eval_eos(
                    BatchKey::new(out.model_number, PLAN_CHUNK + 300),
                    &p,
                )?;
                let mut batch = Vec::with_capacity(pts);
                for (oi, &i) in offsets.iter().enumerate() {
                    let ei = (0..n)
                        .map(|c| out.dm[first + c] * eos.e.val[oi * n + c])
                        .sum::<f64>();
                    batch.push((i, ei));
                }
                Ok(batch)
            };
        let (limit, extra) =
            energy_resolution_progressive(ulp_floor, e_curr, r, eval_offsets)?;
        if std::env::var("STAR_REMESH_DEBUG").is_ok() {
            if extra == 0 {
                eprintln!(
                    "REMESH_ERES model={} group={first} n={n} evals=0 rel={:.3e} limit={limit:.3e} accepted=true (ulp_floor)",
                    out.model_number,
                    (r / target).abs(),
                );
            } else {
                eprintln!(
                    "REMESH_ERES model={} group={first} n={n} evals={} rel={:.3e} limit={limit:.3e} accepted={}",
                    out.model_number,
                    extra * n,
                    (r / target).abs(),
                    within_resolution(r, limit)
                );
            }
        }
        Ok(limit)
    }

    fn solve_energy(
        &self,
        out: &mut State,
        groups: &[(usize, usize, f64)],
    ) -> Result<(), EngineError> {
        self.solve_energy_observed(out, groups, |_| {})
    }

    fn solve_energy_observed(
        &self,
        out: &mut State,
        groups: &[(usize, usize, f64)],
        on_active: impl FnMut(&[usize]),
    ) -> Result<(), EngineError> {
        self.solve_energy_with_eval(out, groups, on_active, &mut |key, b| {
            self.eos_batch(key, b)
        })
    }

    #[allow(clippy::too_many_lines)]
    fn solve_energy_with_eval(
        &self,
        out: &mut State,
        groups: &[(usize, usize, f64)],
        mut on_active: impl FnMut(&[usize]),
        eval_eos: &mut dyn FnMut(
            BatchKey,
            &ThermoBatch,
        ) -> Result<EosOut, EngineError>,
    ) -> Result<(), EngineError> {
        if groups.is_empty() {
            return Ok(());
        }
        let cells: Vec<usize> =
            groups.iter().flat_map(|&(f, n, _)| f..f + n).collect();
        let ns = out.x.n_species();
        let mut b = ThermoBatch {
            first_zone: 0,
            ln_rho: cells.iter().map(|&k| out.ln_rho[k]).collect(),
            ln_t: cells.iter().map(|&k| out.ln_t[k]).collect(),
            abar: Vec::with_capacity(cells.len()),
            zbar: Vec::with_capacity(cells.len()),
            x: SpeciesMajor::zeros(ns, cells.len()),
            eta: Vec::new(),
        };
        for (j, &k) in cells.iter().enumerate() {
            for s in 0..ns {
                b.x.set(s, j, out.x.get(s, k));
            }
            let (a, z) = abar_zbar(&self.net.species, &out.x, k);
            b.abar.push(a);
            b.zbar.push(z);
        }
        let mut group_offset = Vec::with_capacity(groups.len());
        let mut off = 0_usize;
        for &(_, n, _) in groups {
            group_offset.push(off);
            off += n;
        }
        let mut active: Vec<usize> = (0..groups.len()).collect();
        let mut done = vec![false; groups.len()];
        let mut prev = vec![f64::INFINITY; groups.len()];
        let ln_t_start: Vec<f64> =
            groups.iter().map(|&(f, _, _)| out.ln_t[f]).collect();
        // Per group, the last iterate below and above the target (residual
        // and `ln T` of its cells).
        let mut below: Vec<Option<Iterate>> = vec![None; groups.len()];
        let mut above: Vec<Option<Iterate>> = vec![None; groups.len()];
        for iter in 0..30_u32 {
            on_active(&active);
            let packed = (active.len() < groups.len())
                .then(|| pack_active_batch(&b, groups, &group_offset, &active));
            let (batch_ref, active_off) = match packed.as_ref() {
                Some((p, offs)) => (p, offs.as_slice()),
                None => (&b, group_offset.as_slice()),
            };
            let eos = eval_eos(
                BatchKey::new(out.model_number, PLAN_CHUNK + 1 + iter),
                batch_ref,
            )?;
            let mut next_active = Vec::with_capacity(active.len());
            for (ai, &g) in active.iter().enumerate() {
                let (first, n, target) = groups[g];
                let j = group_offset[g];
                let ej = active_off[ai];
                let (mut e, mut de) = (0.0, 0.0);
                for i in 0..n {
                    e += out.dm[first + i] * eos.e.val[ej + i];
                    de += out.dm[first + i] * eos.e.d_ln_t[ej + i];
                }
                let r = e - target;
                if iter >= 25 && std::env::var("STAR_REMESH_DEBUG").is_ok() {
                    eprintln!(
                        "energy-solve: iter {iter} group at {first} n {n} rel {:.3e} de {de:.3e} lnT {:.6}",
                        r / target,
                        b.ln_t[j]
                    );
                }
                // From iteration 20 on, a group whose residual no longer
                // halves has stalled (`#2222`: one cell near hydrogen
                // exhaustion alternates at +-1.4e-13 relative against the
                // 1e-13 tolerance). It is accepted only when the residual
                // is within what the equation of state can resolve at
                // that cell ([`Self::energy_resolution`]); otherwise the
                // solve fails as before. Lab choice, counted.
                let lt = b.ln_t[j..j + n].to_vec();
                if r < 0.0 {
                    below[g] = Some((r, lt));
                } else if r > 0.0 {
                    above[g] = Some((r, lt));
                }
                let converged =
                    r.abs() <= self.controls.energy_tol * target.abs();
                let mut stalled = false;
                if !converged && is_stalled(iter, r, prev[g]) {
                    let limit = self.energy_resolution(
                        out, &b, j, first, n, de, e, r, target, eval_eos,
                    )?;
                    if within_resolution(r, limit) {
                        stalled = true;
                        let rel = (r / target).abs();
                        let of = r.abs() / limit;
                        self.safeguards.record(|t| {
                            t.energy_stalls += 1;
                            t.energy_stall_max_rel =
                                t.energy_stall_max_rel.max(rel);
                            t.energy_stall_max_of_limit =
                                t.energy_stall_max_of_limit.max(of);
                        });
                    }
                }
                prev[g] = r.abs();
                if converged || stalled {
                    done[g] = true;
                } else {
                    check_cold_target(
                        (first, n),
                        (b.ln_rho[j], b.ln_t[j], ln_t_start[g]),
                        (target, e, de, r),
                    )?;
                    let (next, clamped, raw_abs) = energy_step(
                        &b.ln_t[j..j + n],
                        (r, de),
                        (below[g].as_ref(), above[g].as_ref()),
                        (first, n),
                    )
                    .map_err(|e| {
                        err(format!(
                            "{e} (iter={iter}, ln_rho={:e}, ln_t={:e}, \
                             dm={:e}, r={r:e})",
                            b.ln_rho[j], b.ln_t[j], out.dm[first],
                        ))
                    })?;
                    if clamped {
                        self.safeguards.record(|t| {
                            t.energy_clamps += 1;
                            t.energy_clamp_max_shift =
                                t.energy_clamp_max_shift.max(raw_abs);
                        });
                    }
                    b.ln_t[j..j + n].copy_from_slice(&next);
                    next_active.push(g);
                }
            }
            active = next_active;
            if active.is_empty() {
                for (j, &k) in cells.iter().enumerate() {
                    out.ln_t[k] = b.ln_t[j];
                }
                return Ok(());
            }
        }
        // Out of iterations. A group whose residual kept changing sign
        // brackets its target: bisect the bracket down to adjacent doubles
        // of `ln T` and take the closer end (`#2225`). Only groups that
        // would otherwise fail the solve take this way; counted, and printed
        // in the summary.
        let mut j = 0;
        for (g, &(first, n, target)) in groups.iter().enumerate() {
            if !done[g] {
                if let (Some(lo), Some(hi)) = (&below[g], &above[g]) {
                    if let Some((t, rb, jump)) = self.bisect_energy_with(
                        out,
                        &b,
                        j,
                        (first, n, target),
                        lo,
                        hi,
                        eval_eos,
                    )? {
                        b.ln_t[j..j + n].copy_from_slice(&t);
                        done[g] = true;
                        let (rel, jrel) =
                            ((rb / target).abs(), (jump / target).abs());
                        self.safeguards.record(|s| {
                            s.energy_brackets += 1;
                            s.energy_bracket_max_rel =
                                s.energy_bracket_max_rel.max(rel);
                            s.energy_bracket_max_jump =
                                s.energy_bracket_max_jump.max(jrel);
                        });
                        crate::diag::set(
                            "remesh_energy",
                            format!("group at cell {first} ({n} cells) bisected: residual {rel:.3e}, change across the last double {jrel:.3e} of the group energy"),
                        );
                    }
                }
            }
            j += n;
        }
        if done.iter().all(|d| *d) {
            for (j, &k) in cells.iter().enumerate() {
                out.ln_t[k] = b.ln_t[j];
            }
            return Ok(());
        }
        let left = done.iter().filter(|d| !**d).count();
        let first_left = groups
            .iter()
            .zip(&done)
            .find(|(_, d)| !**d)
            .map(|(g, _)| *g);
        let detail =
            first_left.map_or_else(String::new, |(first, n, target)| {
                let dm: f64 = out.dm[first..first + n].iter().sum();
                let rho = Exact::exp(out.ln_rho[first]);
                let t_guess = Exact::exp(out.ln_t[first]);
                let e_target = target / dm;
                let (mut new_pos, mut old_pos) = (0usize, 0usize);
                let mut parents: Option<(usize, usize)> = None;
                for op in &self.ops {
                    let (old_n, new_n) = match *op {
                        CellOp::Keep(_) => (1, 1),
                        CellOp::Split(_, k) => (1, k),
                        CellOp::Merge(_, k) => (k, 1),
                        CellOp::Rezone(_, m, k) => (m, k),
                    };
                    if new_pos < first + n && new_pos + new_n > first {
                        let (lo, hi) = (old_pos, old_pos + old_n);
                        parents = Some(match parents {
                            Some((p0, p1)) => (p0.min(lo), p1.max(hi)),
                            None => (lo, hi),
                        });
                    }
                    old_pos += old_n;
                    new_pos += new_n;
                }
                let (p_str, pe_str, seam_dx) = if let Some((p0, p1)) = parents {
                    let (mut emin, mut emax) =
                        (f64::INFINITY, f64::NEG_INFINITY);
                    for &ev in &self.old_e
                        [p0.min(self.old_e.len())..p1.min(self.old_e.len())]
                    {
                        if ev.is_finite() {
                            emin = emin.min(ev);
                            emax = emax.max(ev);
                        }
                    }
                    let pe = if emin.is_finite() {
                        format!("{emin:.6e}..{emax:.6e}")
                    } else {
                        "n/a".to_owned()
                    };
                    let (xs, hi_lim, q0, q1) = match &self.old_state {
                        Some(st) => (&st.x, st.n_zones(), p0, p1),
                        None => (&out.x, out.n_zones(), first, first + n),
                    };
                    let mut mdx = 0.0_f64;
                    if hi_lim >= 2 {
                        let s0 = q0.saturating_sub(1);
                        let s1 = (q1 + 1).min(hi_lim);
                        for k in s0 + 1..s1 {
                            mdx = mdx.max(max_dx_between(xs, k - 1, k));
                        }
                    }
                    (format!("{p0}..{p1}"), pe, mdx)
                } else {
                    ("none".to_owned(), "n/a".to_owned(), f64::NAN)
                };
                format!(
                    " dm={dm:.6e} rho={rho:.6e} t_guess={t_guess:.6e} \
                 e_target={e_target:.6e} parent_cells={p_str} \
                 parent_e={pe_str} seam_max_dx={seam_dx:.6e}"
                )
            });
        let first_pair = first_left.map(|(f, n, _)| (f, n));
        Err(err(format!(
            "energy solve did not converge in {left} groups (first: cell, cells {first_pair:?} of {}){detail}",
            out.n_zones()
        )))
    }
}

/// One energy-solve iterate of a group: residual (erg) and `ln T` of its
/// cells.
type Iterate = (f64, Vec<f64>);

/// Largest residual a bisected bracket may leave, relative to the group's
/// energy: far below any physical effect, far above the rounding of the
/// equation of state; a larger step of `e` across adjacent doubles of
/// `ln T` is not rounding, and the solve fails as before (`#2225`).
const BRACKET_MAX_REL: f64 = 1e-10;

/// Copies only `active` groups from `b` into a compact [`ThermoBatch`] and
/// returns their starting offsets inside the compact batch.
fn pack_active_batch(
    b: &ThermoBatch,
    groups: &[(usize, usize, f64)],
    group_offset: &[usize],
    active: &[usize],
) -> (ThermoBatch, Vec<usize>) {
    let ns = b.x.n_species();
    let total: usize = active.iter().map(|&g| groups[g].1).sum();
    let mut packed = ThermoBatch {
        first_zone: groups[active[0]].0,
        ln_rho: Vec::with_capacity(total),
        ln_t: Vec::with_capacity(total),
        abar: Vec::with_capacity(total),
        zbar: Vec::with_capacity(total),
        x: SpeciesMajor::zeros(ns, total),
        eta: Vec::new(),
    };
    let mut offs = Vec::with_capacity(active.len());
    for &g in active {
        let j = group_offset[g];
        let n = groups[g].1;
        let dst = packed.ln_t.len();
        offs.push(dst);
        packed.ln_rho.extend_from_slice(&b.ln_rho[j..j + n]);
        packed.ln_t.extend_from_slice(&b.ln_t[j..j + n]);
        packed.abar.extend_from_slice(&b.abar[j..j + n]);
        packed.zbar.extend_from_slice(&b.zbar[j..j + n]);
        for i in 0..n {
            for sp in 0..ns {
                packed.x.set(sp, dst + i, b.x.get(sp, j + i));
            }
        }
    }
    (packed, offs)
}

/// Largest step in `ln T` a single Newton iteration of
/// [`StarMesh::solve_energy`] may take when the group is not pushed out of
/// its bracket. Degenerate cells with tiny `de/dlnT` otherwise produce
/// `-r / de > 700`, overflowing `exp(ln T)` to `inf`.
const MAX_DLNT_STEP: f64 = 1.0;

/// Relative energy residual the split and merge temperature solve asks for.
const AMR_E_TOL: f64 = 1e-13;

/// Largest relative energy residual accepted when the solve has stopped
/// improving. The EOS energy carries rounding of about `1e-13` of itself
/// (measured floor `1.1e-13`), so [`AMR_E_TOL`] is not always reachable;
/// MESA stops at `1e-11 ln 10` (`mesh_adjust.f90:1635-1637`,
/// `num/private/mod_root.f90:100-105`).
const AMR_E_STALL_TOL: f64 = 1e-12;

/// Split and merge temperature solves accepted above [`AMR_E_TOL`], at
/// their rounding floor.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct AmrStalls {
    /// Number of cell solves.
    pub cells: u64,
    /// Largest relative energy residual accepted.
    pub max_rel: f64,
}

impl AmrStalls {
    fn add(&mut self, rel: f64) {
        self.merge(Self {
            cells: 1,
            max_rel: rel,
        });
    }

    /// Adds `other`'s solves.
    pub fn merge(&mut self, other: Self) {
        self.cells += other.cells;
        self.max_rel = self.max_rel.max(other.max_rel);
    }
}

/// `ln T` at which `eval(ln T) = (e, de/dlnT)` gives the specific energy
/// `target_e` (erg g^-1), by Newton steps from `guess`, to [`AMR_E_TOL`].
/// When the residual stops falling, the best point is taken if it is
/// within [`AMR_E_STALL_TOL`], and its relative residual returned too.
///
/// # Errors
/// `eval`'s, a singular derivative, and no convergence in 30 rounds.
fn amr_ln_t(
    target_e: f64,
    guess: f64,
    mut eval: impl FnMut(f64) -> Result<(f64, f64), String>,
) -> Result<(f64, Option<f64>), String> {
    let mut ln_t = guess;
    let mut best: Option<(f64, f64)> = None;
    for _ in 0..30_u32 {
        let (e, de) = eval(ln_t)?;
        let r = e - target_e;
        let rel = (r / target_e).abs();
        if rel <= AMR_E_TOL {
            return Ok((ln_t, None));
        }
        if let Some((at, least)) = best {
            if rel >= least {
                return Ok((at, Some(least)));
            }
        }
        if rel <= AMR_E_STALL_TOL {
            best = Some((ln_t, rel));
        }
        if !(de.is_finite() && de != 0.0) {
            return Err("singular de/dlnT".to_owned());
        }
        ln_t += (-r / de).clamp(-MAX_DLNT_STEP, MAX_DLNT_STEP);
    }
    Err("lnT inversion did not converge".to_owned())
}

/// Safeguarded Newton step for a remesh energy-solve group.
///
/// Rejects non-positive/NaN `de` and non-finite raw shifts `-r / de`. When
/// both bracket sides `(below, above)` exist and the raw Newton step would
/// leave the open bracket `(min, max)` on the group's first cell, steps to
/// the bracket midpoint instead; otherwise clamps `|shift|` to
/// [`MAX_DLNT_STEP`]. Returns `(next_ln_t, clamped, raw_shift_abs)`.
/// Fails clearly when Newton cooled below the starting temperature and hit a
/// non-positive `de/dlnT` while energy is still above `target`, indicating
/// the target lies below the zero-temperature Fermi floor.
fn check_cold_target(
    (first, n): (usize, usize),
    (ln_rho, ln_t, ln_t_start): (f64, f64, f64),
    (target, e_cold, de, r): (f64, f64, f64, f64),
) -> Result<(), EngineError> {
    if (de.is_nan() || de <= 0.0) && r > 0.0 && ln_t < ln_t_start {
        return Err(err(format!(
            "energy target below the zero-temperature energy at cell {first} \
             ({n} cells): ln_rho={ln_rho:.6e}, ln_T={ln_t:.6e} \
             (start={ln_t_start:.6e}), target={target:.6e} erg, \
             e_cold={e_cold:.6e} erg, de/dlnT={de:e}"
        )));
    }
    Ok(())
}

fn energy_step(
    cur: &[f64],
    (r, de): (f64, f64),
    bracket: (Option<&Iterate>, Option<&Iterate>),
    (first, n): (usize, usize),
) -> Result<(Vec<f64>, bool, f64), EngineError> {
    if de.is_nan() || de <= 0.0 {
        return Err(err(format!(
            "energy solve: de/dlnT = {de:e} at cell {first}"
        )));
    }
    let raw = -r / de;
    if !raw.is_finite() {
        return Err(err(format!(
            "energy solve: non-finite shift {raw:e} (r = {r:e}, de/dlnT = {de:e}) at cell {first} ({n} cells)"
        )));
    }
    if raw.abs() > MAX_DLNT_STEP {
        if let (Some((_, lo)), Some((_, hi))) = bracket {
            let (min0, max0) = if lo[0] <= hi[0] {
                (lo[0], hi[0])
            } else {
                (hi[0], lo[0])
            };
            let next0 = cur[0] + raw;
            if !(next0 > min0 && next0 < max0) {
                let mid: Vec<f64> =
                    lo.iter().zip(hi).map(|(a, b)| 0.5 * (a + b)).collect();
                return Ok((mid, true, raw.abs()));
            }
        }
        let step = raw.clamp(-MAX_DLNT_STEP, MAX_DLNT_STEP);
        let next: Vec<f64> = cur.iter().map(|t| t + step).collect();
        return Ok((next, true, raw.abs()));
    }
    let next: Vec<f64> = cur.iter().map(|t| t + raw).collect();
    Ok((next, false, raw.abs()))
}

/// From iteration 20 on, a residual `r` that is no longer at most half the
/// previous one `prev` has stalled ([`StarMesh::solve_energy`]).
fn is_stalled(iter: u32, r: f64, prev: f64) -> bool {
    iter >= 20 && r.abs() > 0.5 * prev
}

/// A stalled residual is accepted only within the resolution limit of the
/// equation of state ([`StarMesh::energy_resolution`]).
fn within_resolution(r: f64, limit: f64) -> bool {
    limit.is_finite() && r.abs() <= limit
}

/// Evaluates progressive offset rings `half = 2, 4, 8, 16` around `i = 0`
/// (`0, 4, 8, 16, 32` cumulative extra samples; `1, 5, 9, 17, 33` total
/// points), returning `(limit, extra_samples)` as soon as
/// `within_resolution(r, limit)` holds.
fn energy_resolution_progressive(
    ulp_floor: f64,
    e_curr: f64,
    r: f64,
    mut eval_offsets: impl FnMut(&[i32]) -> Result<Vec<(i32, f64)>, EngineError>,
) -> Result<(f64, usize), EngineError> {
    let mut limit = 2.0 * ulp_floor;
    if within_resolution(r, limit) {
        return Ok((limit, 0));
    }
    let mut samples: Vec<(i32, f64)> = vec![(0, e_curr)];
    let mut prev_half = 0_i32;
    for half in [2_i32, 4, 8, 16] {
        let offsets: Vec<i32> = (-half..=half)
            .filter(|&i| i != 0 && i.abs() > prev_half)
            .collect();
        samples.extend(eval_offsets(&offsets)?);
        prev_half = half;
        #[allow(clippy::cast_precision_loss)]
        let cnt = samples.len() as f64;
        let mean = samples.iter().map(|&(_, v)| v).sum::<f64>() / cnt;
        let (mut sxy, mut sxx) = (0.0, 0.0);
        for &(i, v) in &samples {
            sxy += f64::from(i) * (v - mean);
            sxx += f64::from(i * i);
        }
        let slope = sxy / sxx;
        let noise = samples
            .iter()
            .map(|&(i, v)| (v - mean - slope * f64::from(i)).abs())
            .fold(0.0_f64, f64::max);
        limit = 2.0 * (noise + ulp_floor);
        if within_resolution(r, limit) {
            break;
        }
    }
    Ok((limit, samples.len() - 1))
}

/// The limited slope (per g, toward the centre) of a cell-averaged
/// quantity `v = [outer neighbour, cell, inner neighbour]` with cell
/// masses `dm` in the same order: the mean of the slopes to the two
/// neighbouring centres, zero at an extremum, and the smaller of the two
/// where the mean would take a face value outside the range of the cell
/// and its neighbour (`get1_lpp`, linear branch,
/// `mesh_adjust.f90:1720-1807`). The cell's value at mass `m` from the
/// centre is `v[1] + slope (m - m_c)`, `m_c` its centre.
#[must_use]
pub fn limited_slope(v: [f64; 3], dm: [f64; 3]) -> f64 {
    let [vm, v0, vp] = v;
    let sm1 = (vm - v0) / ((dm[0] + dm[1]) / 2.0);
    let s00 = (v0 - vp) / ((dm[1] + dm[2]) / 2.0);
    if sm1 * s00 <= 0.0 {
        return 0.0;
    }
    let mut b = (sm1 + s00) / 2.0;
    let half = dm[1] / 2.0;
    let (e1, e2) = (v0 + b * half, v0 - b * half);
    if (vm - e1) * (e1 - v0) < 0.0 || (v0 - e2) * (e2 - vp) < 0.0 {
        b = if sm1.abs() <= s00.abs() { sm1 } else { s00 };
    }
    b
}

/// Carry `j_rot` across a remesh by keeping `w = j / r^2` unchanged at faces
/// that stay at the same mass depth, interpolating `w` linearly in mass at new
/// faces, reconstructing `j = w * r_new^2`, and applying one multiplicative
/// factor per changed stretch to keep `sum j dm_bar` unchanged (`#2462`,
/// departure from `mesh_adjust.f90:1955-2112`, `j` at `:2097`).
///
/// `jn` holds the baseline `rotation_mass::adjust_omega` output on entry,
/// which is retained for any stretch that hits a safety guard (single face,
/// stretch starting on no old face, interior stretch ending on no old face,
/// or near-zero / sign-flipped new angular momentum).
fn carry_spin(
    from: &State,
    j: &[f64],
    dm: &[f64],
    ln_r: &[f64],
    jn: &mut [f64],
) {
    let no = from.dm.len();
    let nn = dm.len();
    if no < 2
        || nn < 2
        || j.len() != no
        || from.ln_r.len() != no
        || ln_r.len() != nn
        || jn.len() != nn
    {
        return;
    }
    let depth = |d: &[f64]| -> Vec<f64> {
        let mut v = vec![0.0; d.len()];
        for k in 1..d.len() {
            v[k] = v[k - 1] + d[k - 1];
        }
        v
    };
    let bar = |d: &[f64], k: usize| -> f64 {
        let n = d.len();
        if k == 0 {
            0.5 * d[0]
        } else if k + 1 == n {
            0.5 * d[n - 2] + d[n - 1]
        } else {
            0.5 * (d[k - 1] + d[k])
        }
    };
    let (fo, fnw) = (depth(&from.dm), depth(dm));
    let w = |k: usize| j[k] / Exact::exp(2.0 * from.ln_r[k]);
    // Old face at the same mass depth, within a small part of the cell.
    let same = |k: usize| -> Option<usize> {
        let i = fo.partition_point(|&x| x < fnw[k]);
        [i.saturating_sub(1), i.min(no - 1)]
            .into_iter()
            .find(|&c| (fo[c] - fnw[k]).abs() <= 1e-5 * dm[k])
    };
    let at: Vec<Option<usize>> = (0..nn).map(same).collect();
    let changed = |k: usize| -> bool {
        at[k].is_none_or(|c| (bar(&from.dm, c) / bar(dm, k) - 1.0).abs() > 1e-9)
    };
    let mut k = 0;
    while k < nn {
        if !changed(k) {
            if let Some(c) = at[k] {
                jn[k] = j[c];
            }
            k += 1;
            continue;
        }
        let a = k;
        while k < nn && changed(k) {
            k += 1;
        }
        let b = k - 1;
        let Some(oa) = at[a] else {
            continue;
        };
        let ob = match at[b] {
            Some(c) => c,
            None if b + 1 == nn => no - 1,
            None => continue,
        };
        if oa > ob {
            continue;
        }
        let mut j_cand = Vec::with_capacity(b - a + 1);
        for q in a..=b {
            let v = at[q].map_or_else(
                || {
                    let i =
                        fo.partition_point(|&x| x < fnw[q]).clamp(1, no - 1);
                    let span = fo[i] - fo[i - 1];
                    let f = if span > 0.0 {
                        (fnw[q] - fo[i - 1]) / span
                    } else {
                        0.0
                    };
                    w(i - 1) + f * (w(i) - w(i - 1))
                },
                w,
            );
            j_cand.push(v * Exact::exp(2.0 * ln_r[q]));
        }
        let old: f64 = (oa..=ob).map(|c| j[c] * bar(&from.dm, c)).sum();
        let new: f64 = j_cand
            .iter()
            .enumerate()
            .map(|(off, &jq)| jq * bar(dm, a + off))
            .sum();
        let sum_abs: f64 = j_cand
            .iter()
            .enumerate()
            .map(|(off, &jq)| (jq * bar(dm, a + off)).abs())
            .sum();
        if old == 0.0 && new == 0.0 {
            jn[a..=b].copy_from_slice(&j_cand);
        } else if old.is_finite()
            && new.is_finite()
            && old * new > 0.0
            && new.abs() > 1e-12 * sum_abs.max(old.abs())
        {
            let factor = old / new;
            if factor.is_finite() && factor > 0.0 {
                for (dst, &src) in jn[a..=b].iter_mut().zip(&j_cand) {
                    *dst = src * factor;
                }
            }
        }
    }
}

/// MESA's linear reconstruction of cell `k`'s mass fractions for the
/// remap (`mesh_adjust.f90:255-287` with `get1_lpp`, linear branch,
/// `:1720-1807`), as `(c0, c1)`: species `s` at mass coordinate `m` (g,
/// from the centre) of the cell is `c0[s] + c1[s] (m - m_c)`, `m_c` the
/// cell's centre. `c0` is the cell's mass fractions over their sum. Each
/// slope `c1[s]` (g^-1) is the mean of the slopes to the neighbouring
/// centres, zero at an extremum and in the first and last cell, and the
/// smaller of the two where the mean would leave the neighbours' range at
/// a face; then the largest slope (the smallest, if they do not sum
/// positive) is
/// set to minus the sum of the others, so the reconstruction sums to one,
/// and every slope is zero if a face value would leave `[0, 1]`.
///
/// `dm` (g, length `nz`) and `x` (`ns` by `nz`) are the old mesh's cells,
/// surface first. Only `x` enters the slopes, so any composition field on
/// the old mesh (the previous step's, for a multistep burn) is
/// reconstructed from its own slopes. MESA's slopes are in `dq`; slopes in
/// `dm` give the same reconstruction up to rounding.
#[must_use]
pub fn linear_composition(
    dm: &[f64],
    x: &SpeciesMajor,
    k: usize,
) -> (Vec<f64>, Vec<f64>) {
    let nz = dm.len();
    let ns = x.n_species();
    let sum_x: f64 = (0..ns).map(|j| x.get(j, k)).sum();
    let c0: Vec<f64> = (0..ns).map(|j| x.get(j, k) / sum_x).collect();
    let mut c1 = vec![0.0; ns];
    if k == 0 || k + 1 >= nz {
        return (c0, c1);
    }
    for (j, c) in c1.iter_mut().enumerate() {
        *c = limited_slope(
            [x.get(j, k - 1), x.get(j, k), x.get(j, k + 1)],
            [dm[k - 1], dm[k], dm[k + 1]],
        );
    }
    // Fortran's maxloc and minloc: the first extreme entry.
    let sum: f64 = c1.iter().sum();
    let pick = if sum > 0.0 {
        c1.iter()
            .enumerate()
            .fold(0, |a, (i, v)| if *v > c1[a] { i } else { a })
    } else {
        c1.iter()
            .enumerate()
            .fold(0, |a, (i, v)| if *v < c1[a] { i } else { a })
    };
    c1[pick] = 0.0;
    c1[pick] = -c1.iter().sum::<f64>();
    for j in 0..ns {
        let d = c1[j].abs() * dm[k] / 2.0;
        if c0[j] + d > 1.0 || c0[j] - d < 0.0 {
            c1.fill(0.0);
            break;
        }
    }
    (c0, c1)
}

#[cfg(test)]
mod tests {
    use super::{
        energy_step, fill_thermo_batch, grav_energy, is_stalled,
        within_resolution, BatchKey, CellOp, DegenerateRemap, EosOut,
        HighTCoeff, Iterate, SpeciesMajor, StarMesh, State, ThermoBatch,
        MAX_DLNT_STEP, PLAN_CHUNK,
    };
    use crate::wind_mesh::WindMesh;
    use spyres_next_engine::Component;
    use spyres_next_num::Exact;
    use std::sync::{Arc, Mutex};

    /// Synthetic step-EOS fixture matching the geometry of the old
    /// rounding-kink bracket (`#2225`): energy jumps by `4.6e-13` across
    /// `lt_mid = lt_lo + 34 ulp`, and Newton alternates bit-for-bit between
    /// `lt_lo` and `lt_hi = lt_lo + 68 ulp` with `|r / target| = 2.3e-13`,
    /// strictly above the flat-side `energy_resolution` limit (~3.4e-15).
    fn synthetic_step_eos(
        lt_lo: f64,
        lt_mid: f64,
        lt_hi: f64,
        jump_half: f64,
        p: &ThermoBatch,
    ) -> EosOut {
        let de = jump_half / (lt_hi - lt_lo);
        let mut eos = EosOut::default();
        eos.e.val = p
            .ln_t
            .iter()
            .map(|&lt| {
                if lt < lt_mid {
                    1.0 - jump_half
                } else {
                    1.0 + jump_half
                }
            })
            .collect();
        eos.e.d_ln_t = vec![de; p.ln_t.len()];
        eos
    }

    /// `e = exp(3 ln T)` whose value carries an error of `noise` (relative)
    /// that changes sign from call to call.
    fn noisy(noise: f64) -> impl FnMut(f64) -> Result<(f64, f64), String> {
        let mut sign = 1.0;
        move |ln_t| {
            sign = -sign;
            let e = <Exact as spyres_next_num::MathPolicy>::exp(3.0 * ln_t);
            Ok((e * (1.0 + sign * noise), 3.0 * e))
        }
    }

    #[test]
    fn the_amr_temperature_solve_accepts_a_rounding_floor_and_reports_it() {
        let target = <Exact as spyres_next_num::MathPolicy>::exp(3.0 * 1.2);
        let (ln_t, stalled) = super::amr_ln_t(target, 1.0, noisy(0.0)).unwrap();
        assert!((ln_t - 1.2).abs() <= 1e-13 && stalled.is_none());
        let (ln_t, stalled) =
            super::amr_ln_t(target, 1.0, noisy(3e-13)).unwrap();
        let rel = stalled.expect("stalled");
        assert!(rel > 1e-13 && rel <= 1e-12, "{rel:e}");
        assert!((ln_t - 1.2).abs() <= 1e-12);
    }

    #[test]
    fn the_amr_temperature_solve_refuses_a_floor_above_1e_12() {
        let target = <Exact as spyres_next_num::MathPolicy>::exp(3.0 * 1.2);
        let got = super::amr_ln_t(target, 1.0, noisy(5e-12));
        assert!(got.is_err(), "{got:?}");
    }

    /// A group of two equal cells split from one cell of the 1.3 Msun
    /// main-sequence run near central hydrogen exhaustion (model 438 at
    /// 99ab472b8, `#2225`), with its energy target. Between two doubles
    /// of `ln T` 68 units in the last place apart the EOS energy changes
    /// by twice what its derivative says (a kink at the scale of its
    /// rounding), so Newton alternates between them at +-2.3e-13
    /// relative, just above the resolution limit the solve measured there
    /// (2.1e-13 to 2.4e-13), and the solve used to fail. The bisection
    /// lands within 1e-14 of the target.
    #[test]
    fn a_target_inside_a_step_of_the_eos_energy_is_bisected_and_accepted() {
        let cfg = crate::StarConfig::new("basic.net", 0.04, 2.0);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.5)
            .with_resolution(2.0, 1.0);
        let mut s = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        let lt_lo = 16.0_f64;
        let lt_mid = f64::from_bits(lt_lo.to_bits() + 34);
        let lt_hi = f64::from_bits(lt_lo.to_bits() + 68);
        let jump_half = 2.3e-13_f64;
        let dm = 2.0_f64;
        let first = 10;
        for k in first..first + 2 {
            s.ln_rho[k] = 6.0;
            s.ln_t[k] = lt_lo;
            s.dm[k] = dm;
        }
        let target = 2.0 * dm;
        let mut step_eos = |_: BatchKey, p: &ThermoBatch| {
            Ok(synthetic_step_eos(lt_lo, lt_mid, lt_hi, jump_half, p))
        };
        mesh.solve_energy_with_eval(
            &mut s,
            &[(first, 2, target)],
            |_| {},
            &mut step_eos,
        )
        .expect("the bracket is accepted");
        let t = mesh.safeguards.tally();
        assert_eq!(t.energy_brackets, 1, "{t:?}");
        assert!(t.energy_bracket_max_rel < 1e-12, "{t:?}");
        // The final bracket spans one double: the change across it is of
        // the order of the step discontinuity.
        assert!(t.energy_bracket_max_jump < 1e-12, "{t:?}");
        let bits = s.ln_t[first].to_bits();
        assert!(
            (lt_lo.to_bits()..=lt_hi.to_bits()).contains(&bits),
            "ln T bits {bits}"
        );
        assert_eq!(s.ln_t[first].to_bits(), s.ln_t[first + 1].to_bits());
    }

    #[test]
    fn solve_energy_skips_converged_groups_and_does_not_count_them_as_stalls() {
        let cfg = crate::StarConfig::new("basic.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.5)
            .with_resolution(2.0, 1.0);
        let mut s = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        let lt_lo = 16.0_f64;
        let lt_mid = f64::from_bits(lt_lo.to_bits() + 34);
        let lt_hi = f64::from_bits(lt_lo.to_bits() + 68);
        let jump_half = 2.3e-13_f64;
        let dm = 2.0_f64;
        // Group 0 (cells 10..12): initialized at its exact energy so it
        // converges on iter 0. Group 1 (cells 12..14): bracketing step case
        // that runs all 30 iterations.
        let (g0, g1) = (10, 12);
        for k in g0..g1 + 2 {
            s.ln_rho[k] = 6.0;
            s.ln_t[k] = lt_lo;
            s.dm[k] = dm;
        }
        let target0 = 2.0 * dm * (1.0 - jump_half);
        let target1 = 2.0 * dm;
        let lt0_bits = s.ln_t[g0].to_bits();
        let mut seen: Vec<Vec<usize>> = Vec::new();
        let mut step_eos = |_: BatchKey, p: &ThermoBatch| {
            Ok(synthetic_step_eos(lt_lo, lt_mid, lt_hi, jump_half, p))
        };
        mesh.solve_energy_with_eval(
            &mut s,
            &[(g0, 2, target0), (g1, 2, target1)],
            |active| seen.push(active.to_vec()),
            &mut step_eos,
        )
        .expect("mixed groups succeed");
        assert_eq!(seen.len(), 30, "group 1 runs all 30 iterations");
        assert_eq!(seen[0], vec![0, 1]);
        assert!(
            seen[1..].iter().all(|a| a == &vec![1]),
            "group 0 must never be re-evaluated after iter 0: {seen:?}"
        );
        let t = mesh.safeguards.tally();
        assert_eq!(t.energy_stalls, 0, "{t:?}");
        assert_eq!(t.energy_brackets, 1, "{t:?}");
        assert_eq!(s.ln_t[g0].to_bits(), lt0_bits);
        assert_eq!(s.ln_t[g0 + 1].to_bits(), lt0_bits);
    }

    /// With the linear mass-additive `Skye` ion offset (`#192`), the
    /// original `4_625_423_866_597_971_713` state converges cleanly in 4
    /// Newton iterations without stalling or bracketing.
    #[test]
    fn the_old_rounding_kink_state_now_converges_in_four_iterations() {
        let cfg = crate::StarConfig::new("basic.net", 0.04, 2.0);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.5)
            .with_resolution(2.0, 1.0);
        let mut s = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        let x = [
            0.000_566_909_742_827_762_3,
            1.989_209_643_095_110_2e-12,
            0.959_770_166_721_463_4,
            0.000_121_728_976_487_692_77,
            0.020_181_642_151_032_176,
            0.007_035_059_899_937_648_5,
            0.004_170_048_847_750_072,
            0.008_154_443_658_511_354,
        ];
        let first = 10;
        for k in first..first + 2 {
            s.ln_rho[k] = 6.073_516_525_745_354_5;
            s.ln_t[k] = f64::from_bits(4_625_423_866_597_971_713);
            s.dm[k] = 2.779_742_892_739_356e30;
            for (sp, v) in x.iter().enumerate() {
                s.x.set(sp, k, *v);
            }
        }
        let target = 1.082_988_398_791_802_3e46;
        let mut seen: Vec<Vec<usize>> = Vec::new();
        mesh.solve_energy_observed(&mut s, &[(first, 2, target)], |active| {
            seen.push(active.to_vec())
        })
        .expect("converges cleanly under linear ion offset");
        assert_eq!(seen.len(), 4, "expected 4 iterations: {seen:?}");
        let t = mesh.safeguards.tally();
        assert_eq!(t.energy_brackets, 0, "{t:?}");
        assert_eq!(t.energy_stalls, 0, "{t:?}");
    }

    #[test]
    fn energy_resolution_widens_rings_when_residual_exceeds_five_sample_limit()
    {
        let ulp_floor = 1.0_f64;
        // Exact linear energy on `i in -2..=2` gives noise = 0, so the
        // 5-sample limit is `2.0 * ulp_floor = 2.0`. A wider offset carries a
        // rounding blip that lets the full 33-point window accept `r = 2.5`.
        let sample = |i: i32| -> f64 {
            let blip = if i == 12 { 1.0 } else { 0.0 };
            100.0 + f64::from(i) + blip
        };

        let mut rings = Vec::new();
        let (limit_wide, extra_wide) = super::energy_resolution_progressive(
            ulp_floor,
            sample(0),
            2.5,
            |offsets| {
                rings.push(offsets.len());
                Ok(offsets.iter().map(|&i| (i, sample(i))).collect())
            },
        )
        .expect("progressive wide");
        assert_eq!(rings, vec![4, 4, 8, 16], "must widen through half=16");
        assert_eq!(extra_wide, 32);
        assert!(super::within_resolution(2.5, limit_wide));

        // Residual above `2.0 * ulp_floor = 2.0` but inside the 5-sample
        // limit stops right after `half = 2`. A blip of `4.0` at `i = 2`
        // gives `noise = 1.6`, so the 5-sample limit is
        // `2.0 * (1.6 + 1.0) = 5.2 > 2.5`.
        let sample5 = |i: i32| -> f64 {
            let blip = if i == 2 { 4.0 } else { 0.0 };
            100.0 + f64::from(i) + blip
        };
        let mut rings_5 = Vec::new();
        let (limit_5, extra_5) = super::energy_resolution_progressive(
            ulp_floor,
            sample5(0),
            2.5,
            |offsets| {
                rings_5.push(offsets.len());
                Ok(offsets.iter().map(|&i| (i, sample5(i))).collect())
            },
        )
        .expect("progressive five");
        assert_eq!(rings_5, vec![4]);
        assert_eq!(extra_5, 4);
        assert!(super::within_resolution(2.5, limit_5));

        // Residual already inside `2.0 * ulp_floor` evaluates 0 extra points.
        let mut calls_0 = 0_usize;
        let (limit_0, extra_0) = super::energy_resolution_progressive(
            ulp_floor,
            sample(0),
            1.5,
            |_| {
                calls_0 += 1;
                Ok(Vec::new())
            },
        )
        .expect("progressive zero");
        assert_eq!(calls_0, 0);
        assert_eq!(extra_0, 0);
        assert_eq!(limit_0, 2.0);
    }

    /// With every mesh function flat and no burning, each target is the
    /// cap `max_dq * mesh_delta_coeff` of the star's mass, as MESA passes
    /// it to the plan (`adjust_mesh.f90:280`), at 0.5 and 1.
    #[test]
    fn the_largest_cell_is_max_dq_times_mesh_delta_coeff_of_the_star() {
        let cfg = crate::StarConfig::new("basic.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.5)
            .with_resolution(2.0, 1.0);
        let mut s = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        let nz = s.n_zones();
        let x0: Vec<f64> =
            (0..s.x.n_species()).map(|sp| s.x.get(sp, 0)).collect();
        for k in 0..nz {
            s.ln_t[k] = s.ln_t[0];
            for (sp, v) in x0.iter().enumerate() {
                s.x.set(sp, k, *v);
            }
        }
        // The star's mass as the targets sum it, from the centre out.
        let mass = crate::physics::face_masses(&s.dm)[0];
        let ln_p = vec![40.0; nz];
        let eps = vec![0.0; nz];
        let cats = vec![0.0; nz * super::NUM_EPS_CATEGORIES];
        for coeff in [0.5, 1.0] {
            mesh.controls.delta_coeff = coeff;
            let t = mesh.targets(&s, &ln_p, &eps, &cats).expect("targets");
            let cap = mesh.controls.max_dq * coeff * mass;
            let bad: Vec<(usize, f64)> = t
                .iter()
                .copied()
                .enumerate()
                .filter(|(_, v)| v.to_bits() != cap.to_bits())
                .collect();
            assert!(bad.is_empty(), "{coeff}: cap {cap:e}, {bad:?}");
        }
    }

    /// Above `logT_min_for_highT_mesh_delta_coeff` the blended coefficient
    /// scales the mesh functions' steps and nothing else: the targets equal
    /// those of a plain coefficient of the same value whose cell-size caps
    /// are scaled back (`adjust_mesh.f90:274` against `:280-284`). Below
    /// `logT_max_for_standard_mesh_delta_coeff` the blend changes nothing.
    #[test]
    fn the_high_temperature_coefficient_scales_the_function_steps_but_not_the_cell_caps(
    ) {
        let cfg = crate::StarConfig::new("basic.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.5)
            .with_resolution(2.0, 1.0);
        let mut s = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        let nz = s.n_zones();
        let ln_p: Vec<f64> = (0..nz).map(|k| 40.0 + 2.0 * s.ln_t[k]).collect();
        let eps = vec![0.0; nz];
        let cats = vec![0.0; nz * super::NUM_EPS_CATEGORIES];
        let high = HighTCoeff {
            coeff: 2.0,
            log_t_max_standard: 9.0,
            log_t_min_high: 9.5,
        };
        // Halving a double is exact, so 2 * (q / 2) is q to the bit.
        let set =
            |m: &mut StarMesh, coeff: f64, h: Option<HighTCoeff>, f: f64| {
                m.controls.delta_coeff = coeff;
                m.controls.high_t = h;
                m.controls.max_dq = 1e-2 * f;
                m.controls.max_surface_cell_dq = Some(1e-12 * f);
                m.controls.max_center_cell_dq = Some(1e-7 * f);
            };
        let bits =
            |t: &[f64]| t.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        s.ln_t[nz - 1] = 9.6 * crate::consts::LN10;
        set(&mut mesh, 1.0, Some(high), 1.0);
        let blended = mesh.targets(&s, &ln_p, &eps, &cats).expect("targets");
        set(&mut mesh, 2.0, None, 0.5);
        let plain2 = mesh.targets(&s, &ln_p, &eps, &cats).expect("targets");
        set(&mut mesh, 1.0, None, 1.0);
        let plain1 = mesh.targets(&s, &ln_p, &eps, &cats).expect("targets");
        assert_eq!(bits(&blended), bits(&plain2));
        assert_ne!(bits(&blended), bits(&plain1), "the blend must act here");
        s.ln_t[nz - 1] = 8.9 * crate::consts::LN10;
        set(&mut mesh, 1.0, Some(high), 1.0);
        let below = mesh.targets(&s, &ln_p, &eps, &cats).expect("targets");
        set(&mut mesh, 1.0, None, 1.0);
        assert_eq!(
            bits(&below),
            bits(&mesh.targets(&s, &ln_p, &eps, &cats).expect("targets"))
        );
    }

    /// Under [`super::DegenerateRemap::Pe`] a split whose parent is
    /// degenerate gets no potential-energy term in its energy target,
    /// while a split of a normal parent does (`#2383`).
    #[test]
    fn a_degenerate_split_gets_no_potential_energy_term_and_a_normal_one_does()
    {
        use super::CellOp;
        let cfg = crate::StarConfig::new("basic.net", 0.02, 1.0);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        mesh.controls.split_slopes = false;
        mesh.controls.max_rel_delta_ie = 0.05;
        let toy = spyres_next_toy::recipe::ToyConfig::baseline(1.0)
            .with_resolution(2.0, 1.0);
        let from = spyres_next_toy::model::zams_model::<Exact>(&toy)
            .expect("toy model")
            .state;
        let nz = from.n_zones();
        // Cells 0 and 1 split in two, each new face at the mean radius.
        mesh.ops = vec![CellOp::Split(0, 2), CellOp::Split(1, 2)];
        mesh.ops.extend((2..nz).map(CellOp::Keep));
        mesh.old_e = vec![1e15; nz];
        let mut out = from.clone();
        let half = |k: usize| from.dm[k] / 2.0;
        use spyres_next_num::MathPolicy;
        let mid = |k: usize| {
            let r =
                0.5 * (Exact::exp(from.ln_r[k]) + Exact::exp(from.ln_r[k + 1]));
            Exact::ln(r)
        };
        out.dm = [half(0), half(0), half(1), half(1)]
            .into_iter()
            .chain(from.dm[2..].iter().copied())
            .collect();
        out.ln_r = [from.ln_r[0], mid(0), from.ln_r[1], mid(1)]
            .into_iter()
            .chain(from.ln_r[2..].iter().copied())
            .collect();
        let e0 = |k: usize| 1e15 * from.dm[k];
        let start = vec![(0, 2, e0(0)), (2, 2, e0(1))];
        let mut normal = start.clone();
        mesh.balance_potential_energy(
            &from,
            &out,
            &mut normal,
            None,
            None,
            (&[], &[]),
        );
        assert!(normal[0].2 != start[0].2 && normal[1].2 != start[1].2);
        let mut one = start.clone();
        mesh.balance_potential_energy(
            &from,
            &out,
            &mut one,
            Some(&[true, false]),
            None,
            (&[], &[]),
        );
        assert_eq!(one[0].2.to_bits(), start[0].2.to_bits());
        assert_eq!(one[1].2.to_bits(), normal[1].2.to_bits());
    }

    #[test]
    fn a_group_stuck_well_above_the_resolution_limit_is_not_accepted() {
        // A group energy of 1e45 erg stuck at 1e-3 relative, not falling,
        // against a resolution limit of 1e-13 relative: stalled, but not
        // accepted, so the solve runs out of iterations and fails.
        let e = 1e45;
        let (r, limit) = (1e-3 * e, 1e-13 * e);
        assert!(is_stalled(25, r, r));
        assert!(!within_resolution(r, limit));
        assert!(!within_resolution(-r, limit));
        // Within the limit it is accepted; before iteration 20, or while
        // the residual still halves, it is not called stalled.
        assert!(within_resolution(0.9 * limit, limit));
        assert!(!is_stalled(19, r, r));
        assert!(!is_stalled(25, 0.4 * r, r));
        assert!(!within_resolution(0.0, f64::NAN));
    }

    /// MESA's `do1_dlog_eps_dlogP_coef` on a hand-made profile, cno
    /// burning only, `dlog P = 0.5` per cell: between cells 2 and 3
    /// `dlog eps / dlog P = 2` (factor `1 - 0.75 * (2 - 1) / 3 = 0.75`),
    /// between 3 and 4 it is 4 (full on, `0.25`); each lowers its two
    /// cells and the next one in.
    #[test]
    fn burning_factors_follow_mesa_by_category_and_smooth_as_mesa_counts() {
        use super::{burn_factors, smooth3, BurnFactors, NUM_EPS_CATEGORIES};
        const W: usize = NUM_EPS_CATEGORIES;
        let ln10 = crate::consts::LN10;
        // Centre at k = 2 so steps across cells 1..=4 equal `0.5 * ln10`
        // exactly (avoiding the rounding of `1.5 * ln10 - ln10`).
        let ln_p: Vec<f64> =
            (0_i32..6).map(|k| 0.5 * ln10 * f64::from(k - 2)).collect();
        let cno = [0.0, 0.0, 1.0, 10.0, 1e3, 1e3];
        let mut cats = vec![0.0; 6 * W];
        for (k, v) in cno.iter().enumerate() {
            cats[k * W + 1] = *v;
        }
        let mut b = BurnFactors {
            smooth_iters: 0,
            ..BurnFactors::default()
        };
        let raw = burn_factors(&b, &ln_p, &cats);
        assert_eq!(raw, vec![1.0, 1.0, 0.75, 0.25, 0.25, 0.25]);
        // Where cno is not the cell's largest category, it does not act.
        let mut pp = cats.clone();
        pp[4 * W] = 2e3;
        assert_eq!(
            burn_factors(&b, &ln_p, &pp),
            vec![1.0, 1.0, 0.75, 0.75, 0.75, 1.0]
        );
        // Off outside (0, 1), and below the eps floor.
        b.extra[1] = 1.0;
        assert_eq!(burn_factors(&b, &ln_p, &cats), vec![1.0; 6]);
        b.extra[1] = 0.25;
        b.eps_min_log10 = 3.5;
        assert_eq!(burn_factors(&b, &ln_p, &cats), vec![1.0; 6]);
        b.eps_min_log10 = -2.0;
        // 1, 2 and 3 iterations of MESA's loop are 1, 3 and 5 passes.
        for (iters, passes) in [(1, 1), (2, 3), (3, 5), (4, 5)] {
            b.smooth_iters = iters;
            let mut want = raw.clone();
            for _ in 0..passes {
                let src = want.clone();
                smooth3(&src, &mut want);
            }
            assert_eq!(burn_factors(&b, &ln_p, &cats), want, "{iters}");
        }
    }

    #[test]
    fn logx_factors_match_mesa_dlogx_dlogp_coef() {
        use super::{apply_logx_factors, LogXFactor};
        use crate::species::Species;
        use spyres_next_engine::state::SpeciesMajor;
        use spyres_next_num::MathPolicy;
        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let j_he4 = sp.index("he4").expect("he4");
        let ln10 = crate::consts::LN10;
        // Choose dlnP so that `dlogP = |dlnP| * ln10 == 0.5` exactly
        // (matching `adjust_mesh_support.f90:199`).
        let step_lnp = 0.5 / ln10;
        let ln_p: Vec<f64> =
            (0_i32..6).map(|k| f64::from(k) * step_lnp).collect();
        let mut xa = SpeciesMajor::zeros(sp.n(), 6);
        // Ratios between adjacent cells (k-1, k):
        // (1,2): 1e-4 -> 1e-3 (dlogX=1.0, ratio=2.0 -> full_on=2.0 -> 0.25)
        // (2,3): 1e-3 -> 1e-3 * 10^0.75 (dlogX=0.75, ratio=1.5 -> 0.625)
        let he4 = [
            1.0e-8,
            1.0e-4,
            1.0e-3,
            1.0e-3 * Exact::pow(10.0, 0.75),
            1.0e-3,
            1.0e-3,
        ];
        for (k, v) in he4.iter().enumerate() {
            xa.set(j_he4, k, *v);
        }
        let logx = vec![LogXFactor {
            species: "he4".to_owned(),
            logx_min_for_extra: -6.0,
            extra: 0.25,
            full_on: 2.0,
            full_off: 1.0,
        }];
        let mut d = vec![1.0; 6];
        apply_logx_factors(&logx, &sp, &xa, &ln_p, &mut d);
        // k=1 (0->1): skipped (1e-8 < 1e-6).
        // k=2 (1->2): dlogX=1.0, ratio=2.0 -> 0.25 on [1,2,3].
        // k=3 (2->3): dlogX=0.75, ratio=1.5 -> 0.625 on [2,3,4] (min keeps 0.25 at 2,3).
        // k=4 (3->4): dlogX=0.75, ratio=1.5 -> 0.625 on [3,4,5] (min keeps 0.25 at 3).
        assert!((d[0] - 1.0).abs() < 1.0e-12, "{d:?}");
        assert!((d[1] - 0.25).abs() < 1.0e-12, "{d:?}");
        assert!((d[2] - 0.25).abs() < 1.0e-12, "{d:?}");
        assert!((d[3] - 0.25).abs() < 1.0e-12, "{d:?}");
        assert!((d[4] - 0.625).abs() < 1.0e-12, "{d:?}");
        assert!((d[5] - 0.625).abs() < 1.0e-12, "{d:?}");

        // Floor hides (0,1) even though ratio is large.
        let mut d_off = vec![1.0; 6];
        let mut logx_off = logx;
        logx_off[0].extra = 1.0;
        apply_logx_factors(&logx_off, &sp, &xa, &ln_p, &mut d_off);
        assert_eq!(d_off, vec![1.0; 6]);
    }

    #[test]
    fn degenerate_newton_step_is_clamped_and_stays_finite() {
        // Representative degenerate He layer (`ns_he` failed at
        // `rho = 5.459852924120116e3, T = inf` from an unclamped `-r / de`).
        let ln_t0 = 14.5_f64;
        let r = -1.0e14;
        let de = 1.0e11; // raw shift = +1000 > 700, so exp(ln_t0 + raw) == inf
        assert!((ln_t0 + (-r / de)).exp().is_infinite());
        let (next, clamped, raw_abs) =
            energy_step(&[ln_t0], (r, de), (None, None), (10, 1))
                .expect("clamped step succeeds");
        assert!(clamped);
        assert_eq!(next, vec![ln_t0 + MAX_DLNT_STEP]);
        assert!(next[0].exp().is_finite());
        assert!((raw_abs - 1000.0).abs() < 1e-12);

        // Once bracketed, a step that overshoots the bracket falls back to
        // the midpoint.
        let lo: Iterate = (r, vec![ln_t0]);
        let hi: Iterate = (1.0e14, vec![ln_t0 + 2.0]);
        let (mid, clamped, _) =
            energy_step(&[ln_t0], (r, de), (Some(&lo), Some(&hi)), (10, 1))
                .expect("bracket midpoint succeeds");
        assert!(clamped);
        assert_eq!(mid, vec![ln_t0 + 1.0]);
    }

    #[test]
    fn degenerate_safeguarded_newton_converges_without_overflow() {
        // Smooth degenerate-to-thermal energy curve where the initial
        // slope at `ln_t = 13.0` gives raw `-r / de > 700`.
        let t0 = 16.0_f64;
        let k = 6.0_f64;
        let e_fn = |t: f64| {
            let x = k * (t - t0);
            let softplus = if x > 40.0 { x } else { x.exp().ln_1p() };
            1.0e17 + 1.0e10 * (t - 13.0) + 1.0e15 * softplus
        };
        let de_fn = |t: f64| {
            let x = k * (t - t0);
            let sig = if x > 40.0 {
                1.0
            } else if x < -40.0 {
                0.0
            } else {
                1.0 / (1.0 + (-x).exp())
            };
            1.0e10 + 1.0e15 * k * sig
        };
        let target = e_fn(16.6);
        let mut cur = vec![13.0_f64];
        let initial_raw = -(e_fn(cur[0]) - target) / de_fn(cur[0]);
        assert!(
            initial_raw > 700.0,
            "expected overflow risk, got {initial_raw}"
        );
        let mut below: Option<Iterate> = None;
        let mut above: Option<Iterate> = None;
        let mut clamped_count = 0_u32;
        let mut converged = false;
        for _ in 0..30 {
            assert!(cur[0].exp().is_finite());
            let r = e_fn(cur[0]) - target;
            if r.abs() <= 1e-13 * target.abs() {
                converged = true;
                break;
            }
            if r < 0.0 {
                below = Some((r, cur.clone()));
            } else {
                above = Some((r, cur.clone()));
            }
            let (next, clamped, _) = energy_step(
                &cur,
                (r, de_fn(cur[0])),
                (below.as_ref(), above.as_ref()),
                (10, 1),
            )
            .expect("step remains valid");
            if clamped {
                clamped_count += 1;
            }
            cur = next;
        }
        assert!(converged, "did not converge; final ln_t = {}", cur[0]);
        assert!(clamped_count > 0);
    }

    #[test]
    fn degenerate_non_finite_or_non_positive_deriv_returns_error() {
        assert!(
            energy_step(&[14.5], (-1.0, 0.0), (None, None), (10, 1)).is_err()
        );
        assert!(
            energy_step(&[14.5], (-1.0, -5.0), (None, None), (10, 1)).is_err()
        );
        assert!(
            energy_step(&[14.5], (-1.0, f64::NAN), (None, None), (10, 1))
                .is_err()
        );
        assert!(energy_step(
            &[14.5],
            (-1.0e308, 1.0e-10),
            (None, None),
            (10, 1)
        )
        .is_err());
    }

    #[test]
    fn solve_energy_reports_target_below_zero_temperature_energy() {
        let e = super::check_cold_target(
            (1272, 1),
            (17.133_94, 7.378_35, 18.378_35),
            (6.55e34, 6.59e34, -2.35e23, 4.28e32),
        )
        .unwrap_err()
        .to_string();
        assert!(
            e.contains("energy target below the zero-temperature energy"),
            "{e}"
        );
        assert!(e.contains("ln_rho="), "{e}");
        assert!(e.contains("target="), "{e}");
        assert!(e.contains("e_cold="), "{e}");
        assert!(super::check_cold_target(
            (1272, 1),
            (17.133_94, 18.378_35, 18.378_35),
            (6.55e34, 6.59e34, -2.35e23, 4.28e32),
        )
        .is_ok());
    }

    #[test]
    fn degenerate_split_pools_group_keeps_parent_composition_and_conserves_energy(
    ) {
        use spyres_next_engine::state::SpeciesMajor;
        let cfg = crate::StarConfig::new("approx21.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        mesh.controls.degenerate = DegenerateRemap::Pe;
        mesh.controls.split_slopes = true;
        mesh.controls.split_linear_x = true;

        let sp = &mesh.net.species;
        let i_he4 = sp.he4;
        let i_fe56 = sp.index("fe56").expect("fe56");
        let ns = sp.n();
        let nz = 3;
        let mut x = SpeciesMajor::zeros(ns, nz);
        let pairs = [
            (0.603_184_6, 0.396_815_4),
            (0.061_889_3, 0.938_110_7),
            (1.0e-7, 0.999_999_9),
        ];
        for (k, (xh, xf)) in pairs.into_iter().enumerate() {
            x.set(i_he4, k, xh);
            x.set(i_fe56, k, xf);
        }
        let from = State {
            dm: vec![2.919e17, 5.381e17, 4.025e17],
            ln_rho: vec![17.069_191, 17.131_814, 17.139_266],
            ln_t: vec![18.378_346, 18.378_346, 18.378_347],
            ln_r: vec![13.815_510, 13.815_509, 13.815_508],
            lum: vec![1.0e34, 1.0e34, 1.0e34],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary {
                m: 1.4 * crate::consts::M_SUN,
                r: 1.0e6,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let mut b = ThermoBatch::default();
        fill_thermo_batch(sp, &from, &mut b);
        mesh.old_e = mesh
            .eos_batch(BatchKey::new(1, PLAN_CHUNK), &b)
            .expect("old eos")
            .e
            .val;
        mesh.ops = vec![CellOp::Keep(0), CellOp::Split(1, 2), CellOp::Keep(2)];
        let degen_splits = mesh
            .degenerate_split_mask(&from)
            .expect("mask")
            .expect("active");
        assert_eq!(degen_splits, vec![false, true, false]);

        let (mut out, groups) = mesh
            .reconstruct(&from, 4, Some(&degen_splits))
            .expect("reconstruct");
        assert_eq!(groups.len(), 1, "pooled into one group per parent");
        assert_eq!(groups[0].0, 1);
        assert_eq!(groups[0].1, 2);
        // Specific volume keeps its slope, while composition and starting ln T
        // stay identical to parent cell 1.
        assert_ne!(out.ln_rho[1].to_bits(), out.ln_rho[2].to_bits());
        assert_eq!(out.ln_t[1].to_bits(), from.ln_t[1].to_bits());
        assert_eq!(out.ln_t[2].to_bits(), from.ln_t[1].to_bits());
        for s in 0..ns {
            assert_eq!(out.x.get(s, 1).to_bits(), from.x.get(s, 1).to_bits());
            assert_eq!(out.x.get(s, 2).to_bits(), from.x.get(s, 1).to_bits());
        }

        mesh.solve_energy(&mut out, &groups).expect("solve energy");
        assert_eq!(out.ln_t[1].to_bits(), out.ln_t[2].to_bits());
        let dln_t = (out.ln_t[1] - from.ln_t[1]).abs();
        assert!(dln_t < 0.05, "dln_t={dln_t:.3e}");

        // Conserve mass, species, and total internal energy to <= 1e-10.
        let m0 = from.dm[1];
        let m1 = out.dm[1] + out.dm[2];
        assert!(((m1 - m0) / m0).abs() <= 1e-10);
        for s in [i_he4, i_fe56] {
            let ms0 = from.dm[1] * from.x.get(s, 1);
            let ms1 = out.dm[1] * out.x.get(s, 1) + out.dm[2] * out.x.get(s, 2);
            assert!(((ms1 - ms0) / ms0).abs() <= 1e-10);
        }
        let mut b1 = ThermoBatch::default();
        fill_thermo_batch(sp, &out, &mut b1);
        let e1 = mesh
            .eos_batch(BatchKey::new(2, PLAN_CHUNK), &b1)
            .expect("new eos")
            .e
            .val;
        let et0 = from.dm[1] * mesh.old_e[1];
        let et1 = out.dm[1] * e1[1] + out.dm[2] * e1[2];
        assert!(
            ((et1 - et0) / et0).abs() <= 1e-10,
            "et0={et0:e} et1={et1:e}"
        );
    }

    #[test]
    fn remesh_grav_energy_scales_with_constant_cgrav() {
        let state = State {
            dm: vec![2.0e29, 4.0e29, 6.0e29],
            ln_rho: vec![1.0, 2.0, 3.0],
            ln_t: vec![14.0, 14.5, 15.0],
            ln_r: vec![10.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()],
            lum: vec![1.0e33; 3],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, 3),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary {
                m: 1.0e29,
                r: 1.0,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let g = crate::consts::G;
        let eg_std = grav_energy(&state, &[]);
        let eg_g = grav_energy(&state, &[g; 3]);
        assert_eq!(eg_std.to_bits(), eg_g.to_bits());
        let eg_2g = grav_energy(&state, &[2.0 * g; 3]);
        assert!(
            ((eg_2g - 2.0 * eg_std) / (2.0 * eg_std)).abs()
                <= 4.0 * f64::EPSILON,
            "eg_2g={eg_2g:e} 2*eg_std={:e}",
            2.0 * eg_std
        );
    }

    #[test]
    fn remesh_cgrav_profiles_align_splits_and_merges_without_panic() {
        let g = crate::consts::G;
        let factor = 2.0;
        let mk_state = |dm: Vec<f64>, ln_r: Vec<f64>| {
            let n = dm.len();
            State {
                dm,
                ln_rho: vec![1.0; n],
                ln_t: vec![14.0; n],
                ln_r,
                lum: vec![1.0e33; n],
                vel: None,
                u: None,
                j_rot: None,
                x: SpeciesMajor::zeros(1, n),
                age: 0.0,
                dt: 1.0,
                model_number: 1,
                inner: spyres_next_engine::state::InnerBoundary {
                    m: 1.0e29,
                    r: 1.0,
                    l: 0.0,
                },
                fields: Vec::new(),
            }
        };
        let cfg = crate::StarConfig::new("basic.net", 0.04, 2.0);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        mesh.cgrav = Some(crate::cgrav::Cgrav::new(Arc::new(
            move |v: &crate::cgrav::CgravView<'_>| {
                Ok(vec![factor * g; v.r.len()])
            },
        )));

        // Fail closed if `profile()` was not run for the pre-remesh state.
        let from_3 = mk_state(
            vec![2.0e29, 4.0e29, 6.0e29],
            vec![10.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()],
        );
        mesh.ops = vec![CellOp::Split(0, 2), CellOp::Keep(1), CellOp::Keep(2)];
        let err = mesh
            .cgrav_profiles(3, 4)
            .expect_err("must fail closed when held profile is empty");
        assert!(err.to_string().contains("0 values for 3 pre-remesh faces"));

        // Split: out.n_zones() > from.n_zones() (3 -> 4).
        mesh.cgrav
            .as_ref()
            .expect("cgrav")
            .profile(&from_3, &[0.0; 3])
            .expect("profile");
        let out_4 = mk_state(
            vec![1.0e29, 1.0e29, 4.0e29, 6.0e29],
            vec![10.0_f64.ln(), 9.0_f64.ln(), 8.0_f64.ln(), 5.0_f64.ln()],
        );
        let (cg_from, cg_out) =
            mesh.cgrav_profiles(3, 4).expect("split profiles");
        assert_eq!(cg_from.len(), 3);
        assert_eq!(cg_out.len(), 4);
        let eg_std = grav_energy(&out_4, &[]);
        let eg_scaled = grav_energy(&out_4, &cg_out);
        assert!(
            ((eg_scaled - factor * eg_std) / (factor * eg_std)).abs()
                <= 4.0 * f64::EPSILON
        );

        // Merge: out.n_zones() < from.n_zones() (3 -> 2).
        mesh.ops = vec![CellOp::Merge(0, 2), CellOp::Keep(2)];
        let out_2 =
            mk_state(vec![6.0e29, 6.0e29], vec![10.0_f64.ln(), 5.0_f64.ln()]);
        let (cg_from_m, cg_out_m) =
            mesh.cgrav_profiles(3, 2).expect("merge profiles");
        assert_eq!(cg_from_m.len(), 3);
        assert_eq!(cg_out_m.len(), 2);
        let eg_std_m = grav_energy(&out_2, &[]);
        let eg_scaled_m = grav_energy(&out_2, &cg_out_m);
        assert!(
            ((eg_scaled_m - factor * eg_std_m) / (factor * eg_std_m)).abs()
                <= 4.0 * f64::EPSILON
        );
    }

    #[test]
    fn he4_fe56_merge_with_linear_ion_offset_conserves_energy_inside_bracket() {
        let cfg = crate::StarConfig::new("approx21.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let sp = &mesh.net.species;
        let i_he4 = sp.he4;
        let i_fe56 = sp.index("fe56").expect("fe56");
        let ns = sp.n();
        let mut x = SpeciesMajor::zeros(ns, 2);
        x.set(i_he4, 0, 0.813_440);
        x.set(i_fe56, 0, 0.186_560);
        x.set(i_he4, 1, 0.033_915_2);
        x.set(i_fe56, 1, 0.966_085);
        let dm1 = 3.316_5e-9 * 1.0e27;
        let dm2 = 4.658_5e-9 * 1.0e27;
        let rho1: f64 = 7.837_92e3;
        let rho2: f64 = 8.956_87e3;
        let t1: f64 = 2.852_69e7;
        let t2: f64 = 2.852_82e7;
        let from = State {
            dm: vec![dm1, dm2],
            ln_rho: vec![rho1.ln(), rho2.ln()],
            ln_t: vec![t1.ln(), t2.ln()],
            ln_r: vec![13.815_5, 13.815_5],
            lum: vec![1.0e34, 1.0e34],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary {
                m: 1.4 * crate::consts::M_SUN,
                r: 1.0e6,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        let mut b = ThermoBatch::default();
        fill_thermo_batch(sp, &from, &mut b);
        mesh.old_e = mesh
            .eos_batch(BatchKey::new(1, PLAN_CHUNK), &b)
            .expect("old eos")
            .e
            .val;
        mesh.ops = vec![CellOp::Merge(0, 2)];
        let (mut out, groups) =
            mesh.reconstruct(&from, 1, None).expect("reconstruct");
        assert_eq!(out.dm.len(), 1);
        mesh.solve_energy(&mut out, &groups).expect("solve energy");
        let t_new = out.ln_t[0].exp();
        let t_ref = 2.852_8e7;
        // Under `#192b` (with `Skye_use_ion_offsets` on), `p2` (`X_fe = 0.966`,
        // `g = 1`) routes to un-offset `HELM` while `p1`/`p3` have `f_Skye = 1`
        // (linear `#192` offset), so `T_new` merges cleanly inside
        // `[1.5e7, 3.5e7]` K instead of crashing to <1e4 K (`#192`) or
        // overshooting to 1.54e8 K.
        assert!(
            t_new > 1.5e7 && t_new < 3.5e7,
            "t_new={t_new:.5e} outside [1.5e7, 3.5e7] (ref {t_ref:.5e})"
        );
        let mut b1 = ThermoBatch::default();
        fill_thermo_batch(sp, &out, &mut b1);
        let e1 = mesh
            .eos_batch(BatchKey::new(2, PLAN_CHUNK), &b1)
            .expect("new eos")
            .e
            .val;
        let et0 = dm1 * mesh.old_e[0] + dm2 * mesh.old_e[1];
        let et1 = out.dm[0] * e1[0];
        assert!(
            ((et1 - et0) / et0).abs() <= 1e-10,
            "et0={et0:e} et1={et1:e}"
        );
    }

    fn minimal_state(nz: usize) -> State {
        State {
            dm: vec![1.0e29; nz],
            ln_rho: vec![0.0; nz],
            ln_t: vec![15.0; nz],
            ln_r: vec![10.0; nz],
            lum: vec![1.0e33; nz],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(1, nz),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary {
                m: 0.0,
                r: 0.0,
                l: 0.0,
            },
            fields: Vec::new(),
        }
    }

    fn test_mesh() -> StarMesh {
        let cfg = crate::StarConfig::new("approx21.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        )
    }

    #[test]
    fn on_reject_restores_both_face_buffers_across_double_refusal_then_accept()
    {
        let mut mesh = test_mesh();
        mesh.mesa_planner = true;
        let mesa = Arc::new(Mutex::new(vec![
            [false, false],
            [true, false],
            [false, true],
            [true, true],
        ]));
        let mixed = Arc::new(Mutex::new(vec![false, true, false, true, false]));
        mesh.mesa_faces = Some(Arc::clone(&mesa));
        mesh.mixed_faces = Some(Arc::clone(&mixed));
        let st = minimal_state(4);
        // Step 1 accepted.
        mesh.on_accept(&st);
        let mesa_ok = mesa.lock().expect("mesa").clone();
        let mixed_ok = mixed.lock().expect("mixed").clone();
        // Try 1 mutates both shared buffers (visible to mesa_limits during
        // assess_try), then is refused.
        *mesa.lock().expect("mesa") = vec![[true, true]; 6];
        *mixed.lock().expect("mixed") = vec![true; 7];
        mesh.on_reject();
        assert_eq!(*mesa.lock().expect("mesa"), mesa_ok);
        assert_eq!(*mixed.lock().expect("mixed"), mixed_ok);
        // Try 2 mutates both again, then is refused a second time.
        *mesa.lock().expect("mesa") = vec![[false, true]; 2];
        *mixed.lock().expect("mixed") = vec![false; 3];
        mesh.on_reject();
        assert_eq!(*mesa.lock().expect("mesa"), mesa_ok);
        assert_eq!(*mixed.lock().expect("mixed"), mixed_ok);
        // Try 3 succeeds and updates the accepted copies.
        let mesa_3 = vec![[true, false], [false, false], [true, true]];
        let mixed_3 = vec![false, false, true, false];
        *mesa.lock().expect("mesa") = mesa_3.clone();
        *mixed.lock().expect("mixed") = mixed_3.clone();
        mesh.on_accept(&st);
        // A later refusal rolls back to try 3, not step 1.
        *mesa.lock().expect("mesa") = vec![[false, false]; 5];
        *mixed.lock().expect("mixed") = vec![true; 6];
        mesh.on_reject();
        assert_eq!(*mesa.lock().expect("mesa"), mesa_3);
        assert_eq!(*mixed.lock().expect("mixed"), mixed_3);
    }

    #[test]
    fn snapshot_and_restore_preserves_both_face_buffers_across_length_change() {
        let mut mesh = test_mesh();
        mesh.mesa_planner = true;
        let mesa = Arc::new(Mutex::new(vec![
            [false, false],
            [true, false],
            [false, true],
            [true, true],
        ]));
        let mixed = Arc::new(Mutex::new(vec![false, true, true, false, true]));
        mesh.mesa_faces = Some(Arc::clone(&mesa));
        mesh.mixed_faces = Some(Arc::clone(&mixed));
        // Pre-accept snapshot round-trips as empty.
        let pre_snap = mesh.snapshot();
        *mesa.lock().expect("mesa") = vec![[true, true]; 2];
        *mixed.lock().expect("mixed") = vec![true; 3];
        mesh.restore(&pre_snap).expect("restore pre-accept");
        assert!(mesa.lock().expect("mesa").is_empty());
        assert!(mixed.lock().expect("mixed").is_empty());
        assert!(mesh.accepted_mesa_faces.is_none());
        assert!(mesh.accepted_mixed.is_none());
        // Post-accept snapshot saves accepted copies (even if live try buffers
        // differ when snapshot is called) and restores shared Arcs in place.
        let mesa_ok = vec![[false, true], [true, false], [true, true]];
        let mixed_ok = vec![false, true, false, true];
        *mesa.lock().expect("mesa") = mesa_ok.clone();
        *mixed.lock().expect("mixed") = mixed_ok.clone();
        mesh.on_accept(&minimal_state(3));
        let snap = mesh.snapshot();
        *mesa.lock().expect("mesa") = vec![[false, false]; 7];
        *mixed.lock().expect("mixed") = vec![true; 8];
        mesh.restore(&snap).expect("restore post-accept");
        assert_eq!(*mesa.lock().expect("mesa"), mesa_ok);
        assert_eq!(*mixed.lock().expect("mixed"), mixed_ok);
        assert_eq!(mesh.accepted_mesa_faces.as_deref(), Some(&mesa_ok[..]));
        assert_eq!(mesh.accepted_mixed.as_deref(), Some(&mixed_ok[..]));
    }

    #[test]
    fn mixed_errors_after_acceptance_on_length_mismatch_or_clear() {
        let mut mesh = test_mesh();
        let mixed = Arc::new(Mutex::new(Vec::new()));
        mesh.mixed_faces = Some(Arc::clone(&mixed));
        // Pre-accept empty buffer yields Ok(None).
        assert_eq!(mesh.mixed(4).expect("pre-accept empty"), None);
        // Matching length yields Ok(Some(...)).
        let ok_flags = vec![false, true, false, true, false];
        *mixed.lock().expect("mixed") = ok_flags.clone();
        assert_eq!(
            mesh.mixed(4).expect("matching length"),
            Some(ok_flags.clone())
        );
        // Once accepted, wrong length and cleared buffer both return Err.
        mesh.on_accept(&minimal_state(4));
        assert!(mesh.mixed(5).is_err());
        mixed.lock().expect("mixed").clear();
        assert!(mesh.mixed(4).is_err());
        // Losing mixed_faces entirely after acceptance also returns Err.
        mesh.mixed_faces = None;
        assert!(mesh.mixed(4).is_err());
    }

    #[test]
    fn mesa_planner_errors_when_faces_empty_or_mismatched() {
        let mut mesh = test_mesh();
        mesh.mesa_planner = true;
        let mesa = Arc::new(Mutex::new(Vec::new()));
        mesh.mesa_faces = Some(Arc::clone(&mesa));
        let mut x = SpeciesMajor::zeros(mesh.net.species.n(), 4);
        let i_h1 = mesh.net.species.h1;
        let i_he4 = mesh.net.species.he4;
        for k in 0..4 {
            x.set(i_h1, k, 0.7);
            x.set(i_he4, k, 0.3);
        }
        let st = State {
            dm: vec![1.0e29; 4],
            ln_rho: vec![1.0; 4],
            ln_t: vec![16.0; 4],
            ln_r: vec![10.8, 10.6, 10.4, 10.2],
            lum: vec![1.0e33; 4],
            vel: None,
            u: None,
            j_rot: None,
            x,
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary {
                m: 1.0e32,
                r: 1.0e9,
                l: 0.0,
            },
            fields: Vec::new(),
        };
        // Mid-run empty mesa_faces (skip_first_plan == false) errors loudly
        // as required by prems_relax.rs:89.
        assert!(mesh.mesa_input(&st, &[10.0; 4], &[0.0; 4], &[]).is_err());
        assert!(mesh.plan_inner(&st).is_err());
        // With skip_first_plan == true (first model of run), plan skips once.
        mesh.skip_first_plan = true;
        assert!(mesh.plan_inner(&st).expect("first model skip").is_none());
        // Once a step has been accepted, empty or wrong-length buffers error.
        *mesa.lock().expect("mesa") = vec![[true, false]; 4];
        mesh.on_accept(&st);
        mesa.lock().expect("mesa").clear();
        assert!(mesh.mesa_input(&st, &[10.0; 4], &[0.0; 4], &[]).is_err());
        assert!(mesh.plan_inner(&st).is_err());
        *mesa.lock().expect("mesa") = vec![[true, false]; 3];
        assert!(mesh.mesa_input(&st, &[10.0; 4], &[0.0; 4], &[]).is_err());
    }

    #[test]
    fn smooth_rezone_3_to_2_and_2_to_3() {
        let mut dm3 = vec![0.68, 0.68, 0.68];
        let t3 = vec![1.0, 1.0, 1.0];
        let new2 = super::cut_smooth_segment(
            &dm3,
            &t3,
            (None, None),
            2.5,
            None,
            1e-14,
            2,
            true,
            true,
        )
        .expect("3 -> 2");
        assert_eq!(new2.len(), 2);
        let s_old: f64 = dm3.iter().sum();
        let s_new: f64 = new2.iter().sum();
        assert!(((s_new - s_old) / s_old).abs() < 1e-14);
        assert!(super::max_adj_ratio(&new2) <= 1.2);

        dm3 = vec![1.35, 1.35];
        let t2 = vec![1.0, 1.0];
        let new3 = super::cut_smooth_segment(
            &dm3,
            &t2,
            (None, None),
            2.5,
            None,
            1e-14,
            2,
            true,
            true,
        )
        .expect("2 -> 3");
        assert_eq!(new3.len(), 3);
        let s_old2: f64 = dm3.iter().sum();
        let s_new3: f64 = new3.iter().sum();
        assert!(((s_new3 - s_old2) / s_old2).abs() < 1e-14);
        assert!(super::max_adj_ratio(&new3) <= 1.2);

        // 2x sawtooth [1.5, 0.75, 0.75] flattens cleanly without changing nz.
        let saw = vec![1.5, 0.75, 0.75];
        let flat = super::cut_smooth_segment(
            &saw,
            &t3,
            (None, None),
            2.5,
            None,
            1e-14,
            2,
            true,
            true,
        )
        .expect("3 -> 3 flatten");
        assert_eq!(flat.len(), 3);
        assert!(super::max_adj_ratio(&flat) <= 1.0 + 1e-12);
    }

    #[test]
    fn smooth_pins_mixing_and_composition_edges() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.controls.protect_outer = 1;
        mesh.controls.protect_inner = 1;
        mesh.controls.max_dx_merge = 0.01;
        let nz = 12usize;
        let ns = mesh.net.species.n();
        let mixed = Arc::new(Mutex::new(vec![false; nz + 1]));
        for m in &mut mixed.lock().expect("mixed")[..6] {
            *m = true;
        }
        mesh.mixed_faces = Some(Arc::clone(&mixed));
        let mut st = minimal_state(nz);
        st.dm = vec![1.5e31; nz];
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            let h = if k < 8 { 0.70 } else { 0.50 };
            st.x.set(0, k, h);
            st.x.set(1, k, 1.0 - h);
        }
        let t = vec![1.0e31; nz];
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("smooth_ops");
        // Verify exact face mass conservation at mixing edge face 6
        // (`mx[..6] = true`, so face 6 separates mixed cell 5 from unmixed
        // cell 6; the old check for face 5 pinned the interior mixed face)
        // and comp jump face 8.
        let mut fo_old = vec![0.0; nz + 1];
        for k in 0..nz {
            fo_old[k + 1] = fo_old[k] + st.dm[k];
        }
        let mut fo_new = vec![0.0];
        let mut rz = 0;
        let mut acc = 0.0;
        for op in &ops {
            match *op {
                CellOp::Keep(k) => {
                    acc += st.dm[k];
                    fo_new.push(acc);
                }
                CellOp::Split(k, n) => {
                    for _ in 0..n {
                        acc += st.dm[k] / n as f64;
                        fo_new.push(acc);
                    }
                }
                CellOp::Merge(k, n) => {
                    acc += st.dm[k..k + n].iter().sum::<f64>();
                    fo_new.push(acc);
                }
                CellOp::Rezone(..) => {
                    for &d in &rdm[rz] {
                        acc += d;
                        fo_new.push(acc);
                    }
                    rz += 1;
                }
            }
        }
        let has_face =
            |m: f64| fo_new.iter().any(|&f| (f - m).abs() <= 1e-12 * m);
        assert!(has_face(fo_old[6]), "mixing edge face 6 must stay pinned");
        assert!(
            has_face(fo_old[8]),
            "composition jump face 8 must stay pinned"
        );
    }

    fn smooth_face_positions(
        st: &State,
        ops: &[CellOp],
        rdm: &[Vec<f64>],
    ) -> Vec<f64> {
        let mut fo_new = vec![0.0];
        let mut rz = 0;
        let mut acc = 0.0;
        for op in ops {
            match *op {
                CellOp::Keep(k) => {
                    acc += st.dm[k];
                    fo_new.push(acc);
                }
                CellOp::Split(k, n) => {
                    for _ in 0..n {
                        acc += st.dm[k] / n as f64;
                        fo_new.push(acc);
                    }
                }
                CellOp::Merge(k, n) => {
                    acc += st.dm[k..k + n].iter().sum::<f64>();
                    fo_new.push(acc);
                }
                CellOp::Rezone(..) => {
                    for &d in &rdm[rz] {
                        acc += d;
                        fo_new.push(acc);
                    }
                    rz += 1;
                }
            }
        }
        fo_new
    }

    #[test]
    fn smooth_pins_interior_core_envelope_and_mesa_conv_edges() {
        let nz = 20usize;
        let uniform_state = |ns: usize| {
            let mut st = minimal_state(nz);
            st.dm = vec![1.5e31; nz];
            st.x = SpeciesMajor::zeros(ns, nz);
            for k in 0..nz {
                st.x.set(0, k, 0.70);
                st.x.set(1, k, 0.30);
            }
            st
        };
        let old_faces = |st: &State| {
            let mut fo = vec![0.0; nz + 1];
            for k in 0..nz {
                fo[k + 1] = fo[k] + st.dm[k];
            }
            fo
        };
        let has_face = |fo_new: &[f64], m: f64| {
            fo_new.iter().any(|&f| (f - m).abs() <= 1e-12 * m)
        };
        let t = vec![1.0e31; nz];

        // Middle-of-star mixed region: mx[6..12] -> edges at faces 5 and 12;
        // interior faces 6 and 11 are NOT pinned (rezoned across).
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.controls.protect_outer = 1;
        mesh.controls.protect_inner = 1;
        let ns = mesh.net.species.n();
        let st = uniform_state(ns);
        let fo_old = old_faces(&st);
        let mut mx = vec![false; nz + 1];
        for v in &mut mx[6..12] {
            *v = true;
        }
        mesh.mixed_faces = Some(Arc::new(Mutex::new(mx)));
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("middle smooth_ops");
        let fo_new = smooth_face_positions(&st, &ops, &rdm);
        assert!(has_face(&fo_new, fo_old[5]), "outer edge face 5 must stay");
        assert!(
            has_face(&fo_new, fo_old[12]),
            "inner edge face 12 must stay"
        );
        assert!(!has_face(&fo_new, fo_old[6]), "interior face 6 not pinned");
        assert!(
            !has_face(&fo_new, fo_old[11]),
            "interior face 11 not pinned"
        );

        // Convective core: mx[6..=nz] -> outer edge at face 5.
        let mut mx_core = vec![false; nz + 1];
        for v in &mut mx_core[6..=nz] {
            *v = true;
        }
        mesh.mixed_faces = Some(Arc::new(Mutex::new(mx_core)));
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("core smooth_ops");
        let fo_new = smooth_face_positions(&st, &ops, &rdm);
        assert!(has_face(&fo_new, fo_old[5]), "core edge face 5 must stay");
        assert!(!has_face(&fo_new, fo_old[6]), "interior face 6 not pinned");

        // Convective envelope: mx[1..6] -> inner edge at face 6.
        let mut mx_env = vec![false; nz + 1];
        for v in &mut mx_env[1..6] {
            *v = true;
        }
        mesh.mixed_faces = Some(Arc::new(Mutex::new(mx_env)));
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("env smooth_ops");
        let fo_new = smooth_face_positions(&st, &ops, &rdm);
        assert!(has_face(&fo_new, fo_old[6]), "env edge face 6 must stay");
        assert!(!has_face(&fo_new, fo_old[5]), "interior face 5 not pinned");

        // Matching mesa_faces interior region (incl. k = nz - 1 boundary).
        mesh.mixed_faces = None;
        let mut mc = vec![[false, false]; nz];
        for v in &mut mc[6..12] {
            *v = [true, false];
        }
        mc[nz - 1] = [true, false];
        mesh.mesa_faces = Some(Arc::new(Mutex::new(mc)));
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("mc smooth_ops");
        let fo_new = smooth_face_positions(&st, &ops, &rdm);
        assert!(has_face(&fo_new, fo_old[5]), "mc edge face 5 must stay");
        assert!(has_face(&fo_new, fo_old[12]), "mc edge face 12 must stay");
        assert!(
            !has_face(&fo_new, fo_old[6]),
            "mc interior face 6 not pinned"
        );
        assert!(
            has_face(&fo_new, fo_old[nz - 2]),
            "mc bottom edge face nz-2 must stay"
        );
    }

    #[test]
    fn mesa_conv_errors_on_poisoned_wrong_len_and_unset_after_accept() {
        let nz = 8usize;

        // Wrong length.
        let mut mesh = test_mesh();
        mesh.mesa_faces = Some(Arc::new(Mutex::new(vec![[false, false]; 3])));
        let e = mesh.mesa_conv(nz).expect_err("wrong length must error");
        assert!(e.to_string().contains("expected 8"), "{e}");

        // Unset after accept.
        let mut mesh = test_mesh();
        mesh.mesa_faces = None;
        mesh.accepted_mesa_faces = Some(vec![[false, false]; nz]);
        let e = mesh
            .mesa_conv(nz)
            .expect_err("unset after accept must error");
        assert!(e.to_string().contains("unset after a step"), "{e}");

        // Poisoned mutex.
        let mut mesh = test_mesh();
        let slot = Arc::new(Mutex::new(vec![[false, false]; nz]));
        let slot_p = Arc::clone(&slot);
        let _ = std::thread::spawn(move || {
            let _g = slot_p.lock().unwrap();
            panic!("poison mesa_faces");
        })
        .join();
        mesh.mesa_faces = Some(slot);
        let e = mesh.mesa_conv(nz).expect_err("poisoned lock must error");
        assert!(e.to_string().contains("poisoned"), "{e}");
    }

    #[test]
    fn smooth_planner_refuses_u_state_without_amr() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.amr.use_split_merge_amr = false;
        let nz = 8usize;
        let ns = mesh.net.species.n();
        let mut st = minimal_state(nz);
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            st.x.set(0, k, 0.70);
            st.x.set(1, k, 0.30);
        }
        st.u = Some(vec![0.0; nz]);
        mesh.held = Some(super::IterateValues {
            ln_p: vec![20.0; nz],
            eps_nuc: vec![0.0; nz],
            cats: Vec::new(),
        });
        let e = mesh
            .plan_inner(&st)
            .expect_err("smooth_planner must refuse state.u when AMR is off");
        assert!(
            e.to_string()
                .contains("smooth_planner does not remap Riemann velocity u"),
            "{e}"
        );
    }

    #[test]
    fn clear_face_caches_in_snapshot_clears_all_three_and_keeps_held() {
        let mut mesh = test_mesh();
        let nz = 4usize;
        let mx = Arc::new(Mutex::new(vec![true; nz + 1]));
        let mf = Arc::new(Mutex::new(vec![[true, false]; nz]));
        mesh.mixed_faces = Some(Arc::clone(&mx));
        mesh.mesa_faces = Some(Arc::clone(&mf));
        mesh.accepted_mixed = Some(vec![true; nz + 1]);
        mesh.accepted_mesa_faces = Some(vec![[true, false]; nz]);
        mesh.controls.conv_bdy = Some(super::ConvBdyFunction {
            weight: 1.0,
            dq_limit: 3e-5,
            min_dt_yrs: 1e-3,
        });
        mesh.accepted_bdys = Some(super::StepBoundaries {
            dt: 1.0,
            nz,
            loc: vec![2],
            top: vec![true],
        });
        let held = super::IterateValues {
            ln_p: vec![10.0; nz],
            eps_nuc: vec![1.0; nz],
            cats: Vec::new(),
        };
        mesh.held = Some(held.clone());
        mesh.generation.store(7, super::Ordering::Relaxed);
        mesh.stats = super::RemeshStats {
            remeshes: 3,
            splits: 11,
            merges: 5,
            ratio_refused: 2,
            mesa_unequal_splits: 1,
        };
        mesh.plans_without_face_maps
            .store(4, super::Ordering::Relaxed);

        let mut snap = <StarMesh as Component>::snapshot(&mesh);
        super::clear_face_caches_in_snapshot(&mut snap, true, true, true)
            .expect("clear snapshot face caches");
        mesh.generation.store(99, super::Ordering::Relaxed);
        mesh.stats = super::RemeshStats::default();
        mesh.plans_without_face_maps
            .store(99, super::Ordering::Relaxed);
        <StarMesh as Component>::restore(&mut mesh, &snap)
            .expect("restore cleared snapshot");

        assert!(mx.lock().expect("mx").is_empty());
        assert!(mf.lock().expect("mf").is_empty());
        assert!(mesh.accepted_mixed.is_none());
        assert!(mesh.accepted_mesa_faces.is_none());
        assert!(mesh.accepted_bdys.is_none());
        assert_eq!(mesh.held, Some(held));
        assert_eq!(mesh.generation.load(super::Ordering::Relaxed), 7);
        assert_eq!(mesh.stats.remeshes, 3);
        assert_eq!(mesh.stats.splits, 11);
        assert_eq!(mesh.stats.merges, 5);
        assert_eq!(mesh.stats.ratio_refused, 2);
        assert_eq!(mesh.stats.mesa_unequal_splits, 1);
        assert_eq!(
            mesh.plans_without_face_maps.load(super::Ordering::Relaxed),
            4
        );
    }

    #[test]
    fn smooth_deadband_keeps_calm_mesh_bit_exact() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        let nz = 12usize;
        let mut st = minimal_state(nz);
        st.dm = (0..nz)
            .map(|k| 1.0e31 * (1.0 + 0.05 * (k as f64).sin()))
            .collect();
        let t = vec![1.0e31; nz];
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("smooth_ops");
        assert!(ops.iter().all(|o| matches!(o, CellOp::Keep(_))));
        assert!(rdm.is_empty());
    }

    #[test]
    fn smooth_delta_factor_step_up_and_back() {
        let dm0 = vec![1.0e31; 12];
        let t_fine = vec![0.75e31; 12];
        let refined = super::cut_smooth_segment(
            &dm0,
            &t_fine,
            (None, None),
            2.5,
            None,
            1e-14,
            2,
            true,
            true,
        )
        .expect("1.0 -> 0.75 refines");
        assert_eq!(refined.len(), 16);
        let t_base = vec![1.0e31; refined.len()];
        let back = super::cut_smooth_segment(
            &refined,
            &t_base,
            (None, None),
            2.5,
            None,
            1e-14,
            2,
            true,
            true,
        )
        .expect("0.75 -> 1.0 coarsens back");
        assert_eq!(back.len(), 12);
        let s0: f64 = dm0.iter().sum();
        let s2: f64 = back.iter().sum();
        assert!(((s2 - s0) / s0).abs() < 1e-14);
    }

    #[test]
    fn smooth_small_segments_and_target_step_do_not_oscillate() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.controls.protect_outer = 1;
        mesh.controls.protect_inner = 1;
        let nz = 10usize;
        let ns = mesh.net.species.n();
        let mut st = minimal_state(nz);
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            st.x.set(0, k, 0.70);
            st.x.set(1, k, 0.30);
        }
        // Pin face 3 so `[1..3)` is a 2-cell segment with `dm/t = 1.45` (< 1.50).
        // Under the exact face convention (`!mx[k] && (mx[k-1] || mx[k+1])`),
        // `mixed[..3] = true` leaves face 3 unmixed next to mixed face 2;
        // the old `mixed[..4]` relied on the off-by-1 `mx[k] != mx[k+1]` bug.
        let mixed = Arc::new(Mutex::new(vec![false; nz + 1]));
        for m in &mut mixed.lock().expect("mixed")[..3] {
            *m = true;
        }
        mesh.mixed_faces = Some(Arc::clone(&mixed));
        st.dm = vec![
            1.0e31, 1.45e31, 1.45e31, 1.0e31, 1.0e31, 1.0e31, 1.0e31, 1.0e31,
            1.0e31, 1.0e31,
        ];
        // Also impose a 1.5x target step inside `[3..9)`: must not trigger ratio re-cut.
        let t = vec![
            1.0e31, 1.0e31, 1.0e31, 1.0e31, 1.0e31, 1.0e31, 1.5e31, 1.5e31,
            1.5e31, 1.0e31,
        ];
        st.dm[6] = 1.5e31;
        st.dm[7] = 1.5e31;
        st.dm[8] = 1.5e31;
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("smooth_ops");
        assert!(
            ops.iter().all(|o| matches!(o, CellOp::Keep(_))),
            "expected all Keep, got {ops:?}"
        );
        assert!(rdm.is_empty());
    }

    #[test]
    fn smooth_recut_1000_preserves_he_and_metal_gradient() {
        let nz0 = 20usize;
        let ns = 3usize; // h1, he4, z_metal
        let m_tot = 20.0_f64;
        // Exact analytical linear gradient in enclosed mass coordinate `s ∈ [0, M]`:
        // He4(s) = 0.28 + 0.62 * (s/M), Z(s) = 0.02 + 0.06 * (s/M), H1 = 1 - He4 - Z.
        let exact_x = |s: f64| -> [f64; 3] {
            let f = (s / m_tot).clamp(0.0, 1.0);
            let he = 0.28 + 0.62 * f;
            let z = 0.02 + 0.06 * f;
            [1.0 - he - z, he, z]
        };
        let init_state = || {
            let dm = vec![1.0_f64; nz0];
            let mut x = SpeciesMajor::zeros(ns, nz0);
            let mut s = 0.0;
            for k in 0..nz0 {
                let v = exact_x(s + 0.5 * dm[k]);
                x.set(0, k, v[0]);
                x.set(1, k, v[1]);
                x.set(2, k, v[2]);
                s += dm[k];
            }
            (dm, x)
        };
        let recut_step = |dm: &[f64],
                          x: &SpeciesMajor,
                          new_dm: &[f64],
                          use_slopes: bool|
         -> SpeciesMajor {
            let m = dm.len();
            let n = new_dm.len();
            let mut fo = Vec::with_capacity(m + 1);
            fo.push(0.0);
            for &d in dm {
                fo.push(fo.last().unwrap() + d);
            }
            let slopes: Vec<(Vec<f64>, Vec<f64>)> = (0..m)
                .map(|i| {
                    if use_slopes {
                        super::rezone_species_slopes(dm, x, i, 0.1)
                    } else {
                        let c0 = (0..ns).map(|s| x.get(s, i)).collect();
                        (c0, vec![0.0; ns])
                    }
                })
                .collect();
            let mut out = SpeciesMajor::zeros(ns, n);
            let mut top = 0.0;
            let mut oi = 0usize;
            for (j, &w_dm) in new_dm.iter().enumerate() {
                let bot = if j + 1 == n { fo[m] } else { top + w_dm };
                while oi + 1 < m && fo[oi + 1] <= top {
                    oi += 1;
                }
                let mut acc = [0.0; 3];
                let mut w_sum = 0.0;
                let mut idx = oi;
                while idx < m && fo[idx] < bot {
                    let lo = fo[idx].max(top);
                    let hi = fo[idx + 1].min(bot);
                    let w = hi - lo;
                    if w > 0.0 {
                        let d_mid = fo[idx] + 0.5 * dm[idx] - 0.5 * (lo + hi);
                        let (c0, c1) = &slopes[idx];
                        for s in 0..ns {
                            acc[s] += w * (c0[s] + c1[s] * d_mid);
                        }
                        w_sum += w;
                    }
                    idx += 1;
                }
                for s in 0..ns {
                    let v = acc[s] / w_sum;
                    assert!((0.0..=1.0).contains(&v), "out of [0,1]: {v}");
                    out.set(s, j, v);
                }
                let sum_s: f64 = (0..ns).map(|s| out.get(s, j)).sum();
                assert!((sum_s - 1.0).abs() < 1e-13, "sum={sum_s}");
                top = bot;
            }
            out
        };
        let measure = |dm: &[f64], x: &SpeciesMajor| -> (f64, f64) {
            let mut s = 0.0;
            let (mut max_he, mut max_z) = (0.0_f64, 0.0_f64);
            for k in 0..dm.len() {
                let ex = exact_x(s + 0.5 * dm[k]);
                max_he = max_he.max((x.get(1, k) - ex[1]).abs());
                max_z = max_z.max((x.get(2, k) - ex[2]).abs());
                s += dm[k];
            }
            (max_he, max_z)
        };
        let run_1000 = |use_slopes: bool| -> (f64, f64, f64) {
            let (mut dm, mut x) = init_state();
            let he0: f64 = (0..dm.len()).map(|k| dm[k] * x.get(1, k)).sum();
            let z0: f64 = (0..dm.len()).map(|k| dm[k] * x.get(2, k)).sum();
            for step in 0..1000 {
                let tgt = if step % 2 == 0 { 0.75 } else { 1.0 };
                let t = vec![tgt; dm.len()];
                let new_dm = super::cut_smooth_segment(
                    &dm,
                    &t,
                    (None, None),
                    2.5,
                    None,
                    1e-14,
                    2,
                    true,
                    true,
                )
                .unwrap_or_else(|| dm.clone());
                x = recut_step(&dm, &x, &new_dm, use_slopes);
                dm = new_dm;
            }
            let he1: f64 = (0..dm.len()).map(|k| dm[k] * x.get(1, k)).sum();
            let z1: f64 = (0..dm.len()).map(|k| dm[k] * x.get(2, k)).sum();
            assert!(((he1 - he0) / he0).abs() < 1e-13);
            assert!(((z1 - z0) / z0).abs() < 1e-13);
            let (max_he, max_z) = measure(&dm, &x);
            (max_he, max_z, ((he1 - he0) / he0).abs())
        };
        // Legacy 1->2 / 2->1 cycle over 1000 rounds (sloped split, flat merge).
        let run_legacy_1000 = || -> (f64, f64) {
            let (mut dm, mut x) = init_state();
            for step in 0..1000 {
                let new_dm = if step % 2 == 0 {
                    dm.iter()
                        .flat_map(|&d| [0.5 * d, 0.5 * d])
                        .collect::<Vec<_>>()
                } else {
                    dm.chunks_exact(2).map(|w| w[0] + w[1]).collect::<Vec<_>>()
                };
                x = recut_step(&dm, &x, &new_dm, step % 2 == 0);
                dm = new_dm;
            }
            measure(&dm, &x)
        };
        let (sl_he, sl_z, sl_cons) = run_1000(true);
        let (fl_he, fl_z, _) = run_1000(false);
        let (lg_he, lg_z) = run_legacy_1000();
        eprintln!(
            "1000-recut He/Z drift: sloped=({sl_he:.4e}, {sl_z:.4e}, cons={sl_cons:.2e}) flat=({fl_he:.4e}, {fl_z:.4e}) legacy_2to1=({lg_he:.4e}, {lg_z:.4e})"
        );
        assert!(
            sl_he < fl_he && sl_z < fl_z,
            "sloped reconstruction must smear less than flat overlap"
        );
        assert!(
            sl_he < 1e-12 && sl_z < 1e-12,
            "1000-recut sloped drift too large: he={sl_he:.4e} z={sl_z:.4e}"
        );
    }

    #[test]
    fn smooth_conserves_vel_mlt_vc_j_rot_and_degenerate() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.controls.degenerate = DegenerateRemap::Mesa;
        let nz = 8usize;
        let ns = mesh.net.species.n();
        let mut st = minimal_state(nz);
        st.dm = vec![
            1.0e31, 1.35e31, 1.35e31, 1.35e31, 1.35e31, 1.0e31, 1.0e31, 1.0e31,
        ];
        st.ln_r = (0..nz).map(|k| 25.0 - 0.1 * k as f64).collect();
        st.inner.m = 1.0e32;
        st.inner.r = (24.0_f64).exp();
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            st.x.set(0, k, 0.70);
            st.x.set(1, k, 0.30);
        }
        st.vel = Some(vec![0.0; nz]);
        st.j_rot = Some(vec![1.0e15; nz]);
        st.fields.push(spyres_next_engine::state::ZoneField {
            name: crate::conv_speed::MLT_VC,
            owner: crate::conv_speed::OWNER,
            policy: spyres_next_engine::state::RemapPolicy::FacePoint,
            values: vec![1.0e4; nz],
        });
        let t = vec![1.0e31; nz];
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("smooth_ops");
        assert!(ops.iter().any(|o| matches!(o, CellOp::Rezone(..))));
        let new_dm: Vec<f64> = {
            let mut v = Vec::new();
            let mut rz = 0;
            for op in &ops {
                match *op {
                    CellOp::Keep(k) => v.push(st.dm[k]),
                    CellOp::Split(k, n) => {
                        v.extend(std::iter::repeat_n(st.dm[k] / n as f64, n))
                    }
                    CellOp::Merge(k, n) => v.push(st.dm[k..k + n].iter().sum()),
                    CellOp::Rezone(..) => {
                        v.extend_from_slice(&rdm[rz]);
                        rz += 1;
                    }
                }
            }
            v
        };
        let mut e = vec![0.0; nz];
        let mut b = spyres_next_engine::micro::ThermoBatch::default();
        fill_thermo_batch(&mesh.net.species, &st, &mut b);
        let eos_out = mesh
            .eos_batch(BatchKey::new(1, PLAN_CHUNK + 901), &b)
            .expect("eos");
        e.copy_from_slice(&eos_out.e.val);
        let e_old_tot: f64 = st.dm.iter().zip(&e).map(|(m, ev)| m * ev).sum();
        let sp_old: f64 = (0..nz).map(|k| st.dm[k] * st.x.get(0, k)).sum();
        mesh.ops = ops;
        mesh.rezone_dm = rdm;
        mesh.old_dm = st.dm.clone();
        mesh.old_e = e;
        let (out, groups) = mesh
            .reconstruct(&st, new_dm.len(), None)
            .expect("reconstruct");
        assert_eq!(out.dm.len(), new_dm.len());
        let e_new_tot: f64 = groups.iter().map(|g| g.2).sum::<f64>()
            + mesh
                .ops
                .iter()
                .filter_map(|op| match *op {
                    CellOp::Keep(k) => Some(st.dm[k] * mesh.old_e[k]),
                    _ => None,
                })
                .sum::<f64>();
        assert!(((e_new_tot - e_old_tot) / e_old_tot).abs() < 1e-13);
        let sp_new: f64 =
            (0..out.dm.len()).map(|k| out.dm[k] * out.x.get(0, k)).sum();
        assert!(((sp_new - sp_old) / sp_old).abs() < 1e-14);
        assert!(out.vel.is_some());
        assert!(out.j_rot.is_some());
        assert!(out.field(crate::conv_speed::MLT_VC).is_some());
    }

    #[test]
    fn relax_remesh_defer_gate_and_hold_plan_behave_as_specified() {
        use super::should_defer_relax_remesh;
        use std::sync::atomic::Ordering;

        // Large |dE_grav| relative to |L * dt| defers during relax.
        assert!(should_defer_relax_remesh(-3.4e42, 5.8e32, 0.0379, false));
        assert!(should_defer_relax_remesh(3.4e42, -5.8e32, 0.0379, false));
        // Long step where |dE_grav| <= |L * dt| proceeds.
        assert!(!should_defer_relax_remesh(3.2e42, 5.0e36, 3.16e10, false));
        // End-of-relax override always proceeds.
        assert!(!should_defer_relax_remesh(-3.4e42, 5.8e32, 0.0379, true));
        // Non-finite inputs never silently defer.
        assert!(!should_defer_relax_remesh(f64::NAN, 1.0, 1.0, false));
        assert!(!should_defer_relax_remesh(1.0, f64::INFINITY, 1.0, false));

        // Verify `hold_plan` keeps `skip_first_plan` untouched while set.
        let cfg = crate::StarConfig::new("approx21.net", 0.02, 1.89);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        mesh.skip_first_plan = true;
        mesh.hold_plan.store(true, Ordering::Relaxed);
        let st = State {
            dm: vec![1.0e28],
            ln_rho: vec![0.0],
            ln_t: vec![16.0],
            ln_r: vec![23.0],
            lum: vec![1.0e33],
            vel: None,
            u: None,
            j_rot: None,
            x: SpeciesMajor::zeros(mesh.net.species.n(), 1),
            age: 0.0,
            dt: 1.0,
            model_number: 1,
            inner: spyres_next_engine::state::InnerBoundary::default(),
            fields: Vec::new(),
        };
        let budget = spyres_next_engine::budget::ErrorBudget::new(
            1e-4,
            spyres_next_engine::dial::Accuracy::One,
            &[(spyres_next_engine::budget::ErrorSource::Time, 1.0)],
        )
        .expect("budget");
        let out = <StarMesh as spyres_next_engine::mesh::Mesh<Exact>>::plan(
            &mut mesh, &st, &budget,
        )
        .expect("held plan");
        assert!(out.is_none());
        assert!(
            mesh.skip_first_plan,
            "hold_plan must not consume skip_first_plan"
        );
    }

    #[test]
    fn deferred_relax_remesh_preserves_mixed_and_mesa_faces() {
        let mut mesh = test_mesh();
        let nz = 12usize;
        let ns = mesh.net.species.n();
        let mut st = minimal_state(nz);
        st.dm = vec![1.0e31; nz];
        st.ln_rho = vec![2.0; nz];
        st.ln_t = vec![16.0; nz];
        // Huge core/envelope radius contrast so splitting cell 0 gives large
        // |dE_grav| >> |L * dt|.
        st.ln_r = (0..nz).map(|k| 25.0 - 0.1 * k as f64).collect();
        st.lum = vec![1.0e20; nz];
        st.dt = 1.0e-3;
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            st.x.set(0, k, 0.70);
            st.x.set(1, k, 0.30);
        }
        let mut b = spyres_next_engine::micro::ThermoBatch::default();
        fill_thermo_batch(&mesh.net.species, &st, &mut b);
        let eos_out = mesh
            .eos_batch(BatchKey::new(1, PLAN_CHUNK + 950), &b)
            .expect("eos");
        mesh.old_e = eos_out.e.val.clone();
        mesh.old_dm = st.dm.clone();
        mesh.ops = (0..nz)
            .map(|k| {
                if k == 0 {
                    CellOp::Split(0, 2)
                } else {
                    CellOp::Keep(k)
                }
            })
            .collect();
        mesh.rezone_dm.clear();
        let mixed_vec: Vec<bool> = (0..=nz).map(|k| k < 5).collect();
        let mesa_vec: Vec<[bool; 2]> =
            (0..nz).map(|k| [k >= 2 && k < 6, false]).collect();
        mesh.mixed_faces = Some(Arc::new(Mutex::new(mixed_vec.clone())));
        mesh.mesa_faces = Some(Arc::new(Mutex::new(mesa_vec.clone())));
        mesh.accepted_mixed = Some(mixed_vec.clone());
        mesh.accepted_mesa_faces = Some(mesa_vec.clone());
        let counter = Arc::new(std::sync::atomic::AtomicU64::new(0));
        mesh.defer_large_grav_during_relax = Some(Arc::clone(&counter));
        let mut new_dm = vec![0.5e31, 0.5e31];
        new_dm.extend(st.dm[1..].iter().copied());
        let plan = spyres_next_engine::mesh::MeshPlan { dm: new_dm };
        let mut out = st.clone();
        let mut work = spyres_next_num::CostCounters::default();
        <StarMesh as spyres_next_engine::mesh::Mesh<Exact>>::remap(
            &mut mesh, &plan, &st, &mut out, &mut work,
        )
        .expect("deferred remap succeeds");
        assert_eq!(counter.load(std::sync::atomic::Ordering::Relaxed), 1);
        assert!(mesh.last_remap_deferred);
        assert_eq!(out.n_zones(), nz);
        assert_eq!(mesh.mixed(nz).expect("mixed ok"), Some(mixed_vec));
        assert_eq!(mesh.accepted_mesa_faces, Some(mesa_vec.clone()));
        assert_eq!(
            mesh.mesa_faces
                .as_ref()
                .expect("mesa_faces present")
                .lock()
                .expect("mesa_faces lock")
                .clone(),
            mesa_vec
        );
    }

    #[test]
    fn hold_until_model_skips_remesh_until_window_expires() {
        use spyres_next_engine::budget::{ErrorBudget, ErrorSource};
        use spyres_next_engine::dial::Accuracy;
        use spyres_next_engine::mesh::Mesh;

        let cfg = crate::StarConfig::new("basic.net", 0.02, 1.0);
        let micro = crate::run::Micro::new(&cfg).expect("micro");
        let mut mesh = StarMesh::new(
            WindMesh::new(true),
            &micro.eos,
            Arc::clone(&micro.net),
            true,
        );
        let mut st = State::default();
        st.model_number = 12;
        let hold = Arc::new(std::sync::atomic::AtomicU64::new(15));
        mesh.hold_until_model = Some(Arc::clone(&hold));
        let budget = ErrorBudget::new(
            1e-4,
            Accuracy::One,
            &[(ErrorSource::Newton, 1.0)],
        )
        .expect("budget");
        assert!(<StarMesh as Mesh<Exact>>::plan(&mut mesh, &st, &budget)
            .expect("plan held")
            .is_none());
        assert_eq!(hold.load(std::sync::atomic::Ordering::Relaxed), 15);
    }

    #[test]
    fn targets_with_sub_epsilon_cell_does_not_poison_star_to_min_dq() {
        let mesh = test_mesh();
        let nz = 80usize;
        let mass = 1.0e33_f64;
        let make_state = |with_tiny: bool| {
            let mut st = minimal_state(nz);
            let mut dm = vec![mass / nz as f64; nz];
            if with_tiny {
                dm[5] = 3.0e-17 * mass;
                // Keep total mass identical across both states.
                let delta = (mass / nz as f64) - dm[5];
                dm[4] += 0.5 * delta;
                dm[6] += 0.5 * delta;
            }
            st.dm = dm;
            st.ln_t = (0..nz).map(|k| 12.0 + 0.08 * k as f64).collect();
            st.ln_rho = (0..nz).map(|k| -15.0 + 0.3 * k as f64).collect();
            let ns = mesh.net.species.n();
            st.x = SpeciesMajor::zeros(ns, nz);
            for k in 0..nz {
                st.x.set(0, k, 0.7);
                st.x.set(1, k, 0.3);
            }
            st
        };
        let st_ref = make_state(false);
        let st_tiny = make_state(true);
        let ln_p: Vec<f64> = (0..nz).map(|k| 15.0 + 0.4 * k as f64).collect();
        let eps = vec![0.0; nz];
        let t_ref = mesh.targets(&st_ref, &ln_p, &eps, &[]).expect("ref");
        let t_tiny = mesh.targets(&st_tiny, &ln_p, &eps, &[]).expect("tiny");
        let floor = mesh.controls.min_dq * mass;
        for k in 26..nz {
            assert!(
                t_tiny[k] > 10.0 * floor,
                "cell {k} poisoned to floor: {} vs {}",
                t_tiny[k],
                floor
            );
            let rel = (t_tiny[k] - t_ref[k]).abs() / t_ref[k];
            assert!(
                rel <= 1e-12,
                "cell {k} drifted: tiny={} ref={} rel={rel:.3e}",
                t_tiny[k],
                t_ref[k]
            );
        }
    }

    #[test]
    fn smooth_ops_respects_min_dm_with_delta_scale_below_one() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.smooth_delta_scale = 0.72;
        mesh.smooth_target_ratio_cap = Some(1.25);
        mesh.controls.min_dq = 1e-14;
        mesh.controls.min_dq_for_split = 1e-14;
        let nz = 32usize;
        let mass = 1.0e33_f64;
        let min_dm = mesh.controls.min_dq * mass;
        let mut st = minimal_state(nz);
        let mut dm = vec![0.0; nz];
        // Put cells just above `min_dm` beside a coarse interior so `0.72`
        // scaling and geometric ladders try to push new cells below `min_dm`.
        for (k, d) in dm.iter_mut().enumerate() {
            *d = if k < 6 {
                1.5 * min_dm
            } else {
                mass * (1.25_f64).powi(k as i32 - 6)
            };
        }
        let sum_tail: f64 = dm[6..].iter().sum();
        let sum_head: f64 = dm[..6].iter().sum();
        let scale_tail = (mass - sum_head) / sum_tail;
        for d in &mut dm[6..] {
            *d *= scale_tail;
        }
        st.dm = dm;
        let ns = mesh.net.species.n();
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            st.x.set(0, k, 0.7);
            st.x.set(1, k, 0.3);
        }
        let t = vec![min_dm; nz];
        let (ops, rdm) = mesh.smooth_ops(&st, &t).expect("smooth_ops");
        let mut rz = 0usize;
        for op in &ops {
            match *op {
                CellOp::Split(k, n) => {
                    let child = st.dm[k] / n as f64;
                    assert!(
                        child >= min_dm,
                        "split of cell {k} made child {child:.3e} < {min_dm:.3e}"
                    );
                }
                CellOp::Rezone(..) => {
                    for &d in &rdm[rz] {
                        assert!(
                            d >= min_dm,
                            "rezone emitted cell {d:.3e} < {min_dm:.3e}"
                        );
                    }
                    rz += 1;
                }
                CellOp::Keep(_) | CellOp::Merge(..) => {}
            }
        }
    }

    #[test]
    fn fix4_end_cell_below_min_dlnr_not_split_and_protect_inner_merges_thin_pair(
    ) {
        use spyres_next_num::MathPolicy;
        let mut mesh = test_mesh();
        mesh.controls.merge_if_dlnr_too_small = true;
        mesh.controls.min_dlnr = 1.0e-9;
        mesh.controls.max_center_cell_dq = Some(1.0e-6);
        mesh.controls.protect_inner = 2;
        mesh.controls.protect_outer = 1;
        mesh.controls.allow_split = true;
        mesh.controls.allow_merge = true;

        let nz = 6usize;
        let mass = 1.0e27_f64;
        let mut st = minimal_state(nz);
        st.dm = vec![mass / nz as f64; nz];
        st.inner.r = 3.16e6;
        let ln_rc = Exact::ln(st.inner.r);
        // Bottom cell dlnr = 1e-12 (< min_dlnr = 1e-9), others generous.
        st.ln_r = vec![
            ln_rc + 5.0e-5,
            ln_rc + 4.0e-5,
            ln_rc + 3.0e-5,
            ln_rc + 2.0e-5,
            ln_rc + 1.0e-5,
            ln_rc + 1.0e-12,
        ];
        // Target forces splitting nz-1 if end_cell guard were absent.
        let t = vec![mass; nz];
        let t_split = {
            let mut v = t.clone();
            v[nz - 1] = 1.0e-10 * mass;
            v
        };

        // 1. Both plan_ops and smooth_ops must merge (nz-2, nz-1) despite
        // protect_inner = 2, and must NOT split nz-1.
        mesh.smooth_planner = false;
        let ops_old = mesh
            .plan_ops(&st, &t_split, None)
            .expect("plan_ops thin inner");
        assert!(
            ops_old.contains(&CellOp::Merge(nz - 2, 2)),
            "plan_ops failed to merge thin protected inner pair: {ops_old:?}"
        );
        assert!(
            !ops_old
                .iter()
                .any(|op| matches!(op, CellOp::Split(k, _) if *k == nz - 1)),
            "plan_ops split thin end cell: {ops_old:?}"
        );

        mesh.smooth_planner = true;
        let (ops_sm, _) = mesh
            .smooth_ops(&st, &t_split)
            .expect("smooth_ops thin inner");
        assert!(
            ops_sm.contains(&CellOp::Merge(nz - 2, 2)),
            "smooth_ops failed to merge thin protected inner pair: {ops_sm:?}"
        );
        assert!(
            !ops_sm
                .iter()
                .any(|op| matches!(op, CellOp::Split(k, _) if *k == nz - 1)),
            "smooth_ops split thin end cell: {ops_sm:?}"
        );

        // 2. When the bottom cell has dlnr = 1e-8 (>= 2 * min_dlnr = 2e-9),
        // it must NOT be merged and may still split under max_center_cell_dq.
        st.ln_r[nz - 1] = ln_rc + 1.0e-8;
        mesh.smooth_planner = false;
        let ops_thick = mesh
            .plan_ops(&st, &t_split, None)
            .expect("plan_ops thick inner");
        assert!(
            ops_thick
                .iter()
                .any(|op| matches!(op, CellOp::Split(k, _) if *k == nz - 1)),
            "plan_ops refused to split thick end cell: {ops_thick:?}"
        );
    }

    fn linear_rezone_fixture(
        scale: usize,
        linear_t_mode: bool,
    ) -> (StarMesh, State, Vec<f64>, usize, usize, usize, f64, f64) {
        let mut mesh = test_mesh();
        mesh.controls.max_rel_delta_ie = 0.05;
        let k = 2 * scale;
        let m = 4 * scale;
        let n = 3 * scale;
        let nz = k + m + 2 * scale;
        let ns = 2usize;
        let mut st = minimal_state(nz);
        let dm_cell = 1.0e30 / scale as f64;
        st.dm = vec![dm_cell; nz];
        st.inner.m = 1.0e32;
        st.inner.r = 1.0e10;
        let m_tot: f64 = st.dm.iter().sum();
        let m_mid_ref = 0.5 * m_tot;
        let x_centre = |idx: usize| -> f64 {
            let depth: f64 = st.dm[..idx].iter().sum();
            (m_tot - (depth + 0.5 * st.dm[idx])) - m_mid_ref
        };
        let v0 = 0.2_f64;
        let sv = -0.15 * v0 / m_tot;
        let e0 = 1.0e15_f64;
        let se = 0.4 * e0 / m_tot;
        let t0 = 1.0e7_f64;
        let st_slope = 0.35 * t0 / m_tot;
        let lt0 = t0.ln();
        let slt = 0.35 / m_tot;
        let mut old_e = vec![0.0; nz];
        st.x = SpeciesMajor::zeros(ns, nz);
        for i in 0..nz {
            let dx = x_centre(i);
            let vi = v0 + sv * dx;
            st.ln_rho[i] = -vi.ln();
            // Linear T gives curved ln T = ln(T(m)) so 2nd-order convergence shows up cleanly.
            st.ln_t[i] = if linear_t_mode {
                (t0 + st_slope * dx).ln()
            } else {
                lt0 + slt * dx
            };
            old_e[i] = e0 + se * dx;
            let x0 = (0.70 + 0.08 * dx / m_tot).clamp(0.05, 0.95);
            st.x.set(0, i, x0);
            st.x.set(1, i, 1.0 - x0);
        }
        // Build face radii consistent with v(m) from the inside out.
        let mut r3 = vec![0.0; nz];
        let mut acc = st.inner.r * st.inner.r * st.inner.r;
        for i in (0..nz).rev() {
            let vi = (-st.ln_rho[i]).exp();
            acc += (3.0 / (4.0 * std::f64::consts::PI)) * vi * st.dm[i];
            r3[i] = acc;
        }
        st.ln_r = r3.iter().map(|v| v.ln() / 3.0).collect();
        let omega0 = 1.0e-4_f64;
        st.j_rot = Some(
            st.ln_r
                .iter()
                .map(|&lr| (2.0 / 3.0) * (2.0 * lr).exp() * omega0)
                .collect(),
        );
        // Slightly asymmetric new cell masses inside k..k+m so faces genuinely shift.
        let seg_mass: f64 = st.dm[k..k + m].iter().sum();
        let mut new_seg = Vec::with_capacity(n);
        let mut used = 0.0;
        for j in 0..n {
            let w = if j + 1 == n {
                seg_mass - used
            } else {
                let frac = (1.0 + 0.12 * ((j as f64 + 0.5) / n as f64 - 0.5))
                    / n as f64;
                seg_mass * frac
            };
            new_seg.push(w);
            used += w;
        }
        let mut ops = Vec::new();
        for i in 0..k {
            ops.push(CellOp::Keep(i));
        }
        ops.push(CellOp::Rezone(k, m, n));
        for i in (k + m)..nz {
            ops.push(CellOp::Keep(i));
        }
        mesh.ops = ops;
        mesh.rezone_dm = vec![new_seg.clone()];
        mesh.old_dm = st.dm.clone();
        mesh.old_e = old_e;
        let nn = k + n + (nz - k - m);
        (mesh, st, new_seg, k, m, n, omega0, nn as f64)
    }

    #[test]
    fn rezone_linear_t_e_v_stay_linear_and_second_order_under_halving() {
        let mut lnt_errs = [0.0_f64; 2];
        let mut max_e_err = 0.0_f64;
        let mut max_v_err = 0.0_f64;
        for (idx, &scale) in [1usize, 2usize].iter().enumerate() {
            let (mesh, st, new_seg, k, m, n, _omega0, nn_f) =
                linear_rezone_fixture(scale, true);
            let nn = nn_f as usize;
            let (out, mut groups) =
                mesh.reconstruct(&st, nn, None).expect("reconstruct");
            let (_shift, clamped) = mesh.balance_potential_energy(
                &st,
                &out,
                &mut groups,
                None,
                None,
                (&[], &[]),
            );
            assert_eq!(clamped, 0, "unexpected PE clamp in linear fixture");
            let m_tot: f64 = st.dm.iter().sum();
            let m_mid_ref = 0.5 * m_tot;
            let v0 = 0.2_f64;
            let sv = -0.15 * v0 / m_tot;
            let e0 = 1.0e15_f64;
            let se = 0.4 * e0 / m_tot;
            let t0 = 1.0e7_f64;
            let st_slope = 0.35 * t0 / m_tot;
            // Compute pooled constant d across the rezoned stretch.
            let pe_old = super::cell_specific_pe_cgrav(
                &st.dm,
                &st.ln_r,
                (st.inner.m, st.inner.r),
                &[],
            );
            let pe_new = super::cell_specific_pe_cgrav(
                &out.dm,
                &out.ln_r,
                (out.inner.m, out.inner.r),
                &[],
            );
            let seg_pe_old: f64 =
                (k..k + m).map(|i| st.dm[i] * pe_old[i]).sum();
            let seg_pe_new: f64 =
                (k..k + n).map(|j| out.dm[j] * pe_new[j]).sum();
            let seg_dm: f64 = new_seg.iter().sum();
            let d_const = (seg_pe_old - seg_pe_new) / seg_dm;
            let mut e_err = 0.0_f64;
            let mut v_err = 0.0_f64;
            let mut lt_err = 0.0_f64;
            let mut depth: f64 = out.dm[..k].iter().sum();
            for j in 0..n {
                let dm_j = out.dm[k + j];
                let x_mid = (m_tot - (depth + 0.5 * dm_j)) - m_mid_ref;
                let e_exact = e0 + se * x_mid + d_const;
                let v_exact = v0 + sv * x_mid;
                // Exact cell average of ln(T(m)) over [x_mid - dm_j/2, x_mid + dm_j/2].
                let a = t0 + st_slope * (x_mid - 0.5 * dm_j);
                let b = t0 + st_slope * (x_mid + 0.5 * dm_j);
                let lt_exact = ((b * b.ln() - b) - (a * a.ln() - a)) / (b - a);
                let e_got = groups[j].2 / dm_j;
                let v_got = (-out.ln_rho[k + j]).exp();
                let lt_got = out.ln_t[k + j];
                assert!(
                    e_got.is_finite()
                        && v_got.is_finite()
                        && lt_got.is_finite()
                );
                e_err = e_err.max(((e_got - e_exact) / e_exact).abs());
                v_err = v_err.max(((v_got - v_exact) / v_exact).abs());
                lt_err = lt_err.max((lt_got - lt_exact).abs());
                depth += dm_j;
            }
            lnt_errs[idx] = lt_err;
            max_e_err = max_e_err.max(e_err);
            max_v_err = max_v_err.max(v_err);
        }
        let ratio = lnt_errs[0] / lnt_errs[1];
        eprintln!(
            "RULE_I max_e_err={max_e_err:.3e} max_v_err={max_v_err:.3e} lnt_err=[{:.3e}, {:.3e}] ratio={ratio:.2}",
            lnt_errs[0], lnt_errs[1]
        );
        assert!(
            max_e_err <= 1e-12,
            "e deviated from line + constant d: {max_e_err:.3e}"
        );
        assert!(max_v_err <= 1e-12, "v deviated from line: {max_v_err:.3e}");
        assert!(
            ratio >= 3.5 && lnt_errs[1] < 1e-4,
            "ln_t error not 2nd-order under halving: {:?} (ratio {ratio:.2})",
            lnt_errs
        );
    }

    #[test]
    fn rezone_solid_body_rotation_stays_solid() {
        let (mesh, st, _new_seg, k, m, n, omega0, nn_f) =
            linear_rezone_fixture(1, false);
        let nn = nn_f as usize;
        let (out, _groups) =
            mesh.reconstruct(&st, nn, None).expect("reconstruct");
        let jn = out.j_rot.as_deref().expect("j_rot");
        let jo = st.j_rot.as_deref().expect("old j_rot");
        let bar = |d: &[f64], i: usize| -> f64 {
            let len = d.len();
            if i == 0 {
                0.5 * d[0]
            } else if i + 1 == len {
                0.5 * d[len - 2] + d[len - 1]
            } else {
                0.5 * (d[i - 1] + d[i])
            }
        };
        let a = k;
        let b = k + n;
        let oa = k;
        let ob = k + m;
        let omegas: Vec<f64> = (a..=b)
            .map(|q| jn[q] / ((2.0 / 3.0) * (2.0 * out.ln_r[q]).exp()))
            .collect();
        let old_j: f64 = (oa..=ob).map(|c| jo[c] * bar(&st.dm, c)).sum();
        let new_j: f64 = (a..=b).map(|q| jn[q] * bar(&out.dm, q)).sum();
        let w_ref = omegas[0];
        let max_spread = omegas
            .iter()
            .map(|&w| (w / w_ref - 1.0).abs())
            .fold(0.0_f64, f64::max);
        let factor_shift = (w_ref / omega0 - 1.0).abs();
        let j_err = (new_j / old_j - 1.0).abs();
        eprintln!(
            "RULE_II max_omega_spread={max_spread:.3e} factor_shift={factor_shift:.3e} j_err={j_err:.3e}"
        );
        assert!(
            max_spread <= 1e-13,
            "solid-body omega spread across rezoned stretch: {max_spread:.3e}"
        );
        assert!(j_err <= 1e-12, "stretch J not conserved: {j_err:.3e}");
    }

    #[test]
    fn rezone_totals_conserved_over_stretch() {
        let (mesh, st, _new_seg, k, m, n, _omega0, nn_f) =
            linear_rezone_fixture(1, true);
        let nn = nn_f as usize;
        let (out, mut groups) =
            mesh.reconstruct(&st, nn, None).expect("reconstruct");
        let (_shift, clamped) = mesh.balance_potential_energy(
            &st,
            &out,
            &mut groups,
            None,
            None,
            (&[], &[]),
        );
        assert_eq!(clamped, 0, "unexpected PE clamp");
        let pe_old = super::cell_specific_pe_cgrav(
            &st.dm,
            &st.ln_r,
            (st.inner.m, st.inner.r),
            &[],
        );
        let pe_new = super::cell_specific_pe_cgrav(
            &out.dm,
            &out.ln_r,
            (out.inner.m, out.inner.r),
            &[],
        );
        let bar = |d: &[f64], i: usize| -> f64 {
            let len = d.len();
            if i == 0 {
                0.5 * d[0]
            } else if i + 1 == len {
                0.5 * d[len - 2] + d[len - 1]
            } else {
                0.5 * (d[i - 1] + d[i])
            }
        };
        let m_old: f64 = st.dm[k..k + m].iter().sum();
        let m_new: f64 = out.dm[k..k + n].iter().sum();
        let m_err = ((m_new - m_old) / m_old).abs();
        let mut max_sp_err = 0.0_f64;
        for s in 0..st.x.n_species() {
            let sp_old: f64 =
                (k..k + m).map(|i| st.dm[i] * st.x.get(s, i)).sum();
            let sp_new: f64 =
                (k..k + n).map(|j| out.dm[j] * out.x.get(s, j)).sum();
            max_sp_err = max_sp_err.max(((sp_new - sp_old) / sp_old).abs());
        }
        let tot_old: f64 = (k..k + m)
            .map(|i| st.dm[i] * (mesh.old_e[i] + pe_old[i]))
            .sum();
        let tot_new: f64 = (0..n)
            .map(|j| groups[j].2 + out.dm[k + j] * pe_new[k + j])
            .sum();
        let epe_err = ((tot_new - tot_old) / tot_old.abs()).abs();
        let jo = st.j_rot.as_deref().expect("old j_rot");
        let jn = out.j_rot.as_deref().expect("new j_rot");
        let j_old: f64 = (k..=k + m).map(|c| jo[c] * bar(&st.dm, c)).sum();
        let j_new: f64 = (k..=k + n).map(|q| jn[q] * bar(&out.dm, q)).sum();
        let j_err = ((j_new - j_old) / j_old).abs();
        eprintln!(
            "RULE_III m_err={m_err:.3e} sp_err={max_sp_err:.3e} epe_err={epe_err:.3e} j_err={j_err:.3e}"
        );
        assert!(m_err <= 1e-12, "mass error {m_err:.3e}");
        assert!(max_sp_err <= 1e-12, "species error {max_sp_err:.3e}");
        assert!(epe_err <= 1e-12, "energy+PE error {epe_err:.3e}");
        assert!(j_err <= 1e-12, "J error {j_err:.3e}");
    }

    #[test]
    fn carry_spin_guards_single_face_missing_anchor_and_near_zero_or_flip() {
        // 1. Single-face guard (no panics, baseline preserved).
        let mut st1 = minimal_state(1);
        st1.dm = vec![1.0e30];
        st1.ln_r = vec![24.0];
        let mut jn1 = vec![42.0];
        super::carry_spin(&st1, &[99.0], &st1.dm, &st1.ln_r, &mut jn1);
        assert_eq!(jn1, vec![42.0]);

        // 2. Near-zero / sign-flipped new J guard: keep baseline instead of blowing up or flipping sign.
        let mut st = minimal_state(5);
        st.dm = vec![1.0e30; 5];
        st.ln_r = (0..5).map(|i| 25.0 - 0.1 * i as f64).collect();
        // Old faces span positive-to-negative so old J > 0 while interpolated new J flips negative.
        let j_old = vec![1.0e15, 2.0e15, -5.0e15, 1.0e15, 1.0e15];
        let new_dm = vec![1.0e30, 1.3e30, 0.7e30, 1.0e30, 1.0e30];
        let new_ln_r = vec![25.0, 24.9, 24.75, 24.7, 24.6];
        let baseline = vec![7.0; 5];
        let mut jn = baseline.clone();
        super::carry_spin(&st, &j_old, &new_dm, &new_ln_r, &mut jn);
        assert!(jn.iter().all(|v| v.is_finite()));
        // Stretched faces (1..=3) kept baseline on sign flip/cancellation; untouched faces copied.
        assert_eq!(jn[0], j_old[0]);
        assert_eq!(jn[4], j_old[4]);
        assert_eq!(&jn[1..=3], &baseline[1..=3]);
    }

    #[test]
    fn rezone_degenerate_pooled_dlnt_avoids_per_cell_fermi_collapse() {
        // 4 equal cells of an isothermal (T = 1e6 K) degenerate gas:
        // e(v, T) = K v^{-2/3} + 0.5 a T^2 v^{2/3}, e_th / e_F = 1e-4.
        let t0 = 1.0e6_f64;
        let k_f = 1.0e16_f64; // K * v0^{-2/3} = 1e16 erg/g
        let a_th = 1.0e12_f64 / (t0 * t0); // c_v * T = a * T^2 * v0^{2/3} = 1e12 erg/g
        let eos_fn = |ln_rho: f64, ln_t: f64| -> (f64, f64) {
            let v = (-ln_rho).exp();
            let t = ln_t.exp();
            let v23 = v.powf(2.0 / 3.0);
            let e_f = k_f / v23;
            let e_th = 0.5 * a_th * t * t * v23;
            (e_f + e_th, 2.0 * e_th) // d e / d ln T = a T^2 v^{2/3} = 2 e_th
        };
        let mut mesh = test_mesh();
        let nz = 4usize;
        let mut st = minimal_state(nz);
        st.dm = vec![1.0e30; nz];
        st.inner.m = 1.0e32;
        st.inner.r = 1.0e9;
        let vs: [f64; 4] = [1.0, 1.05, 1.20, 1.50];
        st.ln_rho = vs.iter().map(|v| -v.ln()).collect();
        st.ln_t = vec![t0.ln(); nz];
        let mut r3 = vec![0.0; nz];
        let mut acc = st.inner.r.powi(3);
        for i in (0..nz).rev() {
            acc += (3.0 / (4.0 * std::f64::consts::PI)) * vs[i] * st.dm[i];
            r3[i] = acc;
        }
        st.ln_r = r3.iter().map(|v| v.ln() / 3.0).collect();
        let ns = mesh.net.species.n();
        st.x = SpeciesMajor::zeros(ns, nz);
        for i in 0..nz {
            st.x.set(0, i, 0.5);
            st.x.set(1, i, 0.5);
        }
        let old_e: Vec<f64> = (0..nz)
            .map(|i| eos_fn(st.ln_rho[i], st.ln_t[i]).0)
            .collect();
        mesh.ops =
            vec![CellOp::Keep(0), CellOp::Rezone(1, 2, 2), CellOp::Keep(3)];
        mesh.rezone_dm = vec![vec![0.7e30, 1.3e30]];
        mesh.old_dm = st.dm.clone();
        mesh.old_e = old_e.clone();
        let eval_mock = &mut |_key: BatchKey,
                              b: &ThermoBatch|
         -> Result<EosOut, super::EngineError> {
            let mut out = EosOut::default();
            out.e.val = vec![0.0; b.ln_t.len()];
            out.e.d_ln_t = vec![0.0; b.ln_t.len()];
            for i in 0..b.ln_t.len() {
                let (ev, de) = eos_fn(b.ln_rho[i], b.ln_t[i]);
                out.e.val[i] = ev;
                out.e.d_ln_t[i] = de;
            }
            Ok(out)
        };
        // Baseline (per-cell, no degenerate mask — matches 1568ed54d):
        // cell 1 gets target < e_F(v_new), so per-cell solve cannot match T.
        let (mut out_old, groups_old) =
            mesh.reconstruct(&st, 4, None).expect("reconstruct old");
        assert_eq!(groups_old.len(), 2);
        let old_res = mesh.solve_energy_with_eval(
            &mut out_old,
            &groups_old,
            |_| {},
            eval_mock,
        );
        let cell0_ef = eos_fn(out_old.ln_rho[1], -100.0).0;
        let cell0_target = groups_old[0].2 / out_old.dm[1];
        let cell1_ef = eos_fn(out_old.ln_rho[2], -100.0).0;
        let cell1_target = groups_old[1].2 / out_old.dm[2];
        let cv_t = a_th * t0 * t0;
        eprintln!(
            "DEGEN_OLD groups={} cell0_d_over_cvt={:+.2} cell1_d_over_cvt={:+.2} solve_ok={}",
            groups_old.len(),
            (cell0_target - cell0_ef) / cv_t,
            (cell1_target - cell1_ef) / cv_t,
            old_res.is_ok(),
        );
        assert!(
            cell0_target < cell0_ef || cell1_target < cell1_ef,
            "baseline cell should fall below e_F (prove 1568ed54d failure)"
        );
        assert!(
            old_res.is_err(),
            "baseline per-cell solve unexpectedly succeeded"
        );

        // Pooled d ln T rule (degen_mask = true on all 4 cells):
        let mask = [true; 4];
        let (mut out_new, groups_new) = mesh
            .reconstruct(&st, 4, Some(&mask))
            .expect("reconstruct new");
        assert_eq!(
            groups_new.len(),
            1,
            "contiguous degenerate run must pool into 1 group"
        );
        assert_eq!(groups_new[0].0, 1);
        assert_eq!(groups_new[0].1, 2);
        mesh.solve_energy_with_eval(
            &mut out_new,
            &groups_new,
            |_| {},
            eval_mock,
        )
        .expect("pooled degenerate solve must converge");
        let e_old_tot: f64 = (1..=2).map(|i| st.dm[i] * old_e[i]).sum();
        let e_new_tot: f64 = (1..=2)
            .map(|j| {
                out_new.dm[j] * eos_fn(out_new.ln_rho[j], out_new.ln_t[j]).0
            })
            .sum();
        let e_err = ((e_new_tot - e_old_tot) / e_old_tot).abs();
        let dln_t = out_new.ln_t[1] - t0.ln();
        eprintln!(
            "DEGEN_NEW groups={} dln_t={dln_t:+.4} e_err={e_err:.3e} T_new={:.3e}",
            groups_new.len(),
            out_new.ln_t[1].exp(),
        );
        assert!(e_err <= 1e-12, "pooled total energy error {e_err:.3e}");
        assert!((out_new.ln_t[1] - out_new.ln_t[2]).abs() <= 1e-14);
        assert!(
            out_new.ln_t[1].exp() >= t0 * 0.5,
            "T collapsed: {:.3e}",
            out_new.ln_t[1].exp()
        );
    }

    #[test]
    fn rezone_mixed_stretch_across_eta_limit_keeps_monotone_t_and_part_b() {
        let mut mesh = test_mesh();
        let nz = 6usize;
        let mut st = minimal_state(nz);
        st.dm = vec![1.0e30; nz];
        st.inner.m = 1.0e32;
        st.inner.r = 1.0e9;
        let vs: [f64; 6] = [1.4, 1.3, 1.2, 1.1, 1.02, 0.95];
        st.ln_rho = vs.iter().map(|v| -v.ln()).collect();
        // Strictly increasing T inward (monotone).
        st.ln_t = (0..nz).map(|i| (1.0e6 + 1.0e5 * i as f64).ln()).collect();
        let mut r3 = vec![0.0; nz];
        let mut acc = st.inner.r.powi(3);
        for i in (0..nz).rev() {
            acc += (3.0 / (4.0 * std::f64::consts::PI)) * vs[i] * st.dm[i];
            r3[i] = acc;
        }
        st.ln_r = r3.iter().map(|v| v.ln() / 3.0).collect();
        let ns = mesh.net.species.n();
        st.x = SpeciesMajor::zeros(ns, nz);
        for i in 0..nz {
            st.x.set(0, i, 0.5);
            st.x.set(1, i, 0.5);
        }
        let old_e: Vec<f64> =
            (0..nz).map(|i| 1.0e15 + 1.0e14 * i as f64).collect();
        // Outer cells 0..3 non-degenerate, inner cells 3..6 degenerate.
        let mask = [false, false, false, true, true, true];
        mesh.ops =
            vec![CellOp::Keep(0), CellOp::Rezone(1, 4, 4), CellOp::Keep(5)];
        mesh.rezone_dm = vec![vec![0.8e30, 0.8e30, 1.2e30, 1.2e30]];
        mesh.old_dm = st.dm.clone();
        mesh.old_e = old_e.clone();

        let (_out_full, g_full) =
            mesh.reconstruct(&st, 6, None).expect("reconstruct none");
        let (out_mix, g_mix) = mesh
            .reconstruct(&st, 6, Some(&mask))
            .expect("reconstruct mixed");
        // New cells 0 (0..0.8 in old 1) and 1 (0.8..1.6 in old 1..2) are purely
        // non-degenerate; new cells 2 (1.6..2.8 in old 2..3) and 3 (2.8..4.0 in old 3..4)
        // both touch degenerate old cells 3/4 and pool into ONE group.
        assert_eq!(
            g_mix.len(),
            3,
            "expected 2 single + 1 pooled group, got {g_mix:?}"
        );
        assert_eq!(
            g_mix[0], g_full[0],
            "non-degenerate cell 0 must keep exact part B"
        );
        assert_eq!(
            g_mix[1], g_full[1],
            "non-degenerate cell 1 must keep exact part B"
        );
        assert_eq!(g_mix[2].0, 3);
        assert_eq!(g_mix[2].1, 2);
        assert!(
            ((g_mix[2].2 - (g_full[2].2 + g_full[3].2))
                / (g_full[2].2 + g_full[3].2))
                .abs()
                <= 1e-14
        );
        // Total mass and energy conserved.
        let m_old: f64 = st.dm[1..5].iter().sum();
        let m_new: f64 = out_mix.dm[1..5].iter().sum();
        assert!(((m_new - m_old) / m_old).abs() <= 1e-14);
        let e_old: f64 = (1..5).map(|i| st.dm[i] * old_e[i]).sum();
        let e_new: f64 = g_mix.iter().map(|g| g.2).sum();
        assert!(((e_new - e_old) / e_old).abs() <= 1e-14);
        // Carried ln_t remains strictly monotone across the whole stretch.
        for j in 0..5 {
            assert!(
                out_mix.ln_t[j] < out_mix.ln_t[j + 1],
                "ln_t not monotone at {j}: {} >= {}",
                out_mix.ln_t[j],
                out_mix.ln_t[j + 1]
            );
        }
    }

    #[test]
    fn smooth_targets_honors_min_dq_for_xa_outside_convective_cells() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.controls.max_ratio = 1.0e9;
        mesh.controls.delta_coeff = 1.0;
        mesh.controls.min_dq = 1e-14;
        mesh.controls.max_dq = 1e-2;
        mesh.controls.min_dq_for_xa = 1e-6;
        mesh.controls.mesa_min_dq_for_xa = 1e-14;
        mesh.controls.mesa_min_dq_for_xa_active = false;

        let nz = 12usize;
        let mut st = minimal_state(nz);
        st.dm = vec![
            1.0e28, 1.0e28, 1.0e23, 1.0e23, 1.0e23, 1.0e28, 1.0e23, 1.0e23,
            1.0e23, 1.0e28, 1.0e28, 1.0e28,
        ];
        let mass: f64 = super::face_masses(&st.dm)[0];
        let ns = mesh.net.species.n();
        let he4 = mesh.net.species.index("he4").expect("he4 in approx21");
        let h1 = mesh.net.species.index("h1").expect("h1 in approx21");
        st.x = SpeciesMajor::zeros(ns, nz);
        for k in 0..nz {
            let y = if (3..=6).contains(&k) { 1.0 } else { 0.0 };
            st.x.set(he4, k, y);
            st.x.set(h1, k, 1.0 - y);
        }
        let ln_p = vec![20.0; nz];
        let eps = vec![0.0; nz];
        let cats = Vec::new();
        // Cell 3 is radiative (gradr <= grada), cell 7 is convective (gradr > grada).
        let mut faces = vec![[false, false]; nz];
        faces[7] = [true, true];
        mesh.mesa_faces = Some(Arc::new(Mutex::new(faces)));

        // 1. Default (min_dq_for_xa at MESA's 1e-14 default, even if named):
        //    uniform 1e-6 floor everywhere.
        let t_def = mesh.targets(&st, &ln_p, &eps, &cats).expect("default");
        assert_eq!(t_def[3].to_bits(), (1e-6 * mass).to_bits());
        assert_eq!(t_def[7].to_bits(), (1e-6 * mass).to_bits());

        // 2. Non-default min_dq_for_xa = 1e-4: radiative cell 3 gets 1e-4,
        //    convective cell 7 keeps min_dq_for_xa_convective = 1e-6
        //    (mesh_plan.f90:643-649).
        mesh.controls.mesa_min_dq_for_xa = 1e-4;
        mesh.controls.mesa_min_dq_for_xa_active = true;
        let t_named = mesh
            .targets(&st, &ln_p, &eps, &cats)
            .expect("non-default 1e-4");
        assert_eq!(t_named[3].to_bits(), (1e-4 * mass).to_bits());
        assert_eq!(t_named[7].to_bits(), (1e-6 * mass).to_bits());

        // 3. Non-default smaller min_dq_for_xa = 1e-7: radiative cell 3 drops
        //    to 1e-7, convective cell 7 stays 1e-6.
        mesh.controls.mesa_min_dq_for_xa = 1e-7;
        let t_small = mesh
            .targets(&st, &ln_p, &eps, &cats)
            .expect("non-default 1e-7");
        assert_eq!(t_small[3].to_bits(), (1e-7 * mass).to_bits());
        assert_eq!(t_small[7].to_bits(), (1e-6 * mass).to_bits());

        // 4. min_dq_for_xa_convective <= 0 (e.g. -1 as in tzo): all cells use
        //    min_dq_for_xa (mesh_plan.f90:644-649).
        mesh.controls.min_dq_for_xa = -1.0;
        mesh.controls.mesa_min_dq_for_xa = 1e-4;
        let t_neg_conv =
            mesh.targets(&st, &ln_p, &eps, &cats).expect("conv <= 0");
        assert_eq!(t_neg_conv[3].to_bits(), (1e-4 * mass).to_bits());
        assert_eq!(t_neg_conv[7].to_bits(), (1e-4 * mass).to_bits());
    }

    #[test]
    fn smooth_targets_errors_when_gradr_above_grada_missing_or_empty() {
        let mut mesh = test_mesh();
        mesh.smooth_planner = true;
        mesh.controls.max_ratio = 1.0e9;
        mesh.controls.delta_coeff = 1.0;
        mesh.controls.min_dq = 1e-14;
        mesh.controls.max_dq = 1e-2;
        mesh.controls.min_dq_for_xa = 1e-6;
        mesh.controls.mesa_min_dq_for_xa = 1e-4;
        mesh.controls.mesa_min_dq_for_xa_active = true;

        let nz = 12usize;
        let mut st = minimal_state(nz);
        st.x = SpeciesMajor::zeros(mesh.net.species.n(), nz);
        let ln_p = vec![20.0; nz];
        let eps = vec![0.0; nz];
        let cats = Vec::new();

        // 1. Unset mesa_faces must return Err (never silently false).
        mesh.mesa_faces = None;
        let e = mesh
            .targets(&st, &ln_p, &eps, &cats)
            .expect_err("unset mesa_faces must error");
        assert!(e.to_string().contains("mesa_faces unset"), "{e}");

        // 2. Empty mesa_faces before step 1 must return Err (never silently false).
        mesh.mesa_faces = Some(Arc::new(Mutex::new(Vec::new())));
        let e = mesh
            .targets(&st, &ln_p, &eps, &cats)
            .expect_err("empty mesa_faces must error");
        assert!(e.to_string().contains("0 entries"), "{e}");

        // 3. Wrong length must return Err.
        mesh.mesa_faces = Some(Arc::new(Mutex::new(vec![[false, false]; 3])));
        let e = mesh
            .targets(&st, &ln_p, &eps, &cats)
            .expect_err("wrong-length mesa_faces must error");
        assert!(e.to_string().contains("3 entries"), "{e}");

        // 4. Poisoned lock must return Err.
        let slot = Arc::new(Mutex::new(vec![[false, false]; nz]));
        let poison = Arc::clone(&slot);
        let _ = std::thread::spawn(move || {
            let _guard = poison.lock().expect("lock");
            panic!("poison mesa_faces");
        })
        .join();
        mesh.mesa_faces = Some(slot);
        let e = mesh
            .targets(&st, &ln_p, &eps, &cats)
            .expect_err("poisoned mesa_faces must error");
        assert!(e.to_string().contains("poisoned"), "{e}");

        // 5. min_dq_for_xa_convective <= 0 uses min_dq_for_xa in all cells
        //    without needing gradr > grada (mesh_plan.f90:644-649).
        mesh.mesa_faces = None;
        mesh.controls.min_dq_for_xa = -1.0;
        mesh.targets(&st, &ln_p, &eps, &cats)
            .expect("conv <= 0 uses uniform min_dq_for_xa");
    }

    #[test]
    fn seeded_convective_core_model_keeps_narrow_floor_in_core_and_wide_floor_outside_at_first_remesh(
    ) {
        use crate::recipe::StarConfig;
        use crate::remesh::{MesaFaces, XaFunction};
        use crate::run::{seed_start_mesa_faces, Micro};
        use spyres_next_toy::model::zams_model;
        use spyres_next_toy::recipe::ToyConfig;

        let toy = ToyConfig::baseline(5.0).with_resolution(2.0, 1.0);
        let start = zams_model::<Exact>(&toy).expect("5 Msun ZAMS").state;
        let nz = start.n_zones();

        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.remesh = true;
        cfg.mesh_smooth_planner = true;
        cfg.first_model_of_run = false;
        cfg.mesh_min_dq_for_xa = 1e-6;
        cfg.mesh_mesa_min_dq_for_xa = 1e-4;
        cfg.mesh_mesa_min_dq_for_xa_active = true;
        // Mirrors star_run: fresh empty shared mesa_faces before step 1.
        cfg.mesa_faces = Some(MesaFaces::default());

        let micro = Micro::new(&cfg).expect("microphysics");
        let mut comps = cfg.components(
            micro.eos.clone(),
            micro.kap.clone(),
            Arc::clone(&micro.net),
        );
        let ln_p = vec![20.0; nz];
        let eps = vec![0.0; nz];

        // Before seeding, targets() must fail loudly instead of silently
        // applying the wide radiative floor to convective core cells.
        assert!(
            comps.mesh.targets(&start, &ln_p, &eps, &[]).is_err(),
            "unseeded mesa_faces must return Err on first remesh"
        );

        seed_start_mesa_faces(&mut comps, &micro, &start)
            .expect("seed start mesa_faces from EOS + opacity");

        let faces = comps
            .mesh
            .mesa_faces
            .as_ref()
            .expect("mesa_faces attached")
            .lock()
            .expect("lock")
            .clone();
        assert_eq!(faces.len(), nz);
        assert_eq!(faces[0], [false, false]);
        assert!(
            comps.mesh.accepted_mesa_faces.is_some(),
            "accepted_mesa_faces must be initialized from seeded start faces"
        );
        // Step-1 retry (on_reject) must preserve seeded faces, not clear them.
        comps.mesh.on_reject();
        assert_eq!(
            comps
                .mesh
                .mesa_faces
                .as_ref()
                .expect("mesa_faces")
                .lock()
                .expect("lock")
                .len(),
            nz
        );

        let k_core = (2..nz - 2)
            .rev()
            .find(|&k| faces[k][0] && faces[k][1])
            .expect("5 Msun ZAMS model must have an interior convective core");
        let k_rad = (2..k_core.saturating_sub(2))
            .find(|&k| !faces[k][1])
            .expect("5 Msun ZAMS model must have an interior radiative zone");

        // Isolate the composition floor at k_core (convective) and k_rad
        // (radiative) on the very first remesh before any step has run.
        let mut st = start.clone();
        let he4 = micro.net.species.index("he4").expect("he4");
        let h1 = micro.net.species.index("h1").expect("h1");
        let ns = st.x.n_species();
        for k in [k_core - 1, k_core, k_core + 1, k_rad - 1, k_rad, k_rad + 1] {
            for s in 0..ns {
                st.x.set(s, k, 0.0);
            }
        }
        st.x.set(he4, k_core - 1, 0.0);
        st.x.set(h1, k_core - 1, 1.0);
        st.x.set(he4, k_core, 0.5);
        st.x.set(h1, k_core, 0.5);
        st.x.set(he4, k_core + 1, 1.0);
        st.x.set(h1, k_core + 1, 0.0);
        st.x.set(he4, k_rad - 1, 0.0);
        st.x.set(h1, k_rad - 1, 1.0);
        st.x.set(he4, k_rad, 0.5);
        st.x.set(h1, k_rad, 0.5);
        st.x.set(he4, k_rad + 1, 1.0);
        st.x.set(h1, k_rad + 1, 0.0);

        comps.mesh.controls.p_weight = 0.0;
        comps.mesh.controls.t_weight = 0.0;
        comps.mesh.controls.max_ratio = 1.0e20;
        comps.mesh.controls.delta_coeff = 1.0;
        comps.mesh.controls.min_dq = 1e-14;
        comps.mesh.controls.max_dq = 1e-2;
        comps.mesh.controls.max_surface_cell_dq = None;
        comps.mesh.controls.max_center_cell_dq = None;
        comps.mesh.controls.boundary_dq = 0.0;
        comps.mesh.controls.burn = None;
        comps.mesh.controls.logx.clear();
        comps.mesh.controls.high_t = None;
        comps.mesh.controls.conv_bdy = None;
        comps.mesh.controls.xa = vec![XaFunction {
            species: "he4".to_owned(),
            weight: 1.0e16,
            param: 1.0e-3,
        }];
        let mass = super::face_masses(&st.dm)[0];

        // Wide non-convective floor (1e-4, e.g. pisn_p5): core keeps narrow
        // 1e-6 floor, radiative envelope gets wide 1e-4 floor.
        let t_wide = comps
            .mesh
            .targets(&st, &ln_p, &eps, &[])
            .expect("first remesh with min_dq_for_xa = 1e-4");
        assert_eq!(t_wide[k_core].to_bits(), (1e-6 * mass).to_bits());
        assert_eq!(t_wide[k_rad].to_bits(), (1e-4 * mass).to_bits());

        // Narrow non-convective floor (1e-14, MESA default when explicitly
        // active): core still keeps 1e-6, radiative envelope gets 1e-14.
        comps.mesh.controls.mesa_min_dq_for_xa = 1e-14;
        let t_small = comps
            .mesh
            .targets(&st, &ln_p, &eps, &[])
            .expect("first remesh with min_dq_for_xa = 1e-14");
        assert_eq!(t_small[k_core].to_bits(), (1e-6 * mass).to_bits());
        assert_eq!(t_small[k_rad].to_bits(), (1e-14 * mass).to_bits());
    }
}
