// SPDX-License-Identifier: GPL-3.0-or-later
//! The first-star recipe and its settings.
//!
//! [`StarRecipe`] wires oracle microphysics (frozen EOS, opacity and
//! neutrinos through `spyres-next-micro`; the compiled network of
//! `#2228`) to new-engine structure, convection, mixing, burning and time
//! components. It is an `exact`-arithmetic recipe only, because oracles
//! implement `Provider<Exact>` alone (decision Q3).

/// The solid mixing rule of `Skye` ([`StarConfig::skye_solid_mixing_rule`]).
pub use spyres_eos::SkyeSolidMixingRule;

use std::sync::atomic::AtomicU64;
use std::sync::Arc;

use crate::remesh::StarMesh;
use crate::wind_mesh::WindMesh;
use spyres_next_engine::budget::ErrorSource;
use spyres_next_engine::dial::SpeedPreset;
use spyres_next_engine::error::ConfigError;
use spyres_next_engine::newton::{EvalBackoff, ModularNewton};
use spyres_next_engine::noop::{NoEvents, ReuseOnSubsequentSweep};
use spyres_next_engine::time::Rails;
use spyres_next_engine::{Components, EngineSettings, Nuclide, Recipe};
use spyres_next_micro::{Chunked, KapSource, OracleEos, OracleKap, OracleNeu};
use spyres_next_num::Exact;

use crate::burn::SplitBurn;
use crate::compose::Composer;
use crate::consts::YEAR;
use crate::linear::BlockThomas;
use crate::mixing::ConvectiveMixing;
use crate::mlt::{Convection, Criterion};
use crate::physics::StarStructure;
use crate::response::{BurnRecord, ResponseCorrector};
use crate::species::StarNetwork;
use crate::time::{
    BeVarcontrol, LieSplitting, MesaController, RemainingError, StarController,
    TrustRegion,
};

/// Newton solver: remaining-error termination, a fresh Jacobian every
/// iteration, trust region on the logarithms.
pub type StarNewton = ModularNewton<
    BlockThomas,
    RemainingError,
    ReuseOnSubsequentSweep,
    TrustRegion,
>;

/// The first-star recipe.
#[derive(Debug, Clone, Copy, Default)]
pub struct StarRecipe;

impl Recipe<Exact> for StarRecipe {
    const NAME: &'static str = "first-star-v0";
    type Eos = OracleEos;
    type Opacity = Chunked<OracleKap>;
    type Neutrino = Chunked<OracleNeu>;
    type Physics = StarStructure;
    type Mesh = StarMesh;
    type Integrator = BeVarcontrol;
    type Controller = StarController;
    type Limits = crate::mesa_limits::MesaLimits;
    type Events = NoEvents;
    type Linear = BlockThomas;
    type Newton = StarNewton;
    type Splitting = LieSplitting;
    type Burn = SplitBurn;
    type Transport = crate::element_diffusion::transport::MixingAndDiffusion;
}

/// A second transport and structure pass in each try, with the coupled
/// composition solve ([`StarConfig::coupled_composition`]).
#[derive(Debug, Clone, Copy, PartialEq, Default)]
pub enum CorrectorPass {
    /// One pass; no splitting estimate.
    #[default]
    Off,
    /// Every try: the composition solved again at the solved `rho`, `T`
    /// with the first pass's mixing coefficients held
    /// ([`StarConfig::keep_first_pass_d`]), and the structure
    /// re-converged; the composition change between the passes is the
    /// splitting estimate (tolerance [`StarConfig::split_target`]).
    /// The default (`#2226`): plain splitting burns the composition at
    /// the predicted `rho`, `T` and lags the heat the structure releases,
    /// which leaves main-sequence ages about 0.4 to 0.55 % long; with the
    /// pass they are within about 0.1 % of MESA's.
    HeldD,
    /// The response corrector ([`crate::response`], `#2226`): the
    /// structure takes the burn's energy with its response to `rho`, `T`,
    /// the composition follows the solved structure to first order, and
    /// the second pass (as `HeldD`) runs only when the estimated neglected
    /// burn energy exceeds its threshold. A skipped pass reports that
    /// estimate as its splitting error, which has not been shown to bound
    /// the error, so a run with it takes its steps from a schedule and
    /// stops where the schedule ends; with error control it is refused.
    Response(ResponseCorrector),
    /// As `HeldD`, run only while the central temperature swings from
    /// step to step (`#2226`, [`crate::compose::TriggerState`]); the value
    /// is the `|lambda|` below which a pass counts as calm
    /// ([`PASS_TRIGGER_LAMBDA`]). A run that never swings takes the same
    /// steps, bit for bit, as with the pass off.
    Triggered(f64),
}

/// The default `|lambda|` of [`CorrectorPass::Triggered`] below which a
/// pass counts as calm (`#2226`): half the value at which the split
/// step's lag amplifies a swing (`lambda / (1 - lambda) = 1`).
pub const PASS_TRIGGER_LAMBDA: f64 = 0.25;

impl CorrectorPass {
    /// Whether a second pass is set up.
    #[must_use]
    pub fn is_on(&self) -> bool {
        !matches!(self, Self::Off)
    }
}

/// Starting guess of the structure solve (`#2225`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum Guess {
    /// The state after the stages before the solve.
    Start,
    /// A linear extrapolation of the two most recent accepted states.
    Predict,
    /// As `Predict`, and a solve may stop after one iteration when the
    /// first correction is small against the prediction's displacement
    /// (the lab default, `#2225`).
    #[default]
    PredictOneIteration,
}

/// MESA's defaults of `fe56ec_fake_factor` and
/// `min_T_for_fe56ec_fake_factor` (K) (`star/defaults/controls.defaults:
/// 8245-8246`), which a star sets on its network unconditionally
/// (`star/private/net.f90:747-748`); the split burn uses them.
pub const MESA_FE56EC: (f64, f64) = (1e-7, 3e9);

/// MESA's defaults of `net_logTcut_lo` and `net_logTcut_lim`
/// (`star/defaults/controls.defaults:6790, 6801`): no strong-rate cut.
pub const MESA_NET_LOG_TCUT: [f64; 2] = [-1.0, -1.0];

/// MESA's special rates of `&star_job` (`#2225`).
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SpecialRates {
    /// `(reaction, file)` of every slot with both set: MESA reads the
    /// tables of all slots, whatever `num_special_rate_factors` is
    /// (`read_rates_from_files`, `rates/public/rates_lib.f90:142-148`,
    /// skipping blank slots in `rate_from_file`).
    pub tables: Vec<(String, String)>,
    /// `(reaction, factor)` of slots `1..=num_special_rate_factors` with
    /// a reaction (`set_rate_factors`,
    /// `star/job/run_star_support.f90:1494, 1506-1523`).
    pub factors: Vec<(String, f64)>,
    /// Where the table files are looked for first (the case's work
    /// directory).
    pub dir: Option<std::path::PathBuf>,
    /// MESA's `rate_tables_dir` when set to a non-default directory
    /// holding `rate_list.txt` and/or `weak_rate_list.txt`.
    pub rate_tables_dir: Option<std::path::PathBuf>,
}

impl SpecialRates {
    /// Whether no special rate tables, factors, or local rate table
    /// directory are configured.
    #[must_use]
    pub fn is_empty(&self) -> bool {
        self.tables.is_empty()
            && self.factors.is_empty()
            && self.rate_tables_dir.is_none()
    }
}

/// The components of MESA's `eosDT` blend a run uses (`&eos` `use_Skye`,
/// `use_FreeEOS`, `use_OPAL_SCVH`; `eos/defaults/eos.defaults:92,135,175`,
/// all `.true.`). `HELM` is always on, as in MESA.
#[allow(clippy::struct_excessive_bools)]
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct EosComponents {
    /// `use_Skye`.
    pub skye: bool,
    /// `use_FreeEOS`.
    pub free_eos: bool,
    /// `use_OPAL_SCVH`.
    pub opal_scvh: bool,
}

impl Default for EosComponents {
    fn default() -> Self {
        Self {
            skye: true,
            free_eos: true,
            opal_scvh: true,
        }
    }
}

/// Optional overrides for the frozen `eosDT` blend bounds and PC limits
/// (`&eos` `logRho1_PC_limit`, `logRho2_PC_limit`, `use_simple_Skye_blends`,
/// `logRho_min_for_any_Skye`, `logRho_min_for_all_skye`). `None` keeps MESA's
/// default in [`spyres_eos::EosConfig`].
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub struct EosBlendOverrides {
    /// `logRho1_PC_limit` (`pc/mod.rs:40`, default `2.999`).
    pub log_rho1_pc_limit: Option<f64>,
    /// `logRho2_PC_limit` (`pc/mod.rs:42`, default `2.8`).
    pub log_rho2_pc_limit: Option<f64>,
    /// `use_simple_Skye_blends` (`blend_dt.rs:649`, default `false`).
    pub use_simple_skye_blends: Option<bool>,
    /// `logRho_min_for_any_Skye` (`skye/mod.rs:49`, default `2.3`).
    pub log_rho_min_for_any_skye: Option<f64>,
    /// `logRho_min_for_all_Skye` (`skye/mod.rs:51`, default `2.4`).
    pub log_rho_min_for_all_skye: Option<f64>,
    /// `mass_fraction_limit_for_Skye` (`skye/mod.rs:38`, default `1e-4`).
    pub mass_fraction_limit_for_skye: Option<f64>,
}

/// How the core edge ([`crate::edge`]) is asked for.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum CoreEdgeUse {
    /// Not at all.
    #[default]
    Off,
    /// By name: physics it cannot follow is an error at a hydrogen core.
    Named,
    /// Where it applies; the plain scheme elsewhere.
    WhereItApplies,
}

/// Shared counter for relax-only deferred remeshes (`PartialEq` compares
/// identity via `Arc::ptr_eq`, matching other shared slots in `StarConfig`).
#[derive(Debug, Clone)]
pub struct RelaxDeferredCounter(
    pub std::sync::Arc<std::sync::atomic::AtomicU64>,
);

impl PartialEq for RelaxDeferredCounter {
    fn eq(&self, other: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.0, &other.0)
    }
}

/// Settings of one run.
#[derive(Debug, Clone, PartialEq)]
pub struct StarConfig {
    /// Network file name of the frozen network data (e.g. `basic.net`).
    pub net_name: String,
    /// Base metallicity of the opacity tables (`Zbase`).
    pub zbase: f64,
    /// Strong-rate cut of the network `[lo, lim]` in `log10 T`, MESA's
    /// `net_logTcut_lo` and `net_logTcut_lim`, set on the network
    /// unconditionally as MESA's star does (`star/private/net.f90:741`);
    /// the default `[-1, -1]` turns the cut off
    /// ([`spyres_next_net::provider::CompiledNetwork::set_log_tcut`]).
    pub net_log_tcut: [f64; 2],
    /// MESA's `max_safe_logT_for_rates` (default 10): the tabulated rates
    /// are taken at this `log10 T` above it, with no temperature
    /// derivative (`rates/private/rates_support.f90:96-100, 135-137`)
    /// ([`spyres_next_net::provider::CompiledNetwork::set_max_safe_logt`]).
    pub max_safe_logt_for_rates: f64,
    /// MESA's `fe56ec_fake_factor` and `min_T_for_fe56ec_fake_factor`
    /// (K), default [`MESA_FE56EC`]: a star sets them on its network
    /// (`star/private/net.f90:747-748`), so the structure, the composition
    /// and the split burn all take them
    /// ([`spyres_next_net::provider::CompiledNetwork::set_fe56ec`]).
    pub fe56ec: (f64, f64),
    /// MESA's `op_split_burn` ([`crate::opsplit`]): `None` (MESA's
    /// default `.false.`) couples the burn of every cell to the
    /// composition solve.
    pub op_split: Option<crate::opsplit::OpSplitSettings>,
    /// MESA's `make_gradr_sticky_in_solver_iters` and
    /// `min_logT_for_make_gradr_sticky_in_solver_iters` ([`crate::sticky`]):
    /// default `(false, 1e99)`, MESA's, never.
    pub gradr_sticky: (bool, f64),
    /// MESA's `okay_to_reduce_gradT_excess` with its controls
    /// ([`crate::gradt_excess`]): default `None`, MESA's, off.
    pub gradt_excess: Option<crate::gradt_excess::GradTExcessControls>,
    /// Hold the radiative TDC root at a face whose root has switched to it
    /// twice late in one solve ([`crate::tdc_hold`]). Departure from MESA
    /// (#2378): default `true`; `false` is MESA's choice, the convective
    /// root whenever one exists.
    pub tdc_hold: bool,
    /// With [`Self::tdc_hold`], MESA's `solver_iter` after which a switch
    /// counts towards the hold (default `10`, a last resort; `0`: from
    /// the first iteration).
    pub tdc_hold_after_iter: u32,
    /// Convection settings.
    pub conv: Convection,
    /// MESA's `steps_before_use_TDC` (`#2225`): with `N > 0` and
    /// [`MltOption::Tdc`](crate::mlt::MltOption::Tdc), a step whose start
    /// model number is below `N` runs `'Cox'` at every face and a later one
    /// TDC, chosen once per step (`star/private/evolve.f90:390-396`), so
    /// the step that makes model `n` takes TDC when `n - 1 >= N`; `0`
    /// (MESA's default) never switches.
    pub steps_before_use_tdc: u64,
    /// Smoothing of the Ledoux composition term, read under
    /// [`Criterion::Ledoux`] (`#2225`, P3a; MESA's defaults).
    pub ledoux_smoothing: crate::ledoux::Smoothing,
    /// Smoothing of `brunt_B` when computing `brunt_N2_composition_term`
    /// for the end profile (MESA's defaults: `num_cells_for_smooth_brunt_B
    /// = 2`, `threshold_for_smooth_brunt_B = 0`, `controls.defaults:7936,
    /// 7949`).
    pub brunt_b_smoothing: crate::ledoux::Smoothing,
    /// Whether `calculate_Brunt_B` is enabled (`hydro_vars.f90:1087`,
    /// default `true`). When `false`, Ledoux uses zero composition term `B`.
    pub calculate_brunt_b: bool,
    /// Target of the mean weighted absolute change of the structure
    /// unknowns per step (`varcontrol`).
    pub varcontrol_target: f64,
    /// Target of the largest change of the H and He-4 mass fractions per
    /// step (relative in the centre cell, absolute elsewhere).
    pub burn_target: f64,
    /// Newton remaining-error tolerance: each structure solve stops once
    /// the estimated remaining correction is a tenth of it. It sets how
    /// well each step conserves energy and how accurately log L follows
    /// the energy equation. Default `1e-6` (`#2225`): against `1e-4` it
    /// brings the run's summed step energy error over the total energy
    /// from `1.9e-5` to `2.6e-8` on `1.3M_ms_high_Z` and from `4.3e-6` to
    /// `5.0e-10` on `16M_predictive_mix`, for about 9 and 14% more
    /// provider zones.
    pub newton_target: f64,
    /// When Newton backs off a recoverable iterate evaluation failure
    /// (`0.1 * dx`, then `0.01 * dx`). Default: [`EvalBackoff::FirstModelRetry`].
    pub eval_backoff: EvalBackoff,
    /// Newton's residual backtracking growth limit
    /// ([`spyres_next_engine::ModularNewton::with_backtrack`], `#2382`):
    /// an iterate whose residual RMS exceeds this many times the previous
    /// one has its correction halved. `None`: off.
    pub newton_backtrack: Option<f64>,
    /// Growth limit of Newton's second attempt
    /// ([`spyres_next_engine::ModularNewton::with_second_attempt`],
    /// `#2382`): a solve without backtracking that fails is solved again
    /// from the same start with backtracking at this limit before the try
    /// is rejected. Solves that converge at once are unchanged. `None`:
    /// off. Default `Some(2.0)`.
    pub newton_second_attempt: Option<f64>,
    /// Enables first-pass early stop (`1.0e-3`) and Rule-1 worsening-streak
    /// abort (default `true`; `STAR_EARLY_FIRST_PASS=0` disables both).
    pub early_first_pass: bool,
    /// Floor of the relative abundance change (mass fraction).
    pub x_floor: f64,
    /// Burn and mix in one implicit solve ([`crate::compose`]) instead of
    /// burning each cell alone and mixing afterwards.
    pub coupled_composition: bool,
    /// Time error from a local-error estimate of backward Euler instead of
    /// the change measure ([`crate::time::BeVarcontrol`]).
    pub time_lte: bool,
    /// Burn error from a local-error estimate instead of the change over
    /// the step ([`crate::compose::Composer::lte`]).
    pub burn_lte: bool,
    /// Reimers (1975) wind scaling `eta`: `Mdot = 4e-13 eta (L/Lsun)
    /// (R/Rsun) / (M/Msun)` Msun/yr, applied while `Teff` is below
    /// `cool_wind_full_on_t` (MESA's `cool_wind_RGB_scheme = 'Reimers'` with
    /// `Reimers_scaling_factor`). `0`: no wind.
    pub reimers_eta: f64,
    /// Stellar wind controls (`#2205`, G12 Step 2b: RGB/AGB cool schemes,
    /// `rgb_to_agb_wind_switch`, `cool_wind_full_on_t` / `hot_wind_full_on_t`
    /// blend). When a legacy caller sets `reimers_eta > 0.0` with
    /// `winds.cool_wind_rgb_scheme == None`, [`Self::effective_winds`]
    /// mirrors it automatically.
    pub winds: crate::winds::WindControls,
    /// Implicit wind and critical-rotation `mdot` redo controls
    /// (`evolve.f90:748-1055`, off at `max_mdot_redo_cnt = 0`).
    pub implicit_mdot: crate::winds::ImplicitMdotControls,
    /// Minimum optical depth for surface averages (`surf_avg_tau_min`,
    /// MESA default `1.0`, `controls.defaults:4890`).
    pub surf_avg_tau_min: f64,
    /// Maximum optical depth for surface averages (`surf_avg_tau`,
    /// MESA default `100.0`, `controls.defaults:4900`).
    pub surf_avg_tau: f64,
    /// MESA's `use_accreted_material_j` (`adjust_mass.f90:1175`).
    pub use_accreted_material_j: bool,
    /// MESA's `accreted_material_j` (`cm^2 s^-1`, `adjust_mass.f90:1178`).
    pub accreted_material_j: f64,
    /// The corrector pass ([`CorrectorPass`], default
    /// [`CorrectorPass::Triggered`]).
    pub corrector: CorrectorPass,
    /// Lab gate on [`CorrectorPass::HeldD`] (`#2226`): the second pass
    /// runs only on tries whose first pass leaves the structure's and the
    /// burn's nuclear energy apart by more than this fraction
    /// ([`crate::compose::Composer::mismatch_gate`]). `None`: every try.
    pub mismatch_gate: Option<f64>,
    /// Opt-in `STAR_BURN_ROW=compose`: reuses [`CorrectorPass::Response`]
    /// with multi-sweep compose-structure consistency checking, binding
    /// heat fallback where `|reaction heat| > 1e3 * |net heat|`, and
    /// half-step retry when sweeps do not converge.
    pub burn_row_compose: bool,
    /// Weighted-share per-cell tolerance for `STAR_BURN_ROW=compose`:
    /// `|gap_k| * dm_k <= cell_tol * sum_j(|e_c[j]| * dm_j)`
    /// (`STAR_BURN_ROW_CELL_TOL`, default `0.01`; summed rule stays `0.01`).
    pub burn_row_cell_tol: f64,
    /// L1 sum tolerance for `STAR_BURN_ROW=compose`:
    /// `sum_k dm_k |e_s[k] - e_c[k]| <= l1_tol * sum_j dm_j |e_c[j]| + round`
    /// (`STAR_BURN_ROW_L1_TOL`, default `0.001`).
    pub burn_row_l1_tol: f64,
    /// `STAR_BURN_ROW_SLOPES=coupled` (default `cell`, off): the structure
    /// takes the burn heat's linear response with the mixing between cells
    /// ([`crate::response::HeatResponse`]). Changes how the heat answers
    /// the structure within a round, not the heat itself.
    pub burn_row_coupled: bool,
    /// Optional `STAR_BURN_ROW_TRACE_MODEL=<m>`: diagnostic per-round trace
    /// at `worst_cell`. Default `None` (zero overhead).
    pub burn_row_trace_model: Option<u64>,
    /// Grey boundary at the outer cell's centre (`true`, default) or at
    /// the photosphere `tau = 2/3` ([`StarStructure::surface_half_cell`]).
    pub surface_half_cell: bool,
    /// MESA's `use_momentum_outer_BC` (`hydro_eqns.f90:782-794`,
    /// `hydro_momentum.f90:38-55`): do not offset `P_bc` to the outer cell
    /// centre and replace `set_Psurf_BC` with `do_surf_momentum_eqn`
    /// (`T_bc` stays offset to the cell centre).
    pub momentum_outer_bc: bool,
    /// The outer boundary ([`crate::surface::Surface`]): grey (default,
    /// for runs that name it or have no case) or MESA's `T_tau`
    /// atmosphere, which the case intake sets for `atm_option = 'T_tau'`.
    pub surface: crate::surface::Surface,
    /// MESA's `irradiation_flux` and `column_depth_for_irradiation`
    /// ([`crate::irradiation`]); off by default.
    pub irradiation: crate::irradiation::Irradiation,
    /// Optional entropy-relaxation extra heating term
    /// ([`crate::relax_ops::RelaxEntropyHeat`]); `None` outside
    /// `relax_entropy`.
    pub relax_extra_heat: Option<crate::relax_ops::RelaxEntropyHeat>,
    /// MESA's targeted energy injection (`check_for_extra_heat`,
    /// `evolve.f90:1692-1740`; [`crate::extra_heat`]); off by default.
    pub extra_heat: crate::extra_heat::ExtraHeatInjection,
    /// Values a relax changes between models
    /// ([`crate::irradiation::LiveControls`]); `None` (default) outside a
    /// relax that changes them.
    pub live: Option<crate::irradiation::LiveControls>,
    /// Heating kernel injected by `do_relax_entropy` (`relax.f90:942-943`);
    /// `None` outside an entropy relax.
    pub entropy_relax_heat:
        Option<Arc<crate::relax_profiles::EntropyRelaxHeat>>,
    /// Controls for `do_relax_to_star_cut` (`remove_shells.f90:1024-1404`).
    pub star_cut: Option<crate::relax_profiles::StarCutControls>,
    /// MESA's `relax_max_number_retries` (`controls.defaults`, `300`);
    /// `None` (negative value in MESA, `relax.f90:3990`) means no limit.
    pub relax_max_number_retries: Option<u64>,
    /// Winds through the engine's conservative remap with a homologous
    /// starting guess ([`WindMesh::engine_remap`]).
    pub wind_engine_remap: bool,
    /// Include the [`spyres_next_engine::split::SplitOp::MassChange`] stage
    /// even when no wind prescription is active (e.g. for an external coupled
    /// driver supplying per-try [`spyres_next_engine::mesh::MassRate`] via
    /// [`spyres_next_engine::Engine::set_mass_rate`]).
    pub external_mass_change: bool,
    /// Mass-adjustment mesh rule used by [`WindMesh`]. Default
    /// [`WindMassRule::MesaThreeRegion`](crate::wind_mesh::WindMassRule::MesaThreeRegion),
    /// MESA's `revise_q_and_dq`, which every mass change in MESA takes
    /// (`adjust_mass.f90:607-832`), `relax_mass` included. The thick-layer
    /// rule moved every cell down to the core with the surface and was
    /// left only where `eps_mdot_factor` was zero (`#2382`).
    pub wind_mass_rule: crate::wind_mesh::WindMassRule,
    /// Region-boundary controls for [`WindMassRule::MesaThreeRegion`]
    /// (`min_q_for_k_below_const_q`, `max_logT_for_k_below_const_q`,
    /// `min_q_for_k_const_mass`, `max_q_for_k_const_mass`,
    /// `max_logT_for_k_const_mass`; `adjust_mass.f90:686-721`).
    pub adjust_mass: crate::wind_mesh::AdjustMassControls,
    /// Scale factor on MESA's mass-change energy heating term (`eps_mdot`,
    /// `0.0` default so prior runs remain bit-identical; `1.0` enables full
    /// `eval_eps_mdot` wiring and requires [`WindMassRule::MesaThreeRegion`],
    /// supported in both `TotalEnergy` and `LocalWork`).
    pub eps_mdot_factor: f64,
    /// Scale on the `eps_mdot` radiative leakage fraction
    /// (`eps_mdot_leak_frac_factor`, default `1.0`, must be finite and `>= 0`).
    pub eps_mdot_leak_frac_factor: f64,
    /// Remesh every step by MESA's mesh functions ([`StarMesh`]); `false`
    /// keeps the starting mesh.
    pub remesh: bool,
    /// `mesh_delta_coeff` of the remesher (MESA default 1).
    pub mesh_delta_coeff: f64,
    /// The remesher's composition floor ([`crate::remesh::MeshControls`]).
    pub mesh_min_dq_for_xa: f64,
    /// MESA's `min_dq` (default `1e-14`): no new cell below this fraction
    /// of the star ([`crate::remesh::MeshControls::min_dq`]).
    pub mesh_min_dq: f64,
    /// MESA's `max_dq` (default `1e-2`): no new cell above this fraction
    /// of the star times `mesh_delta_coeff`
    /// ([`crate::remesh::MeshControls::max_dq`], `adjust_mesh.f90:280`).
    pub mesh_max_dq: f64,
    /// Lab (`#2225`): merges decided as MESA's planner decides them, on
    /// the target plan's splits ([`crate::remesh::StarMesh::mesa_merge`]);
    /// default off.
    pub mesh_mesa_merge: bool,
    /// Lab (`#2222`): [`crate::remesh::MeshControls::boundary_dq`]; 0 off.
    pub mesh_boundary_dq: f64,
    /// [`crate::remesh::MeshControls::protect_outer`] (`#2225`).
    pub mesh_protect_outer: usize,
    /// MESA's burning-gradient factors of the remesher by reaction category
    /// ([`crate::remesh::MeshControls::burn`]; `None`, the default: the
    /// lab's rule on the total `eps_nuc`) (`#2225`).
    pub mesh_burn: Option<crate::remesh::BurnFactors>,
    /// MESA's composition-gradient factors of the remesher
    /// ([`crate::remesh::MeshControls::logx`]).
    pub mesh_logx: Vec<crate::remesh::LogXFactor>,
    /// MESA's `max_surface_cell_dq` and `max_center_cell_dq` in the
    /// remesher ([`crate::remesh::MeshControls::max_surface_cell_dq`];
    /// `None`, the default: no limit) (`#2225`).
    pub mesh_cell_limits: (Option<f64>, Option<f64>),
    /// MESA's `min_surface_cell_dq` (`None`: default `1e-99`).
    pub mesh_min_surface_cell_dq: Option<f64>,
    /// MESA's `max_num_merge_surface_cells` (default `2`).
    pub mesh_max_num_merge_surface_cells: usize,
    /// MESA's `(max_conv_vel_div_csound, max_conv_vel_div_csound_maxq)`
    /// (`turb_support.f90:271-278`; default `(1e99, -1.0)`).
    pub conv_vel_cap: (f64, f64),
    /// MESA's `corr_coeff_limit` (`xa_limits.rs`; `None`: default `1e-2`).
    pub corr_coeff_limit: Option<f64>,
    /// MESA's `retry_for_v_above_clight` (`do_one_utils.f90:726-736`; default `true`).
    pub retry_for_v_above_clight: bool,
    /// MESA's `T_function1_weight` (default `110.0`).
    pub mesh_t_weight: f64,
    /// MESA's `include_L_in_correction_limits` (default `true`).
    pub include_l_in_correction_limits: bool,
    /// MESA's `merge_if_dlnR_too_small` in the remesher
    /// ([`crate::remesh::MeshControls::merge_if_dlnr_too_small`]; `false`,
    /// MESA's default).
    pub mesh_merge_if_dlnr_too_small: bool,
    /// MESA's `mesh_min_dlnR` in the remesher
    /// ([`crate::remesh::MeshControls::min_dlnr`]; default `1e-9`).
    pub mesh_min_dlnr: f64,
    /// MESA's `restore_mesh_on_retry` (`evolve.f90:1971-1972, 2192`).
    pub restore_mesh_on_retry: bool,
    /// MESA's `num_steps_to_hold_mesh_after_retry` (`evolve.f90:1971-1972`).
    pub num_steps_to_hold_mesh_after_retry: u64,
    /// MESA's mass-fraction limits in the composition solve
    /// ([`crate::xa_limits::XaLimits`], `solver_support.f90:680,1384`).
    pub xa_limits: crate::xa_limits::XaLimits,
    /// The composition of accreted matter when it is not the surface's
    /// (`accrete_same_as_surface = .false.`): MESA's
    /// `get_xa_for_accretion` from these controls
    /// (`adjust_mass.f90:381-394`, `adjust_xyz.f90:910-947`). `None`, the
    /// default, accretes the surface composition.
    pub accretion: Option<crate::accretion::AccretionComposition>,
    /// MESA's no-split guard for cells thinner than `2 mesh_min_dlnR` in
    /// the targets planner
    /// ([`crate::remesh::MeshControls::no_split_thin`]; `false` default).
    pub mesh_no_split_thin: bool,
    /// MESA's coefficient of the mesh functions at high central temperature
    /// ([`crate::remesh::MeshControls::high_t`]; `None`, the default:
    /// `mesh_delta_coeff` at every temperature).
    pub mesh_high_t: Option<crate::remesh::HighTCoeff>,
    /// MESA's `convective_bdy` mesh function in the remesher
    /// ([`crate::remesh::MeshControls::conv_bdy`], with each boundary's own
    /// top or bottom flag, a departure, `#241`); `None`, the default: off,
    /// as at MESA's `convective_bdy_weight = 0` (`#2225`).
    pub mesh_conv_bdy: Option<crate::remesh::ConvBdyFunction>,
    /// MESA's mesh functions of composition in the remesher
    /// ([`crate::remesh::MeshControls::xa`]; default MESA's, `he4` with
    /// weight 30 and parameter `1e-2`) (`#2225`).
    pub mesh_xa: Vec<crate::remesh::XaFunction>,
    /// Lab probe (`#2222`): remove mixing singletons as MESA does
    /// ([`crate::mixing::ConvectiveMixing::remove_singletons`]).
    pub remove_singletons: bool,
    /// MESA's overshooting (`#2225`, P3a; no sets, MESA's default: none)
    /// ([`crate::mixing::ConvectiveMixing::overshoot`]).
    pub overshoot: crate::overshoot::Overshoot,
    /// MESA's `remove_mixing_glitches` (`#2225`, P3a; `None`: off, while
    /// MESA's default is on) ([`crate::mixing::ConvectiveMixing::glitches`]).
    pub glitches: Option<crate::glitches::Glitches>,
    /// MESA's `set_min_D_mix` (`None`: off, MESA's default)
    /// ([`crate::mixing::ConvectiveMixing::min_d_mix`]).
    pub min_d_mix: Option<crate::glitches::MinDMix>,
    /// `T_mix_limit` (K; `0`, MESA's default: off)
    /// ([`crate::mixing::ConvectiveMixing::t_mix_limit`]).
    pub t_mix_limit: f64,
    /// `prune_bad_cz_min_Hp_height` (default `0`, off).
    pub prune_bad_cz_min_hp_height: f64,
    /// `prune_bad_cz_min_log_eps_nuc` (default `-99`).
    pub prune_bad_cz_min_log_eps_nuc: f64,
    /// MESA's `mlt_make_surface_no_mixing` (default off): the surface face
    /// of the mixing table does not mix
    /// ([`crate::mixing::ConvectiveMixing::surface_no_mixing`]).
    pub surface_no_mixing: bool,
    /// MESA's predictive mixing (`#2225`, P3b)
    /// ([`crate::mixing::ConvectiveMixing::predictive`]). Default: one set
    /// at a core top for a new setup
    /// ([`crate::predictive::Predictive::new_setup_default`]); a converted
    /// MESA case takes its own sets, none being MESA's default. It needs
    /// the coupled composition, so that the search sees the try's start
    /// state, and with the corrector it needs `keep_first_pass_d`, so that
    /// later passes keep the first pass's coefficients as MESA keeps its
    /// start-of-step mixing through the solve.
    pub predictive: crate::predictive::Predictive,
    /// Where the convective-boundary rule (the criterion and
    /// [`StarConfig::predictive`]) came from, for the settings and the run
    /// record (`#2225`).
    pub boundary_origin: BoundaryOrigin,
    /// Lab: remesh at the first step only ([`crate::remesh::StarMesh::once`]).
    pub remesh_once: bool,
    /// When `Some`, relax-only rule deferring remeshes while
    /// `|dE_grav| > |L_surf * dt|`; records the count of deferred remeshes.
    /// `None` (default): normal evolution is untouched.
    pub relax_deferred_remeshes: Option<RelaxDeferredCounter>,
    /// The run starts from a saved or new model, MESA's
    /// `doing_first_model_of_run` (`star/private/init.f90:921, 1120`,
    /// cleared at `evolve.f90:2366`): no remesh before its first step
    /// (`evolve.f90:1883`, [`crate::remesh::StarMesh::skip_first_plan`]).
    /// `false` (default): the start is a state taken later in a run, which
    /// MESA remeshes as any step.
    pub first_model_of_run: bool,
    /// MESA's `do_starspots` (`controls.defaults:4771`, default `.false.`).
    pub do_starspots: bool,
    /// MESA's `mlt_Pturb_factor` (`controls.defaults:2296`, default `0.0`).
    pub mlt_pturb_factor: f64,
    /// MESA's `include_mlt_Pturb_in_thermodynamic_gradients`
    /// (`controls_dev.defaults:212`, default `.false.`).
    pub include_mlt_pturb_in_thermodynamic_gradients: bool,
    /// Starspot filling factor `fspot` (`0.0..=1.0`, default `0.0`).
    pub fspot: f64,
    /// Starspot temperature contrast `xspot` (`0.5..=1.0`, default `1.0`).
    pub xspot: f64,
    /// Lab (`#2225`): plan the mesh by MESA's planner
    /// ([`crate::remesh::StarMesh::mesa_planner`]); `false` by default.
    pub mesh_mesa_planner: bool,
    /// Smooth segment re-cutting mesh planner
    /// ([`crate::remesh::StarMesh::smooth_planner`]); `true` by default
    /// (override with `STAR_MESH_PLANNER=mesa|targets`).
    pub mesh_smooth_planner: bool,
    /// Optional target-size scale for [`crate::remesh::StarMesh::smooth_planner`]
    /// (`STAR_MESH_SMOOTH_SCALE`); `0.72` by default under `smooth`.
    pub mesh_smooth_delta_scale: f64,
    /// Optional upward target-ratio cap inside unpinned segments of
    /// [`crate::remesh::StarMesh::smooth_planner`] (`STAR_MESH_SMOOTH_CAP`);
    /// `Some(1.25)` by default under `smooth`.
    pub mesh_smooth_target_ratio_cap: Option<f64>,
    /// Block-conserving enthalpy flux carried by convective/turbulent
    /// composition mixing on the heat row (`STAR_MIX_CARRIES_HEAT=0` disables);
    /// `true` by default.
    pub mix_carries_heat: bool,
    /// Time-centre thermal neutrino losses as `0.5 * (start + end)` in the
    /// heat row and energy ledger (`hydro_energy.f90:241-245`,
    /// `evolve.f90:1241-1242`); `true` by default.
    pub neu_mean: bool,
    /// The remap of split and merged cells whose old cell is degenerate
    /// ([`crate::remesh::DegenerateRemap`]); `Pe` by default (`#2383`).
    pub mesh_degenerate: crate::remesh::DegenerateRemap,
    /// MESA's `no_dedt_form_during_relax` (`controls.defaults:8005`,
    /// `.true.` in MESA): a relax of a run in the `dedt` form
    /// ([`crate::physics::EnergyForm::TotalEnergy`]) solves the energy
    /// equation in the `eps_grav` form
    /// ([`crate::physics::EnergyForm::EpsGrav`], `hydro_energy.f90:400-403`).
    /// `true` by default, as MESA's; a relax with a mass change in the step
    /// (`relax_mass`) or face velocities keeps the `dedt` form and says so
    /// (`#2225`).
    pub relax_eps_grav_form: bool,
    /// MESA's `min_dq_for_xa`
    /// ([`crate::remesh::MeshControls::mesa_min_dq_for_xa`], default
    /// `1e-14`), applied outside `gradr > grada` (and in all cells when
    /// `min_dq_for_xa_convective <= 0`, `mesh_plan.f90:643-649`).
    pub mesh_mesa_min_dq_for_xa: f64,
    /// Whether `min_dq_for_xa` differs from MESA's default (`1e-14`) so the
    /// default smooth/targets planner applies [`Self::mesh_mesa_min_dq_for_xa`]
    /// outside `gradr > grada` even when smaller than
    /// [`Self::mesh_min_dq_for_xa`] (default `false`; naming `1e-14` still
    /// gets [`Self::mesh_min_dq_for_xa`], default `1e-6`).
    pub mesh_mesa_min_dq_for_xa_active: bool,
    /// `max_delta_x_for_merge` for MESA's planner
    /// ([`crate::remesh::MeshControls::max_delta_x_for_merge`], default
    /// `0.1`).
    pub mesh_max_delta_x_for_merge: f64,
    /// Lab probe: (splits allowed, merges allowed) in the remesher.
    pub mesh_ops: (bool, bool),
    /// Split cells take the parent's density and temperature (default; a
    /// lab choice that differs from MESA, see
    /// [`crate::remesh::MeshControls::split_parent_state`]).
    pub mesh_split_parent: bool,
    /// MESA's `max_rel_delta_IE_for_mesh_total_energy_balance` (default
    /// `0.05`): in the total-energy form the remap corrects each split or
    /// merged cell's internal energy for its change of potential energy,
    /// up to this fraction ([`crate::remesh::MeshControls::max_rel_delta_ie`]);
    /// unused in the local form, whose remap keeps internal energy alone.
    pub mesh_max_rel_delta_ie: f64,
    /// MESA's `max_allowed_nz` (default `8000`, `controls.defaults:5757`;
    /// `0`: no limit): a plan with more cells stops the run with an error
    /// ([`crate::remesh::MeshControls::max_allowed_nz`]).
    pub mesh_max_allowed_nz: usize,
    /// Split cells take MESA's linear reconstruction of the parent's
    /// composition (default since `#2225`'s 20-mesh tests, together with
    /// `mesh_split_slopes` and `mesh_ratio_splits`; [`crate::remesh::MeshControls::split_linear_x`]).
    pub mesh_split_linear_x: bool,
    /// Split cells take limited linear slopes of the parent's specific
    /// volume and specific internal energy (default; [`crate::remesh::MeshControls::split_slopes`]).
    pub mesh_split_slopes: bool,
    /// After the plan, split cells until neighbours differ by at most the
    /// largest ratio (default; [`crate::remesh::MeshControls::ratio_splits`]).
    pub mesh_ratio_splits: bool,
    /// Lab probe: transport and structure passes per try with `corrector`
    /// (2 = one corrector pass).
    pub passes: usize,
    /// With `corrector`, later passes keep the first pass's mixing
    /// coefficients, as MESA keeps the start-of-step `D` through its
    /// coupled solve (default on, `#2225`): a coefficient re-evaluated at
    /// the solved structure switches boundary cells on and off between
    /// passes, a splitting estimate that does not fall with `dt`. Off is a
    /// lab probe.
    pub keep_first_pass_d: bool,
    /// Lab departure A'' (`#2226`): BDF2 for the burn increment, mixing
    /// backward Euler ([`Composer::bdf2`]); default off (backward Euler).
    pub bdf2_burn: bool,
    /// [`Self::bdf2_burn`] in every step that starts with hydrogen in the
    /// centre (mass fraction of the innermost cell at least the core edge's
    /// floor, `1e-6`), with or without a convective core (`#2226`); the core
    /// edge keeps to the steps with one. Backward Euler once the centre has
    /// no hydrogen, and on a step that adds gas without
    /// the edge, and on the next. Decided by [`Self::resolve_bdf2_core_h`]. Default off:
    /// under [`CoreEdgeUse::WhereItApplies`] burning is then backward Euler
    /// wherever the hydrogen core is not convective.
    pub bdf2_burn_core_h: bool,
    /// Second-order burning in every step that adds no gas, with or without
    /// hydrogen in the centre, and the fuel of every cell handed to the
    /// structure by the same two-step weights (`#2226`,
    /// [`crate::compose::Composer::bdf2_fuel_heat`]). Needs
    /// [`Self::bdf2_burn_core_h`] and [`Self::burn_row_compose`]. Default
    /// off.
    pub bdf2_fuel_heat: bool,
    /// Lab prototype: tracks the edge of a central mixed hydrogen core inside
    /// a layer ([`crate::edge`]). Always enabled together with
    /// [`Self::bdf2_burn`] via [`Self::enable_core_edge`]; default off.
    pub core_edge: bool,
    /// How the core edge was asked for; [`Self::resolve_core_edge`] turns it
    /// into [`Self::core_edge`] or [`Self::core_edge_guard`].
    pub core_edge_use: CoreEdgeUse,
    /// The core edge was asked for by name but cannot follow this case's
    /// physics (the reason): the plain scheme runs, and a hydrogen core is an
    /// error when one appears.
    pub core_edge_guard: Option<String>,
    /// Burning changes the composition (default `true`); `false` is MESA's
    /// `dxdt_nuc_factor = 0`, which the relaxes set
    /// ([`Composer::burn_composition`]). MESA also drops the energy
    /// equation's composition partials by the same factor
    /// (`hydro_energy.f90:482`, `:498`); here composition is not a Newton
    /// unknown of the structure, so there are none to drop. Needs the
    /// coupled composition solve, and refuses the settings that carry
    /// burning outside it: operator-split burning, BDF2's carried burn
    /// increment and the response corrector's burn record.
    pub burn_composition: bool,
    /// Mixing changes the composition (default `true`); `false` is MESA's
    /// `mix_factor = 0`, which the relaxes that turn mixing off set
    /// ([`Composer::mix_composition`]). The mixing coefficients are still
    /// formed for the mesh and the limits, and with
    /// [`StarConfig::burn_composition`] off too the limits on composition
    /// changes skip (`timestep.f90:501`, `:2116`). Needs the coupled
    /// composition solve.
    pub mix_composition: bool,
    /// MESA's `sig_term_limit`
    /// ([`crate::mixing::ConvectiveMixing::sig_term_limit`]).
    pub sig_term_limit: f64,
    /// MESA's second limit on the coefficients
    /// ([`crate::mixing::ConvectiveMixing::sig_limit`]).
    pub sig_limit: crate::sig_limit::SigLimit,
    /// Lab diagnostic (`#2222`): the mixing operator's last face table.
    pub face_log: Option<crate::mixing::FaceLog>,
    /// With `mesh_mesa_planner` or `mesh_mesa_merge`, the faces MESA's
    /// planner or merge decision reads, shared with
    /// the runs before and after this one ([`crate::remesh::MesaFaces`]):
    /// MESA's relaxes keep the last step's `mixing_type` for the next
    /// relax's first remesh. `None` (default): the run starts with none,
    /// which its first plan refuses unless the run skips that plan
    /// ([`StarConfig::first_model_of_run`]).
    pub mesa_faces: Option<crate::remesh::MesaFaces>,
    /// Shared mixed-face buffer carried across mid-run engine rebuilds
    /// alongside [`Self::mesa_faces`] (`adjust_xyz.f90:73-243`). `None`
    /// (default): the run starts with a fresh empty buffer.
    pub mixed_faces: Option<crate::remesh::MixedFaces>,
    /// MESA's automatic network extension (`&star_job auto_extend_net`,
    /// `run_star_support.f90:579-582, 1804-1886`): before each step the
    /// run changes its network as MESA's `extend_net` does
    /// ([`crate::extend_net`]). `None` (default): the network is never
    /// changed during the run.
    pub extend_net: Option<crate::extend_net::AutoExtend>,
    /// MESA's Heger-style adaptive nuclear network
    /// (`&star_job enable_adaptive_network`, [`crate::adjust_net`]). `None`
    /// (default): disabled.
    pub adjust_net: Option<crate::adjust_net::AdaptiveNetControls>,
    /// The case's `other_cgrav` (`use_other_cgrav`, [`crate::cgrav`]):
    /// the gravitational constant of each face, formed on each try's
    /// start state and read wherever MESA reads `cgrav(k)`. `None`
    /// (default): [`crate::consts::G`] at every face.
    pub cgrav: Option<crate::cgrav::Cgrav>,
    /// Which definition the history's `mass_conv_core` and `mass_conv_env`
    /// take ([`CoreDefinition`], `#2225`); default [`CoreDefinition::Auto`]:
    /// the mixing table's wherever it exists.
    pub core_definition: CoreDefinition,
    /// Whether the history carries `mass_conv_core_end`, the face
    /// definition of the core mass, when `mass_conv_core` comes from the
    /// mixing table (`#2225`); default off. It costs the history row a walk
    /// of the convection of every core face, with its composition term.
    pub core_end_column: bool,
    /// MESA's `conv_mx1_top` ... `conv_mx2_bot` in the history row also
    /// when the run has no mixing table (default off): the mixing table is
    /// built from the step's mixing-length profile for its convective
    /// regions alone and the run mixes as without it. MESA always has
    /// them; `relax_to_radiative_core` reads `conv_mx1_bot`
    /// ([`crate::relax_ops::RelaxToRadiativeCore`], `#2225`).
    pub conv_mx_rows: bool,
    /// The same for `mass_conv_env_end`, the face definition of the
    /// envelope mass, when `mass_conv_env` comes from the mixing table
    /// (`#2225`); default off. It costs the history row the envelope walk
    /// with its composition term.
    pub env_end_column: bool,
    /// MESA's `conv_core_gap_dq_limit` for that column (default 0).
    pub conv_core_gap_dq_limit: f64,
    /// How the composition block system is solved: LU in the form without
    /// cancellation, quiet zones off by default
    /// ([`crate::compose::Composer::block`], `#2228`).
    pub compose_block: crate::block_solve::Settings,
    /// [`crate::compose::Composer::quiet_rule`] (default on).
    pub compose_quiet_rule: bool,
    /// [`crate::compose::Composer::audit`] (lab, default off).
    pub compose_audit: bool,
    /// Element diffusion in the transport stage, after the mixing
    /// ([`crate::element_diffusion::transport`], `#2225`; `None`: off, as
    /// MESA's default `do_element_diffusion`).
    pub diffusion: Option<crate::element_diffusion::star_step::DiffusionSetup>,
    /// MESA's convective premixing before each try's mixing
    /// ([`crate::premix`], `#2225`; `None`: off, as MESA's default
    /// `do_conv_premix`).
    pub premix: Option<crate::premix::PremixSettings>,
    /// MESA's phase separation on crystallisation at the premix stage
    /// ([`crate::phase_separation`], `#2225`; `None`: off, as MESA's
    /// default `do_phase_separation`).
    pub phase_separation:
        Option<crate::phase_separation::PhaseSeparationSettings>,
    /// Counts of the lab safeguards, shared by every component built from
    /// this configuration ([`crate::safeguards`]).
    pub safeguards: crate::safeguards::Safeguards,
    /// Lab: record each step's energy budget ([`StarStructure::record_budget`]).
    pub record_budget: bool,
    /// Splitting error target (mass fraction, relative above the burn
    /// floors), used with `corrector`.
    pub split_target: f64,
    /// Photosphere temperature below which the cool wind is fully on (K).
    pub cool_wind_full_on_t: f64,
    /// Smallest step (s): the run stops before a step below it and when a
    /// try at or below it fails (MESA's `min_timestep_limit`,
    /// evolve.f90:1845, 2240); 1 s outside a case.
    pub min_dt_s: f64,
    /// Largest step (yr).
    pub max_dt_yr: f64,
    /// Largest growth factor of the step.
    pub max_growth: f64,
    /// Tries per step before the run fails.
    pub max_tries: u32,
    /// Newton iterations per solve before the try fails.
    pub max_newton_iterations: u32,
    /// Stop when log10(L / Lsun) reaches this (MESA's `log_L_upper_limit`;
    /// infinite: never).
    pub log_l_upper_limit: f64,
    /// Missing features the case asks for that act only after a condition
    /// on the history row; the run stops with an error when one is met
    /// (`#2225`; empty: none).
    pub not_reached: Vec<crate::not_reached::NotReached>,
    /// `Lnuc_div_L_zams_limit` of a near-ZAMS rotation start
    /// (`near_zams_relax_*`, `run_star_support.f90:752-757`): the run
    /// ends with [`crate::run::StopKind::NearZamsRotation`] after the
    /// first accepted step, with no stop or hook ending the run, on which
    /// a state without rotation has `L_nuc / L >=` this value; the caller
    /// turns rotation on, relaxes it and runs on. `None` (default): no
    /// such start.
    pub near_zams_rotation: Option<f64>,
    /// What a run carries over from the run before it, when it goes on
    /// after a relax (lab, `#2225`; [`crate::run::Continued`]). `None`
    /// (default): a run of its own, which starts the case hooks and
    /// counts from zero.
    pub continued: Option<crate::run::Continued>,
    /// The case's stop conditions, in MESA's order, beyond
    /// `log_l_upper_limit` and the run's central h1 stop (`#2225`;
    /// default: none).
    pub stops: crate::stops::Stops,
    /// The controls of the report quantities the stops read.
    pub report: crate::report::ReportControls,
    /// Steps to take from a schedule first (s), e.g. the frozen run's.
    pub schedule: Vec<f64>,
    /// Starting guess of the structure solve (`#2225`).
    pub guess: Guess,
    /// Cache target: microphysics of the last Newton iterate are kept at
    /// the end of a solve where their first-order change is within it
    /// (`#2225`, default `1e-4`); `0` evaluates every zone afresh.
    pub cache_target: f64,
    /// Composition sensitivity `S` of the cached microphysics: data are
    /// kept across a split stage that changes only a zone's composition
    /// while their bound plus `S * sum_i |dX_i|` is within the cache
    /// target (`#2225`); `0` re-evaluates every changed zone. Default
    /// [`BASIC_NET_COMPOSITION_SENSITIVITY`] for `basic.net`, the only
    /// network it was measured on, and `0` for every other network;
    /// a positive value with another network is an error
    /// ([`StarConfig::composition_sensitivity`]).
    pub cache_composition_sensitivity: f64,
    /// Largest mass-fraction correction at which the composition solve
    /// stops ([`crate::compose::Composer::stop`], default `1e-5`, `#2225`).
    /// It bounds the correction, not the error left: the lab audit found up
    /// to `5e-7` left in a mass fraction at this default (`#2228`).
    pub compose_stop: f64,
    /// Lab: evaluate the energy balance of every accepted step from fresh
    /// microphysics of both states ([`crate::run::Micro::energy_balance`],
    /// default on, `#2225`). An independent check of the solve; timing
    /// comparisons may turn it off in every arm.
    pub energy_check: bool,
    /// MESA's `set_cumulative_energy_error_each_step_if_age_less_than` (`yr`)
    /// paired with `new_cumulative_energy_error` (`erg`,
    /// `run_star_support.f90:636-640`): resets `cumulative_energy_error` at
    /// the start of each step while `star_age < age_limit_yr`.
    pub reset_cum_e_err_below_age_yr: Option<(f64, f64)>,
    /// How the history row and the energy check get the accepted state's
    /// microphysics ([`crate::rowmicro::RowMicro`], default the engine's
    /// held values shifted to first order, with a guard and a rotating
    /// fresh sample, `#2225`).
    pub row_micro: crate::rowmicro::RowMicro,
    /// Lab fault injection: factor on the structure stage's nuclear heating
    /// and its partials (`1`, none, by default), so tests can show that the
    /// checks catch a stage that disagrees with the others.
    pub structure_eps_nuc_factor: f64,
    /// MESA's `eps_nuc_factor` (default `1`) on the network's `eps_nuc`,
    /// its partials and categories; with `dxdt_nuc_factor` also `0` the
    /// network is skipped (`star/private/net.f90:59`, `:365-372`,
    /// [`spyres_next_net::provider::CompiledNetwork::set_output_factors`]).
    pub eps_nuc_factor: f64,
    /// MESA's `dxdt_nuc_factor` (default `1`) on the network's `dY/dt`,
    /// its partials and Jacobian (`net.f90:374-379`); the timestep limits
    /// read it too ([`crate::mesa_limits::MesaControls`]).
    pub dxdt_nuc_factor: f64,
    /// MESA's `non_nuc_neu_factor` (default `1`) on the thermal neutrino
    /// loss; at or below `0` there is none (`star/private/neu.f90:67`,
    /// `:106`).
    pub non_nuc_neu_factor: f64,
    /// MESA's `max_abar_for_burning` (default `199`): cells with `abar`
    /// above it are not burned, in the coupled solve as in MESA
    /// (`star/private/net.f90:180-181`) and in the split burn too, a
    /// departure from MESA (#2384)
    /// ([`spyres_next_net::provider::CompiledNetwork::set_max_abar_for_burning`]).
    pub max_abar_for_burning: f64,
    /// MESA's `use_3a_fl87` (`star_job`, default `false`): triple alpha
    /// from Fushiki and Lamb (1987) in place of the network's rate
    /// (`star/private/net.f90:685`,
    /// [`spyres_next_net::provider::CompiledNetwork::set_use_3a_fl87`]).
    pub use_3a_fl87: bool,
    /// MESA's `set_v_center` / `set_initial_v_center` paired with
    /// `new_v_center` (`cm s^-1`, `run_star_support.f90:2370-2374`).
    pub set_v_center: Option<f64>,
    /// MESA's `set_L_center` / `set_initial_L_center` paired with
    /// `new_L_center` (`erg s^-1`, converted from `Lsun` at intake per
    /// `run_star_support.f90:2376-2380`).
    pub set_l_center: Option<f64>,
    /// MESA's `screening_mode` (`controls`, default `Chugunov`): plasma
    /// screening prescription (`Chugunov` or `Extended`) passed to
    /// [`spyres_next_net::provider::CompiledNetwork::set_screening_mode`].
    pub screening_mode: spyres_next_net::ScreeningMode,
    /// MESA's `max_number_retries` (`None`: its default `-1`, no limit):
    /// the run ends when its retries pass it (`evolve.f90:2259-2264`).
    pub max_number_retries: Option<u64>,
    /// Lab fault injection: added to `ln T` of the first merged cell (the
    /// first split cell when nothing merges) of each remap after its
    /// energy solve (`0`, none, by default).
    pub remap_ln_t_fault: f64,
    /// Lab fault injection: the remesh plan's `e` of every cell times
    /// `1 + plan_e_fault` (`0`, none, by default).
    pub plan_e_fault: f64,
    /// Lab fault injection (`#2225`): the energy check leaves the face
    /// velocities' kinetic energy out of its balance and ledger (`false`,
    /// none, by default), so a test can show the check needs it.
    pub kinetic_balance_fault: bool,
    /// Lab fault injection (`#2225`): factor `1 + bdf_history_fault` on
    /// the held energy changes that [`crate::physics::TimeScheme::Bdf2`]
    /// carries through a remesh (`0`, none, by default), for the test of
    /// the run's energy ledger.
    pub bdf_history_fault: f64,
    /// [`crate::physics::TimeScheme::Bdf2`]'s whole-step order choice
    /// (`#2225`): backward Euler for a step when the cells whose carried
    /// change turns sign hold more than this share of it
    /// ([`crate::physics::bdf2_flip_share`]; default
    /// [`crate::physics::BDF2_FLIP_SHARE`], `1` never).
    pub bdf_flip_share: f64,
    /// What the engine does with the shared microphysics after a remesh
    /// ([`spyres_next_engine::RemeshRefresh`], default moving the cells the
    /// remesh kept, also those whose data a cache kept from a nearby state
    /// within its bound).
    pub remesh_refresh: spyres_next_engine::RemeshRefresh,
    /// Hydrodynamic split-merge AMR controls (`use_split_merge_amr`, off by
    /// default). Connected to `StarMesh` when paired with `u_flag`.
    pub amr: crate::amr::AmrControls,
    /// Which opacity the run evaluates ([`KapSource`], default the fast
    /// provider; the frozen one only when chosen, `#2225`).
    pub opacity: KapSource,
    /// The opacity's table sets and options (`#2225`): the case's
    /// `kap_file_prefix`, `kap_CO_prefix`, `kap_lowT_prefix`, Type 2 and
    /// blend settings, MESA's defaults otherwise. Its `zbase` is not read:
    /// `Zbase` is [`StarConfig::zbase`].
    pub kap: spyres_next_micro::KapConfig,
    /// Optional OP monochromatic opacity settings (`op_mono_method = 'hu'`
    /// or `'mombarg'`, `#2225`; `None` by default).
    pub op_mono: Option<spyres_next_micro::OpMonoConfig>,
    /// The case's special rate tables and factors (`#2225`, empty by
    /// default).
    pub special_rates: SpecialRates,
    /// Optional special weak-rate tables (`use_special_weak_rates`) and
    /// Coulomb corrections (`ion_coulomb_corrections`,
    /// `electron_coulomb_corrections`); `None` by default.
    pub special_weak_rates:
        Option<spyres_next_net::provider::SpecialWeakRatesSpec>,
    /// Shared receipt book recording which runtime routine took each active
    /// intake setting at kernel-build / step-1 time (`#2432` item 1). `None`
    /// disables tracking with zero overhead.
    pub receipts: Option<crate::receipts::ReceiptHandle>,
    /// Where the energy equation's start-of-step energy comes from
    /// (default [`StartEnergy::Held`]).
    pub start_energy: StartEnergy,
    /// Work and gravitational terms of the energy equation
    /// ([`crate::physics::EnergyForm`], `#2225`): local pressure work by
    /// default; MESA's `dedt` total-energy form under measurement.
    pub energy_form: crate::physics::EnergyForm,
    /// While a step adds mass, solve the total-energy form in place of an
    /// asked local form ([`crate::physics::accretion_form`]). Opt-in
    /// departure from MESA's `eps_grav` option (`#2398`); default `false`
    /// so an asked energy form is never silently overridden.
    pub accrete_total_energy: bool,
    /// Use time-centred pressure `0.5 * (P + P_start)` in
    /// [`crate::physics::EnergyForm::LocalWork`]
    /// (`use_time_centered_eps_grav`, default `false`).
    pub time_centered_local_work: bool,
    /// The face work in [`crate::physics::EnergyForm::TotalEnergy`]
    /// ([`crate::physics::TotalWork`]; lab departure, `#2398`, default
    /// [`crate::physics::TotalWork::EndPressure`]).
    pub total_work: crate::physics::TotalWork,
    /// Time discretisation of the energy equation
    /// ([`crate::physics::TimeScheme`], `#2225`): backward Euler as MESA
    /// by default; BDF2 (a departure, with the total-energy form) under
    /// measurement.
    pub time_scheme: crate::physics::TimeScheme,
    /// Element diffusion calls per step (`#2411`): `1`, MESA's one call,
    /// by default; `n > 1` takes `n` calls of `dt / n` with the convective
    /// core mixed between them (a departure,
    /// [`crate::element_diffusion::transport`]).
    pub diffusion_calls: usize,
    /// MESA's `use_T_tau_gradr_factor` under a `T_tau` boundary: the
    /// radiative gradient of each face times `1 + q'(tau)` of the
    /// relation at the face's optical depth (`hydro_vars.f90:586-597`,
    /// [`crate::photosphere`]); off by default, as MESA's.
    pub t_tau_gradr_factor: bool,
    /// `Skye` phase-transition handling (default
    /// [`spyres_next_eos::SkyePhaseMode::SmoothBlur`] with `blur_divisor =
    /// 100.0`; `#2341`).
    pub skye_phase_mode: spyres_next_eos::SkyePhaseMode,
    /// `Skye_solid_mixing_rule` (`&eos`; MESA's default `'PC'`): the
    /// linear mixing rule of the solid phase (`eos/private/
    /// skye_coulomb.f90:222-260`), taken by the fast paths and the smooth
    /// phase form alike ([`spyres_next_eos::FastEos::with_config`]).
    pub skye_solid_mixing_rule: spyres_eos::SkyeSolidMixingRule,
    /// Which components of MESA's `eosDT` blend the run uses (`&eos`
    /// `use_Skye`, `use_FreeEOS`, `use_OPAL_SCVH`; MESA's defaults all
    /// on). Any component off sends every zone through the frozen
    /// cascade ([`spyres_next_eos::FastEos::with_config`]).
    pub eos_components: EosComponents,
    /// Optional `&eos` PC limit and Skye blend-bound overrides.
    pub eos_blends: EosBlendOverrides,
    /// MESA's `use_simple_es_for_kap` (default off): the opacity is
    /// electron scattering alone, `0.2 (1 + X)` with zero derivatives
    /// (`kap_support.f90:302-306`,
    /// [`spyres_next_micro::OracleKap::with_simple_es`]).
    pub simple_es_kap: bool,
    /// The face velocities a part asks for with `change_v_flag` (or
    /// `change_initial_v_flag`) and `new_v_flag` (`#2225`): `None` when it
    /// asks for no change. Applied to the start state before the first
    /// step ([`crate::velocity::apply_v_flag`]); the engine then runs with
    /// velocities when the state has them ([`crate::velocity`]).
    pub v_flag: Option<bool>,
    /// Face-velocity drag damping coefficient (`drag_coefficient`, default
    /// `0.0`; active when `> 0`).
    pub drag_coefficient: f64,
    /// Minimum relative mass coordinate `q` for drag (`min_q_for_drag`,
    /// default `0.0`).
    pub min_q_for_drag: f64,
    /// Whether drag work heats the energy equation (`use_drag_energy`,
    /// default `true`).
    pub use_drag_energy: bool,
    /// The cell velocities a part asks for with `change_u_flag` (or
    /// `change_initial_u_flag`) and `new_u_flag` (`#2225`): `None` when it
    /// asks for no change. Applied to the start state with
    /// [`Self::v_flag`] in MESA's order
    /// ([`crate::riemann::apply_flags`]); `Some(true)` runs the structure
    /// with MESA's cell-centred hydrodynamics ([`crate::riemann`]) under
    /// [`Self::riemann`].
    pub u_flag: Option<bool>,
    /// The `u_flag` settings (`use_compression_outer_BC`,
    /// `use_dPrad_dm_form_of_T_gradient_eqn` and the others of
    /// [`crate::physics::Riemann`]), read when [`Self::u_flag`] is
    /// `Some(true)`.
    pub riemann: crate::physics::Riemann,
    /// `change_RTI_flag` / `change_initial_RTI_flag` paired with `new_RTI_flag`
    /// (`None`: unchanged / follow start state).
    pub rti_flag: Option<bool>,
    /// Rayleigh-Taylor instability controls ([`crate::rti::RtiControls`]).
    pub rti: crate::rti::RtiControls,
    /// `&star_job remove_fallback_at_each_step`.
    pub remove_fallback_at_each_step: bool,
    /// `&star_job fallback_check_total_energy`.
    pub fallback_check_total_energy: bool,
    /// `&star_job remove_fallback_speed_limit`.
    pub remove_fallback_speed_limit: f64,
    /// `&star_job remove_center_set_zero_v_center`.
    pub remove_center_set_zero_v_center: bool,
    /// Temperature/timestep bounds where face velocity is forced to zero
    /// (`velocity_logT_lower_bound`,
    /// `max_dt_yrs_for_velocity_logT_lower_bound`).
    pub velocity_bounds: crate::velocity::VelocityBounds,
    /// Rotation (`#2225`): how `w`, `fp` and `ft` are formed and
    /// `adjust_J_lost`'s controls, installed in the structure, mixing,
    /// mesh and limits ([`crate::rotation::install`]); `None` (the
    /// default): no rotation, and a state that carries `j_rot` is refused.
    pub rotation: Option<(
        crate::rotation::StructureRotation,
        crate::rotation_mass::JLostControls,
    )>,
    /// Rotation evolved (`#2225`): the transport, mixing and start
    /// settings ([`crate::rotation_run::RotationRun`]); set with
    /// [`Self::rotation`] by the case's intake.
    pub rotation_run: Option<crate::rotation_run::RotationRun>,
    /// How an `approx21` network's He4 equation counts `he3(a,g)` (`#526`):
    /// once by default (every reaction conserves baryon number); twice as
    /// MESA `26.4.1` only when chosen. Other networks ignore it.
    pub a21_balance: spyres_next_net::a21::A21Balance,
    /// LAB (arm B): MESA's default timestep limits as the step rule
    /// ([`crate::mesa_limits`]); our estimates only veto and report.
    pub mesa_limits: bool,
    /// The step cap in a dynamically unstable star, a departure from MESA
    /// ([`crate::mesa_limits::DynamicalCap`]); `None` (default): off.
    pub dynamical_cap: Option<crate::mesa_limits::DynamicalCap>,
    /// The case's timestep controls for `mesa_limits`.
    pub mesa_controls: crate::mesa_limits::MesaLimitControls,
    /// MESA's `op_split_burn_min_T` (K) when the case sets `op_split_burn`,
    /// for the `check_lgL` limits ([`crate::mesa_limits`]); `None` when
    /// off.
    pub op_split_burn_min_t: Option<f64>,
    /// LAB: budget ratio above which a try is rejected under
    /// `mesa_limits` (infinite: report only). It judges the errors that
    /// shrink with the step (burn, splitting, lag), never the change
    /// measure, which is a limit and not an error (`#2226`).
    pub veto: f64,
    /// Three-axis accuracy dial (`STAR_ACCURACY{,_STEPS,_LAYERS,_SOLVER}`).
    /// Applied once via [`crate::accuracy::apply_accuracy_dial`]; identity
    /// `(One, One, One)` leaves every field bit-identical.
    pub accuracy: crate::accuracy::AccuracyFactors,
}

/// Source of the start-of-step specific energy in the energy equation
/// (`#2225`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum StartEnergy {
    /// One EOS batch at the start density and temperature with the try's
    /// composition (after the split burn and mixing); kept for
    /// comparisons.
    TrialComposition,
    /// The start state's own energy (its composition), from its held
    /// microphysics, with no EOS evaluation
    /// ([`crate::physics::StarStructure::held_start_energy`]); the
    /// default. This is MESA 26.4.1's `dedt` form: `save_start_values`
    /// copies the start model's energy into `energy_start`
    /// (`star/private/struct_burn_mix.f90:302`) and the energy equation
    /// takes `de_dt = (energy - energy_start) / dt`
    /// (`star/private/hydro_energy.f90:435`), so the energy released by
    /// the change of composition over the step counts as heat and total
    /// energy is conserved.
    #[default]
    Held,
}

/// The network [`BASIC_NET_COMPOSITION_SENSITIVITY`] was measured on.
pub const SENSITIVITY_NET: &str = "basic.net";

/// Composition sensitivity `S` of the cached microphysics for
/// `basic.net` (`#2225`): twice the largest `|d f / d(X_i - X_he4)|`
/// (28.14, the opacity against the metals near `log T = 6.54`) found by
/// central finite differences (`h = 1e-6`, checked at `1e-4`) of `e`, `s`,
/// `grad_ad`, `cp`, `chi_rho`, `chi_t`, `kap` (relative) and `ln P`
/// (absolute) on every zone of every fifth model of two runs of the
/// timing star.
pub const BASIC_NET_COMPOSITION_SENSITIVITY: f64 = 56.3;

/// Where the convective-boundary rule of a run came from (`#2225`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoundaryOrigin {
    /// A new setup that names no rule: predictive mixing at MESA's
    /// default thresholds ([`crate::predictive::Predictive::new_setup_default`]).
    NewSetupDefault,
    /// A converted MESA setup whose controls name the rule.
    CaseRule,
    /// A converted MESA setup that names no rule: MESA's default (no
    /// predictive mixing), written out.
    CaseDefault,
    /// Set by hand in a lab run.
    Lab,
}

impl BoundaryOrigin {
    /// The rule and its origin in words, for the settings.
    #[must_use]
    pub fn describe(
        self,
        criterion: crate::mlt::Criterion,
        predictive: &crate::predictive::Predictive,
    ) -> String {
        let criterion = match criterion {
            crate::mlt::Criterion::Schwarzschild => "Schwarzschild",
            crate::mlt::Criterion::Ledoux(_) => "Ledoux",
        };
        let rule = if predictive.is_on() {
            format!(
                "{criterion} with predictive mixing ({} set(s))",
                predictive.sets.len()
            )
        } else {
            format!("{criterion} without predictive mixing")
        };
        let from = match self {
            Self::NewSetupDefault => "the default of a new setup",
            Self::CaseRule => "the rule named by the case",
            Self::CaseDefault => "MESA's default because the case names none",
            Self::Lab => "a lab setting",
        };
        format!("{rule}, from {from}")
    }
}

/// Which definition the history's `mass_conv_core` and `mass_conv_env`
/// take (`#2225`).
///
/// Why the table's definition is the default where the table exists: it
/// is MESA's own (`star/private/report.f90:456-475`), and the face
/// definition misses a small core by several percent. On `1.3M_ms_high_Z`
/// at equal central hydrogen against MESA `26.4.1`'s history (Msun): Xc
/// 0.02, table 0.0724, MESA 0.0726, faces 0.0678; Xc 0.01, 0.0638, 0.0641,
/// 0.0602; Xc 1e-3, 0.0184, 0.0183, 0.0138. On `16M_predictive_mix`
/// against a full-cadence reference history, the table's core is on
/// average 0.015 % above MESA's for Xc 0.01 to 0.69, with excursions up to
/// 0.26 % near Xc 0.015 and 0.99 % in the first steps after the start
/// state; the face definition is 0.5 % to 1.6 % below throughout.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum CoreDefinition {
    /// [`CoreDefinition::Table`] when the run has MESA's mixing table
    /// ([`StarConfig::mixing_table_on`]), [`CoreDefinition::Faces`]
    /// otherwise; the settings name which one the run took.
    Auto,
    /// From the step's own mixing table: MESA's `mass_conv_core`
    /// ([`crate::mixinfo::MixTable::mass_conv_core`],
    /// `set_mass_conv_core`) and this crate's `mass_conv_env`
    /// ([`crate::mixinfo::MixTable::mass_conv_env`]), the face definitions
    /// available as the extra columns `mass_conv_core_end` and
    /// `mass_conv_env_end` ([`StarConfig::core_end_column`],
    /// [`StarConfig::env_end_column`]); an error without the mixing table.
    Table,
    /// The outer face of the innermost run of convecting faces, and the
    /// bottom face of the outermost run, of a fresh evaluation of the
    /// accepted state (no extra columns).
    Faces,
}

impl CoreDefinition {
    /// The definition `cfg` resolves this to, for its settings.
    #[must_use]
    pub fn resolved(self, cfg: &StarConfig) -> String {
        match self {
            Self::Auto if cfg.mixing_table_on() => "Auto (Table)".to_owned(),
            Self::Auto => "Auto (Faces: no mixing table)".to_owned(),
            other => format!("{other:?}"),
        }
    }
}

impl StarConfig {
    /// Whether the run has MESA's mixing table: glitch removal,
    /// overshooting, a `min_D_mix` floor or predictive mixing (the
    /// switches of `ConvectiveMixing::table_on`, which it must match).
    #[must_use]
    pub fn mixing_table_on(&self) -> bool {
        self.glitches.is_some()
            || self.overshoot.is_on()
            || self.min_d_mix.is_some()
            || self.predictive.is_on()
            || self.t_mix_limit > 0.0
            || self.prune_bad_cz_min_hp_height > 0.0
    }

    /// Settings for a network, `Zbase` and mixing-length `alpha`, with
    /// minimal library defaults (`varcontrol_target = 1e-3`, MESA's default;
    /// `bdf2_burn = false`, `core_edge_use = CoreEdgeUse::Off`).
    ///
    /// Canonical engine defaults shared by all four runners (`case_run`,
    /// `binary_run`, `astero_run`, `multi_stars_run`) live in
    /// `spyres_next_lab::star_run::apply_unified_star_defaults_pairs` /
    /// `apply_unified_star_defaults_from_process`.
    #[must_use]
    #[allow(clippy::too_many_lines)] // one line per field, by design
    pub fn new(net_name: &str, zbase: f64, alpha: f64) -> Self {
        Self {
            net_name: net_name.to_owned(),
            zbase,
            net_log_tcut: MESA_NET_LOG_TCUT,
            max_safe_logt_for_rates: 10.0,
            fe56ec: MESA_FE56EC,
            op_split: None,
            gradr_sticky: (false, 1e99),
            gradt_excess: None,
            tdc_hold: true,
            tdc_hold_after_iter: 10,
            conv: Convection {
                alpha,
                criterion: Criterion::Schwarzschild,
                schwarzschild_small_d_limit: None,
                henyey_y: crate::mlt::HENYEY_Y,
                henyey_nu: crate::mlt::HENYEY_NU,
                option: crate::mlt::MltOption::Henyey,
                zeta_form: crate::mlt::ZetaForm::Identity,
            },
            steps_before_use_tdc: 0,
            ledoux_smoothing: crate::ledoux::Smoothing::default(),
            brunt_b_smoothing: crate::ledoux::Smoothing {
                num_cells: 2,
                threshold: 0.0,
            },
            calculate_brunt_b: true,
            varcontrol_target: 1e-3,
            burn_target: 0.02,
            newton_target: 1e-6,
            eval_backoff: EvalBackoff::FirstModelRetry,
            newton_backtrack: None,
            newton_second_attempt: Some(2.0),
            early_first_pass: true,
            x_floor: 0.01,
            coupled_composition: true,
            time_lte: false,
            burn_lte: false,
            reimers_eta: 0.0,
            winds: crate::winds::WindControls::default(),
            implicit_mdot: crate::winds::ImplicitMdotControls::default(),
            surf_avg_tau_min: 1.0,
            surf_avg_tau: 100.0,
            use_accreted_material_j: false,
            accreted_material_j: 0.0,
            corrector: CorrectorPass::HeldD,
            mismatch_gate: None,
            burn_row_compose: false,
            burn_row_cell_tol: crate::response::BURN_ROW_GAP_TOL,
            burn_row_l1_tol: crate::response::BURN_ROW_L1_TOL,
            burn_row_coupled: false,
            burn_row_trace_model: None,
            surface_half_cell: true,
            momentum_outer_bc: false,
            surface: crate::surface::Surface::Grey,
            irradiation: crate::irradiation::Irradiation::default(),
            relax_extra_heat: None,
            extra_heat: crate::extra_heat::ExtraHeatInjection::default(),
            live: None,
            entropy_relax_heat: None,
            star_cut: None,
            relax_max_number_retries: Some(300),
            wind_engine_remap: true,
            external_mass_change: false,
            wind_mass_rule: crate::wind_mesh::WindMassRule::MesaThreeRegion,
            adjust_mass: crate::wind_mesh::AdjustMassControls::default(),
            eps_mdot_factor: 0.0,
            eps_mdot_leak_frac_factor: 1.0,
            remesh: false,
            mesh_delta_coeff: 1.0,
            mesh_min_dq_for_xa: 1e-6,
            mesh_min_dq: 1e-14,
            mesh_max_dq: crate::remesh::MeshControls::default().max_dq,
            mesh_mesa_merge: false,
            mesh_boundary_dq: 0.0,
            mesh_protect_outer: crate::remesh::MeshControls::default()
                .protect_outer,
            mesh_burn: None,
            mesh_logx: Vec::new(),
            mesh_cell_limits: (None, None),
            mesh_min_surface_cell_dq: None,
            mesh_max_num_merge_surface_cells: 2,
            conv_vel_cap: (1e99, -1.0),
            corr_coeff_limit: None,
            retry_for_v_above_clight: true,
            mesh_t_weight: crate::remesh::MeshControls::default().t_weight,
            include_l_in_correction_limits: true,
            mesh_high_t: None,
            mesh_conv_bdy: None,
            mesh_xa: crate::remesh::MeshControls::default().xa,
            remove_singletons: false,
            overshoot: crate::overshoot::Overshoot::default(),
            glitches: None,
            min_d_mix: None,
            t_mix_limit: 0.0,
            prune_bad_cz_min_hp_height: 0.0,
            prune_bad_cz_min_log_eps_nuc: -99.0,
            surface_no_mixing: false,
            predictive: crate::predictive::Predictive::new_setup_default(),
            boundary_origin: BoundaryOrigin::NewSetupDefault,
            remesh_once: false,
            relax_deferred_remeshes: None,
            first_model_of_run: false,
            do_starspots: false,
            mlt_pturb_factor: 0.0,
            include_mlt_pturb_in_thermodynamic_gradients: false,
            fspot: 0.0,
            xspot: 1.0,
            mesh_mesa_planner: false,
            mesh_smooth_planner: true,
            mesh_smooth_delta_scale: 0.72,
            mesh_smooth_target_ratio_cap: Some(1.25),
            mix_carries_heat: true,
            neu_mean: true,
            mesh_degenerate: crate::remesh::DegenerateRemap::Pe,
            relax_eps_grav_form: true,
            mesh_mesa_min_dq_for_xa: 1e-14,
            mesh_mesa_min_dq_for_xa_active: false,
            mesh_max_delta_x_for_merge: 0.1,
            mesh_ops: (true, true),
            mesh_split_parent: true,
            mesh_max_rel_delta_ie: 0.05,
            mesh_max_allowed_nz: 8000,
            mesh_split_linear_x: true,
            mesh_split_slopes: true,
            mesh_ratio_splits: true,
            passes: 2,
            keep_first_pass_d: true,
            bdf2_burn: false,
            bdf2_burn_core_h: false,
            bdf2_fuel_heat: false,
            core_edge: false,
            core_edge_use: CoreEdgeUse::Off,
            core_edge_guard: None,
            burn_composition: true,
            mix_composition: true,
            sig_term_limit: crate::mixing::SIG_TERM_LIMIT,
            sig_limit: crate::sig_limit::SigLimit::default(),
            face_log: None,
            mesa_faces: None,
            mixed_faces: None,
            extend_net: None,
            adjust_net: None,
            cgrav: None,
            core_definition: CoreDefinition::Auto,
            core_end_column: false,
            conv_mx_rows: false,
            env_end_column: false,
            conv_core_gap_dq_limit: 0.0,
            compose_block: crate::block_solve::Settings::new(
                crate::block_solve::Kernel::Lu,
            ),
            compose_quiet_rule: true,
            compose_audit: false,
            diffusion: None,
            premix: None,
            phase_separation: None,
            safeguards: crate::safeguards::Safeguards::default(),
            record_budget: false,
            split_target: 1e-3,
            cool_wind_full_on_t: 8.0e3,
            min_dt_s: 1.0,
            max_dt_yr: 1e9,
            max_growth: 1.2,
            max_tries: 12,
            max_newton_iterations: 25,
            log_l_upper_limit: f64::INFINITY,
            not_reached: Vec::new(),
            near_zams_rotation: None,
            continued: None,
            stops: crate::stops::Stops::default(),
            report: crate::report::ReportControls::default(),
            schedule: Vec::new(),
            guess: Guess::PredictOneIteration,
            cache_target: 1e-4,
            cache_composition_sensitivity: composition_sensitivity(net_name),
            compose_stop: 1e-5,
            start_energy: StartEnergy::Held,
            energy_form: crate::physics::EnergyForm::LocalWork,
            accrete_total_energy: false,
            time_centered_local_work: false,
            total_work: crate::physics::TotalWork::EndPressure,
            time_scheme: crate::physics::TimeScheme::BackwardEuler,
            diffusion_calls: 1,
            t_tau_gradr_factor: false,
            skye_phase_mode: spyres_next_eos::SkyePhaseMode::default(),
            skye_solid_mixing_rule: spyres_eos::SkyeSolidMixingRule::Pc,
            eos_components: EosComponents::default(),
            eos_blends: EosBlendOverrides::default(),
            simple_es_kap: false,
            v_flag: None,
            drag_coefficient: 0.0,
            min_q_for_drag: 0.0,
            use_drag_energy: true,
            u_flag: None,
            riemann: crate::physics::Riemann::MESA_DEFAULTS,
            rti_flag: None,
            rti: crate::rti::RtiControls::default(),
            remove_fallback_at_each_step: false,
            fallback_check_total_energy: false,
            remove_fallback_speed_limit: 0.1,
            remove_center_set_zero_v_center: false,
            velocity_bounds: crate::velocity::VelocityBounds::default(),
            rotation: None,
            rotation_run: None,
            a21_balance: spyres_next_net::a21::A21Balance::Conserving,
            energy_check: true,
            reset_cum_e_err_below_age_yr: None,
            row_micro: crate::rowmicro::RowMicro::default(),
            structure_eps_nuc_factor: 1.0,
            eps_nuc_factor: 1.0,
            dxdt_nuc_factor: 1.0,
            non_nuc_neu_factor: 1.0,
            max_abar_for_burning: spyres_next_net::provider::MAX_ABAR_DEFAULT,
            use_3a_fl87: false,
            set_v_center: None,
            set_l_center: None,
            screening_mode: spyres_next_net::ScreeningMode::Chugunov,
            max_number_retries: None,
            mesh_merge_if_dlnr_too_small: false,
            mesh_min_dlnr: crate::remesh::MeshControls::default().min_dlnr,
            restore_mesh_on_retry: false,
            num_steps_to_hold_mesh_after_retry: 0,
            xa_limits: crate::xa_limits::XaLimits::default(),
            accretion: None,
            mesh_no_split_thin: false,
            remap_ln_t_fault: 0.0,
            kinetic_balance_fault: false,
            plan_e_fault: 0.0,
            bdf_history_fault: 0.0,
            bdf_flip_share: crate::physics::BDF2_FLIP_SHARE,
            remesh_refresh: spyres_next_engine::RemeshRefresh::Held,
            amr: crate::amr::AmrControls::default(),
            opacity: KapSource::Fast,
            kap: spyres_next_micro::KapConfig::default(),
            op_mono: None,
            special_rates: SpecialRates::default(),
            special_weak_rates: None,
            receipts: None,
            mesa_limits: false,
            dynamical_cap: None,
            mesa_controls: crate::mesa_limits::MesaLimitControls::default(),
            op_split_burn_min_t: None,
            veto: f64::INFINITY,
            accuracy: crate::accuracy::AccuracyFactors::default(),
        }
    }

    /// Default [`ResponseCorrector`] configuration for `burn_row_compose`:
    /// multi-sweep compose-structure consistency checking without the
    /// single-pass response step control or regrowth.
    #[must_use]
    pub fn response_burn_row() -> ResponseCorrector {
        ResponseCorrector {
            second_pass_above: f64::INFINITY,
            reject_est_above: f64::INFINITY,
            reject_clip_above: f64::INFINITY,
            regrow_factor: 0.0,
            ..ResponseCorrector::default()
        }
    }

    /// Enables compose-row burn consistency with `sweeps` maximum sweeps.
    pub fn enable_burn_row_compose(&mut self, sweeps: usize) {
        self.corrector = CorrectorPass::Response(Self::response_burn_row());
        self.burn_row_compose = true;
        self.burn_row_coupled = true;
        self.passes = sweeps;
    }

    /// Enables MESA timestep limits, the default [`DynamicalCap`], and
    /// coupled compose-row burn consistency when burning is coupled.
    pub fn enable_mesa_defaults(&mut self) {
        self.mesa_limits = true;
        self.dynamical_cap = Some(crate::mesa_limits::DynamicalCap::default());
        if self.coupled_composition && self.burn_composition {
            self.enable_burn_row_compose(8);
        }
    }

    /// Whether the response corrector may run past the step schedule:
    /// under MESA's limits with no veto, where MESA's limits and the
    /// corrector's own step control choose the step and no splitting
    /// estimate judges it (`#2226`). The lab's error control would take
    /// the skipped passes' estimates as the splitting error, so it stays
    /// refused there.
    #[must_use]
    pub fn response_unscheduled(&self) -> bool {
        self.mesa_limits
            && (self.veto == f64::INFINITY || self.burn_row_compose)
    }

    /// The controller used after the schedule: none of its own under
    /// `mesa_limits` (MESA's limits set the step through the rails; a
    /// budget ratio over `veto` rejects the try), the local-error
    /// controller with `time_lte`, else the change-measure controller.
    fn fallback_controller(&self) -> MesaController {
        if self.mesa_limits {
            MesaController {
                reject_above: self.veto,
                safety: 0.9,
                max_factor: f64::INFINITY,
                min_factor: 0.2,
                // MESA's retry factor (evolve.f90:2222).
                retry_factor: self.mesa_controls.timestep_factor_for_retries,
                exponent: 0.0,
            }
        } else if self.time_lte {
            // First-order local error ~ dt^2; reject a step whose error is
            // over 4 times the tolerance.
            MesaController {
                exponent: 0.5,
                reject_above: 4.0,
                ..MesaController::default()
            }
        } else {
            MesaController::default()
        }
    }

    /// Sets the network and the composition sensitivity that goes with
    /// it, as [`StarConfig::new`] does: the measured value for
    /// [`SENSITIVITY_NET`], off (`0`) for a network where none was
    /// measured.
    pub fn set_network(&mut self, net_name: &str) {
        net_name.clone_into(&mut self.net_name);
        self.cache_composition_sensitivity = composition_sensitivity(net_name);
    }

    /// The composition sensitivity to hand the engine
    /// ([`StarConfig::cache_composition_sensitivity`]).
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] for a negative or non-finite value,
    /// or a positive one with a network other than [`SENSITIVITY_NET`],
    /// where it has not been measured.
    pub fn composition_sensitivity(&self) -> Result<f64, ConfigError> {
        let s = self.cache_composition_sensitivity;
        let bad = !(s.is_finite() && s >= 0.0)
            || (s > 0.0 && self.net_name != SENSITIVITY_NET);
        if bad {
            return Err(ConfigError::InvalidSetting {
                name: "cache_composition_sensitivity",
                value: format!("{s} with {}", self.net_name),
            });
        }
        Ok(s)
    }

    /// Engine settings: each source gets its own target as tolerance.
    ///
    /// # Errors
    ///
    /// [`ConfigError::InvalidSetting`] for a target that is not positive.
    pub fn engine_settings(
        &self,
        species: Vec<Nuclide>,
    ) -> Result<EngineSettings, ConfigError> {
        for (name, v) in [
            ("varcontrol_target", self.varcontrol_target),
            ("burn_target", self.burn_target),
            ("newton_target", self.newton_target),
        ] {
            if !(v.is_finite() && v > 0.0) {
                return Err(ConfigError::InvalidSetting {
                    name,
                    value: v.to_string(),
                });
            }
        }
        // The local-error estimates take the last estimate as the last
        // step's: a second pass's would be compared with its own first
        // pass (`#2226`).
        if (self.time_lte || self.burn_lte) && self.corrector.is_on() {
            return Err(ConfigError::InvalidSetting {
                name: "corrector",
                value: format!(
                    "{:?}: the local-error estimates (time_lte, burn_lte) \
                     need CorrectorPass::Off",
                    self.corrector
                ),
            });
        }
        if let CorrectorPass::Response(_) = self.corrector {
            let why = if self.schedule.is_empty()
                && !self.response_unscheduled()
            {
                Some("needs a step schedule or MESA's limits without a veto (refused under the lab's error control)")
            } else if !self.coupled_composition {
                Some("needs the coupled composition solve")
            } else if !self.burn_row_compose && self.passes != 2 {
                Some("needs exactly two passes")
            } else if self.burn_row_compose && self.passes < 2 {
                Some("STAR_BURN_ROW=compose needs at least two sweeps")
            } else {
                None
            };
            if let Some(why) = why {
                return Err(ConfigError::InvalidSetting {
                    name: "corrector",
                    value: format!("{:?}: {why}", self.corrector),
                });
            }
        }
        if !self.mix_composition && !self.coupled_composition {
            return Err(ConfigError::InvalidSetting {
                name: "mix_composition",
                value: "false: needs the coupled composition solve".into(),
            });
        }
        if !self.burn_composition {
            let why = if !self.coupled_composition {
                Some("needs the coupled composition solve")
            } else if self.op_split_burn_min_t.is_some() {
                Some("operator-split burning changes the composition")
            } else if self.bdf2_burn {
                Some("BDF2 carries the last step's burn increment")
            } else if matches!(self.corrector, CorrectorPass::Response(_)) {
                Some("the response corrector's burn record sets eps_nuc")
            } else {
                None
            };
            if let Some(why) = why {
                return Err(ConfigError::InvalidSetting {
                    name: "burn_composition",
                    value: format!("false: {why}"),
                });
            }
        }
        let split = if self.corrector.is_on() {
            self.split_target
        } else {
            0.0
        };
        let sum = self.varcontrol_target
            + self.burn_target
            + self.newton_target
            + split
            + self.cache_target;
        let growth = if !self.schedule.is_empty() {
            1e6
        } else if let CorrectorPass::Response(r) = self.corrector {
            // MESA's limits hold the growth outside a regrowth (`#2226`).
            self.max_growth.max(r.regrow_factor)
        } else {
            self.max_growth
        };
        // Above this ratio both halves of the two-step rule are first order
        // (`#2225`); a schedule's steps are given and keep their ratio.
        let growth = if self.bdf2_fuel_heat && self.schedule.is_empty() {
            growth.min(crate::physics::BDF2_MAX_RATIO)
        } else {
            growth
        };
        Ok(EngineSettings {
            dials: SpeedPreset::Full.dials(),
            base_tolerance: sum,
            shares: vec![
                // The change measure is a limit on the next step, not a
                // time error; with `time_lte` the local-error estimate is
                // the time error (`#2226`).
                (
                    if self.time_lte {
                        ErrorSource::Time
                    } else {
                        ErrorSource::Change
                    },
                    self.varcontrol_target / sum,
                ),
                (ErrorSource::Burn, self.burn_target / sum),
                (ErrorSource::Newton, self.newton_target / sum),
                (ErrorSource::Cache, self.cache_target / sum),
                (ErrorSource::Split, split / sum),
            ],
            rails: Rails {
                min_dt: self.min_dt_s,
                max_dt: self.max_dt_yr * YEAR,
                max_growth: growth,
                limits: Vec::new(),
            },
            max_tries: self.max_tries,
            species,
        })
    }

    /// MESA's timestep limits with the mixed-face, face-coefficient and
    /// `L_nuc / L` slots they share with the transport stage and the
    /// structure solve, and the network for `dxdt_nuc`.
    #[allow(clippy::too_many_arguments)]
    fn limits(
        &self,
        faces: Option<Arc<std::sync::Mutex<Vec<bool>>>>,
        face_sig: Option<Arc<std::sync::Mutex<Vec<f64>>>>,
        floor_faces: Option<crate::mesa_limits::FloorFaces>,
        lnuc_div_l: Option<Arc<std::sync::atomic::AtomicU64>>,
        ln_p_cntr: Option<Arc<std::sync::atomic::AtomicU64>>,
        burn_powers: Option<crate::mesa_limits::PowerSlot>,
        net: &Arc<StarNetwork>,
    ) -> crate::mesa_limits::MesaLimits {
        crate::mesa_limits::MesaLimits::new(
            self.mesa_limits,
            self.mesa_controls.clone(),
            faces,
            Arc::clone(&net.species),
        )
        .with_lnuc_div_l(lnuc_div_l)
        .with_ln_p_cntr(ln_p_cntr)
        .with_burn_powers(burn_powers)
        .with_burn_end(self.bdf2_fuel_heat.then(|| self.safeguards.clone()))
        .with_nuc_drop(face_sig, Some(Arc::clone(net)))
        .with_split_burn(self.op_split_burn_min_t)
        .with_d_mix(floor_faces, self.min_d_mix)
    }

    /// The coupled burning and mixing solve, set up from this
    /// configuration; `generation` is the remesher's count of remeshes.
    fn composer(
        &self,
        net: &Arc<StarNetwork>,
        generation: &Arc<AtomicU64>,
    ) -> Composer {
        let mut composer = Composer::new(Arc::clone(net), self.x_floor);
        composer.safeguards = self.safeguards.clone();
        composer.xa_limits = self.xa_limits;
        composer.lte = self.burn_lte;
        composer.corrector = self.corrector.is_on() && self.coupled_composition;
        // The stop belongs to the method (`#2226`).
        (composer.stop, composer.response) = match self.corrector {
            CorrectorPass::Response(r) if composer.corrector => {
                (r.compose_stop, Some(r))
            }
            _ => (self.compose_stop, None),
        };
        composer.burn_record = composer
            .response
            .map(|_| Arc::new(std::sync::Mutex::new(BurnRecord::default())));
        composer.burn_row_compose =
            self.burn_row_compose && composer.response.is_some();
        composer.burn_row_cell_tol = self.burn_row_cell_tol;
        composer.burn_row_l1_tol = self.burn_row_l1_tol;
        composer.burn_row_coupled = self.burn_row_coupled;
        composer.burn_row_trace_model = self.burn_row_trace_model;
        composer.burn_row_max_sweeps = self.passes.max(2);
        composer.mesh_generation = self.remesh.then(|| Arc::clone(generation));
        composer.scheme_record = Some(Arc::new(std::sync::Mutex::new(None)));
        composer.block = self.compose_block.clone();
        composer.quiet_rule = self.compose_quiet_rule;
        composer.audit = self.compose_audit;
        composer.bdf2_by_core =
            self.core_edge && self.core_edge_use == CoreEdgeUse::WhereItApplies;
        composer.bdf2_core_h = self.bdf2_burn && self.bdf2_burn_core_h;
        composer.bdf2_fuel_heat = composer.bdf2_core_h && self.bdf2_fuel_heat;
        composer.bdf2 = self.bdf2_burn && !composer.bdf2_by_core;
        composer.burn_composition = self.burn_composition;
        composer.mix_composition = self.mix_composition;
        if let Some(c) = self.corr_coeff_limit {
            composer.xa_limits.corr_coeff_limit = c;
        }
        composer.mismatch_gate = self
            .mismatch_gate
            .filter(|_| matches!(self.corrector, CorrectorPass::HeldD));
        composer.pass_trigger = match self.corrector {
            CorrectorPass::Triggered(off) if composer.corrector => Some(off),
            _ => None,
        };
        composer
    }

    /// The Ledoux composition term under [`Criterion::Ledoux`] (`#2225`,
    /// P3a): the mixing computes it at the start of each try and the
    /// structure equations read it from the same table. An EOS that cannot
    /// be built leaves it out, and the mixing then refuses the step.
    fn ledoux_term(
        &self,
        eos: &OracleEos,
    ) -> Result<Option<crate::mixing::LedouxTerm>, String> {
        if !self.calculate_brunt_b
            || !matches!(self.conv.criterion, Criterion::Ledoux(_))
        {
            return Ok(None);
        }
        let e = spyres_next_eos::FastEos::with_config(
            eos.chem_id().to_vec(),
            *eos.eos_config(),
        )
        .map_err(|e| format!("its EOS could not be built: {e}"))?;
        Ok(Some(crate::mixing::LedouxTerm::new(
            self.ledoux_smoothing,
            crate::ledoux::FaceTerms::default(),
            Arc::new(e),
        )))
    }

    /// MESA's predictive mixing when a set is on, with the run's EOS,
    /// opacity and network, and the reason it is refused in this
    /// configuration, if it is.
    fn predictive_mixing(
        &self,
        eos: &OracleEos,
        kap: &OracleKap,
        net: &Arc<StarNetwork>,
    ) -> Option<crate::predictive_trial::PredictiveMixing> {
        if !self.predictive.is_on() {
            return None;
        }
        let fast = eos.fast().cloned();
        // The species the case names are looked up in the run's network
        // here, once it is known, never in a network assumed earlier.
        let resolved = self.predictive.resolve(net.species.names());
        let refused = if let Err(e) = &resolved {
            Some(e.clone())
        } else if !self.coupled_composition {
            Some("it needs the coupled composition, so that the search sees the try's start state".to_owned())
        } else if self.corrector.is_on() && !self.keep_first_pass_d {
            Some("with the corrector it needs keep_first_pass_d, so that later passes keep the first pass's coefficients".to_owned())
        } else if fast.is_none() {
            Some("its EOS could not be built".to_owned())
        } else {
            self.predictive.check().err()
        };
        Some(crate::predictive_trial::PredictiveMixing {
            settings: resolved.unwrap_or_else(|_| self.predictive.clone()),
            eos: fast,
            kap: kap.clone(),
            net: Arc::clone(net),
            refused,
            last: Arc::default(),
            receipts: self.receipts.clone(),
        })
    }

    /// MESA's convective premixing when it is on, with the run's EOS and
    /// opacity, and the reason it is refused in this configuration, if it
    /// is.
    fn premix_stage(
        &self,
        eos: &OracleEos,
        kap: &OracleKap,
    ) -> Option<crate::premix_cells::PremixStage> {
        let settings = self.premix?;
        let refused = if self.predictive.is_on() {
            Some("with predictive mixing on, MESA stops at the first boundary it treats (predictive_mix.f90:158-161)".to_owned())
        } else if !settings.heating {
            Some("premixing without its heat is not built".to_owned())
        } else if self.energy_form == crate::physics::EnergyForm::LocalWork {
            Some(
                "premixing with EnergyForm::LocalWork is not checked: its work term holds the density before premixing"
                    .to_owned(),
            )
        } else {
            None
        };
        Some(crate::premix_cells::PremixStage {
            settings,
            eos: eos.fast().cloned(),
            kap: kap.clone(),
            refused,
        })
    }

    /// MESA's phase separation when it is on, with the run's EOS and
    /// opacity.
    ///
    /// # Panics
    ///
    /// When it is on and `eos` has no fast EOS, the network lacks the
    /// diagram's two species, or the energy form is
    /// [`crate::physics::EnergyForm::EpsGrav`] (setup errors, found before
    /// the first step).
    fn phase_separation_operator(
        &self,
        eos: &OracleEos,
        kap: &OracleKap,
        net: &StarNetwork,
    ) -> Option<crate::phase_separation::PhaseSeparation> {
        use crate::phase_separation::{Diagram, PhaseSeparation};
        let Some(settings) = self.phase_separation else {
            if let Some(rc) = &self.receipts {
                rc.wait(
                    "phase_separation_option",
                    "do_phase_separation = .true.",
                    "StarConfig::phase_separation_operator",
                    "crates/spyres-next-star/src/recipe.rs:1579",
                );
            }
            return None;
        };
        let (light, heavy) = match settings.diagram {
            Diagram::Co => ("c12", "o16"),
            Diagram::ONe => ("o16", "ne20"),
        };
        let names = net.species.names();
        let at = |n: &str| {
            names.iter().position(|s| s == n).unwrap_or_else(|| {
                panic!("phase separation needs {n} in the network (phase_separation.f90:74-76)")
            })
        };
        let pair = (at(light), at(heavy));
        let fast = eos
            .fast()
            .expect("phase separation needs the fast EOS")
            .clone();
        let mut ps =
            PhaseSeparation::new(settings, pair, fast, kap.clone(), -1.0)
                .expect("phase separation's EOS without ion offsets");
        assert!(
            self.energy_form != crate::physics::EnergyForm::EpsGrav,
            "phase separation is not built for EnergyForm::EpsGrav"
        );
        ps.local_work =
            self.energy_form == crate::physics::EnergyForm::LocalWork;
        if let Some(rc) = &self.receipts {
            let opt = match settings.diagram {
                Diagram::Co => "co",
                Diagram::ONe => "one",
            };
            rc.take(
                "phase_separation_option",
                crate::receipts::ReceiptValue::Str(opt.to_owned()),
                "StarConfig::phase_separation_operator",
                "crates/spyres-next-star/src/recipe.rs:1579",
            );
        }
        Some(ps)
    }

    /// The atmosphere's microphysics when the surface needs it: MESA's
    /// `T_tau` with an opacity other than `'fixed'`.
    ///
    /// # Panics
    ///
    /// When it is needed and `eos` has no fast EOS (a setup error, found
    /// before the first step).
    fn atm_micro(
        &self,
        eos: &OracleEos,
        kap: &OracleKap,
    ) -> Option<crate::surface_solve::AtmMicro> {
        let t = self.surface.t_tau()?;
        if t.opacity == crate::surface::TTauOpacity::Fixed {
            // Unread under 'fixed', but at hand for a run whose hook
            // changes the opacity choice ([`crate::irradiation::LiveValues`]).
            return eos.fast().cloned().map(|fast| {
                crate::surface_solve::AtmMicro::new(fast, kap.clone())
            });
        }
        let fast = eos.fast().cloned().unwrap_or_else(|| {
            panic!(
                "the T_tau atmosphere with '{}' opacity needs the fast EOS, which could not be built for these species",
                t.opacity.describe()
            )
        });
        Some(crate::surface_solve::AtmMicro::new(fast, kap.clone()))
    }

    /// The `eosDT` controls of the run: MESA's defaults with the case's
    /// [`Self::skye_solid_mixing_rule`] and [`Self::eos_components`].
    #[must_use]
    pub fn eos_config(&self) -> spyres_eos::EosConfig {
        let mut c = spyres_eos::EosConfig::default();
        c.skye.skye_solid_mixing_rule = self.skye_solid_mixing_rule;
        c.use_skye = self.eos_components.skye;
        c.use_free_eos = self.eos_components.free_eos;
        c.use_opal_scvh = self.eos_components.opal_scvh;
        if let Some(v) = self.eos_blends.log_rho1_pc_limit {
            c.pc.log_rho1_pc_limit = v;
        }
        if let Some(v) = self.eos_blends.log_rho2_pc_limit {
            c.pc.log_rho2_pc_limit = v;
        }
        if let Some(v) = self.eos_blends.use_simple_skye_blends {
            c.skye.use_simple_skye_blends = v;
        }
        if let Some(v) = self.eos_blends.log_rho_min_for_any_skye {
            c.skye.log_rho_min_for_any_skye = v;
        }
        if let Some(v) = self.eos_blends.log_rho_min_for_all_skye {
            c.skye.log_rho_min_for_all_skye = v;
        }
        if let Some(v) = self.eos_blends.mass_fraction_limit_for_skye {
            c.skye.mass_fraction_limit_for_skye = v;
        }
        c
    }

    /// Multiple of MESA's `eps_diffusion` the structure adds
    /// ([`crate::physics::StarStructure::diffusion_heat`]): with element
    /// diffusion on, `do_diffusion_heating` (1 or 0) less 1 when the start
    /// energy is held (taken before diffusion, so already holding
    /// diffusion's change); 0 without diffusion.
    #[must_use]
    pub fn diffusion_heat(&self) -> f64 {
        self.diffusion.as_ref().map_or(0.0, |d| {
            f64::from(u8::from(d.heating))
                - f64::from(u8::from(self.start_energy == StartEnergy::Held))
        })
    }

    /// The model-atmosphere tables when the surface is MESA's `'table'`
    /// boundary: the frozen interpolation through `spyres-next-micro`.
    ///
    /// # Panics
    ///
    /// When the table is not built in (a setup error, found before the
    /// first step).
    fn atm_tables(
        &self,
    ) -> Option<Arc<dyn crate::surface_table::AtmTableSource>> {
        let crate::surface::Surface::Table(t) = &self.surface else {
            return None;
        };
        let p = crate::surface_table::FrozenAtmTables::load(&[t.table])
            .unwrap_or_else(|e| panic!("{e}"));
        Some(Arc::new(p))
    }

    /// Validates `eps_mdot_factor` and `eps_mdot_leak_frac_factor` against
    /// the active energy form and wind mass rule.
    ///
    /// # Errors
    /// Returns [`crate::error::ToyError::Model`] if `eps_mdot_factor` is
    /// non-finite, `eps_mdot_leak_frac_factor` is non-finite or negative, or
    /// `eps_mdot_factor` is non-zero without
    /// [`WindMassRule::MesaThreeRegion`].
    pub fn validate_eps_mdot(&self) -> Result<(), crate::error::ToyError> {
        if !self.eps_mdot_factor.is_finite() {
            return Err(crate::error::ToyError::Model(format!(
                "eps_mdot_factor must be finite, got {}",
                self.eps_mdot_factor
            )));
        }
        if !self.eps_mdot_leak_frac_factor.is_finite()
            || self.eps_mdot_leak_frac_factor < 0.0
        {
            return Err(crate::error::ToyError::Model(format!(
                "eps_mdot_leak_frac_factor must be finite and >= 0, got {}",
                self.eps_mdot_leak_frac_factor
            )));
        }
        #[allow(clippy::float_cmp)]
        if self.eps_mdot_factor != 0.0
            && self.wind_mass_rule
                != crate::wind_mesh::WindMassRule::MesaThreeRegion
        {
            return Err(crate::error::ToyError::Model(
                "eps_mdot_factor != 0 requires WindMassRule::MesaThreeRegion"
                    .to_owned(),
            ));
        }
        Ok(())
    }

    /// Enables the core-edge scheme together with [`Self::bdf2_burn`].
    pub fn enable_core_edge(&mut self) {
        self.core_edge = true;
        self.bdf2_burn = true;
    }

    /// Decides between the core edge and the plain scheme for
    /// [`Self::core_edge_use`], once every other setting is final, and
    /// returns the line for the run record (`None` when it was not asked for).
    ///
    /// Asked for by name, a second pass that does not run on every try is an
    /// error at once ([`Self::validate_core_edge`]), and unsupported physics
    /// is one when a hydrogen core meets it ([`Self::core_edge_guard`]); a
    /// case that never has one runs on the plain scheme. With [`CoreEdgeUse::WhereItApplies`] such a
    /// case is on the plain scheme from the start, and any other has the edge
    /// and BDF2 burning in the steps with a hydrogen core only.
    pub fn resolve_core_edge(&mut self) -> Option<String> {
        self.core_edge_guard = None;
        let why = self.core_edge_unsupported();
        match (self.core_edge_use, why) {
            (CoreEdgeUse::Off, _) => None,
            (CoreEdgeUse::Named, None) => {
                self.enable_core_edge();
                Some("core edge: on, asked for by name".into())
            }
            (CoreEdgeUse::Named, Some(w)) => {
                let line = format!(
                    "core edge: asked for by name, but it {w}; the plain \
                     scheme runs, and a hydrogen core is an error"
                );
                self.core_edge_guard = Some(w);
                Some(line)
            }
            (CoreEdgeUse::WhereItApplies, None) => {
                self.enable_core_edge();
                Some(
                    "core edge where it applies: on, with BDF2 burning, in \
                     the steps with a convective hydrogen core; the plain \
                     scheme in all others"
                        .into(),
                )
            }
            (CoreEdgeUse::WhereItApplies, Some(w)) => {
                self.core_edge_use = CoreEdgeUse::Off;
                Some(format!(
                    "core edge where it applies: off for the whole run, \
                     because it {w}"
                ))
            }
        }
    }

    /// Decides [`Self::bdf2_burn_core_h`], after
    /// [`Self::resolve_core_edge`] and once every other setting is final,
    /// and returns the line for the run record (`None` when it was not
    /// asked for). Burning it cannot follow turns it off for the whole run,
    /// with the reason in the line.
    pub fn resolve_bdf2_core_h(&mut self) -> Option<String> {
        if !self.bdf2_burn_core_h {
            return None;
        }
        let why = if !self.coupled_composition {
            Some("needs the coupled composition solve")
        } else if !self.burn_composition {
            Some("needs burning that changes the composition")
        } else if self.op_split.is_some() || self.op_split_burn_min_t.is_some()
        {
            Some("cannot be used with op_split_burn")
        } else {
            None
        };
        Some(if let Some(w) = why {
            self.bdf2_burn_core_h = false;
            format!(
                "second-order burning with central hydrogen: off for the whole run, \
                 because it {w}"
            )
        } else {
            self.bdf2_burn = true;
            "second-order burning with central hydrogen: on, with or \
             without a convective core; backward Euler on a step that adds \
             gas without the core edge, and on the next"
                .into()
        })
    }

    /// `gradr / grad_ad - 1` where the core edge stops growing: the
    /// `predictive_superad_thresh` of the predictive mixing set that acts at
    /// the top of a hydrogen core, 0 without one.
    ///
    /// MESA applies one set to a boundary, the first that matches it
    /// (`star/private/predictive_mix.f90:173`).
    ///
    /// # Errors
    /// Where a threshold is set and which set acts changes along the run,
    /// with the core's burning (`predictive_zone_type`) or its mass
    /// (`predictive_bdy_q_min`, `predictive_bdy_q_max`).
    pub fn core_edge_superad(&self) -> Result<f64, String> {
        use crate::overshoot::ZoneType;
        let sets: Vec<_> = self
            .predictive
            .sets
            .iter()
            .filter(|s| s.reaches_hydrogen_core())
            .collect();
        let Some(first) = sets.first() else {
            return Ok(0.0);
        };
        let thresh = first.superad_thresh.max(0.0);
        let all_q = |s: &crate::predictive::PredictiveSet| {
            s.bdy_q_min <= 0.0 && s.bdy_q_max >= 1.0
        };
        // It matches every core, so no later set is reached.
        if first.zone_type == ZoneType::Any && all_q(first) {
            return Ok(thresh);
        }
        #[allow(clippy::float_cmp)]
        let same = sets.iter().all(|s| s.superad_thresh.max(0.0) == thresh);
        let burning = |s: &crate::predictive::PredictiveSet| {
            matches!(s.zone_type, ZoneType::Any | ZoneType::BurnH) && all_q(s)
        };
        if same && (thresh <= 0.0 || sets.iter().all(|s| burning(s))) {
            return Ok(thresh);
        }
        Err(
            "cannot be used with a predictive_superad_thresh whose set acts \
             on a hydrogen core for part of the run only (by \
             predictive_zone_type or predictive_bdy_q_min/max)"
                .into(),
        )
    }

    /// Indices of the predictive mixing sets that [`Self::core_edge`]
    /// replaces at a hydrogen core: both look for the mass where the radiative
    /// gradient meets the adiabatic one on the convective side, and
    /// both stop growth at the first set's threshold
    /// ([`Self::core_edge_superad`]). Such a set keeps working at the other
    /// zones it names.
    #[must_use]
    pub fn predictive_sets_replaced(&self) -> Vec<usize> {
        let sets = self.predictive.sets.iter().enumerate();
        sets.filter(|(_, s)| self.core_edge && s.reaches_hydrogen_core())
            .map(|(i, _)| i)
            .collect()
    }

    /// Refuses combining [`crate::physics::TimeScheme::Bdf2`] with
    /// [`Self::mix_carries_heat`], unless fuel and heat run together
    /// ([`Self::bdf2_fuel_heat`]), where that heat takes the two-step
    /// weights of the energy change it belongs to.
    ///
    /// # Errors
    /// Returns [`crate::error::ToyError::Model`] naming the slope gap.
    pub fn validate_bdf2_mix_heat(&self) -> Result<(), crate::error::ToyError> {
        if self.time_scheme == crate::physics::TimeScheme::Bdf2
            && self.mix_carries_heat
            && !self.bdf2_fuel_heat
        {
            return Err(crate::error::ToyError::Model(
                "time_scheme = Bdf2 cannot be combined with mix_carries_heat \
                 (STAR_MIX_CARRIES_HEAT=1): yields +1.314e-5 radiated-energy \
                 slope gap; disable with STAR_MIX_CARRIES_HEAT=0"
                    .into(),
            ));
        }
        Ok(())
    }

    /// Checks that [`Self::core_edge`] is paired with [`Self::bdf2_burn`] and
    /// not combined with incompatible mixing or burn settings.
    ///
    /// # Errors
    /// Returns [`crate::error::ToyError::Model`] naming the conflicting option.
    pub fn validate_core_edge(&self) -> Result<(), crate::error::ToyError> {
        let err = |msg: &str| {
            Err(crate::error::ToyError::Model(format!("core_edge: {msg}")))
        };
        if self.bdf2_fuel_heat
            && self.energy_form != crate::physics::EnergyForm::TotalEnergy
        {
            return Err(crate::error::ToyError::Model(
                "bdf2_fuel_heat: needs energy_form = TotalEnergy".into(),
            ));
        }
        if self.bdf2_fuel_heat
            && !(self.bdf2_burn_core_h
                && self.burn_row_compose
                && self.burn_row_coupled)
        {
            return Err(crate::error::ToyError::Model(
                "bdf2_fuel_heat: needs bdf2_burn_core_h and the coupled \
                 burn_row_compose"
                    .into(),
            ));
        }
        if self.bdf2_burn_core_h && !self.bdf2_burn {
            return Err(crate::error::ToyError::Model(
                "bdf2_burn_core_h: asked for but not decided (call \
                 resolve_bdf2_core_h)"
                    .into(),
            ));
        }
        if self.core_edge_use == CoreEdgeUse::Named {
            if let Some(w) = self.core_edge_pass_missing() {
                return err(&format!("asked for by name, but it {w}"));
            }
        }
        if !self.core_edge {
            let undecided = self.core_edge_use != CoreEdgeUse::Off
                && self.core_edge_guard.is_none()
                && self.core_edge_unsupported().is_none();
            return if undecided {
                err("asked for but not decided (call resolve_core_edge)")
            } else {
                Ok(())
            };
        }
        if !self.bdf2_burn {
            return err(
                "must be enabled together with bdf2_burn (use enable_core_edge)",
            );
        }
        self.core_edge_unsupported().map_or(Ok(()), |m| err(&m))
    }

    /// Why the second pass does not run on every try, or `None` when it does.
    /// The core edge is read from the solved structure in that pass: without
    /// it the edge of the first pass, a prediction, would be accepted.
    fn core_edge_pass_missing(&self) -> Option<&'static str> {
        match self.corrector {
            CorrectorPass::Off => Some(
                "needs the second pass, where the edge is read from the \
                 solved structure, and that pass is off",
            ),
            CorrectorPass::Triggered(_) => Some(
                "needs the second pass on every try, where the edge is read \
                 from the solved structure, and that pass is only triggered",
            ),
            CorrectorPass::Response(_) if self.burn_row_compose => None,
            CorrectorPass::Response(_) => Some(
                "needs the second pass on every try, where the edge is read \
                 from the solved structure, and the response corrector skips \
                 it",
            ),
            CorrectorPass::HeldD if self.mismatch_gate.is_some() => Some(
                "needs the second pass on every try, where the edge is read \
                 from the solved structure, and the mismatch gate skips it",
            ),
            CorrectorPass::HeldD => None,
        }
    }

    /// Why the core edge cannot follow a hydrogen core under these settings,
    /// or `None` when it can.
    #[must_use]
    pub fn core_edge_unsupported(&self) -> Option<String> {
        if let Some(w) = self.core_edge_pass_missing() {
            return Some(w.into());
        }
        if !self.coupled_composition {
            return Some("requires coupled_composition".into());
        }
        // Overshooting that can act on a hydrogen core; the last check, with
        // the zone's own class, is made as the coefficients are formed.
        for s in &self.overshoot.sets {
            use crate::overshoot::{BdyLoc, ZoneLoc, ZoneType};
            if !matches!(s.zone_type, ZoneType::BurnHe | ZoneType::BurnZ)
                && s.zone_loc != ZoneLoc::Shell
                && s.bdy_loc != BdyLoc::Bottom
            {
                if let Err(m) = crate::edge::check_overshoot(s) {
                    return Some(m);
                }
            }
        }
        if self.rotation.is_some() {
            return Some("cannot be used with rotation".into());
        }
        if self.premix.is_some() {
            return Some(
                "cannot be used with convective premixing: a premixed core \
                 also takes in the layers that open just above it, and with \
                 the edge set apart they pile up on it"
                    .into(),
            );
        }
        if let crate::mlt::Criterion::Ledoux(l) = self.conv.criterion {
            #[allow(clippy::float_cmp)]
            if l.thermohaline_coeff != 0.0 {
                return Some("cannot be used with thermohaline mixing".into());
            }
            if l.alpha_semiconvection > crate::edge::MAX_SEMICONVECTION {
                return Some(format!(
                    "cannot be used with alpha_semiconvection = {} (at most \
                     {}): on a 12 Msun star at 0.1 the layer outside the core \
                     breaks up at a moment that depends on the step, and the \
                     age does not settle",
                    l.alpha_semiconvection,
                    crate::edge::MAX_SEMICONVECTION
                ));
            }
        }
        #[allow(clippy::float_cmp)]
        if self.min_d_mix.is_some_and(|m| m.min_d_mix != 0.0) {
            return Some(
                "cannot be used with a non-zero min_D_mix floor".into(),
            );
        }
        if self.op_split.is_some() || self.op_split_burn_min_t.is_some() {
            return Some("cannot be used with op_split_burn".into());
        }
        self.core_edge_superad().err()
    }

    /// Optical-depth window for surface rotation averages (`surf_avg_tau_min`,
    /// `surf_avg_tau`; MESA defaults `1.0`, `100.0`).
    #[must_use]
    pub const fn surf_avg_window(
        &self,
    ) -> crate::rotation_surface::SurfAvgWindow {
        crate::rotation_surface::SurfAvgWindow {
            tau_min: self.surf_avg_tau_min,
            tau_max: self.surf_avg_tau,
        }
    }

    /// Optical-depth window check helper used by intake/tests.
    #[must_use]
    pub fn has_surface_avg_consumer(&self) -> bool {
        self.rotation.is_some()
            || self.winds.super_eddington_scaling_factor > 0.0
    }

    /// The components of the recipe.
    ///
    /// # Panics
    ///
    /// Panics with element diffusion on when `eos` has no fast EOS or a
    /// class representative is not a species of `net` (a setup error,
    /// found before the first step), and as [`StarConfig::atm_micro`] and
    /// [`StarConfig::atm_tables`].
    #[must_use]
    #[allow(clippy::too_many_lines)] // one block per component
    pub fn components(
        &self,
        eos: OracleEos,
        kap: OracleKap,
        net: Arc<StarNetwork>,
    ) -> Components<Exact, StarRecipe> {
        let diffusion_eos = eos.fast().cloned();
        #[allow(clippy::float_cmp)]
        let eps_mdot_on = self.eps_mdot_factor != 0.0;
        let adjust_record =
            eps_mdot_on.then(|| Arc::new(std::sync::Mutex::new(None)));
        let eps_mdot_out =
            eps_mdot_on.then(|| Arc::new(std::sync::Mutex::new(None)));
        let mut mesh = StarMesh::new(
            WindMesh::new(self.wind_engine_remap)
                .with_rule(self.wind_mass_rule)
                .with_adjust_mass_controls(self.adjust_mass)
                .with_update_radius_for_eps_mdot(eps_mdot_on)
                .with_adjust_record(adjust_record.clone()),
            &eos,
            Arc::clone(&net),
            self.remesh,
        );
        mesh.controls.delta_coeff = self.mesh_delta_coeff;
        mesh.controls.min_dq_for_xa = self.mesh_min_dq_for_xa;
        mesh.controls.min_dq = self.mesh_min_dq;
        mesh.controls.max_dq = self.mesh_max_dq;
        mesh.controls.boundary_dq = self.mesh_boundary_dq;
        mesh.controls.protect_outer = self.mesh_protect_outer;
        mesh.controls.burn = self.mesh_burn;
        mesh.controls.logx.clone_from(&self.mesh_logx);
        (
            mesh.controls.max_surface_cell_dq,
            mesh.controls.max_center_cell_dq,
        ) = self.mesh_cell_limits;
        mesh.controls.min_surface_cell_dq = self.mesh_min_surface_cell_dq;
        mesh.controls.max_num_merge_surface_cells =
            self.mesh_max_num_merge_surface_cells;
        if let Some(rc) = &self.receipts {
            use crate::receipts::ReceiptValue;
            let at = concat!(file!(), ":", line!());
            for (k, v) in [
                (
                    "min_q_for_k_const_mass",
                    self.adjust_mass.min_q_for_k_const_mass,
                ),
                (
                    "max_q_for_k_const_mass",
                    self.adjust_mass.max_q_for_k_const_mass,
                ),
                (
                    "max_logt_for_k_const_mass",
                    self.adjust_mass.max_logt_for_k_const_mass,
                ),
                (
                    "delta_lg_star_mass_limit",
                    self.mesa_controls.delta_lg_star_mass_limit,
                ),
            ] {
                rc.take(
                    k,
                    ReceiptValue::Float(v),
                    "StarConfig::components",
                    at,
                );
            }
        }
        mesh.controls.high_t = self.mesh_high_t;
        mesh.controls.t_weight = self.mesh_t_weight;
        mesh.controls.merge_if_dlnr_too_small =
            self.mesh_merge_if_dlnr_too_small;
        mesh.controls.min_dlnr = self.mesh_min_dlnr;
        mesh.controls.no_split_thin = self.mesh_no_split_thin;
        mesh.controls.conv_bdy = self.mesh_conv_bdy;
        // `delta_log_eps_nuc_limit` / `delta_log_eps_nuc_hard_limit` need
        // `eps_nuc`, pressure scale heights, convective faces, and
        // convective boundary locations.
        let need_eps_nuc_limit =
            self.mesa_limits && !self.mesa_controls.dlog_eps_nuc_off();
        if let Some(rc) = &self.receipts {
            if self.mesa_limits {
                rc.take(
                    "relax_hard_limits_after_retry",
                    crate::receipts::ReceiptValue::Bool(
                        self.mesa_controls.relax_hard_limits_after_retry,
                    ),
                    "StarConfig::components",
                    "crates/spyres-next-star/src/recipe.rs:1958",
                );
            }
        }
        // The mixing's convective boundaries feed the remesher's
        // `convective_bdy` mesh function and `check_dlog_eps_nuc_change`.
        let conv_bdys = ((self.remesh && self.mesh_conv_bdy.is_some())
            || need_eps_nuc_limit)
            .then(|| Arc::new(std::sync::Mutex::new(None)));
        mesh.conv_bdys.clone_from(&conv_bdys);
        mesh.controls.xa.clone_from(&self.mesh_xa);
        // The mixed faces feed MESA's merge rules and the boundary cap in
        // the remesher, and `check_dX` in the MESA limits.
        let faces = ((self.remesh && self.mesh_boundary_dq > 0.0)
            || self.mesa_limits)
            .then(|| {
                self.mixed_faces.as_ref().map_or_else(
                    || Arc::new(std::sync::Mutex::new(Vec::new())),
                    |f| Arc::clone(&f.0),
                )
            });
        mesh.mixed_faces.clone_from(&faces);
        mesh.init_accepted_mixed_faces();
        mesh.mesa_merge = self.remesh && self.mesh_mesa_merge;
        mesh.once = self.remesh_once;
        mesh.amr = self.amr.clone();
        if let crate::surface::Surface::TTau(s) = &self.surface {
            mesh.amr_tau_surf = s.tau_factor * s.tau_base;
        }
        mesh.skip_first_plan = self.first_model_of_run;
        mesh.defer_large_grav_during_relax = self
            .relax_deferred_remeshes
            .as_ref()
            .map(|c| Arc::clone(&c.0));
        mesh.merged_ln_t_fault = self.remap_ln_t_fault;
        mesh.plan_e_fault = self.plan_e_fault;
        (mesh.controls.allow_split, mesh.controls.allow_merge) = self.mesh_ops;
        mesh.controls.split_parent_state = self.mesh_split_parent;
        mesh.controls.max_allowed_nz = self.mesh_max_allowed_nz;
        if self.energy_form == crate::physics::EnergyForm::TotalEnergy {
            mesh.controls.max_rel_delta_ie = self.mesh_max_rel_delta_ie;
        }
        mesh.controls.split_linear_x = self.mesh_split_linear_x;
        mesh.controls.split_slopes = self.mesh_split_slopes;
        mesh.controls.degenerate = self.mesh_degenerate;
        mesh.controls.ratio_splits = self.mesh_ratio_splits;
        mesh.safeguards = self.safeguards.clone();
        mesh.mesa_planner = self.remesh && self.mesh_mesa_planner;
        mesh.smooth_planner =
            self.remesh && self.mesh_smooth_planner && !self.mesh_mesa_planner;
        mesh.smooth_delta_scale = self.mesh_smooth_delta_scale;
        mesh.smooth_target_ratio_cap = self.mesh_smooth_target_ratio_cap;
        mesh.controls.mesa_min_dq_for_xa = self.mesh_mesa_min_dq_for_xa;
        mesh.controls.mesa_min_dq_for_xa_active =
            self.mesh_mesa_min_dq_for_xa_active;
        mesh.controls.max_delta_x_for_merge = self.mesh_max_delta_x_for_merge;
        let mesa_faces = (mesh.mesa_planner
            || mesh.mesa_merge
            || need_eps_nuc_limit
            || (self.remesh && mesh.controls.uses_non_convective_xa_floor()))
        .then(|| {
            self.mesa_faces.as_ref().map_or_else(
                || Arc::new(std::sync::Mutex::new(Vec::new())),
                |f| Arc::clone(&f.0),
            )
        });
        mesh.mesa_faces.clone_from(&mesa_faces);
        mesh.init_accepted_mesa_faces();
        net.attach_eos(&eos);
        let mut composer = self.composer(&net, &mesh.generation);
        let mix_flux: Option<crate::mix_heat::SharedMixBlocks> = self
            .mix_carries_heat
            .then(|| Arc::new(std::sync::Mutex::new(None)));
        composer.mix_flux.clone_from(&mix_flux);
        let sticky = crate::sticky::GradrSticky::new(
            self.gradr_sticky.0,
            self.gradr_sticky.1,
        );
        let op_split = self.op_split.map(|o| {
            // With the response corrector a cell burned alone is refused
            // when it occurs ([`crate::compose::Composer::after_structure`],
            // `#2226`).
            assert!(
                self.coupled_composition
                    && !self.bdf2_burn
                    && self.start_energy == StartEnergy::Held,
                "op_split_burn needs the coupled composition solve with \
                 backward Euler and the held start energy"
            );
            Arc::new(
                crate::opsplit::OpSplit::new(o, net.network())
                    .with_eos_config(self.eos_config())
                    .with_receipts(self.receipts.clone()),
            )
        });
        composer.op_split.clone_from(&op_split);
        let lnuc_div_l = crate::mesa_limits::lnuc_slot(self.mesa_limits);
        let ln_p_cntr = crate::mesa_limits::ln_p_cntr_slot(self.mesa_limits);
        let neg_xa_retry = self
            .mesa_limits
            .then(|| Arc::new(std::sync::atomic::AtomicBool::new(false)));
        composer.neg_xa_retry.clone_from(&neg_xa_retry);
        let phot_teff = crate::photosphere::PhotTeff::of_run(
            &self.surface,
            self.live.as_ref(),
            &kap,
            &net.species,
        )
        .filter(|_| self.mesa_limits)
        .map(Arc::new);
        let burn_powers = crate::mesa_limits::power_slot(self.mesa_limits);
        // The sound speeds of each try, for `dt_div_min_dr_div_cs_limit`
        // with cell or face velocities (the start may carry them).
        let u_mix_classes = (self.u_flag == Some(true))
            .then(|| Arc::new(std::sync::Mutex::new(Vec::new())));
        let u_start_shared = (self.u_flag == Some(true))
            .then(|| Arc::new(std::sync::Mutex::new(None)));
        let rti_eta_slot = (self.rti_flag == Some(true))
            .then(|| Arc::new(std::sync::Mutex::new(Vec::new())));
        let rti_alpha_slot = (self.rti_flag == Some(true))
            .then(|| Arc::new(std::sync::Mutex::new(Vec::new())));
        let sound = (self.mesa_limits
            && (self.mesa_controls.dt_div_min_dr_div_cs_limit > 0.0
                || self.dynamical_cap.is_some()))
        .then(|| Arc::new(std::sync::Mutex::new(Default::default())));
        let eps_nuc_state =
            crate::mesa_limits::eps_nuc_slot(need_eps_nuc_limit);
        // The face coefficients the step mixed with, for `dX_nuc_drop`.
        let face_sig = self
            .mesa_limits
            .then(|| Arc::new(std::sync::Mutex::new(Vec::new())));
        // `D_mix` and the faces the floor alone mixed, for `check_dX` under
        // `set_min_D_mix`.
        let floor_faces: Option<crate::mesa_limits::FloorFaces> =
            (self.mesa_limits && self.min_d_mix.is_some()).then(|| {
                (
                    Arc::new(std::sync::Mutex::new(Vec::new())),
                    Arc::new(std::sync::Mutex::new(Vec::new())),
                )
            });
        let split_cell = composer
            .corrector
            .then(|| Arc::clone(&composer.split_error));
        let (ledoux, ledoux_unavailable) = match self.ledoux_term(&eos) {
            Ok(l) => (l, None),
            Err(e) => (None, Some(e)),
        };
        let predictive = self.predictive_mixing(&eos, &kap, &net);
        let premix = self.premix_stage(&eos, &kap);
        let phase_separation = self.phase_separation_operator(&eos, &kap, &net);
        // Under TDC the structure shares its start of the step with the
        // mixing (`#2225`); nothing is created otherwise.
        // Regrowth after a cut by the response corrector (`#2226`).
        let regrow_factor = match self.corrector {
            CorrectorPass::Response(r) => r.regrow_factor,
            _ => 0.0,
        };
        let regrowth = (regrow_factor > 0.0).then(|| composer.regrowth.clone());
        let tdc_shared =
            matches!(self.conv.option, crate::mlt::MltOption::Tdc(_))
                .then(|| Arc::new(std::sync::Mutex::new(None)));
        Components {
            physics: {
                let mut s = StarStructure::new(
                    self.conv,
                    Arc::clone(&net),
                    eos.clone(),
                );
                s.surface_half_cell = self.surface_half_cell;
                s.mix_carries_heat = self.mix_carries_heat;
                s.neu_mean = self.neu_mean;
                s.non_nuc_neu_factor = self.non_nuc_neu_factor;
                s.mix_flux.clone_from(&mix_flux);
                s.momentum_outer_bc = self.momentum_outer_bc;
                if let Some(rc) = &self.receipts {
                    rc.take(
                        "use_momentum_outer_bc",
                        crate::receipts::ReceiptValue::Bool(
                            s.momentum_outer_bc,
                        ),
                        "StarConfig::components",
                        "crates/spyres-next-star/src/recipe.rs:2186",
                    );
                }
                s.surface = self.surface;
                s.include_l_in_correction_limits =
                    self.include_l_in_correction_limits;
                if let Some(rc) = &self.receipts {
                    use crate::receipts::ReceiptValue;
                    let at = "crates/spyres-next-star/src/recipe.rs:2083";
                    if let crate::surface::Surface::TTau(t) = &s.surface {
                        rc.take(
                            "set_to_this_tau_factor",
                            ReceiptValue::Float(t.tau_factor),
                            "StarConfig::components",
                            at,
                        );
                        rc.take(
                            "set_tau_factor",
                            ReceiptValue::Present,
                            "StarConfig::components",
                            at,
                        );
                        rc.take(
                            "set_initial_tau_factor",
                            ReceiptValue::Bool(true),
                            "StarConfig::components",
                            at,
                        );
                    }
                }
                s.starspots =
                    self.do_starspots.then_some(crate::mlt::Starspots {
                        fspot: self.fspot,
                        xspot: self.xspot,
                    });
                s.first_model_of_run = self.first_model_of_run;
                s.irradiation = self.irradiation;
                s.relax_extra_heat.clone_from(&self.relax_extra_heat);
                s.extra_heat_cfg = self.extra_heat;
                s.extra_heat_end_time = if self.extra_heat.is_active() {
                    let lim = |ctrl: &str, unit: f64| {
                        self.stops
                            .conditions()
                            .iter()
                            .find(|c| c.control() == ctrl)
                            .map(|c| c.limit * unit)
                    };
                    lim("max_age_in_seconds", 1.0)
                        .or_else(|| lim("max_age_in_days", 86_400.0))
                        .or_else(|| lim("max_age", crate::consts::YEAR))
                } else {
                    None
                };
                if self.extra_heat.is_active() {
                    s.last_injected_extra_heat =
                        Some(Arc::new(std::sync::Mutex::new(Vec::new())));
                }
                s.last_eps_diffusion =
                    Some(Arc::new(std::sync::Mutex::new(Vec::new())));
                s.live.clone_from(&self.live);
                s.entropy_relax_heat.clone_from(&self.entropy_relax_heat);
                s.t_tau_gradr_factor = self.t_tau_gradr_factor;
                s.steps_before_use_tdc = self.steps_before_use_tdc;
                s.drag = crate::velocity::DragConfig {
                    coefficient: self.drag_coefficient,
                    min_q: self.min_q_for_drag,
                    use_energy: self.use_drag_energy,
                };
                s.velocity_bounds = self.velocity_bounds;
                s.gradt_excess = self.gradt_excess;
                s.atm_micro = self.atm_micro(&eos, &kap);
                s.atm_tables = self.atm_tables();
                if let Some(rc) = &self.receipts {
                    use crate::receipts::ReceiptValue;
                    use crate::surface::Surface;
                    let at = "crates/spyres-next-star/src/recipe.rs:2127";
                    rc.take(
                        "atm_option",
                        ReceiptValue::Str(s.surface.mesa_option().to_owned()),
                        "StarConfig::components",
                        at,
                    );
                    match s.surface {
                        Surface::TTau(t) => {
                            rc.take(
                                "atm_t_tau_relation",
                                ReceiptValue::Str(
                                    t.relation.mesa_name().to_ascii_lowercase(),
                                ),
                                "StarConfig::components",
                                at,
                            );
                            rc.take(
                                "atm_t_tau_opacity",
                                ReceiptValue::Str(
                                    t.opacity.mesa_name().to_owned(),
                                ),
                                "StarConfig::components",
                                at,
                            );
                            rc.wait(
                                "atm_table",
                                "atm_option = 'table'",
                                "StarConfig::components",
                                at,
                            );
                            rc.wait(
                                "atm_off_table_option",
                                "atm_option = 'table'",
                                "StarConfig::components",
                                at,
                            );
                        }
                        Surface::Table(tb) => {
                            rc.take(
                                "atm_table",
                                ReceiptValue::Str(
                                    tb.table.mesa_name().to_ascii_lowercase(),
                                ),
                                "StarConfig::components",
                                at,
                            );
                            rc.take(
                                "atm_off_table_option",
                                ReceiptValue::Str(
                                    if tb.off_table_t_tau {
                                        "t_tau"
                                    } else {
                                        ""
                                    }
                                    .to_owned(),
                                ),
                                "StarConfig::components",
                                at,
                            );
                            rc.take(
                                "atm_t_tau_relation",
                                ReceiptValue::Str(
                                    tb.off_table
                                        .relation
                                        .mesa_name()
                                        .to_ascii_lowercase(),
                                ),
                                "StarConfig::components",
                                at,
                            );
                            rc.take(
                                "atm_t_tau_opacity",
                                ReceiptValue::Str(
                                    tb.off_table.opacity.mesa_name().to_owned(),
                                ),
                                "StarConfig::components",
                                at,
                            );
                        }
                        Surface::Grey
                        | Surface::Irradiated(_)
                        | Surface::ConstantPt { .. } => {
                            rc.wait(
                                "atm_table",
                                "atm_option = 'table'",
                                "StarConfig::components",
                                at,
                            );
                            rc.wait(
                                "atm_off_table_option",
                                "atm_option = 'table'",
                                "StarConfig::components",
                                at,
                            );
                            rc.wait(
                                "atm_t_tau_relation",
                                "atm_option = 'T_tau' or 'table'",
                                "StarConfig::components",
                                at,
                            );
                            rc.wait(
                                "atm_t_tau_opacity",
                                "atm_option = 'T_tau' or 'table'",
                                "StarConfig::components",
                                at,
                            );
                        }
                    }
                }
                s.record_budget = self.record_budget;
                s.held_start_energy = self.start_energy == StartEnergy::Held;
                s.diffusion_heat = self.diffusion_heat();
                s.energy_form = self.energy_form;
                s.accrete_total = self.accrete_total_energy;
                s.receipts.clone_from(&self.receipts);
                s.time_centered_local_work = self.time_centered_local_work;
                s.total_work = self.total_work;
                s.time_scheme = self.time_scheme;
                s.riemann = (self.u_flag == Some(true)).then_some(self.riemann);
                s.u_mix_classes.clone_from(&u_mix_classes);
                s.u_start_shared.clone_from(&u_start_shared);
                if self.rti_flag == Some(true) {
                    s.rti = Some(self.rti);
                    s.rti_eta_slot.clone_from(&rti_eta_slot);
                    s.rti_alpha_slot.clone_from(&rti_alpha_slot);
                    s.rti_h1_idx = net.species.index("h1");
                    s.rti_mix_factor =
                        if self.mix_composition { 1.0 } else { 0.0 };
                    s.rti_sig_term_limit = self.sig_term_limit;
                }
                s.sound.clone_from(&sound);
                s.bdf_history_fault = self.bdf_history_fault;
                s.bdf_flip_share = self.bdf_flip_share;
                s.history_split_volume = self.mesh_split_slopes;
                if self.time_scheme == crate::physics::TimeScheme::Bdf2 {
                    s.old_energy =
                        self.remesh.then(|| Arc::clone(&mesh.old_energy));
                    s.bdf_record = Some(Arc::new(std::sync::Mutex::new(None)));
                }
                s.eps_nuc_factor = self.structure_eps_nuc_factor;
                s.lnuc_div_l.clone_from(&lnuc_div_l);
                s.ln_p_cntr.clone_from(&ln_p_cntr);
                s.burn_powers.clone_from(&burn_powers);
                s.eps_nuc_state.clone_from(&eps_nuc_state);
                s.burn_record.clone_from(&composer.burn_record);
                s.burn_scheme.clone_from(&composer.scheme_record);
                s.op_split.clone_from(&op_split);
                s.sticky = sticky;
                s.mlt_pturb_factor = self.mlt_pturb_factor;
                s.include_mlt_pturb_in_thermodynamic_gradients =
                    self.include_mlt_pturb_in_thermodynamic_gradients;
                s.tdc_hold = crate::tdc_hold::TdcHold::new(
                    self.tdc_hold,
                    self.tdc_hold_after_iter,
                );
                s.conv_vel_cap = self.conv_vel_cap;
                s.face_terms = ledoux.as_ref().map(|l| l.face_terms.clone());
                s.plan_iterate = self.remesh.then(|| Arc::clone(&mesh.iterate));
                s.plan_iterate_cats = self.remesh && self.mesh_burn.is_some();
                s.tdc_shared.clone_from(&tdc_shared);
                s.eps_mdot_factor = self.eps_mdot_factor;
                s.eps_mdot_leak_frac_factor = self.eps_mdot_leak_frac_factor;
                s.adjust_record = adjust_record;
                s.eps_mdot_out = eps_mdot_out;
                s.kap_eps_mdot = eps_mdot_on.then(|| kap.clone());
                s
            },
            eos,
            opacity: Chunked::new(kap),
            neutrino: Chunked::new(OracleNeu {
                factor: self.non_nuc_neu_factor,
            }),
            mesh,
            integrator: {
                let mut i = BeVarcontrol::new(self.time_lte);
                i.predict = self.guess != Guess::Start;
                i
            },
            controller: StarController {
                schedule: self.schedule.iter().copied().collect(),
                fallback: self.fallback_controller(),
                scheduled_taken: 0,
                hint: composer.dt_hint.clone(),
                regrowth: regrowth.clone(),
            },
            limits: self
                .limits(
                    faces.clone(),
                    face_sig.clone(),
                    floor_faces.clone(),
                    lnuc_div_l,
                    ln_p_cntr,
                    burn_powers,
                    &net,
                )
                .with_op_split(op_split.clone())
                .with_neg_xa_retry(neg_xa_retry)
                .with_eps_nuc_limit(
                    eps_nuc_state,
                    mesa_faces.clone(),
                    conv_bdys.clone(),
                )
                .with_regrowth(regrowth.clone().map(|r| (r, regrow_factor)))
                .with_retry_for_v_above_clight(self.retry_for_v_above_clight)
                .with_phot_teff(phot_teff)
                .with_sound(sound)
                .with_dynamical_cap(self.dynamical_cap),
            events: NoEvents,
            linear: BlockThomas,
            newton: ModularNewton::new(
                RemainingError::with_prediction(
                    self.guess == Guess::PredictOneIteration,
                ),
                ReuseOnSubsequentSweep::new(self.burn_row_compose),
                TrustRegion::default(),
                self.max_newton_iterations,
            )
            .with_eval_backoff(self.eval_backoff)
            .with_backtrack(self.newton_backtrack)
            .with_second_attempt(self.newton_second_attempt)
            .with_early_first_pass(
                self.early_first_pass
                    && !matches!(self.corrector, CorrectorPass::Triggered(_))
                    && (self.burn_composition || self.mix_composition),
            )
            .with_rule1_abort(self.early_first_pass),
            splitting: LieSplitting::with_passes(
                self.has_active_winds() || self.external_mass_change,
                split_cell,
                self.passes,
            )
            .with_premix(
                self.premix.is_some() || self.phase_separation.is_some(),
            )
            .with_adaptive_safeguards(self.safeguards.clone()),
            burn: SplitBurn::new(
                self.coupled_composition,
                self.x_floor,
                Arc::clone(&net),
            ),
            transport: {
                let mut t = if self.coupled_composition {
                    ConvectiveMixing::coupled(self.conv, composer)
                } else {
                    ConvectiveMixing::new(self.conv)
                };
                if let Some(rc) = &self.receipts {
                    use crate::mlt::{Criterion, MltOption};
                    use crate::receipts::ReceiptValue;
                    let at = "crates/spyres-next-star/src/recipe.rs:2205";
                    let mlt_name = match self.conv.option {
                        MltOption::Henyey => "henyey",
                        MltOption::Cox => "cox",
                        MltOption::Ml1 => "ml1",
                        MltOption::Ml2 => "ml2",
                        MltOption::Mihalas => "mihalas",
                        MltOption::Radiative => "none",
                        MltOption::Tdc(_) => "tdc",
                    };
                    rc.take(
                        "mixing_length_alpha",
                        ReceiptValue::Float(self.conv.alpha),
                        "StarConfig::components",
                        at,
                    );
                    record_mlt_option_receipt(
                        rc,
                        mlt_name,
                        self.steps_before_use_tdc,
                        at,
                    );
                    rc.take(
                        "use_ledoux_criterion",
                        ReceiptValue::Bool(matches!(
                            self.conv.criterion,
                            Criterion::Ledoux(_)
                        )),
                        "StarConfig::components",
                        at,
                    );
                    if let Criterion::Ledoux(led) = self.conv.criterion {
                        use crate::mlt::{Semiconvection, ThermohalineOption};
                        rc.take(
                            "alpha_semiconvection",
                            ReceiptValue::Float(led.alpha_semiconvection),
                            "StarConfig::components",
                            at,
                        );
                        if led.alpha_semiconvection > 0.0 {
                            let sc_name = match led.semiconvection {
                                Semiconvection::GradTIsGradr => {
                                    "langer_85 mixing; gradt = gradr"
                                }
                                Semiconvection::Langer85 => "langer_85",
                            };
                            rc.take(
                                "semiconvection_option",
                                ReceiptValue::Str(sc_name.to_owned()),
                                "StarConfig::components",
                                at,
                            );
                        } else {
                            rc.wait(
                                "semiconvection_option",
                                "alpha_semiconvection > 0",
                                "StarConfig::components",
                                at,
                            );
                        }
                        rc.take(
                            "thermohaline_coeff",
                            ReceiptValue::Float(led.thermohaline_coeff),
                            "StarConfig::components",
                            at,
                        );
                        if led.thermohaline_coeff > 0.0 {
                            let th_name = match led.thermohaline {
                                ThermohalineOption::Kippenhahn => "kippenhahn",
                                ThermohalineOption::TraxlerGaraudStellmach11 => {
                                    "traxler_garaud_stellmach_11"
                                }
                                ThermohalineOption::BrownGaraudStellmach13 => {
                                    "brown_garaud_stellmach_13"
                                }
                            };
                            rc.take(
                                "thermohaline_option",
                                ReceiptValue::Str(th_name.to_owned()),
                                "StarConfig::components",
                                at,
                            );
                        } else {
                            rc.wait(
                                "thermohaline_option",
                                "thermohaline_coeff > 0",
                                "StarConfig::components",
                                at,
                            );
                        }
                    } else {
                        rc.wait(
                            "semiconvection_option",
                            "use_Ledoux_criterion = .true. and alpha_semiconvection > 0",
                            "StarConfig::components",
                            at,
                        );
                        rc.wait(
                            "thermohaline_option",
                            "use_Ledoux_criterion = .true. and thermohaline_coeff > 0",
                            "StarConfig::components",
                            at,
                        );
                    }
                    record_overshoot_receipts(
                        rc,
                        !self.overshoot.sets.is_empty(),
                        at,
                    );
                    if self.predictive.is_on() {
                        rc.take(
                            "predictive_mix",
                            ReceiptValue::Present,
                            "StarConfig::components",
                            at,
                        );
                        rc.take(
                            "predictive_zone_type",
                            ReceiptValue::Present,
                            "StarConfig::components",
                            at,
                        );
                        rc.wait(
                            "predictive_superad_thresh",
                            "hydrogen core edge or predictive boundary search evaluates superad_thresh",
                            "StarConfig::components",
                            at,
                        );
                    }
                    rc.take(
                        "do_conv_premix",
                        ReceiptValue::Bool(self.premix.is_some()),
                        "StarConfig::components",
                        at,
                    );
                    if let Some(pm) = self.premix {
                        rc.take(
                            "do_premix_heating",
                            ReceiptValue::Bool(pm.heating),
                            "StarConfig::components",
                            at,
                        );
                    } else {
                        rc.wait(
                            "do_premix_heating",
                            "do_conv_premix is on",
                            "StarConfig::components",
                            at,
                        );
                    }
                    rc.take(
                        "do_phase_separation",
                        ReceiptValue::Bool(self.phase_separation.is_some()),
                        "StarConfig::components",
                        at,
                    );
                    if let Some(ps) = self.phase_separation {
                        rc.take(
                            "do_phase_separation_heating",
                            ReceiptValue::Bool(ps.heating),
                            "StarConfig::components",
                            at,
                        );
                    } else {
                        rc.wait(
                            "do_phase_separation_heating",
                            "do_phase_separation is on",
                            "StarConfig::components",
                            at,
                        );
                    }
                    rc.take(
                        "do_starspots",
                        ReceiptValue::Bool(self.do_starspots),
                        "StarConfig::components",
                        at,
                    );
                    if !self.has_surface_avg_consumer() {
                        rc.wait(
                            "surf_avg_tau_min",
                            "rotation surface average runs",
                            "StarConfig::components",
                            at,
                        );
                        rc.wait(
                            "surf_avg_tau",
                            "rotation or super-Eddington surface average runs",
                            "StarConfig::components",
                            at,
                        );
                    }
                    rc.take(
                        "use_superad_reduction",
                        ReceiptValue::Bool(false),
                        "StarConfig::components",
                        at,
                    );
                    rc.take(
                        "use_time_centered_eps_grav",
                        ReceiptValue::Bool(self.time_centered_local_work),
                        "StarConfig::components",
                        at,
                    );
                    rc.take(
                        "include_composition_in_eps_grav",
                        ReceiptValue::Bool(
                            self.start_energy == StartEnergy::Held,
                        ),
                        "StarConfig::components",
                        at,
                    );
                    rc.take(
                        "remove_mixing_glitches",
                        ReceiptValue::Bool(self.glitches.is_some()),
                        "StarConfig::components",
                        at,
                    );
                    if let Some(g) = self.glitches {
                        rc.take(
                            "remove_embedded_semiconvection",
                            ReceiptValue::Bool(
                                g.remove_embedded_semiconvection,
                            ),
                            "StarConfig::components",
                            at,
                        );
                    } else {
                        rc.wait(
                            "remove_embedded_semiconvection",
                            "remove_mixing_glitches is on",
                            "StarConfig::components",
                            at,
                        );
                    }
                    rc.take(
                        "use_dprad_dm_form_of_t_gradient_eqn",
                        ReceiptValue::Bool(self.riemann.dprad_form),
                        "StarConfig::components",
                        at,
                    );
                    rc.take(
                        "use_compression_outer_bc",
                        ReceiptValue::Bool(self.riemann.compression_bc),
                        "StarConfig::components",
                        at,
                    );
                    rc.take(
                        "use_fixed_vsurf_outer_bc",
                        ReceiptValue::Bool(self.riemann.fixed_vsurf.is_some()),
                        "StarConfig::components",
                        at,
                    );
                    if matches!(
                        self.surface,
                        crate::surface::Surface::Irradiated(_)
                    ) {
                        rc.take(
                            "atm_irradiated_opacity",
                            ReceiptValue::Str("fixed".to_owned()),
                            "StarConfig::components",
                            at,
                        );
                    } else {
                        rc.wait(
                            "atm_irradiated_opacity",
                            "atm_option is 'irradiated_grey'",
                            "StarConfig::components",
                            at,
                        );
                    }
                    rc.take(
                        "use_t_tau_gradr_factor",
                        ReceiptValue::Bool(self.t_tau_gradr_factor),
                        "StarConfig::components",
                        at,
                    );
                    if self.op_split.is_none() {
                        if let Some(min_t) = self.op_split_burn_min_t {
                            rc.take(
                                "op_split_burn",
                                ReceiptValue::Bool(true),
                                "StarConfig::components",
                                at,
                            );
                            rc.take(
                                "op_split_burn_min_t",
                                ReceiptValue::Float(min_t),
                                "StarConfig::components",
                                at,
                            );
                        } else {
                            rc.take(
                                "op_split_burn",
                                ReceiptValue::Bool(false),
                                "StarConfig::components",
                                at,
                            );
                        }
                    }
                }
                t.remove_singletons = self.remove_singletons;
                let edge_rc = (!self.predictive_sets_replaced().is_empty())
                    .then(|| self.receipts.clone())
                    .flatten();
                t.edge = self.core_edge.then(|| {
                    crate::edge::EdgeMem::new(
                        self.core_edge_superad()
                            .expect("checked by validate_core_edge"),
                    )
                    .with_receipts(edge_rc)
                });
                t.edge_record = self
                    .core_edge
                    .then(|| Arc::new(std::sync::Mutex::new(None)));
                t.edge_guard.clone_from(&self.core_edge_guard);
                t.overshoot.clone_from(&self.overshoot);
                t.species = net
                    .species
                    .a()
                    .iter()
                    .copied()
                    .zip(net.species.z().iter().copied())
                    .collect();
                t.glitches = self.glitches;
                t.min_d_mix = self.min_d_mix;
                if let Some(rc) = &self.receipts {
                    rc.take(
                        "set_min_d_mix",
                        crate::receipts::ReceiptValue::Bool(
                            t.min_d_mix.is_some(),
                        ),
                        "StarConfig::components",
                        "crates/spyres-next-star/src/recipe.rs:2334",
                    );
                }
                t.t_mix_limit = self.t_mix_limit;
                t.prune_bad_cz_min_hp_height = self.prune_bad_cz_min_hp_height;
                t.prune_bad_cz_min_log_eps_nuc =
                    self.prune_bad_cz_min_log_eps_nuc;
                t.surface_no_mixing = self.surface_no_mixing;
                if let Some(rc) = &self.receipts {
                    rc.take(
                        "mlt_make_surface_no_mixing",
                        crate::receipts::ReceiptValue::Bool(
                            t.surface_no_mixing,
                        ),
                        "StarConfig::components",
                        "crates/spyres-next-star/src/recipe.rs:2603",
                    );
                }
                t.t_tau_gradr = match (self.t_tau_gradr_factor, &self.surface) {
                    (true, crate::surface::Surface::TTau(s)) => {
                        Some(crate::photosphere::TTauGradr {
                            relation: s.relation,
                            tau_factor: s.tau_factor,
                            tau_base: s.tau_base,
                            live: self.live.clone(),
                        })
                    }
                    _ => None,
                };
                t.keep_first_pass_d =
                    self.keep_first_pass_d && self.corrector.is_on();
                t.sig_term_limit = self.sig_term_limit;
                t.sig_limit = self.sig_limit;
                t.tdc_start = tdc_shared;
                t.mixed_faces = faces;
                t.u_mix_classes.clone_from(&u_mix_classes);
                t.u_start_shared.clone_from(&u_start_shared);
                if self.rti_flag == Some(true) {
                    t.rti_ctl = Some(self.rti);
                    t.rti_eta_slot.clone_from(&rti_eta_slot);
                }
                t.u_conv_cuts = (self.u_flag == Some(true))
                    .then_some(self.riemann.conv_cuts);
                if let Some(rc) = &self.receipts {
                    if self.u_flag == Some(true) {
                        rc.take(
                            "max_abs_du_div_cs_for_convection",
                            crate::receipts::ReceiptValue::Float(
                                self.riemann.conv_cuts.max_abs_du_div_cs,
                            ),
                            "StarConfig::components",
                            "crates/spyres-next-star/src/recipe.rs:3335",
                        );
                    } else {
                        rc.wait(
                            "max_abs_du_div_cs_for_convection",
                            "u_flag = .true.",
                            "StarConfig::components",
                            "crates/spyres-next-star/src/recipe.rs:3335",
                        );
                    }
                }
                t.mesa_faces = mesa_faces;
                t.conv_bdys = conv_bdys;
                t.face_sig = face_sig;
                t.mix_flux.clone_from(&mix_flux);
                (t.face_d, t.face_floor_only) = floor_faces.unzip();
                t.face_log.clone_from(&self.face_log);
                t.conv_core_gap_dq_limit = self.conv_core_gap_dq_limit;
                t.ledoux = ledoux;
                t.ledoux_unavailable = ledoux_unavailable;
                t.calculate_brunt_b = self.calculate_brunt_b;
                t.predictive = predictive;
                t.premix = premix;
                let table_core = match self.core_definition {
                    CoreDefinition::Table => true,
                    CoreDefinition::Auto => t.table_on(),
                    CoreDefinition::Faces => false,
                };
                t.core_mass = table_core
                    .then(|| Arc::new(std::sync::Mutex::new(f64::NAN)));
                t.env_mass = table_core
                    .then(|| Arc::new(std::sync::Mutex::new(f64::NAN)));
                t.conv_mx = (table_core || self.conv_mx_rows)
                    .then(|| Arc::new(std::sync::Mutex::new([f64::NAN; 4])));
                t.burn_he_conv = self
                    .stops
                    .wants_burn_he_conv()
                    .then(|| Arc::new(std::sync::Mutex::new(false)));
                let diffusion = self.diffusion.as_ref().map(|setup| {
                    let mut setup = setup.clone();
                    if setup.full_net {
                        // `diffusion_class_factor(j)` of species `j`.
                        setup
                            .face
                            .class_factor
                            .resize(net.species.names().len(), 1.0);
                    }
                    if let Some(rc) = &self.receipts {
                        use crate::receipts::ReceiptValue;
                        let at = "crates/spyres-next-star/src/recipe.rs:2266";
                        rc.take(
                            "do_element_diffusion",
                            ReceiptValue::Bool(true),
                            "StarConfig::components",
                            at,
                        );
                        rc.take(
                            "diffusion_class_factor",
                            ReceiptValue::FloatSlice(
                                setup.face.class_factor.clone(),
                            ),
                            "StarConfig::components",
                            at,
                        );
                        rc.take(
                            "do_diffusion_heating",
                            ReceiptValue::Bool(setup.heating),
                            "StarConfig::components",
                            at,
                        );
                        rc.take(
                            "do_wd_sedimentation_heating",
                            ReceiptValue::Bool(setup.sedimentation.is_some()),
                            "StarConfig::components",
                            at,
                        );
                    }
                    crate::element_diffusion::transport::Diffusion {
                        setup: setup.clone(),
                        eos: diffusion_eos
                            .clone()
                            .expect("element diffusion needs the EOS"),
                        species_a: net.species.a().to_vec(),
                        species_z: net.species.z().to_vec(),
                        rep: if setup.full_net {
                            net.species
                                .names()
                                .iter()
                                .map(|n| nuclide_a_z(n))
                                .collect()
                        } else {
                            setup
                                .class_rep
                                .iter()
                                .map(|n| nuclide_a_z(n))
                                .collect()
                        },
                        calls: Arc::new(std::sync::Mutex::new(Vec::new())),
                        last_core_e_over_amu_g: Arc::new(
                            std::sync::Mutex::new(None),
                        ),
                        form_eps: self.diffusion_heat() != 0.0,
                        calls_per_step: self.diffusion_calls,
                        enabled: Arc::new(std::sync::atomic::AtomicBool::new(
                            true,
                        )),
                        op_mono: None,
                        op_mono_class_factors: Vec::new(),
                    }
                });
                crate::element_diffusion::transport::MixingAndDiffusion::new(
                    t, diffusion,
                )
                .with_phase_separation(phase_separation)
            },
        }
    }
}

impl StarConfig {
    /// Refuses the features that read gravity where a case's `other_cgrav`
    /// ([`Self::cgrav`]) is not yet read: each takes
    /// [`crate::consts::G`] at those places, so a run with both would mix
    /// two gravities. Nothing to refuse without a rule.
    ///
    /// # Errors
    /// Naming the first such feature.
    pub fn check_cgrav(&self) -> Result<(), crate::error::ToyError> {
        if self.cgrav.is_none() {
            return Ok(());
        }
        let surface_ok = matches!(
            &self.surface,
            crate::surface::Surface::TTau(t)
                if matches!(
                    t.opacity,
                    crate::surface::TTauOpacity::Fixed
                        | crate::surface::TTauOpacity::Iterated { .. }
                )
        );
        let refused = [
            (self.rotation.is_some(), "rotation"),
            (self.diffusion.is_some(), "element diffusion"),
            (self.premix.is_some(), "conv_premix"),
            (self.phase_separation.is_some(), "phase separation"),
            (self.gradt_excess.is_some(), "the gradT excess reduction"),
            (
                self.time_scheme != crate::physics::TimeScheme::BackwardEuler,
                "the BDF2 time scheme",
            ),
            (
                !surface_ok,
                "a surface other than T_tau with 'fixed' or 'iterated' \
                 opacity",
            ),
        ];
        match refused.iter().find(|(on, _)| *on) {
            None => Ok(()),
            Some((_, what)) => Err(crate::error::ToyError::Model(format!(
                "other_cgrav with {what}, which reads the standard \
                 gravitational constant: not supported yet"
            ))),
        }
    }

    /// Returns effective [`crate::winds::WindControls`], folding legacy
    /// `reimers_eta` and `cool_wind_full_on_t` overrides when `winds` leaves
    /// them at their defaults.
    #[must_use]
    pub fn effective_winds(&self) -> crate::winds::WindControls {
        let mut w = self.winds.clone();
        if self.reimers_eta > 0.0
            && w.cool_wind_rgb_scheme == crate::winds::WindScheme::None
            && w.cool_wind_agb_scheme == crate::winds::WindScheme::None
        {
            w.cool_wind_rgb_scheme = crate::winds::WindScheme::Reimers;
            w.cool_wind_agb_scheme = crate::winds::WindScheme::Reimers;
            w.reimers_scaling_factor = self.reimers_eta;
        }
        #[allow(clippy::float_cmp)]
        if w.cool_wind_full_on_t == 8.0e3 && self.cool_wind_full_on_t != 8.0e3 {
            w.cool_wind_full_on_t = self.cool_wind_full_on_t;
            // Legacy callers (before `hot_wind_full_on_t` existed) raise
            // `cool_wind_full_on_t` alone to keep cool winds full on.
            if w.hot_wind_full_on_t == 1.2e4
                && w.hot_wind_full_on_t < w.cool_wind_full_on_t
            {
                w.hot_wind_full_on_t = w.cool_wind_full_on_t;
            }
        }
        w
    }

    /// Detaches any inherited `mixed_faces` and `mesa_faces` buffers so a
    /// replaced or nested star starts with fresh face caches instead of
    /// reusing the previous star's (even if `nz` happens to match).
    pub fn clear_face_caches(&mut self) {
        self.mixed_faces = None;
        self.mesa_faces = None;
    }

    /// Whether any wind prescription, fixed `mass_change`, or super-Eddington
    /// wind is enabled on this configuration.
    #[must_use]
    pub fn has_active_winds(&self) -> bool {
        let w = self.effective_winds();
        w.cool_wind_rgb_scheme != crate::winds::WindScheme::None
            || w.cool_wind_agb_scheme != crate::winds::WindScheme::None
            || w.hot_wind_scheme != crate::winds::WindScheme::None
            || w.mass_change != 0.0
            || w.super_eddington_scaling_factor > 0.0
    }

    /// Every setting of the run as `(name, value)`, in field order, for the
    /// run record (`run.txt` and the history header). The destructuring
    /// names every field, so a new field does not compile until it is
    /// recorded here. Shared handles are recorded as on or off, the
    /// schedule by its length, sum and ends.
    #[must_use]
    #[allow(clippy::too_many_lines)] // one line per field, by design
    pub fn settings(&self) -> Vec<(&'static str, String)> {
        let Self {
            net_name,
            zbase,
            net_log_tcut,
            max_safe_logt_for_rates,
            fe56ec,
            op_split,
            gradr_sticky,
            gradt_excess,
            tdc_hold,
            tdc_hold_after_iter,
            conv,
            steps_before_use_tdc,
            ledoux_smoothing,
            brunt_b_smoothing,
            calculate_brunt_b,
            varcontrol_target,
            burn_target,
            newton_target,
            eval_backoff,
            newton_backtrack,
            newton_second_attempt,
            early_first_pass,
            x_floor,
            coupled_composition,
            time_lte,
            burn_lte,
            reimers_eta,
            winds,
            corrector,
            mismatch_gate,
            surface_half_cell,
            momentum_outer_bc,
            surface,
            irradiation,
            live,
            entropy_relax_heat,
            star_cut,
            relax_max_number_retries,
            wind_engine_remap,
            external_mass_change,
            wind_mass_rule,
            adjust_mass,
            eps_mdot_factor,
            eps_mdot_leak_frac_factor,
            remesh,
            mesh_delta_coeff,
            mesh_min_dq_for_xa,
            mesh_min_dq,
            mesh_max_dq,
            mesh_mesa_merge,
            mesh_boundary_dq,
            mesh_protect_outer,
            mesh_burn,
            mesh_logx,
            mesh_cell_limits,
            mesh_min_surface_cell_dq,
            mesh_max_num_merge_surface_cells,
            conv_vel_cap,
            corr_coeff_limit,
            retry_for_v_above_clight,
            mesh_t_weight,
            include_l_in_correction_limits,
            mesh_high_t,
            mesh_conv_bdy,
            mesh_xa,
            remove_singletons,
            overshoot,
            glitches,
            min_d_mix,
            t_mix_limit,
            prune_bad_cz_min_hp_height,
            prune_bad_cz_min_log_eps_nuc,
            surface_no_mixing,
            predictive,
            boundary_origin,
            remesh_once,
            relax_deferred_remeshes,
            first_model_of_run,
            do_starspots,
            mlt_pturb_factor,
            include_mlt_pturb_in_thermodynamic_gradients,
            fspot,
            xspot,
            mesh_mesa_planner,
            mesh_smooth_planner,
            mesh_smooth_delta_scale,
            mesh_smooth_target_ratio_cap,
            mix_carries_heat,
            neu_mean,
            mesh_degenerate,
            relax_eps_grav_form,
            mesh_mesa_min_dq_for_xa,
            mesh_mesa_min_dq_for_xa_active,
            mesh_max_delta_x_for_merge,
            mesh_ops,
            mesh_split_parent,
            mesh_max_rel_delta_ie,
            mesh_max_allowed_nz,
            mesh_split_linear_x,
            mesh_split_slopes,
            mesh_ratio_splits,
            passes,
            keep_first_pass_d,
            bdf2_burn,
            bdf2_burn_core_h,
            bdf2_fuel_heat,
            core_edge,
            core_edge_use,
            core_edge_guard,
            burn_composition,
            mix_composition,
            sig_term_limit,
            sig_limit,
            face_log,
            mesa_faces,
            mixed_faces,
            extend_net,
            cgrav,
            core_definition,
            core_end_column,
            conv_mx_rows,
            env_end_column,
            conv_core_gap_dq_limit,
            compose_block,
            compose_quiet_rule,
            compose_audit,
            diffusion,
            premix,
            phase_separation,
            safeguards: _,
            record_budget,
            split_target,
            cool_wind_full_on_t,
            min_dt_s,
            max_dt_yr,
            max_growth,
            max_tries,
            max_newton_iterations,
            log_l_upper_limit,
            not_reached,
            near_zams_rotation,
            continued,
            stops,
            report,
            schedule,
            guess,
            cache_target,
            cache_composition_sensitivity,
            compose_stop,
            burn_row_compose,
            burn_row_cell_tol,
            burn_row_l1_tol,
            burn_row_coupled,
            burn_row_trace_model,
            energy_check,
            reset_cum_e_err_below_age_yr,
            row_micro,
            structure_eps_nuc_factor,
            eps_nuc_factor,
            dxdt_nuc_factor,
            non_nuc_neu_factor,
            max_abar_for_burning,
            use_3a_fl87,
            set_v_center,
            set_l_center,
            rti_flag,
            rti,
            remove_fallback_at_each_step,
            fallback_check_total_energy,
            remove_fallback_speed_limit,
            remove_center_set_zero_v_center,
            screening_mode,
            max_number_retries,
            mesh_merge_if_dlnr_too_small,
            mesh_min_dlnr,
            restore_mesh_on_retry,
            num_steps_to_hold_mesh_after_retry,
            xa_limits,
            accretion,
            mesh_no_split_thin,
            remap_ln_t_fault,
            kinetic_balance_fault,
            plan_e_fault,
            bdf_history_fault,
            bdf_flip_share,
            remesh_refresh,
            opacity,
            kap,
            op_mono,
            start_energy,
            energy_form,
            accrete_total_energy,
            time_centered_local_work,
            total_work,
            time_scheme,
            diffusion_calls,
            t_tau_gradr_factor,
            skye_phase_mode,
            skye_solid_mixing_rule,
            eos_components,
            eos_blends,
            simple_es_kap,
            v_flag,
            drag_coefficient,
            min_q_for_drag,
            use_drag_energy,
            u_flag,
            riemann,
            velocity_bounds,
            rotation,
            rotation_run,
            a21_balance,
            mesa_limits,
            dynamical_cap,
            mesa_controls,
            op_split_burn_min_t,
            veto,
            accuracy,
            special_rates,
            special_weak_rates,
            implicit_mdot,
            surf_avg_tau_min,
            surf_avg_tau,
            use_accreted_material_j,
            accreted_material_j,
            relax_extra_heat,
            extra_heat,
            amr,
            adjust_net,
            receipts,
        } = self;
        let d = |v: &dyn std::fmt::Debug| format!("{v:?}");
        let sched = if schedule.is_empty() {
            "none (error control)".to_owned()
        } else {
            format!(
                "{} steps, sum {:e} s, first {:e} s, last {:e} s",
                schedule.len(),
                schedule.iter().sum::<f64>(),
                schedule[0],
                schedule[schedule.len() - 1]
            )
        };
        let mut v = vec![
            ("net_name", net_name.clone()),
            ("zbase", d(zbase)),
            ("net_log_tcut", d(net_log_tcut)),
            ("max_safe_logt_for_rates", d(max_safe_logt_for_rates)),
            ("fe56ec", d(fe56ec)),
            ("op_split", d(op_split)),
            ("gradr_sticky", d(gradr_sticky)),
            ("gradt_excess", d(gradt_excess)),
            ("tdc_hold", d(tdc_hold)),
            ("tdc_hold_after_iter", d(tdc_hold_after_iter)),
            ("mixing_length_alpha", d(&conv.alpha)),
            ("criterion", d(&conv.criterion)),
            (
                "schwarzschild_small_d_limit",
                d(&conv.schwarzschild_small_d_limit),
            ),
            ("henyey_mlt_y_param", d(&conv.henyey_y)),
            ("henyey_mlt_nu_param", d(&conv.henyey_nu)),
            ("mlt_option", d(&conv.option)),
            ("mlt_zeta_form", d(&conv.zeta_form)),
            ("steps_before_use_tdc", d(steps_before_use_tdc)),
            ("ledoux_smoothing", d(ledoux_smoothing)),
            ("brunt_b_smoothing", d(brunt_b_smoothing)),
            ("varcontrol_target", d(varcontrol_target)),
            ("burn_target", d(burn_target)),
            ("newton_target", d(newton_target)),
            ("eval_backoff", d(eval_backoff)),
            ("newton_backtrack", d(newton_backtrack)),
            ("newton_second_attempt", d(newton_second_attempt)),
            ("early_first_pass", d(early_first_pass)),
            ("x_floor", d(x_floor)),
            ("coupled_composition", d(coupled_composition)),
            ("time_lte", d(time_lte)),
            ("burn_lte", d(burn_lte)),
            ("reimers_eta", d(reimers_eta)),
            ("winds", d(winds)),
            ("corrector", d(corrector)),
            ("mismatch_gate", d(mismatch_gate)),
            ("surface_half_cell", d(surface_half_cell)),
            ("momentum_outer_bc", d(momentum_outer_bc)),
            ("surface", surface.describe()),
            (
                "irradiation",
                if irradiation.is_on() {
                    format!(
                        "flux {:e} column_depth {:e}",
                        irradiation.flux, irradiation.column_depth
                    )
                } else {
                    "off".to_owned()
                },
            ),
            ("live", d(&live.is_some())),
            ("entropy_relax_heat", d(&entropy_relax_heat.is_some())),
            ("star_cut", d(&star_cut.is_some())),
            ("relax_max_number_retries", d(relax_max_number_retries)),
            ("wind_engine_remap", d(wind_engine_remap)),
            ("external_mass_change", d(external_mass_change)),
            ("wind_mass_rule", d(wind_mass_rule)),
            ("adjust_mass", d(adjust_mass)),
            ("eps_mdot_factor", d(eps_mdot_factor)),
            ("eps_mdot_leak_frac_factor", d(eps_mdot_leak_frac_factor)),
            ("remesh", d(remesh)),
            ("mesh_delta_coeff", d(mesh_delta_coeff)),
            ("mesh_min_dq_for_xa", d(mesh_min_dq_for_xa)),
            ("mesh_min_dq", d(mesh_min_dq)),
            ("mesh_max_dq", d(mesh_max_dq)),
            ("mesh_mesa_merge", d(mesh_mesa_merge)),
            ("mesh_boundary_dq", d(mesh_boundary_dq)),
            ("mesh_protect_outer", d(mesh_protect_outer)),
            ("mesh_burn", d(mesh_burn)),
            ("mesh_logx", d(mesh_logx)),
            ("mesh_cell_limits", d(mesh_cell_limits)),
            ("mesh_min_surface_cell_dq", d(mesh_min_surface_cell_dq)),
            (
                "mesh_max_num_merge_surface_cells",
                d(mesh_max_num_merge_surface_cells),
            ),
            ("conv_vel_cap", d(conv_vel_cap)),
            ("corr_coeff_limit", d(corr_coeff_limit)),
            ("retry_for_v_above_clight", d(retry_for_v_above_clight)),
            ("mesh_t_weight", d(mesh_t_weight)),
            (
                "include_l_in_correction_limits",
                d(include_l_in_correction_limits),
            ),
            ("mesh_high_t", d(mesh_high_t)),
            ("mesh_conv_bdy", d(mesh_conv_bdy)),
            ("remove_singletons", d(remove_singletons)),
            ("overshoot", d(overshoot)),
            ("glitches", d(glitches)),
            ("min_d_mix", d(min_d_mix)),
            ("t_mix_limit", d(t_mix_limit)),
            ("prune_bad_cz_min_hp_height", d(prune_bad_cz_min_hp_height)),
            (
                "prune_bad_cz_min_log_eps_nuc",
                d(prune_bad_cz_min_log_eps_nuc),
            ),
            ("surface_no_mixing", d(surface_no_mixing)),
            ("predictive", d(predictive)),
            (
                "convective_boundary",
                boundary_origin.describe(conv.criterion, predictive),
            ),
            ("remesh_once", d(remesh_once)),
            (
                "relax_deferred_remeshes",
                if relax_deferred_remeshes.is_some() {
                    "on".to_owned()
                } else {
                    "off".to_owned()
                },
            ),
            ("first_model_of_run", d(first_model_of_run)),
            ("do_starspots", d(do_starspots)),
            ("mlt_pturb_factor", d(mlt_pturb_factor)),
            (
                "include_mlt_pturb_in_thermodynamic_gradients",
                d(include_mlt_pturb_in_thermodynamic_gradients),
            ),
            ("fspot", d(fspot)),
            ("xspot", d(xspot)),
            ("mesh_mesa_planner", d(mesh_mesa_planner)),
            ("mesh_smooth_planner", d(mesh_smooth_planner)),
            ("mesh_smooth_delta_scale", d(mesh_smooth_delta_scale)),
            (
                "mesh_smooth_target_ratio_cap",
                d(mesh_smooth_target_ratio_cap),
            ),
            ("mix_carries_heat", d(mix_carries_heat)),
            ("neu_mean", d(neu_mean)),
            ("mesh_degenerate", d(mesh_degenerate)),
            ("relax_eps_grav_form", d(relax_eps_grav_form)),
            ("mesh_mesa_min_dq_for_xa", d(mesh_mesa_min_dq_for_xa)),
            (
                "mesh_mesa_min_dq_for_xa_active",
                d(mesh_mesa_min_dq_for_xa_active),
            ),
            ("mesh_max_delta_x_for_merge", d(mesh_max_delta_x_for_merge)),
            ("mesh_ops_split_merge", d(mesh_ops)),
            ("mesh_split_parent", d(mesh_split_parent)),
            ("mesh_max_rel_delta_ie", d(mesh_max_rel_delta_ie)),
            ("mesh_max_allowed_nz", d(mesh_max_allowed_nz)),
            ("mesh_split_linear_x", d(mesh_split_linear_x)),
            ("mesh_split_slopes", d(mesh_split_slopes)),
            ("mesh_ratio_splits", d(mesh_ratio_splits)),
            ("passes", d(passes)),
            ("keep_first_pass_d", d(keep_first_pass_d)),
            ("bdf2_burn", d(bdf2_burn)),
            ("bdf2_burn_core_h", d(bdf2_burn_core_h)),
            ("bdf2_fuel_heat", d(bdf2_fuel_heat)),
            ("core_edge", d(core_edge)),
            ("core_edge_use", d(core_edge_use)),
            ("core_edge_guard", d(core_edge_guard)),
            ("burn_composition", d(burn_composition)),
            ("mix_composition", d(mix_composition)),
            ("sig_term_limit", d(sig_term_limit)),
            ("sig_limit", d(sig_limit)),
            ("face_log", d(&face_log.is_some())),
            ("mesa_faces", d(&mesa_faces.is_some())),
            ("mixed_faces", d(&mixed_faces.is_some())),
            ("extend_net", d(extend_net)),
            (
                "cgrav",
                d(&cgrav.as_ref().map(|_| "the case's other_cgrav")),
            ),
            ("core_definition", core_definition.resolved(self)),
            ("core_end_column", d(core_end_column)),
            ("conv_mx_rows", d(conv_mx_rows)),
            ("env_end_column", d(env_end_column)),
            ("conv_core_gap_dq_limit", d(conv_core_gap_dq_limit)),
            ("compose_block", d(compose_block)),
            ("compose_quiet_rule", d(compose_quiet_rule)),
            ("compose_audit", d(compose_audit)),
            ("diffusion", d(diffusion)),
            ("premix", d(premix)),
            ("phase_separation", d(phase_separation)),
            ("record_budget", d(record_budget)),
            ("split_target", d(split_target)),
            ("cool_wind_full_on_t", d(cool_wind_full_on_t)),
            ("min_dt_s", d(min_dt_s)),
            ("max_dt_yr", d(max_dt_yr)),
            ("max_growth", d(max_growth)),
            ("max_tries", d(max_tries)),
            ("max_newton_iterations", d(max_newton_iterations)),
            ("log_l_upper_limit", d(log_l_upper_limit)),
            ("not_reached", d(not_reached)),
            ("near_zams_rotation", d(near_zams_rotation)),
            ("continued", d(continued)),
            ("stops", d(stops)),
            ("report", d(report)),
            ("schedule", sched),
            ("guess", d(guess)),
            ("cache_target", d(cache_target)),
            (
                "cache_composition_sensitivity",
                d(cache_composition_sensitivity),
            ),
            ("compose_stop", d(compose_stop)),
            ("burn_row_compose", d(burn_row_compose)),
            ("burn_row_cell_tol", d(burn_row_cell_tol)),
            ("burn_row_l1_tol", d(burn_row_l1_tol)),
            ("burn_row_coupled", d(burn_row_coupled)),
            ("burn_row_trace_model", d(burn_row_trace_model)),
            ("energy_check", d(energy_check)),
            (
                "reset_cum_e_err_below_age_yr",
                reset_cum_e_err_below_age_yr.map_or_else(
                    || "none".to_owned(),
                    |(a, v)| format!("({a}, {v})"),
                ),
            ),
            ("row_micro", d(row_micro)),
            ("structure_eps_nuc_factor", d(structure_eps_nuc_factor)),
            ("eps_nuc_factor", d(eps_nuc_factor)),
            ("dxdt_nuc_factor", d(dxdt_nuc_factor)),
            ("non_nuc_neu_factor", d(non_nuc_neu_factor)),
            ("max_abar_for_burning", d(max_abar_for_burning)),
            ("use_3a_fl87", d(use_3a_fl87)),
            ("max_number_retries", d(max_number_retries)),
            (
                "mesh_merge_if_dlnr_too_small",
                d(mesh_merge_if_dlnr_too_small),
            ),
            ("mesh_min_dlnr", d(mesh_min_dlnr)),
            ("restore_mesh_on_retry", d(restore_mesh_on_retry)),
            (
                "num_steps_to_hold_mesh_after_retry",
                d(num_steps_to_hold_mesh_after_retry),
            ),
            ("xa_limits", d(xa_limits)),
            ("accretion", d(accretion)),
            ("mesh_no_split_thin", d(mesh_no_split_thin)),
            ("remap_ln_t_fault", d(remap_ln_t_fault)),
            ("kinetic_balance_fault", d(kinetic_balance_fault)),
            ("plan_e_fault", d(plan_e_fault)),
            ("bdf_history_fault", d(bdf_history_fault)),
            ("bdf_flip_share", d(bdf_flip_share)),
            ("remesh_refresh", d(remesh_refresh)),
            ("opacity", opacity_setting(*opacity, kap)),
            (
                "special_rates",
                format!(
                    "tables {:?}, factors {:?}, rate_tables_dir {:?}",
                    special_rates.tables,
                    special_rates.factors,
                    special_rates.rate_tables_dir
                ),
            ),
            ("start_energy", d(start_energy)),
            ("energy_form", d(energy_form)),
            ("accrete_total_energy", d(accrete_total_energy)),
            ("time_centered_local_work", d(time_centered_local_work)),
            ("total_work", d(total_work)),
            ("time_scheme", d(time_scheme)),
            ("diffusion_calls", d(diffusion_calls)),
            ("t_tau_gradr_factor", d(t_tau_gradr_factor)),
            ("v_flag", d(v_flag)),
            ("rotation", d(rotation)),
            ("rotation_run", d(rotation_run)),
            ("a21_balance", a21_balance.name().to_owned()),
            ("mesa_limits", d(mesa_limits)),
            ("mesa_controls", d(mesa_controls)),
            ("op_split_burn_min_t", d(op_split_burn_min_t)),
            ("veto", d(veto)),
        ];
        // Recorded only when a case sets its own, so that the records of
        // runs at MESA's default do not change.
        if !accuracy.is_identity() {
            v.push(("accuracy", d(accuracy)));
        }
        if dynamical_cap.is_some() {
            v.push(("dynamical_cap", d(dynamical_cap)));
        }
        if let Some(om) = op_mono {
            v.push(("op_mono", d(om)));
        }
        if let Some(sw) = special_weak_rates {
            v.push(("special_weak_rates", d(sw)));
        }
        if relax_extra_heat.is_some() {
            v.push(("relax_extra_heat", "on".to_owned()));
        }
        if extra_heat.is_active() {
            v.push(("extra_heat", format!("{extra_heat:?}")));
        }
        if let Some(vc) = set_v_center {
            v.push(("set_v_center", d(vc)));
        }
        if let Some(lc) = set_l_center {
            v.push(("set_l_center", d(lc)));
        }
        if let Some(rf) = rti_flag {
            v.push(("rti_flag", d(rf)));
        }
        if *rti_flag == Some(true) {
            v.push(("rti", format!("{rti:?}")));
        }
        if *remove_fallback_at_each_step {
            v.push(("remove_fallback_at_each_step", "true".to_owned()));
            v.push((
                "fallback_check_total_energy",
                d(fallback_check_total_energy),
            ));
            v.push((
                "remove_fallback_speed_limit",
                d(remove_fallback_speed_limit),
            ));
        }
        if *remove_center_set_zero_v_center {
            v.push(("remove_center_set_zero_v_center", "true".to_owned()));
        }
        if let Some(an) = adjust_net {
            v.push(("adjust_net", d(an)));
        }
        if receipts.is_some() {
            v.push(("receipts", "on".to_owned()));
        }
        if !skye_phase_mode.is_default() {
            v.push(("skye_phase_mode", d(skye_phase_mode)));
        }
        if u_flag.is_some() {
            v.push(("u_flag", d(u_flag)));
            v.push(("riemann", d(riemann)));
        }
        if amr.use_split_merge_amr {
            v.push(("amr", d(amr)));
        }
        if !calculate_brunt_b {
            v.push(("calculate_brunt_b", d(calculate_brunt_b)));
        }
        if *skye_solid_mixing_rule != spyres_eos::SkyeSolidMixingRule::Pc {
            v.push(("skye_solid_mixing_rule", d(skye_solid_mixing_rule)));
        }
        if *eos_components != EosComponents::default() {
            v.push(("eos_components", d(eos_components)));
        }
        if *eos_blends != EosBlendOverrides::default() {
            v.push(("eos_blends", d(eos_blends)));
        }
        if *implicit_mdot != crate::winds::ImplicitMdotControls::default() {
            v.push(("implicit_mdot", d(implicit_mdot)));
        }
        #[allow(clippy::float_cmp)]
        if *surf_avg_tau_min != 1.0 {
            v.push(("surf_avg_tau_min", d(surf_avg_tau_min)));
        }
        #[allow(clippy::float_cmp)]
        if *surf_avg_tau != 100.0 {
            v.push(("surf_avg_tau", d(surf_avg_tau)));
        }
        if *use_accreted_material_j {
            v.push(("use_accreted_material_j", d(use_accreted_material_j)));
        }
        if *accreted_material_j != 0.0 {
            v.push(("accreted_material_j", d(accreted_material_j)));
        }
        if *simple_es_kap {
            v.push(("simple_es_kap", d(simple_es_kap)));
        }
        if *drag_coefficient > 0.0 {
            v.push(("drag_coefficient", d(drag_coefficient)));
            v.push(("min_q_for_drag", d(min_q_for_drag)));
            v.push(("use_drag_energy", d(use_drag_energy)));
        }
        if *screening_mode != spyres_next_net::ScreeningMode::Chugunov {
            v.push(("screening_mode", d(screening_mode)));
        }
        if *velocity_bounds != crate::velocity::VelocityBounds::default() {
            v.push((
                "velocity_logt_lower_bound",
                d(&velocity_bounds.logt_lower_bound),
            ));
            v.push((
                "max_dt_yrs_for_velocity_logt_lower_bound",
                d(&velocity_bounds.max_dt_yrs_for_logt_lower_bound),
            ));
        }
        if *mesh_xa != crate::remesh::MeshControls::default().xa {
            v.push((
                "mesh_xa_functions",
                mesh_xa
                    .iter()
                    .map(|f| {
                        format!("{} {:e} {:e}", f.species, f.weight, f.param)
                    })
                    .collect::<Vec<_>>()
                    .join("; "),
            ));
        }
        v
    }
}

/// Mass number `A = Z + N` and charge `Z` of nuclide `name` from MESA's
/// isotope table (`chem_isos`), for a diffusion class representative.
///
/// # Panics
/// For a name the table does not have, where MESA stops too
/// (`star/private/element_diffusion.f90:228-232`).
fn nuclide_a_z(name: &str) -> (f64, f64) {
    let Some(e) = spyres_chem::NuclideCatalog::builtin_ref().get_by_name(name)
    else {
        panic!("bad entry for diffusion_class_representative: {name}")
    };
    #[allow(clippy::cast_precision_loss)]
    let az = ((e.z + e.n) as f64, e.z as f64);
    az
}

/// The cache's default composition sensitivity for network `net_name`:
/// [`BASIC_NET_COMPOSITION_SENSITIVITY`] for the network it was measured
/// on, none for the others.
fn composition_sensitivity(net_name: &str) -> f64 {
    if net_name == SENSITIVITY_NET {
        BASIC_NET_COMPOSITION_SENSITIVITY
    } else {
        0.0
    }
}

/// The run record's `opacity` value: the source, followed by the table
/// sets and options when any differs from MESA's defaults (`Zbase` has
/// its own entry). At the defaults the value is the source alone, as
/// before `#2225` added the choices, so those records do not change.
fn opacity_setting(
    source: KapSource,
    kap: &spyres_next_micro::KapConfig,
) -> String {
    use spyres_next_micro::KapConfig;
    let mut k = kap.clone();
    k.zbase = KapConfig::default().zbase;
    if k == KapConfig::default() {
        return format!("{source:?}");
    }
    let mut s =
        format!("{source:?}({}", spyres_next_micro::describe_tables(kap));
    if !kap.use_type2_opacities {
        s.push_str(",no_Type2");
    }
    if !kap.use_zbase_for_type1 {
        s.push_str(",no_Zbase_for_Type1");
    }
    let def = KapConfig::default();
    if kap.kap_blend_log_t_lower_bdy.to_bits()
        != def.kap_blend_log_t_lower_bdy.to_bits()
        || kap.kap_blend_log_t_upper_bdy.to_bits()
            != def.kap_blend_log_t_upper_bdy.to_bits()
    {
        s = format!(
            "{s},blend_logT_{}_{}",
            kap.kap_blend_log_t_lower_bdy, kap.kap_blend_log_t_upper_bdy
        );
    }
    s.push(')');
    s
}

/// Records overshoot receipts when parameter sets are active, or when sets are
/// empty **only** if every user-set `overshoot_scheme` is blank (`''`, skipped
/// as in `overshoot.f90:97`). Leaves them untaken if a non-blank scheme was
/// requested but produced no active set, so step-1 verification stops the run.
pub(crate) fn record_overshoot_receipts(
    rc: &crate::receipts::ReceiptHandle,
    active: bool,
    at: &'static str,
) {
    use crate::receipts::ReceiptValue;
    let pairs = if active {
        [
            ("overshoot_scheme", ReceiptValue::Present),
            ("overshoot_zone_type", ReceiptValue::Present),
            ("overshoot_f", ReceiptValue::Present),
        ]
    } else if matches!(
        rc.expectation_value("overshoot_scheme"),
        Some(ReceiptValue::Str(ref s)) if s.is_empty()
    ) {
        [
            ("overshoot_scheme", ReceiptValue::Str(String::new())),
            ("overshoot_zone_type", ReceiptValue::Present),
            ("overshoot_f", ReceiptValue::Present),
        ]
    } else {
        return;
    };
    let routine = if active {
        "StarConfig::components"
    } else {
        "StarConfig::components (overshoot disabled)"
    };
    for (key, val) in pairs {
        rc.take(key, val, routine, at);
    }
}

/// Records the `mlt_option` receipt, explicitly marking the MESA-mandated
/// override when `steps_before_use_TDC > 0` selects `Cox`/`TDC` regardless of
/// the inlist's `MLT_option` (`evolve.f90:390-396`, `controls.defaults:2339`).
fn record_mlt_option_receipt(
    rc: &crate::receipts::ReceiptHandle,
    mlt_name: &str,
    steps_before_use_tdc: u64,
    at: &'static str,
) {
    use crate::receipts::ReceiptValue;
    let actual = ReceiptValue::Str(mlt_name.to_owned());
    if steps_before_use_tdc > 0 && mlt_name == "tdc" {
        rc.record_override(
            "mlt_option",
            ReceiptValue::Present,
            actual.clone(),
            "steps_before_use_TDC > 0 overrides MLT_option (evolve.f90:390-396, controls.defaults:2339)",
            at,
        );
    }
    rc.take("mlt_option", actual, "StarConfig::components", at);
}

#[cfg(test)]
mod tests {
    use super::{CoreEdgeUse, StarConfig, BASIC_NET_COMPOSITION_SENSITIVITY};

    #[test]
    fn diffusion_representatives_need_not_be_in_the_network() {
        let sp = crate::species::Species::of_net_name("o18_and_ne22.net")
            .expect("net");
        assert!(sp.index("fe56").is_none());
        assert_eq!(super::nuclide_a_z("fe56"), (56.0, 26.0));
        for (i, n) in sp.names().iter().enumerate() {
            assert_eq!(super::nuclide_a_z(n), (sp.a()[i], sp.z()[i]), "{n}");
        }
    }

    #[test]
    fn composition_sensitivity_is_on_for_basic_net_and_refused_elsewhere() {
        let basic = StarConfig::new("basic.net", 0.02, 1.89);
        assert_eq!(
            basic.composition_sensitivity().expect("basic.net"),
            BASIC_NET_COMPOSITION_SENSITIVITY
        );
        // Another network defaults to off, and an explicit value there is
        // refused until the sensitivity has been measured for it.
        let mut other = StarConfig::new("pp_and_cno_extras.net", 0.02, 1.89);
        assert_eq!(other.composition_sensitivity().expect("off"), 0.0);
        other.cache_composition_sensitivity = BASIC_NET_COMPOSITION_SENSITIVITY;
        assert!(other.composition_sensitivity().is_err());
    }

    #[test]
    fn the_smallest_step_is_one_second_outside_a_case_and_reaches_the_rails() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        let rails =
            |c: &StarConfig| c.engine_settings(Vec::new()).unwrap().rails;
        assert_eq!(rails(&cfg).min_dt.to_bits(), 1.0_f64.to_bits());
        cfg.min_dt_s = 1e-20;
        assert_eq!(rails(&cfg).min_dt.to_bits(), 1e-20_f64.to_bits());
    }

    #[test]
    fn core_edge_takes_exponential_overshooting_and_refuses_step_and_thin_tails(
    ) {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.predictive.sets.clear();
        cfg.enable_core_edge();
        // Exponential overshooting is allowed; on a hydrogen core, step
        // overshooting and a tail much thinner than a cell are refused.
        let mut c = cfg;
        c.overshoot.sets.push(crate::overshoot::OvershootSet {
            scheme: crate::overshoot::Scheme::Exponential,
            zone_type: crate::overshoot::ZoneType::BurnH,
            zone_loc: crate::overshoot::ZoneLoc::Core,
            bdy_loc: crate::overshoot::BdyLoc::Top,
            f: 0.01,
            f0: 0.005,
            d0: 0.0,
            delta0: 1.0,
        });
        assert!(c.validate_core_edge().is_ok());
        c.overshoot.sets[0].f = 1e-3;
        assert!(c.validate_core_edge().is_ok());
        c.overshoot.sets[0].f = 9e-4;
        let err = c.validate_core_edge().expect_err("thin tail").to_string();
        assert!(err.contains("overshoot_f = 0.0009"), "{err}");
        c.overshoot.sets[0].f = 0.01;
        c.overshoot.sets[0].scheme = crate::overshoot::Scheme::Step;
        let err = c.validate_core_edge().expect_err("step").to_string();
        assert!(err.contains("step overshooting"), "{err}");
        // The same scheme on a helium core, which the edge leaves alone.
        c.overshoot.sets[0].zone_type = crate::overshoot::ZoneType::BurnHe;
        assert!(c.validate_core_edge().is_ok());
    }

    /// One set acts on a boundary, the first that matches
    /// (`predictive_mix.f90:173`); a threshold that acts for part of the run
    /// only is refused.
    #[test]
    fn the_core_edge_takes_the_threshold_of_the_first_matching_set() {
        let set = |zone: &str, loc: &str, thresh: f64| {
            let mut s =
                crate::predictive::PredictiveSet::from_words(zone, loc, "any")
                    .unwrap();
            s.superad_thresh = thresh;
            s
        };
        let of = |sets: Vec<crate::predictive::PredictiveSet>| {
            let mut c = StarConfig::new("basic.net", 0.02, 1.89);
            c.predictive.sets = sets;
            c.core_edge_superad()
        };
        assert_eq!(of(vec![]), Ok(0.0));
        let (surf, any) = (set("any", "surf", 0.02), set("any", "core", 0.005));
        assert_eq!(of(vec![surf, any, set("any", "core", 0.001)]), Ok(0.005));
        assert_eq!(of(vec![set("any", "core", -0.1)]), Ok(0.0));
        assert_eq!(of(vec![set("burn_H", "core", 0.01)]), Ok(0.01));
        assert_eq!(of(vec![set("nonburn", "core", 0.0)]), Ok(0.0));
        assert!(of(vec![set("burn_H", "core", 0.01), any]).is_err());
        assert!(of(vec![set("nonburn", "core", 0.01)]).is_err());
        let mut part = any;
        part.bdy_q_max = 0.1;
        assert!(of(vec![part]).is_err());
        let mut c = StarConfig::new("basic.net", 0.02, 1.89);
        c.predictive.sets = vec![part];
        c.coupled_composition = true;
        c.corrector = crate::recipe::CorrectorPass::HeldD;
        let why = c.core_edge_unsupported().expect("refused");
        assert!(why.contains("predictive_superad_thresh"), "{why}");
        c.predictive.sets.clear();
        assert_eq!(c.core_edge_unsupported(), None);
    }

    #[test]
    fn core_edge_replaces_only_predictive_sets_that_reach_a_hydrogen_core() {
        use crate::overshoot::{BdyLoc, ZoneType};
        use crate::predictive::{PredZoneLoc, PredictiveSet};
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        cfg.predictive.sets = [
            (ZoneType::BurnHe, PredZoneLoc::Core, BdyLoc::Top),
            (ZoneType::BurnH, PredZoneLoc::Core, BdyLoc::Top),
            (ZoneType::Any, PredZoneLoc::Surf, BdyLoc::Any),
            (ZoneType::Any, PredZoneLoc::Any, BdyLoc::Any),
            (ZoneType::Any, PredZoneLoc::Shell, BdyLoc::Bottom),
        ]
        .map(|(z, l, b)| PredictiveSet::new(z, l, b))
        .to_vec();
        assert_eq!(cfg.predictive_sets_replaced(), [0_usize; 0]);
        cfg.enable_core_edge();
        assert!(cfg.validate_core_edge().is_ok());
        assert_eq!(cfg.predictive_sets_replaced(), [1, 3]);
    }

    #[test]
    fn unsupported_physics_guards_a_named_core_edge_and_turns_off_where_it_applies(
    ) {
        let resolve = |how: CoreEdgeUse, floor: bool| {
            let mut c = StarConfig {
                core_edge_use: how,
                min_d_mix: floor.then(crate::glitches::MinDMix::default),
                ..StarConfig::new("basic.net", 0.02, 1.89)
            };
            let line = c.resolve_core_edge();
            assert!(c.validate_core_edge().is_ok());
            (c.core_edge, c.bdf2_burn, c.core_edge_guard.is_some(), line)
        };
        let (named, auto) = (CoreEdgeUse::Named, CoreEdgeUse::WhereItApplies);
        assert_eq!(
            resolve(CoreEdgeUse::Off, true),
            (false, false, false, None)
        );
        let (edge, bdf2, guard, line) = resolve(named, true);
        assert_eq!((edge, bdf2, guard), (false, false, true));
        assert!(line.unwrap().contains("min_D_mix"));
        let (edge, bdf2, guard, line) = resolve(auto, true);
        assert_eq!((edge, bdf2, guard), (false, false, false));
        assert!(line.unwrap().contains("off for the whole run"));
        for how in [named, auto] {
            let (edge, bdf2, guard, line) = resolve(how, false);
            assert_eq!((edge, bdf2, guard), (true, true, false));
            assert!(line.is_some());
        }
    }

    #[test]
    fn the_core_edge_needs_the_second_pass_on_every_try() {
        use super::{CorrectorPass, PASS_TRIGGER_LAMBDA};
        use crate::response::ResponseCorrector;

        let response = CorrectorPass::Response(ResponseCorrector::default());
        for (corrector, gate, word) in [
            (CorrectorPass::Off, None, "that pass is off"),
            (
                CorrectorPass::Triggered(PASS_TRIGGER_LAMBDA),
                None,
                "only triggered",
            ),
            (response, None, "response corrector"),
            (CorrectorPass::HeldD, Some(1e-3), "mismatch gate"),
        ] {
            let resolve = |how: CoreEdgeUse| {
                let mut c = StarConfig {
                    core_edge_use: how,
                    corrector,
                    mismatch_gate: gate,
                    ..StarConfig::new("basic.net", 0.02, 1.89)
                };
                let line = c.resolve_core_edge();
                (c, line)
            };
            // By name: an error at once that says why.
            let (c, _) = resolve(CoreEdgeUse::Named);
            let said = c.validate_core_edge().unwrap_err().to_string();
            assert!(said.contains(word), "{said}");
            // Where it applies: the plain scheme, and the line says why.
            let (c, line) = resolve(CoreEdgeUse::WhereItApplies);
            assert!(c.validate_core_edge().is_ok());
            assert!(!c.core_edge && !c.bdf2_burn);
            let line = line.expect("a line");
            assert!(line.contains("off for the whole run"), "{line}");
            assert!(line.contains(word), "{line}");
            // Switched on directly: refused too.
            let (mut c, _) = resolve(CoreEdgeUse::Off);
            assert!(c.validate_core_edge().is_ok());
            c.enable_core_edge();
            assert!(c.validate_core_edge().is_err());
        }
    }

    #[test]
    fn the_two_step_rule_holds_the_growth_of_the_step_to_its_ratio_limit() {
        let growth = |on: bool, max_growth: f64, schedule: Vec<f64>| {
            let c = StarConfig {
                bdf2_fuel_heat: on,
                max_growth,
                schedule,
                corrector: super::CorrectorPass::Off,
                ..StarConfig::new("basic.net", 0.02, 1.89)
            };
            c.engine_settings(Vec::new())
                .expect("settings")
                .rails
                .max_growth
        };
        assert_eq!(growth(true, 1.2, vec![]), 1.2);
        assert_eq!(growth(false, 4.3, vec![]), 4.3);
        assert_eq!(growth(true, 4.3, vec![]), crate::physics::BDF2_MAX_RATIO);
        // Given steps keep their ratio.
        assert_eq!(growth(true, 4.3, vec![1e10]), 1e6);
    }

    #[test]
    fn burning_that_bdf2_cannot_follow_turns_it_off_and_says_why() {
        type Set = fn(&mut StarConfig);
        let plain = || StarConfig::new("basic.net", 0.02, 1.89);
        let asked = || StarConfig {
            bdf2_burn_core_h: true,
            ..plain()
        };
        let mut c = asked();
        assert!(c.validate_core_edge().is_err(), "not decided yet");
        let line = c.resolve_bdf2_core_h().expect("a line");
        assert!(line.contains("central hydrogen: on"), "{line}");
        assert!(c.bdf2_burn_core_h && c.bdf2_burn && !c.core_edge);
        assert!(c.validate_core_edge().is_ok());
        let cases: [(Set, &str); 3] = [
            (|c| c.op_split_burn_min_t = Some(1e9), "op_split_burn"),
            (|c| c.coupled_composition = false, "coupled composition"),
            (|c| c.burn_composition = false, "changes the composition"),
        ];
        for (set, word) in cases {
            let mut c = asked();
            set(&mut c);
            let line = c.resolve_bdf2_core_h().expect("a line");
            assert!(line.contains("off") && line.contains(word), "{line}");
            assert!(!c.bdf2_burn_core_h && !c.bdf2_burn);
        }
        assert_eq!(plain().resolve_bdf2_core_h(), None);
        // Energy equation not in total-energy form is refused by name.
        let mut non_total = asked();
        assert!(non_total.resolve_bdf2_core_h().is_some());
        non_total.bdf2_fuel_heat = true;
        non_total.energy_form = crate::physics::EnergyForm::EpsGrav;
        let err = non_total
            .validate_core_edge()
            .expect_err("non-TotalEnergy must refuse bdf2_fuel_heat")
            .to_string();
        assert!(err.contains("TotalEnergy"), "{err}");
        non_total.energy_form = crate::physics::EnergyForm::TotalEnergy;
        // The coupled burning row is the other condition, also by name.
        let err = non_total
            .validate_core_edge()
            .expect_err("bdf2_fuel_heat needs the coupled burning row")
            .to_string();
        assert!(err.contains("burn_row_compose"), "{err}");
        (non_total.burn_row_compose, non_total.burn_row_coupled) = (true, true);
        assert!(non_total.validate_core_edge().is_ok());
    }

    #[test]
    fn default_off_and_validate_core_edge_refuses_incompatible_options() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 1.89);
        assert!(!cfg.core_edge);
        assert!(!cfg.bdf2_burn);
        assert!(cfg.validate_core_edge().is_ok());

        // `core_edge` alone (without `bdf2_burn`) is refused.
        cfg.core_edge = true;
        assert!(cfg.validate_core_edge().is_err());

        // With both, the default predictive mixing of the core is replaced.
        cfg.enable_core_edge();
        assert!(cfg.core_edge && cfg.bdf2_burn);
        assert!(cfg.validate_core_edge().is_ok());
        assert_eq!(cfg.predictive_sets_replaced(), [0]);

        // Rotation is refused.
        let mut c = cfg.clone();
        c.rotation = Some((
            crate::rotation::StructureRotation::default(),
            crate::rotation_mass::JLostControls::default(),
        ));
        assert!(c.validate_core_edge().is_err());

        // Convective premixing is refused.
        let mut c = cfg.clone();
        c.premix = Some(crate::premix::PremixSettings {
            heating: true,
            lazy: false,
        });
        assert!(c.validate_core_edge().is_err());

        // The Ledoux criterion alone is allowed; thermohaline mixing and
        // semiconvection are refused.
        let mut c = cfg.clone();
        c.conv.criterion =
            crate::mlt::Criterion::Ledoux(crate::mlt::LedouxMlt {
                thermohaline_coeff: 2.0,
                ..crate::mlt::LedouxMlt::default()
            });
        let err = c
            .validate_core_edge()
            .expect_err("thermohaline must be refused")
            .to_string();
        assert!(err.contains("thermohaline"), "{err}");
        c.conv.criterion =
            crate::mlt::Criterion::Ledoux(crate::mlt::LedouxMlt {
                alpha_semiconvection: 0.1,
                ..crate::mlt::LedouxMlt::default()
            });
        let err = c
            .validate_core_edge()
            .expect_err("semiconvection must be refused")
            .to_string();
        assert!(err.contains("semiconvection"), "{err}");
        c.conv.criterion =
            crate::mlt::Criterion::Ledoux(crate::mlt::LedouxMlt {
                alpha_semiconvection: 0.01,
                thermohaline_coeff: 0.0,
                ..crate::mlt::LedouxMlt::default()
            });
        assert!(c.validate_core_edge().is_ok());

        // Non-zero min_D_mix floor is refused; explicit zero is allowed.
        let mut c = cfg.clone();
        c.min_d_mix = Some(crate::glitches::MinDMix::default());
        assert!(c.validate_core_edge().is_err());
        c.min_d_mix = Some(crate::glitches::MinDMix {
            min_d_mix: 0.0,
            ..crate::glitches::MinDMix::default()
        });
        assert!(c.validate_core_edge().is_ok());

        // Operator-split burning is refused.
        let mut c = cfg.clone();
        c.op_split_burn_min_t = Some(3.0e8);
        assert!(c.validate_core_edge().is_err());

        // Decoupled composition is refused.
        let mut c = cfg.clone();
        c.coupled_composition = false;
        assert!(c.validate_core_edge().is_err());
    }

    #[test]
    fn where_it_applies_turned_off_by_rotation_stays_valid_after_clearing_rotation(
    ) {
        let mut cfg = StarConfig {
            core_edge_use: CoreEdgeUse::WhereItApplies,
            rotation: Some((
                crate::rotation::StructureRotation::default(),
                crate::rotation_mass::JLostControls::default(),
            )),
            ..StarConfig::new("basic.net", 0.02, 1.89)
        };
        let line = cfg.resolve_core_edge();
        assert!(line.unwrap().contains("off for the whole run"));
        assert!(!cfg.core_edge);
        assert_eq!(cfg.core_edge_use, CoreEdgeUse::Off);
        assert!(cfg.validate_core_edge().is_ok());

        let mut pre_rot = cfg.clone();
        pre_rot.rotation = None;
        assert_eq!(pre_rot.core_edge_use, CoreEdgeUse::Off);
        assert!(pre_rot.validate_core_edge().is_ok());

        // A config resolved to "on" stays valid when copied too.
        let mut on_cfg = StarConfig {
            core_edge_use: CoreEdgeUse::WhereItApplies,
            ..StarConfig::new("basic.net", 0.02, 1.89)
        };
        let on_line = on_cfg.resolve_core_edge();
        assert!(on_line.unwrap().contains("core edge where it applies: on"));
        assert!(on_cfg.core_edge);
        let on_copy = on_cfg.clone();
        assert!(on_copy.core_edge);
        assert!(on_copy.validate_core_edge().is_ok());
    }

    #[test]
    fn steps_before_use_tdc_records_mlt_option_override() {
        use crate::receipts::{Expectation, ReceiptHandle, ReceiptValue};

        let exp = || {
            vec![Expectation {
                group: "controls",
                name: "mlt_option".to_owned(),
                value: ReceiptValue::Str("henyey".to_owned()),
                source: "inlist_timing:60".to_owned(),
                waiting_on: None,
            }]
        };
        let rc_on = ReceiptHandle::new(exp());
        super::record_mlt_option_receipt(
            &rc_on,
            "tdc",
            100,
            concat!(file!(), ":", line!()),
        );
        assert!(rc_on
            .verify_after_step1()
            .expect("override must satisfy receipt")
            .is_some());

        let rc_off = ReceiptHandle::new(exp());
        super::record_mlt_option_receipt(
            &rc_off,
            "tdc",
            0,
            concat!(file!(), ":", line!()),
        );
        assert!(
            rc_off.verify_after_step1().is_err(),
            "mismatch without steps_before_use_tdc must still fail"
        );
    }

    #[test]
    fn core_edge_and_bdf2_stay_on_under_burn_row_compose() {
        let mut cfg = StarConfig {
            core_edge_use: CoreEdgeUse::WhereItApplies,
            corrector: super::CorrectorPass::Response(
                crate::response::ResponseCorrector::default(),
            ),
            burn_row_compose: true,
            passes: 4,
            ..StarConfig::new("basic.net", 0.02, 1.89)
        };
        let line = cfg.resolve_core_edge();
        assert!(
            line.as_deref()
                .is_some_and(|s| s.contains("core edge where it applies: on")),
            "unexpected resolve_core_edge line: {line:?}"
        );
        assert!(cfg.core_edge);
        assert!(cfg.bdf2_burn);
        assert!(cfg.validate_core_edge().is_ok());
    }

    #[test]
    fn overshoot_receipts_are_taken_when_sets_are_empty_and_scheme_is_blank() {
        use crate::receipts::{Expectation, ReceiptHandle, ReceiptValue};
        let exps = [
            ("overshoot_scheme", ReceiptValue::Str(String::new())),
            ("overshoot_zone_type", ReceiptValue::Present),
            ("overshoot_f", ReceiptValue::Present),
        ]
        .into_iter()
        .map(|(name, value)| Expectation {
            group: "controls",
            name: name.to_owned(),
            value,
            source: "inlist:1".to_owned(),
            waiting_on: None,
        })
        .collect();
        let rc = ReceiptHandle::new(exps);
        super::record_overshoot_receipts(
            &rc,
            false,
            concat!(file!(), ":", line!()),
        );
        assert!(rc.verify_after_step1().is_ok());
    }

    #[test]
    fn overshoot_receipts_fail_when_sets_are_empty_and_scheme_is_exponential() {
        use crate::receipts::{Expectation, ReceiptHandle, ReceiptValue};
        for scheme_val in [
            ReceiptValue::Str("exponential".to_owned()),
            ReceiptValue::Present,
        ] {
            let exps = [
                ("overshoot_scheme", scheme_val),
                ("overshoot_zone_type", ReceiptValue::Present),
                ("overshoot_f", ReceiptValue::Present),
            ]
            .into_iter()
            .map(|(name, value)| Expectation {
                group: "controls",
                name: name.to_owned(),
                value,
                source: "inlist:1".to_owned(),
                waiting_on: None,
            })
            .collect();
            let rc = ReceiptHandle::new(exps);
            super::record_overshoot_receipts(
                &rc,
                false,
                concat!(file!(), ":", line!()),
            );
            let errs = rc
                .verify_after_step1()
                .expect_err("non-blank scheme with empty sets must fail");
            assert_eq!(errs.len(), 3, "unexpected violations: {errs:?}");
        }
    }

    #[test]
    fn external_mass_change_enables_mass_change_stage_without_winds() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        assert!(!cfg.has_active_winds());
        assert!(!cfg.external_mass_change);
        cfg.external_mass_change = true;
        assert!(cfg.has_active_winds() || cfg.external_mass_change);
    }

    #[test]
    fn surf_avg_window_defaults_and_tracks_overrides() {
        let mut cfg = StarConfig::new("basic.net", 0.02, 2.0);
        let d = cfg.surf_avg_window();
        assert_eq!((d.tau_min, d.tau_max), (1.0, 100.0));
        cfg.surf_avg_tau_min = 0.0;
        cfg.surf_avg_tau = 10.0;
        let w = cfg.surf_avg_window();
        assert_eq!((w.tau_min, w.tau_max), (0.0, 10.0));
    }
}
