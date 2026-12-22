// SPDX-License-Identifier: GPL-3.0-or-later
//! Canonical 1D stellar structure state (`StarModel`) corresponding to
//! `star_data_def.f90` and `alloc.f90`.
//!
//! # Staggered Grid Convention
//! Zones run from **surface** (`k = 0`, Fortran `k = 1`) to **center**
//! (`k = nz - 1`, Fortran `k = nz`).
//! - **Cell-centered quantities**: `lnd[k]`, `ln_t[k]`, `u[k]`,
//!   `xa[k * species + j]`, `dq[k]`, `dm[k]`, `rmid[k]`, and all EOS/opacity/net
//!   thermodynamic quantities (`rho`, `t`, `pgas`, `prad`, `peos`, `energy`,
//!   `entropy`, `grada`, `cv`, `cp`, `chi_rho`, `chi_t`, `gamma1`, `gamma3`,
//!   `eta`, `gam`, `mu`, `lnfree_e`, `csound`, `opacity`, `non_nuc_neu`,
//!   `eps_nuc`, `eps_grav`).
//! - **Face-centered quantities (outer boundary of cell `k`)**: `ln_r[k]`,
//!   `lum[k]`, `v[k]`, `omega[k]`, `q[k]`, `xq[k]`, `m[k]`, `dm_bar[k]`,
//!   `grav[k]`, `tau[k]`, `gradt[k]`, `gradr[k]`, `gradl[k]`,
//!   `scale_height[k]`, `mlt_vc[k]`, `mlt_d[k]`, `mlt_cdc[k]`, `brunt_b[k]`,
//!   and `brunt_n2[k]`.

use spyres_chem::NuclideCatalog;
use spyres_const::{MixingType, L_SUN, M_SUN, R_SUN, STANDARD_CGRAV};
use spyres_eos::{EosConfig, NUM_EOS_BASIC_RESULTS};
use spyres_kap::KapConfig;
use spyres_schema::provenance::FrozenControls;

use crate::controls::{StarControls, StarError, StarJobControls, VarLayout};
use crate::state::hydro_state::HydroAuxState;
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Surface temperature and pressure from the atmosphere and their partials
/// (`lnT_surf, dlnT_dL, dlnT_dlnR, dlnT_dlnM, dlnT_dlnkap` and the matching
/// `lnP_surf` set of `get_surf_PT`, `star/private/hydro_vars.f90:779-1030`).
/// Partials in `L` are per erg/s; the others are logarithmic.
#[derive(
    Debug, Clone, Copy, Default, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct SurfPt {
    /// $\ln T_{\mathrm{surf}}$ (`lnT_surf`).
    pub ln_t: f64,
    /// `dlnT_dL`.
    pub dlnt_dl: f64,
    /// `dlnT_dlnR`.
    pub dlnt_dlnr: f64,
    /// `dlnT_dlnM`.
    pub dlnt_dlnm: f64,
    /// `dlnT_dlnkap`.
    pub dlnt_dlnkap: f64,
    /// $\ln P_{\mathrm{surf}}$ (`lnP_surf`).
    pub ln_p: f64,
    /// `dlnP_dL`.
    pub dlnp_dl: f64,
    /// `dlnP_dlnR`.
    pub dlnp_dlnr: f64,
    /// `dlnP_dlnM`.
    pub dlnp_dlnm: f64,
    /// `dlnP_dlnkap`.
    pub dlnp_dlnkap: f64,
}

/// Canonical 1D stellar structure and evolution state (`Star_Info` in
/// `star_data/public/star_data_def.f90` and `star_data_step_work.inc`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct StarModel {
    /// Active number of Lagrangian zones (`nz`).
    pub nz: usize,
    /// Number of active nuclear species (`species`).
    pub species: usize,
    /// 1-based `chem_id` indices of active species (`len = species`).
    pub chem_id: Vec<usize>,
    /// Isotope names (`"h1"`, `"he4"`, etc., `len = species`).
    pub iso_names: Vec<String>,
    /// Lookup from 1-based `chem_id` to 0-based species index (`None` if absent).
    pub net_iso: Vec<Option<usize>>,
    /// Dynamic solver variable and equation layout (`VarLayout`).
    pub layout: VarLayout,
    /// Job-level controls (`&star_job`).
    pub job: FrozenControls<StarJobControls>,
    /// Evolutionary and physics controls (`&controls`).
    pub controls: FrozenControls<StarControls>,
    /// EOS configuration (`EosConfig`).
    pub eos_config: FrozenControls<EosConfig>,
    /// Opacity configuration (`KapConfig`).
    pub kap_config: FrozenControls<KapConfig>,

    // --- Scalar Evolutionary State ---
    /// Current evolutionary step counter (`model_number`). During a step it
    /// is already the number of the model being computed,
    /// `model_number_old + 1` (`prepare_for_new_try`,
    /// `star/private/evolve.f90:2012, 2017`).
    pub model_number: usize,
    /// Model number of the previous generation (`model_number_old`), stored
    /// by `new_generation` (`star/private/evolve_support.f90:80`) through
    /// [`StarModel::save_old_values`].
    #[serde(default)]
    pub model_number_old: usize,
    /// Number of stored model generations (`generations`): `0` before a model
    /// exists (`star/private/init.f90:665`), `1` after a model is built or
    /// loaded (`star/private/init.f90:965-1033`,
    /// `star/private/read_model.f90:438, 463`), and `2` once
    /// `prepare_for_new_step` has stored the previous model
    /// (`star/private/evolve.f90:1897`).
    #[serde(default)]
    pub generations: u8,
    /// Starting model number at load or `set_initial_model_number` (`init_model_number`).
    pub init_model_number: isize,
    /// Whether the upcoming step is the first evolutionary step of a run (`doing_first_model_of_run`).
    pub doing_first_model_of_run: bool,
    /// Whether the upcoming step is the first model after loading a restart
    /// or saved photo (`doing_first_model_after_restart`,
    /// `star_data/public/star_data_step_work.inc:922`,
    /// `star/private/init.f90:901, 922`). Skipped in `FMPHOTO2` checkpoints
    /// because `star/private/photo_out.f90` omits it.
    #[serde(skip)]
    pub doing_first_model_after_restart: bool,
    /// Stellar age in years (`star_age = time / secyer`).
    pub star_age: f64,
    /// Previous step stellar age in years (`star_age_old`).
    pub star_age_old: f64,
    /// Exact stellar age in seconds (`time`).
    pub time_sec: f64,
    /// Exact previous-step stellar age in seconds (`time_old`).
    pub time_old_sec: f64,
    /// Current timestep $\Delta t$ in seconds (`dt`).
    pub dt: f64,
    /// Next proposed timestep $\Delta t_{\mathrm{next}}$ in seconds (`dt_next`).
    pub dt_next: f64,
    /// Previous timestep $\Delta t_{\mathrm{old}}$ in seconds (`dt_old`).
    pub dt_old: f64,
    /// Current step timestep-limiter ratio (`dt_limit_ratio`), copied to `dt_limit_ratio_old` by `new_generation`.
    #[serde(default)]
    pub dt_limit_ratio: f64,
    /// Previous step timestep-limiter ratio (`dt_limit_ratio_old` for H211 filter).
    pub dt_limit_ratio_old: f64,
    /// Total stellar mass $M_*$ in grams (`mstar`).
    pub mstar: f64,
    /// Start-of-step stellar mass in grams (`mstar_start`).
    pub mstar_start: f64,
    /// Previous step stellar mass in grams (`mstar_old`).
    pub mstar_old: f64,
    /// Enveloped mass exterior to the inner boundary $M_* - M_{\mathrm{center}}$ (`xmstar`).
    pub xmstar: f64,
    /// Mass-loss/accretion rate $\dot{M}$ in $\mathrm{g\,s^{-1}}$ (`mstar_dot`).
    pub mstar_dot: f64,
    /// Inner boundary core mass $M_{\mathrm{center}}$ in grams (`M_center`).
    pub m_center: f64,
    /// Previous-step inner boundary core mass in grams (`M_center_old`).
    pub m_center_old: f64,
    /// Previous-step envelope mass $M_\star - M_{\mathrm{center}}$ in grams
    /// (`xmstar_old`), restored on a retry
    /// (`star/private/evolve_support.f90:85, 158`).
    #[serde(default)]
    pub xmstar_old: f64,
    /// Inner boundary core radius $R_{\mathrm{center}}$ in cm (`R_center`).
    pub r_center: f64,
    /// Previous-step inner boundary core radius in cm (`R_center_old`).
    pub r_center_old: f64,
    /// Inner boundary core luminosity $L_{\mathrm{center}}$ in $\mathrm{erg\,s^{-1}}$ (`L_center`).
    pub l_center: f64,
    /// Previous-step inner boundary core luminosity in $\mathrm{erg\,s^{-1}}$ (`L_center_old`).
    pub l_center_old: f64,
    /// Inner boundary core velocity $v_{\mathrm{center}}$ in $\mathrm{cm\,s^{-1}}$ (`v_center`).
    pub v_center: f64,
    /// Previous-step inner boundary core velocity in $\mathrm{cm\,s^{-1}}$ (`v_center_old`).
    pub v_center_old: f64,
    /// 1-based zone index below newly accreted material (`k_below_just_added`, `1` when none).
    pub k_below_just_added: usize,
    /// Reference surface entropy $\ln s_0$ for accretion revision checks (`surf_lnS`).
    pub surf_lns: f64,
    /// Number of forced accretion surface entropy revisions in active solve (`num_surf_revisions`).
    pub num_surf_revisions: usize,
    /// Whether the active solve forced an extra iteration for accretion (`used_extra_iter_in_solver_for_accretion`).
    pub used_extra_iter_in_solver_for_accretion: bool,
    /// Whether the active solve used `gold` or `gold2` tolerances (`using_gold_tolerances`).
    pub using_gold_tolerances: bool,
    /// Whether the last trial failed on `xa < min_xa_hard_limit` (`why_Tlim == Tlim_neg_X`).
    pub why_tlim_neg_x: bool,
    /// Last 1-based timestep limit code (`why_Tlim`; `0` before first pick).
    #[serde(default)]
    pub why_tlim: usize,
    /// Whether the active `star_solver` call skips `corr_coeff_limit` (`skip_global_corr_coeff_limit`).
    pub solver_skip_global_corr_coeff_limit: bool,
    /// Whether the active `star_solver` call is on `first_try` of the step (`first_try`).
    pub solver_first_try_of_step: bool,
    /// Retry counter within the active step (`retry_cnt` for `set_max_tries`).
    pub step_retry_cnt: usize,
    /// Last line-search trial index reached inside `adjust_correction` (`solver_adjust_iter`, `star_solver.f90:813`).
    #[serde(default)]
    pub solver_adjust_iter: usize,
    /// Mean normalized residual norm from the latest solver iteration (`residual_norm`, `star_solver.f90:487`).
    #[serde(default)]
    pub residual_norm: f64,
    /// Maximum normalized absolute residual from the latest solver iteration (`max_residual`, `star_solver.f90:488`).
    #[serde(default)]
    pub max_residual: f64,
    /// Diagnostic reason recorded before a retry or solver failure (`retry_message`, `star_solver.f90:515, 706`).
    #[serde(default)]
    pub retry_message: String,
    /// Sequential 1-based counter of `do_solver_converge` invocations (`solver_call_number`, `struct_burn_mix.f90:390`).
    #[serde(default)]
    pub solver_call_number: usize,
    /// Mass fraction $q$ down to which `adjust_J_lost` modified `j_rot` (`adjust_J_q`, `1.0` default).
    pub adjust_j_q: f64,
    /// Cumulative Newton solver iterations across run (`total_num_solver_iterations`).
    pub total_num_solver_iterations: usize,
    /// Cumulative solver calls across run (`total_num_solver_calls_made`,
    /// counted after every `do_solver_converge`, `struct_burn_mix.f90:178`).
    pub total_num_solver_calls: usize,
    /// Cumulative step retries (`num_retries`).
    pub num_retries: usize,
    /// Step, solver and `set_vars` counters read by `history_getval`
    /// (`star/private/history.f90:1512-1579`).
    #[serde(default)]
    pub run_counters: crate::state::run_counters::RunCounters,
    /// `number_of_history_columns` and `history_names_dict`
    /// (`star/private/history.f90:130-151, 584-595`); the column count is
    /// written to photos (`star/private/photo_out.f90:149-150`).
    #[serde(default)]
    pub history_names: crate::io::history::names::HistoryNames,
    /// Per-zone `raw_rate`, `screened_rate`, `eps_nuc_rate` and
    /// `eps_neu_rate` from `save_rates` (`star/private/net.f90:790-811`);
    /// recomputed by every net evaluation, so not in photos.
    #[serde(skip)]
    pub zone_rates: crate::state::zone_rates::ZoneRates,
    /// Cumulative wind/implicit-step redos (`num_redos`).
    pub num_redos: usize,
    /// Cumulative microphysics cache hits in [`crate::hydro::vars::set_hydro_vars`].
    #[serde(skip)]
    pub micro_cache_hits: usize,
    /// Cumulative microphysics cache misses in [`crate::hydro::vars::set_hydro_vars`].
    #[serde(skip)]
    pub micro_cache_misses: usize,

    // --- Primary State Vectors (len = nz, `xa` len = nz * species) ---
    /// Cell-centered $\ln(\rho/\mathrm{g\,cm^{-3}})$ (`lnd`).
    pub lnd: Vec<f64>,
    /// Cell-centered $\ln(T/\mathrm{K})$ (`lnT`).
    pub ln_t: Vec<f64>,
    /// Face-centered $\ln(R/\mathrm{cm})$ (`lnR`).
    pub ln_r: Vec<f64>,
    /// Face-centered luminosity $L_k$ in $\mathrm{erg\,s^{-1}}$ (`L`).
    pub lum: Vec<f64>,
    /// Face-centered velocity $v_k$ in $\mathrm{cm\,s^{-1}}$ (`v`).
    pub v: Vec<f64>,
    /// Cell-centered Riemann velocity $u_k$ in $\mathrm{cm\,s^{-1}}$ (`u`).
    pub u: Vec<f64>,
    /// Face-centered angular velocity $\Omega_k$ in $\mathrm{rad\,s^{-1}}$ (`omega`).
    pub omega: Vec<f64>,
    /// Face-centered specific angular momentum $j_{\mathrm{rot},k}$ in $\mathrm{cm^2\,s^{-1}}$.
    pub j_rot: Vec<f64>,
    /// Cell-centered species mass fractions $X_{j,k}$ in zone-major layout `xa[k * species + j]`.
    pub xa: Vec<f64>,
    /// Packed hydro state vector `xh[k * nvar_hydro + i]` (`xh`).
    pub xh: Vec<f64>,

    // --- Start-of-Step and Old State Vectors ---
    /// Start-of-step $\ln\rho$ (`lnd_start`).
    pub lnd_start: Vec<f64>,
    /// Start-of-step $\ln T$ (`lnT_start`).
    pub ln_t_start: Vec<f64>,
    /// Start-of-step $\ln R$ (`lnR_start`).
    pub ln_r_start: Vec<f64>,
    /// Start-of-step luminosity $L$ (`L_start`).
    pub lum_start: Vec<f64>,
    /// Start-of-step face velocity $v$ (`v_start`).
    pub v_start: Vec<f64>,
    /// Start-of-step cell velocity $u$ (`u_start`).
    pub u_start: Vec<f64>,
    /// Start-of-step $\ln P_{\mathrm{gas}}$ (`lnPgas_start`).
    pub ln_pgas_start: Vec<f64>,
    /// Start-of-step $\ln P_{\mathrm{eos}}$ (`lnPeos_start`).
    pub ln_peos_start: Vec<f64>,
    /// Start-of-step $\ln E$ (`lnE_start`).
    pub ln_e_start: Vec<f64>,
    /// Start-of-step $\ln S$ (`lnS_start`).
    pub ln_s_start: Vec<f64>,
    /// Start-of-step Coulomb coupling parameter $\Gamma_{\mathrm{Coul,start},k}$
    /// (`gam_start`, `star_data/public/star_data_step_work.inc:845`,
    /// saved in `star/private/struct_burn_mix.f90:320`).
    #[serde(default)]
    pub gam_start: Vec<f64>,
    /// Start-of-step specific internal energy $e$ (`energy_start`).
    pub energy_start: Vec<f64>,
    /// Start-of-step total pressure $P_{\mathrm{eos}}$ (`Peos_start`).
    pub peos_start: Vec<f64>,
    /// Start-of-step thermal neutrino energy loss rate (`non_nuc_neu_start`).
    pub non_nuc_neu_start: Vec<f64>,
    /// Start-of-step electron mole fraction $Y_e$ (`ye_start`, intra-step).
    #[serde(skip)]
    pub ye_start: Vec<f64>,
    /// Start-of-step total nuclear energy rate $\epsilon_{\mathrm{nuc}}$ (`eps_nuc_start`, intra-step).
    #[serde(skip)]
    pub eps_nuc_start: Vec<f64>,
    /// Start-of-step mean molecular weight (`mu_start`, intra-step;
    /// `star/private/struct_burn_mix.f90:323`).
    #[serde(skip)]
    pub mu_start: Vec<f64>,
    /// Start-of-step integrated nuclear luminosity by category in $\mathrm{erg\,s^{-1}}$ (`luminosity_by_category_start`, intra-step).
    #[serde(skip)]
    pub lum_by_category_start: Vec<[f64; spyres_chem::NUM_CATEGORIES]>,
    /// Start-of-step species mass fractions (`xa_start`).
    pub xa_start: Vec<f64>,
    /// Accumulated Newton step species increments `xa - xa_start` (`xa_sub_xa_start`).
    pub xa_sub_xa_start: Vec<f64>,
    /// Start-of-step packed hydro vector (`xh_start`).
    pub xh_start: Vec<f64>,
    /// Previous-step $\ln\rho$ (`lnd_old`).
    pub lnd_old: Vec<f64>,
    /// Previous-step $\ln T$ (`lnT_old`).
    pub ln_t_old: Vec<f64>,
    /// Previous-step $\ln R$ (`lnR_old`).
    pub ln_r_old: Vec<f64>,
    /// Previous-step luminosity $L$ (`L_old`).
    pub lum_old: Vec<f64>,
    /// Previous-step radial velocity $v$ (`v_old`).
    pub v_old: Vec<f64>,
    /// Previous-step cell velocity $u$ (`u_old`).
    pub u_old: Vec<f64>,
    /// Previous-step species mass fractions (`xa_old`).
    pub xa_old: Vec<f64>,
    /// Previous-step zone mass fractions (`dq_old`).
    pub dq_old: Vec<f64>,

    // --- Lagrangian Mass Grid and Geometry ---
    /// Cell relative mass fraction $\Delta q_k = \Delta m_k / M_{\mathrm{env}}$ (`dq`).
    pub dq: Vec<f64>,
    /// Face interior mass fraction $q_k \in (0, 1]$ (`q[0] = 1.0`).
    pub q: Vec<f64>,
    /// Face exterior mass fraction $1 - q_k$ (`xq`).
    pub xq: Vec<f64>,
    /// Cell mass $\Delta m_k = \Delta q_k M_{\mathrm{env}}$ in grams (`dm`).
    pub dm: Vec<f64>,
    /// Face control-volume mass $\overline{\Delta m}_k$ in grams (`dm_bar`).
    pub dm_bar: Vec<f64>,
    /// Face enclosed mass $m_k = M_{\mathrm{center}} + q_k M_{\mathrm{env}}$ in grams (`m`).
    pub m: Vec<f64>,
    /// Face gravitational mass $m_{\mathrm{grav},k}$ in grams (`m_grav`).
    pub m_grav: Vec<f64>,
    /// Face local gravitational constant $G_k$ in $\mathrm{cm^3\,g^{-1}\,s^{-2}}$ (`cgrav`).
    pub cgrav: Vec<f64>,
    /// Face gravitational acceleration $g_k = G_k m_{\mathrm{grav},k} / r_k^2$ (`grav`).
    pub grav: Vec<f64>,
    /// Face radius $r_k = \exp(\ln R_k)$ in cm (`r`).
    pub r: Vec<f64>,
    /// Cell volumetric mid-radius $r_{\mathrm{mid},k} = [\tfrac{1}{2}(r_k^3 + r_{k+1}^3)]^{1/3}$ (`rmid`).
    pub rmid: Vec<f64>,

    // --- Composition Moments (len = nz) ---
    /// Mean atomic mass number $\bar{A}_k$ (`abar`).
    pub abar: Vec<f64>,
    /// Mean atomic charge $\bar{Z}_k$ (`zbar`).
    pub zbar: Vec<f64>,
    /// Mean squared atomic charge $\overline{Z^2}_k$ (`z2bar`).
    pub z2bar: Vec<f64>,
    /// Mean $Z^{5/3}$ (`z53bar`).
    pub z53bar: Vec<f64>,
    /// Electron mole fraction $Y_{e,k} = \bar{Z}_k / \bar{A}_k$ (`ye`).
    pub ye: Vec<f64>,
    /// Hydrogen mass fraction $X_k$ (`X`).
    pub xh_mass: Vec<f64>,
    /// Helium mass fraction $Y_k$ (`Y`).
    pub yhe_mass: Vec<f64>,
    /// Metal mass fraction $Z_k$ (`Z`).
    pub z_mass: Vec<f64>,

    // --- EOS Thermodynamic Quantities (len = nz) ---
    /// Cell mass density $\rho_k = \exp(\ln\rho_k)$ in $\mathrm{g\,cm^{-3}}$ (`rho`).
    pub rho: Vec<f64>,
    /// Cell temperature $T_k = \exp(\ln T_k)$ in K (`T`).
    pub t: Vec<f64>,
    /// Cell gas pressure $P_{\mathrm{gas},k}$ in $\mathrm{dyn\,cm^{-2}}$ (`Pgas`).
    pub pgas: Vec<f64>,
    /// Cell $\ln P_{\mathrm{gas},k}$ (`lnPgas`).
    pub ln_pgas: Vec<f64>,
    /// Cell radiation pressure $P_{\mathrm{rad},k} = \tfrac{1}{3} a T_k^4$ (`Prad`).
    pub prad: Vec<f64>,
    /// Cell total pressure $P_{\mathrm{eos},k} = P_{\mathrm{gas},k} + P_{\mathrm{rad},k}$ (`Peos`).
    pub peos: Vec<f64>,
    /// Cell $\ln P_{\mathrm{eos},k}$ (`lnPeos`).
    pub ln_peos: Vec<f64>,
    /// Cell specific internal energy $e_k$ in $\mathrm{erg\,g^{-1}}$ (`energy`).
    pub energy: Vec<f64>,
    /// Cell $\ln e_k$ (`lnE`).
    pub ln_e: Vec<f64>,
    /// Cell specific entropy $s_k$ (`entropy`): $\mathrm{erg\,g^{-1}\,K^{-1}}$
    /// (`exp(lnS)`) written in EOS/micro (`star/private/micro.f90:470`), and
    /// $k_{\mathrm{B}}$ per baryon (`exp(lnS)/(avo*kerg)`) overwritten in
    /// `do_report` (`star/private/report.f90:278`).
    pub entropy: Vec<f64>,
    /// Cell $\ln s_k$ (`lnS`).
    pub ln_s: Vec<f64>,
    /// Adiabatic temperature gradient $\nabla_{\mathrm{ad},k} = (\partial\ln T/\partial\ln P)_s$ (`grada`).
    pub grada: Vec<f64>,
    /// Specific heat at constant volume $C_{V,k}$ (`Cv`).
    pub cv: Vec<f64>,
    /// Specific heat at constant pressure $C_{P,k}$ (`Cp`).
    pub cp: Vec<f64>,
    /// Density exponent $\chi_{\rho,k} = (\partial\ln P/\partial\ln\rho)_T$ (`chiRho`).
    pub chi_rho: Vec<f64>,
    /// Temperature exponent $\chi_{T,k} = (\partial\ln P/\partial\ln T)_\rho$ (`chiT`).
    pub chi_t: Vec<f64>,
    /// First adiabatic exponent $\Gamma_{1,k} = (\partial\ln P/\partial\ln\rho)_s$ (`gamma1`).
    pub gamma1: Vec<f64>,
    /// Third adiabatic exponent $\Gamma_{3,k}$ (`gamma3`).
    pub gamma3: Vec<f64>,
    /// Electron degeneracy parameter $\eta_k = \mu_e / (k_{\mathrm{B}} T)$ (`eta`).
    pub eta: Vec<f64>,
    /// Coulomb coupling parameter $\Gamma_{\mathrm{Coul},k}$ (`gam`).
    pub gam: Vec<f64>,
    /// Mean molecular weight $\mu_k$ (`mu`).
    pub mu: Vec<f64>,
    /// Logarithm of free electrons per nucleon $\ln n_{e,\mathrm{free}}$ (`lnfree_e`).
    pub lnfree_e: Vec<f64>,
    /// Adiabatic sound speed $c_{s,k} = \sqrt{\Gamma_{1,k} P_k / \rho_k}$ in $\mathrm{cm\,s^{-1}}$ (`csound`).
    pub csound: Vec<f64>,
    /// Raw 26-slot EOS basic results per zone `eos_res[k]` (`res`).
    pub eos_res: Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
    /// Raw 26-slot $\partial/\partial\ln\rho$ EOS partials per zone (`d_dlnd`).
    pub eos_d_dlnd: Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
    /// Raw 26-slot $\partial/\partial\ln T$ EOS partials per zone (`d_dlnT`).
    pub eos_d_dlnt: Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
    /// Cell $\ln P_{\mathrm{eos},k}$ as [`StarAdOrder1`] (`lnPeos_ad`).
    pub ln_peos_ad: Vec<StarAdOrder1>,
    /// Cell $\ln e_k$ as [`StarAdOrder1`] (`lnE_ad`).
    pub ln_e_ad: Vec<StarAdOrder1>,
    /// Cell $\ln s_k$ as [`StarAdOrder1`] (`lnS_ad`).
    pub ln_s_ad: Vec<StarAdOrder1>,

    // --- Opacity and Optical Depth (len = nz) ---
    /// Cell Rosseland mean opacity $\kappa_k$ in $\mathrm{cm^2\,g^{-1}}$ (`opacity`).
    pub opacity: Vec<f64>,
    /// Cell $\partial\kappa_k / \partial\ln\rho_k$ (`d_opacity_dlnd`).
    pub d_opacity_dlnd: Vec<f64>,
    /// Cell $\partial\kappa_k / \partial\ln T_k$ (`d_opacity_dlnT`).
    pub d_opacity_dlnt: Vec<f64>,
    /// Face optical depth $\tau_k$ (`tau`).
    pub tau: Vec<f64>,
    /// Photospheric optical depth base $\tau_{\mathrm{base}}$ (`tau_base`).
    pub tau_base: f64,

    // --- Thermal Neutrinos and Nuclear Reaction Network ---
    /// Cell thermal neutrino energy loss rate $\epsilon_{\nu,\mathrm{thermal},k}$ (`non_nuc_neu`).
    pub non_nuc_neu: Vec<f64>,
    /// Cell $\partial \epsilon_{\nu,\mathrm{thermal},k} / \partial\ln\rho_k$.
    pub d_non_nuc_neu_dlnd: Vec<f64>,
    /// Cell $\partial \epsilon_{\nu,\mathrm{thermal},k} / \partial\ln T_k$.
    pub d_non_nuc_neu_dlnt: Vec<f64>,
    /// Cell nuclear energy generation rate $\epsilon_{\mathrm{nuc},k}$ in $\mathrm{erg\,g^{-1}\,s^{-1}}$ (`eps_nuc`).
    pub eps_nuc: Vec<f64>,
    /// Cell $\partial \epsilon_{\mathrm{nuc},k} / \partial\ln\rho_k$ (`d_epsnuc_dlnd`).
    pub d_epsnuc_dlnd: Vec<f64>,
    /// Cell $\partial \epsilon_{\mathrm{nuc},k} / \partial\ln T_k$ (`d_epsnuc_dlnT`).
    pub d_epsnuc_dlnt: Vec<f64>,
    /// Cell $\partial \epsilon_{\mathrm{nuc},k} / \partial X_{j,k}$ (`len = nz * species`).
    pub d_epsnuc_dx: Vec<f64>,
    /// Cell nuclear neutrino energy loss rate $\epsilon_{\nu,\mathrm{nuc},k}$.
    pub eps_nuc_neu_total: Vec<f64>,
    /// Cell nuclear abundance rate $\dot{X}_{j,k,\mathrm{nuc}}$ (`len = nz * species`).
    pub dxdt_nuc: Vec<f64>,
    /// Cell $\partial \dot{X}_{j,k,\mathrm{nuc}} / \partial\ln\rho_k$ (`len = nz * species`).
    pub d_dxdt_nuc_dlnd: Vec<f64>,
    /// Cell $\partial \dot{X}_{j,k,\mathrm{nuc}} / \partial\ln T_k$ (`len = nz * species`).
    pub d_dxdt_nuc_dlnt: Vec<f64>,
    /// Cell dense nuclear Jacobian $\partial \dot{X}_{i,k} / \partial X_{j,k}$ (`len = nz * species * species`).
    pub d_dxdt_nuc_dx: Vec<f64>,
    /// Cell gravitational energy rate $\epsilon_{\mathrm{grav},k}$ as [`StarAdOrder1`] (`eps_grav_ad`).
    pub eps_grav_ad: Vec<StarAdOrder1>,
    /// Cell mass-loss advection energy rate $\epsilon_{\dot{M},k}$ (`eps_mdot`).
    pub eps_mdot: Vec<f64>,

    // --- Face Gradients, MLT, Mixing, and Brunt-Väisälä (len = nz) ---
    /// Face actual temperature gradient $\nabla_{T,k}$ (`gradT`).
    pub gradt: Vec<f64>,
    /// Face radiative temperature gradient $\nabla_{\mathrm{rad},k}$ (`gradr`).
    pub gradr: Vec<f64>,
    /// Face Ledoux temperature gradient $\nabla_{L,k} = \nabla_{\mathrm{ad},k} + B_k$ (`gradL`).
    pub gradl: Vec<f64>,
    /// Face pressure scale height $H_{P,k}$ in cm (`scale_height`).
    pub scale_height: Vec<f64>,
    /// Face convective velocity $v_{\mathrm{conv},k}$ in $\mathrm{cm\,s^{-1}}$ (`mlt_vc`).
    pub mlt_vc: Vec<f64>,
    /// Face MLT diffusion coefficient $D_{\mathrm{MLT},k}$ in $\mathrm{cm^2\,s^{-1}}$ (`mlt_D`).
    pub mlt_d: Vec<f64>,
    /// Face convective conductivity $c_{\mathrm{dc},k}$ (`mlt_cdc`).
    pub mlt_cdc: Vec<f64>,
    /// Face convective efficiency $\Gamma_{\mathrm{MLT},k}$ (`mlt_Gamma`).
    pub mlt_gamma: Vec<f64>,
    /// Face final Eulerian diffusion coefficient $D_{\mathrm{mix},k}$ in $\mathrm{cm^2\,s^{-1}}$ (`D_mix`).
    pub d_mix: Vec<f64>,
    /// Face convective velocity after boundary/overshoot resolution (`conv_vel`).
    pub conv_vel: Vec<f64>,
    /// Face Lagrangian diffusion coefficient $\sigma_k = (4\pi r_k^2 \rho_{\mathrm{face},k})^2 D_{\mathrm{mix},k} / \overline{\Delta m}_k$ (`sig`).
    pub sig: Vec<f64>,
    /// Face mixing classification (`mixing_type`).
    pub mixing_type: Vec<MixingType>,
    /// Face composition gradient term $B_k$ (`brunt_B`).
    pub brunt_b: Vec<f64>,
    /// Face Brunt-Väisälä frequency squared $N_k^2$ in $\mathrm{s^{-2}}$ (`brunt_N2`).
    pub brunt_n2: Vec<f64>,
    /// Face $\nabla_{T,k}$ with 3-cell stencil partials (`gradT_ad`).
    pub gradt_ad: Vec<StarAdOrder1>,
    /// Face $\nabla_{\mathrm{rad},k}$ with 3-cell stencil partials (`gradr_ad`).
    pub gradr_ad: Vec<StarAdOrder1>,
    /// Face $\nabla_{L,k}$ with 3-cell stencil partials (`gradL_ad`).
    pub gradl_ad: Vec<StarAdOrder1>,
    /// Face $H_{P,k}$ with 3-cell stencil partials (`scale_height_ad`).
    pub scale_height_ad: Vec<StarAdOrder1>,
    /// Face $v_{\mathrm{conv},k}$ with 3-cell stencil partials (`mlt_vc_ad`).
    pub mlt_vc_ad: Vec<StarAdOrder1>,
    /// Face $D_{\mathrm{MLT},k}$ with 3-cell stencil partials (`mlt_D_ad`).
    pub mlt_d_ad: Vec<StarAdOrder1>,
    /// Face $c_{\mathrm{dc},k}$ with 3-cell stencil partials (`mlt_cdc_ad`).
    pub mlt_cdc_ad: Vec<StarAdOrder1>,

    // --- Surface Boundary Conditions ---
    /// Effective temperature $T_{\mathrm{eff}}$ in K (`Teff`), as the last
    /// `set_phot_info` stored it ([`crate::io::report::set_phot_info`]).
    pub teff: f64,
    /// Cached photosphere summary (`photosphere_r`, `photosphere_L`, etc.)
    /// stored by the last `set_phot_info` call
    /// (`star/private/star_utils.f90:1094-1125`).
    #[serde(default)]
    pub photosphere: Option<crate::io::report::PhotosphereInfo>,
    /// Atmosphere surface $\ln P_{\mathrm{surf}}$ and $\ln T_{\mathrm{surf}}$
    /// with their partials in $(L, \ln R, \ln M, \ln \kappa)$, as
    /// `get_surf_PT` returns them (`star/private/hydro_vars.f90:779-1030`).
    /// The surface equations read these (`get_PT_bc_ad`). They hold the
    /// values of the last evaluation of the equations, as `s% T_surf` and
    /// `s% P_surf` do (`star/private/hydro_eqns.f90:854-855`).
    #[serde(default)]
    pub surf_pt: SurfPt,
    /// Diagnostic $\ln P_{\mathrm{surf}}$ with stencil partials, derived from
    /// [`StarModel::surf_pt`] and the cell-1 opacity partials.
    pub ln_peos_surf_ad: StarAdOrder1,
    /// Diagnostic $\ln T_{\mathrm{surf}}$ with stencil partials, derived from
    /// [`StarModel::surf_pt`] and the cell-1 opacity partials.
    pub ln_t_surf_ad: StarAdOrder1,
    /// Surface boundary temperature $T_{\mathrm{surf}}$ (`s% T_surf`, K),
    /// initialized to `0.0` (`star/private/init.f90:698`) and updated at
    /// `set_Teff_info_for_eqns` (`star/private/hydro_vars.f90:416, 464`) and
    /// `get_PT_bc_ad` / `PT_eqns_surf` (`star/private/hydro_eqns.f90:855`,
    /// #1848).
    #[serde(default)]
    pub t_surf: f64,
    /// Surface boundary pressure $P_{\mathrm{surf}}$ (`s% P_surf`,
    /// $\mathrm{erg\,cm^{-3}}$), initialized to `0.0`
    /// (`star/private/init.f90:699`) and updated at
    /// `set_Teff_info_for_eqns` (`star/private/hydro_vars.f90:415, 465`) and
    /// `get_PT_bc_ad` / `PT_eqns_surf` (`star/private/hydro_eqns.f90:854`,
    /// #1848).
    #[serde(default)]
    pub p_surf: f64,
    /// Auxiliary start-of-step thermodynamic arrays, heating channels,
    /// rotational factors, RTI profiles, and EOS composition partials (`aux`).
    pub aux: HydroAuxState,
    /// The `&controls` namelist variables as the last read left them: every
    /// assignment of the run's inlists, then of each mid-run
    /// [`crate::controls::read_controls::star_read_controls`]. Upstream keeps these
    /// in the `ctrls_io` module variables, which persist between reads
    /// (`star/private/ctrls_io.f90:600-711`). `None` for a model not built
    /// from an inlist. Not part of a saved model or photo.
    #[serde(skip)]
    pub controls_namelist:
        Option<crate::controls::read_controls::ControlsNamelist>,
    /// The run this star belongs to, whose rates state and rate-table
    /// cache all its stars share (#1656). Not part of a saved model.
    #[serde(skip, default = "crate::micro::rates_run::current_rates_run")]
    pub rates_run: spyres_net::RatesRun,
    /// The current definition of this star's net (#1656).
    #[serde(skip, default = "crate::micro::rates_run::star_net_definition")]
    pub net_definition: u64,
}

impl StarModel {
    /// Allocates a zero-initialized [`StarModel`] with `nz` zones and the
    /// specified nuclear species `chem_id` list.
    #[must_use]
    pub fn new(
        nz: usize,
        chem_id: Vec<usize>,
        job: StarJobControls,
        controls: StarControls,
    ) -> Self {
        // Match `star_def_init` (`star/private/star_private_def.f90:449`).
        spyres_math::math_init();
        let species = chem_id.len();
        let catalog = NuclideCatalog::builtin_ref();
        let mut iso_names = Vec::with_capacity(species);
        let mut net_iso = vec![None; 7857];
        for (j, &cid) in chem_id.iter().enumerate() {
            let name = catalog
                .get_by_id(cid)
                .map_or_else(|| format!("iso_{cid}"), |n| n.name.clone());
            iso_names.push(name);
            if cid < net_iso.len() {
                net_iso[cid] = Some(j);
            }
        }
        let layout = VarLayout::from_controls(species, &controls);
        let mstar = controls.initial_mass * M_SUN;
        let kap_config = KapConfig {
            zbase: controls.zbase,
            ..KapConfig::default()
        };

        let mut model = Self {
            nz,
            species,
            chem_id,
            iso_names,
            net_iso,
            layout: layout.clone(),
            job: FrozenControls::freeze_initial(
                job,
                "stage_1",
                "star_job",
                "StarModel::new",
            ),
            controls: FrozenControls::freeze_initial(
                controls,
                "stage_1",
                "controls",
                "StarModel::new",
            ),
            eos_config: FrozenControls::freeze_initial(
                EosConfig::default(),
                "stage_1",
                "eos",
                "StarModel::new",
            ),
            kap_config: FrozenControls::freeze_initial(
                kap_config,
                "stage_1",
                "kap",
                "StarModel::new",
            ),
            model_number: 0,
            model_number_old: 0,
            generations: 0,
            init_model_number: 0,
            doing_first_model_of_run: true,
            doing_first_model_after_restart: false,
            star_age: 0.0,
            star_age_old: 0.0,
            time_sec: 0.0,
            time_old_sec: 0.0,
            // `alloc_star_data` and `set_starting_star_data` leave
            // `dt = 0` and `dt_next = 0` (`star/private/init.f90:372, 487,
            // 556-557, 686, 722`); `dt_old` is not set and the module
            // array `star_handles` (`star_data/public/star_data_def.f90:110`)
            // starts zeroed.
            dt: 0.0,
            dt_next: 0.0,
            dt_old: 0.0,
            dt_limit_ratio: 0.0,
            dt_limit_ratio_old: 0.0,
            mstar,
            mstar_start: mstar,
            mstar_old: mstar,
            xmstar: mstar,
            mstar_dot: 0.0,
            m_center: 0.0,
            m_center_old: 0.0,
            // Match `StarModel::new`'s pre-step `mstar_old`/`m_center_old`
            // defaults (`mstar = M_center + xmstar` in
            // `star_data/public/star_data_step_input.inc:26-28`). Upstream
            // leaves `*_old` scalars unset at init
            // (`star/private/init_model.f90:89-91`, `star/private/alloc.f90`)
            // until `new_generation` populates them
            // (`star/private/evolve_support.f90:84-86`), and
            // `set_current_to_old` restores `xmstar = xmstar_old` before
            // `set_m_and_dm` (`star/private/evolve_support.f90:157-159`,
            // `star/private/star_utils.f90:635-648`).
            xmstar_old: mstar,
            r_center: 0.0,
            r_center_old: 0.0,
            l_center: 0.0,
            l_center_old: 0.0,
            v_center: 0.0,
            v_center_old: 0.0,
            k_below_just_added: 1,
            surf_lns: 0.0,
            num_surf_revisions: 0,
            used_extra_iter_in_solver_for_accretion: false,
            using_gold_tolerances: false,
            why_tlim_neg_x: false,
            why_tlim: 0,
            solver_skip_global_corr_coeff_limit: false,
            solver_first_try_of_step: true,
            step_retry_cnt: 0,
            solver_adjust_iter: 0,
            residual_norm: 0.0,
            max_residual: 0.0,
            retry_message: String::new(),
            solver_call_number: 0,
            adjust_j_q: 1.0,
            total_num_solver_iterations: 0,
            total_num_solver_calls: 0,
            num_retries: 0,
            run_counters: crate::state::run_counters::RunCounters::default(),
            history_names: crate::io::history::names::HistoryNames::default(),
            zone_rates: crate::state::zone_rates::ZoneRates::default(),
            num_redos: 0,
            micro_cache_hits: 0,
            micro_cache_misses: 0,
            lnd: vec![0.0; nz],
            ln_t: vec![0.0; nz],
            ln_r: vec![0.0; nz],
            lum: vec![0.0; nz],
            v: vec![0.0; nz],
            u: vec![0.0; nz],
            omega: vec![0.0; nz],
            j_rot: vec![0.0; nz],
            xa: vec![0.0; nz * species],
            xh: vec![0.0; nz * layout.nvar_hydro],
            lnd_start: vec![0.0; nz],
            ln_t_start: vec![0.0; nz],
            ln_r_start: vec![0.0; nz],
            lum_start: vec![0.0; nz],
            v_start: vec![0.0; nz],
            u_start: vec![0.0; nz],
            ln_pgas_start: vec![0.0; nz],
            ln_peos_start: vec![0.0; nz],
            ln_e_start: vec![0.0; nz],
            ln_s_start: vec![0.0; nz],
            gam_start: vec![0.0; nz],
            energy_start: vec![0.0; nz],
            peos_start: vec![0.0; nz],
            non_nuc_neu_start: vec![0.0; nz],
            ye_start: Vec::new(),
            eps_nuc_start: Vec::new(),
            mu_start: Vec::new(),
            lum_by_category_start: Vec::new(),
            xa_start: vec![0.0; nz * species],
            xa_sub_xa_start: Vec::new(),
            xh_start: vec![0.0; nz * layout.nvar_hydro],
            lnd_old: vec![0.0; nz],
            ln_t_old: vec![0.0; nz],
            ln_r_old: vec![0.0; nz],
            lum_old: vec![0.0; nz],
            v_old: vec![0.0; nz],
            u_old: vec![0.0; nz],
            xa_old: vec![0.0; nz * species],
            dq_old: vec![0.0; nz],
            dq: vec![1.0 / (nz.max(1) as f64); nz],
            q: vec![0.0; nz],
            xq: vec![0.0; nz],
            dm: vec![0.0; nz],
            dm_bar: vec![0.0; nz],
            m: vec![0.0; nz],
            m_grav: vec![0.0; nz],
            cgrav: vec![STANDARD_CGRAV; nz],
            grav: vec![0.0; nz],
            r: vec![0.0; nz],
            rmid: vec![0.0; nz],
            abar: vec![0.0; nz],
            zbar: vec![0.0; nz],
            z2bar: vec![0.0; nz],
            z53bar: vec![0.0; nz],
            ye: vec![0.0; nz],
            xh_mass: vec![0.0; nz],
            yhe_mass: vec![0.0; nz],
            z_mass: vec![0.0; nz],
            rho: vec![0.0; nz],
            t: vec![0.0; nz],
            pgas: vec![0.0; nz],
            ln_pgas: vec![0.0; nz],
            prad: vec![0.0; nz],
            peos: vec![0.0; nz],
            ln_peos: vec![0.0; nz],
            energy: vec![0.0; nz],
            ln_e: vec![0.0; nz],
            entropy: vec![0.0; nz],
            ln_s: vec![0.0; nz],
            grada: vec![0.0; nz],
            cv: vec![0.0; nz],
            cp: vec![0.0; nz],
            chi_rho: vec![0.0; nz],
            chi_t: vec![0.0; nz],
            gamma1: vec![0.0; nz],
            gamma3: vec![0.0; nz],
            eta: vec![0.0; nz],
            gam: vec![0.0; nz],
            mu: vec![0.0; nz],
            lnfree_e: vec![0.0; nz],
            csound: vec![0.0; nz],
            eos_res: vec![[0.0; NUM_EOS_BASIC_RESULTS]; nz],
            eos_d_dlnd: vec![[0.0; NUM_EOS_BASIC_RESULTS]; nz],
            eos_d_dlnt: vec![[0.0; NUM_EOS_BASIC_RESULTS]; nz],
            ln_peos_ad: vec![StarAdOrder1::ZERO; nz],
            ln_e_ad: vec![StarAdOrder1::ZERO; nz],
            ln_s_ad: vec![StarAdOrder1::ZERO; nz],
            opacity: vec![0.0; nz],
            d_opacity_dlnd: vec![0.0; nz],
            d_opacity_dlnt: vec![0.0; nz],
            tau: vec![0.0; nz],
            tau_base: 2.0 / 3.0,
            non_nuc_neu: vec![0.0; nz],
            d_non_nuc_neu_dlnd: vec![0.0; nz],
            d_non_nuc_neu_dlnt: vec![0.0; nz],
            eps_nuc: vec![0.0; nz],
            d_epsnuc_dlnd: vec![0.0; nz],
            d_epsnuc_dlnt: vec![0.0; nz],
            d_epsnuc_dx: vec![0.0; nz * species],
            eps_nuc_neu_total: vec![0.0; nz],
            dxdt_nuc: vec![0.0; nz * species],
            d_dxdt_nuc_dlnd: vec![0.0; nz * species],
            d_dxdt_nuc_dlnt: vec![0.0; nz * species],
            d_dxdt_nuc_dx: vec![0.0; nz * species * species],
            eps_grav_ad: vec![StarAdOrder1::ZERO; nz],
            eps_mdot: vec![0.0; nz],
            gradt: vec![0.0; nz],
            gradr: vec![0.0; nz],
            gradl: vec![0.0; nz],
            scale_height: vec![0.0; nz],
            mlt_vc: vec![0.0; nz],
            mlt_d: vec![0.0; nz],
            mlt_cdc: vec![0.0; nz],
            mlt_gamma: vec![0.0; nz],
            d_mix: vec![0.0; nz],
            conv_vel: vec![0.0; nz],
            sig: vec![0.0; nz],
            mixing_type: vec![MixingType::NoMixing; nz],
            brunt_b: vec![0.0; nz],
            brunt_n2: vec![0.0; nz],
            gradt_ad: vec![StarAdOrder1::ZERO; nz],
            gradr_ad: vec![StarAdOrder1::ZERO; nz],
            gradl_ad: vec![StarAdOrder1::ZERO; nz],
            scale_height_ad: vec![StarAdOrder1::ZERO; nz],
            mlt_vc_ad: vec![StarAdOrder1::ZERO; nz],
            mlt_d_ad: vec![StarAdOrder1::ZERO; nz],
            mlt_cdc_ad: vec![StarAdOrder1::ZERO; nz],
            // `s% Teff = -1  ! need to calculate it` (`star/private/init.f90:708`).
            teff: -1.0,
            photosphere: None,
            surf_pt: SurfPt::default(),
            ln_peos_surf_ad: StarAdOrder1::ZERO,
            ln_t_surf_ad: StarAdOrder1::ZERO,
            // `s% T_surf = 0`, `s% P_surf = 0`
            // (`star/private/init.f90:698-699`).
            t_surf: 0.0,
            p_surf: 0.0,
            aux: HydroAuxState::new(nz, species),
            controls_namelist: None,
            rates_run: crate::micro::rates_run::current_rates_run(),
            net_definition: crate::micro::rates_run::star_net_definition(),
        };
        // `allocate_star_info_arrays` sets
        // `s% alpha_mlt(1:nz) = s% mixing_length_alpha`
        // (`star/private/alloc.f90:980-984`).
        model
            .aux
            .mixing
            .alpha_mlt
            .fill(model.controls.mixing_length_alpha);
        // `fill_arrays_with_NaNs` is only supported at `.false.`
        // (`inlist/inventory/star_controls.rs:62`).
        model.aux.init_report_zone_arrays(
            nz,
            false,
            model.controls.mix_wind.zero_when_allocate,
        );
        // The case's `other_*` hooks are set on the star in `extras_controls`,
        // before any model is built or loaded
        // (`star/job/run_star_support.f90:429-459`).
        crate::init::job_init::apply_active_extras_hooks(&mut model);
        model
    }

    /// Returns the species mass-fraction slice `xa[k, 0..species]` for cell `k`.
    #[must_use]
    #[inline]
    pub fn cell_xa(&self, k: usize) -> &[f64] {
        &self.xa[k * self.species..(k + 1) * self.species]
    }

    /// Returns the mutable species mass-fraction slice `xa[k, 0..species]` for cell `k`.
    #[inline]
    pub fn cell_xa_mut(&mut self, k: usize) -> &mut [f64] {
        &mut self.xa[k * self.species..(k + 1) * self.species]
    }

    /// Surface luminosity in solar luminosities ($L_0 / L_\odot$).
    #[must_use]
    #[inline]
    pub fn surface_l_lsun(&self) -> f64 {
        self.lum.first().copied().unwrap_or(0.0) / L_SUN
    }

    /// Surface radius in solar radii ($r_0 / R_\odot$).
    #[must_use]
    #[inline]
    pub fn surface_r_rsun(&self) -> f64 {
        spyres_math::exp(self.ln_r.first().copied().unwrap_or(0.0)) / R_SUN
    }

    /// Returns the approximate live heap byte size of this [`StarModel`].
    #[must_use]
    pub fn heap_bytes(&self) -> usize {
        use std::mem::size_of_val;
        let prim_bytes = crate::state::primary_state::primary_heap_bytes(self);
        let extra_f64: usize = [
            &self.abar,
            &self.zbar,
            &self.z2bar,
            &self.z53bar,
            &self.ye,
            &self.xh_mass,
            &self.yhe_mass,
            &self.z_mass,
            &self.rho,
            &self.t,
            &self.pgas,
            &self.ln_pgas,
            &self.prad,
            &self.peos,
            &self.ln_peos,
            &self.ln_e,
            &self.entropy,
            &self.ln_s,
            &self.grada,
            &self.cv,
            &self.cp,
            &self.chi_rho,
            &self.chi_t,
            &self.gamma1,
            &self.gamma3,
            &self.eta,
            &self.gam,
            &self.gam_start,
            &self.mu,
            &self.lnfree_e,
            &self.csound,
            &self.opacity,
            &self.d_opacity_dlnd,
            &self.d_opacity_dlnt,
            &self.tau,
            &self.non_nuc_neu,
            &self.d_non_nuc_neu_dlnd,
            &self.d_non_nuc_neu_dlnt,
            &self.d_epsnuc_dlnd,
            &self.d_epsnuc_dlnt,
            &self.d_epsnuc_dx,
            &self.eps_nuc_neu_total,
            &self.d_dxdt_nuc_dlnd,
            &self.d_dxdt_nuc_dlnt,
            &self.d_dxdt_nuc_dx,
            &self.aux.eos_frac_pc,
            &self.aux.latent_ddlnrho,
            &self.aux.latent_ddlnt,
            &self.aux.d_eps_grav_dx,
            &self.aux.dln_e_dxa_for_partials,
            &self.aux.dln_peos_dxa_for_partials,
            &self.aux.am_sig_omega,
            &self.aux.am_sig_j,
            &self.aux.extra_jdot,
            &self.aux.extra_omegadot,
            &self.aux.d_extra_jdot_domega_m1,
            &self.aux.d_extra_jdot_domega_00,
            &self.aux.d_extra_jdot_domega_p1,
            &self.aux.d_extra_omegadot_domega_m1,
            &self.aux.d_extra_omegadot_domega_00,
            &self.aux.d_extra_omegadot_domega_p1,
            &self.aux.edv,
            &self.aux.extra_diffusion_factor,
            &self.aux.e_field,
            &self.aux.g_field_element_diffusion,
            &self.aux.diffusion_d_self,
            &self.aux.typical_charge,
            &self.aux.v_rad,
            &self.aux.g_rad,
            &self.aux.diffusion_dx,
            &self.aux.max_abs_xa_corr,
        ]
        .into_iter()
        .map(|v| size_of_val(v.as_slice()))
        .sum();
        let ad_bytes: usize = [
            &self.ln_peos_ad,
            &self.ln_e_ad,
            &self.ln_s_ad,
            &self.eps_grav_ad,
            &self.gradt_ad,
            &self.gradr_ad,
            &self.gradl_ad,
            &self.scale_height_ad,
            &self.mlt_vc_ad,
            &self.mlt_d_ad,
            &self.mlt_cdc_ad,
            &self.aux.eq_ad,
            &self.aux.chi_ad,
            &self.aux.u_face_ad,
            &self.aux.p_face_ad,
            &self.aux.extra_grav,
            &self.aux.extra_pressure,
            &self.aux.uq_ad,
        ]
        .into_iter()
        .map(|v| size_of_val(v.as_slice()))
        .sum();
        let eos_raw = size_of_val(self.eos_res.as_slice())
            + size_of_val(self.eos_d_dlnd.as_slice())
            + size_of_val(self.eos_d_dlnt.as_slice())
            + size_of_val(self.aux.kap_frac.as_slice())
            + size_of_val(self.aux.nonnucneu_channels.as_slice());
        prim_bytes
            + extra_f64
            + ad_bytes
            + eos_raw
            + size_of_val(self.net_iso.as_slice())
    }

    fn validate_v_flag_buffers(&self, enable_v: bool) -> Result<(), StarError> {
        let expected_xh = self.nz * self.layout.nvar_hydro;
        if self.xh.len() != expected_xh {
            return Err(StarError::InvalidInput(format!(
                "set_v_flag: xh length {} != nz ({}) * nvar_hydro ({})",
                self.xh.len(),
                self.nz,
                self.layout.nvar_hydro,
            )));
        }
        if self.xh_start.len() != expected_xh {
            return Err(StarError::InvalidInput(format!(
                "set_v_flag: xh_start length {} != nz ({}) * nvar_hydro ({})",
                self.xh_start.len(),
                self.nz,
                self.layout.nvar_hydro,
            )));
        }
        let check_old = self.generations > 1 && self.dq_old.len() == self.nz;
        if self.v.len() != self.nz
            || self.v_start.len() != self.nz
            || (check_old && self.v_old.len() != self.nz)
        {
            return Err(StarError::InvalidInput(format!(
                "set_v_flag: velocity vector lengths (v={}, v_start={}, v_old={}) must match nz ({})",
                self.v.len(),
                self.v_start.len(),
                self.v_old.len(),
                self.nz,
            )));
        }
        if enable_v && self.controls.u_flag {
            if self.layout.i_u.is_none() {
                return Err(StarError::InvalidInput(String::from(
                    "set_v_flag: u_flag is set but layout.i_u is None",
                )));
            }
            if self.u.len() != self.nz
                || self.u_start.len() != self.nz
                || (check_old && self.u_old.len() != self.nz)
            {
                return Err(StarError::InvalidInput(format!(
                    "set_v_flag: u-velocity vector lengths (u={}, u_start={}, u_old={}) must match nz ({})",
                    self.u.len(),
                    self.u_start.len(),
                    self.u_old.len(),
                    self.nz,
                )));
            }
        }
        if !enable_v && self.layout.i_v.is_none() {
            return Err(StarError::InvalidInput(String::from(
                "set_v_flag(false): v_flag is set but layout.i_v is None",
            )));
        }
        Ok(())
    }

    /// Toggles `controls.v_flag` by shifting columns in `xh` and `xh_start`,
    /// updates `layout`, and sets `aux.need_to_setvars = true`
    /// (`star/private/set_flags.f90:31-119`, `star/private/alloc.f90:2435`).
    ///
    /// Preserves all non-velocity columns of `xh` and `xh_start` bit-for-bit
    /// without repacking or clamping (`RSP2` / `RTI` columns remain intact).
    /// When enabling `v_flag` while `u_flag` is set, computes face velocities
    /// from `xh[:, i_u]` (`v[0] = xh[0, i_u]`,
    /// `v[k] = 0.5 * (xh[k - 1, i_u] + xh[k, i_u])`, `set_flags.f90:71-76`),
    /// clears `controls.u_flag` (`:92-94`, `:122-219`), and also stores them in
    /// `self.v` (unlike `set_flags.f90:71-76`, where upstream relies on
    /// `update_vars` -> `unpack_xh` at `hydro_vars.f90:226,331-335`,
    /// `SPYRES`'s `hydro_vars::set_vars` copies `self.v` into
    /// `self.v_start` without calling `unpack_xh`). Enabling `v_flag` zeroes
    /// `v_center` (`set_flags.f90:68`), `v_start` (matching `insert(xh_start)`
    /// zeroing `xh_start(i_v, 1:nz)` at `:70,116`), and `v` in the non-`u_flag`
    /// path (`:78-85`). Disabling `v_flag` (or clearing `u_flag`) leaves
    /// `v`/`v_start` (and `u`/`u_start`) untouched, matching
    /// `set_flags.f90:51-55,146-150` (every `spyres-star` reader gates on
    /// `controls.v_flag` / `controls.u_flag`).
    ///
    /// Zeroes `v_old` (and `u_old` when clearing `u_flag`) only when
    /// `generations > 1 && dq_old.len() == nz`: `StarModel` holds no separate
    /// packed `xh_old` vector (`restore_from_old` copies `v_old`/`u_old` and
    /// calls `pack_xh`, equivalent to `evolve_support.f90:147-194`), so this
    /// is the `StarModel` equivalent of upstream's `del(s% xh_old)` /
    /// `insert(s% xh_old)` column operations (`set_flags.f90:54,87,101,111,116,149`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] without modifying `self` when
    /// `xh`, `xh_start`, or velocity buffer lengths do not match
    /// `nz` / `layout.nvar_hydro`, or when `layout.i_v` / `layout.i_u` is
    /// inconsistent with `controls`.
    pub fn set_v_flag(&mut self, v_flag: bool) -> Result<(), StarError> {
        if self.controls.v_flag == v_flag {
            return Ok(());
        }
        self.validate_v_flag_buffers(v_flag)?;
        let nz = self.nz;
        let old_u_flag = self.controls.u_flag;
        let old_nvar = self.layout.nvar_hydro;
        let update_old = self.generations > 1 && self.dq_old.len() == nz;
        let new_layout = VarLayout::with_flags(
            self.species,
            v_flag,
            if v_flag { false } else { self.controls.u_flag },
            self.controls.rsp2_flag,
            self.controls.rti_flag,
        )
        .with_w_div_wc(self.controls.w_div_wc_flag);

        if v_flag {
            let i_v = new_layout.i_v.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "set_v_flag(true): new layout missing i_v",
                ))
            })?;
            if self.controls.u_flag {
                let i_u_old = self.layout.i_u.ok_or_else(|| {
                    StarError::InvalidInput(String::from(
                        "set_v_flag: missing layout.i_u",
                    ))
                })?;
                let mid_nvar = old_nvar + 1;
                let i_u_shifted =
                    if i_u_old >= i_v { i_u_old + 1 } else { i_u_old };
                let mut xh_mid =
                    shift_insert_hydro_col(&self.xh, nz, old_nvar, i_v);
                let xh_start_mid =
                    shift_insert_hydro_col(&self.xh_start, nz, old_nvar, i_v);
                if nz > 0 {
                    let v0 = xh_mid[i_u_shifted];
                    xh_mid[i_v] = v0;
                    // Upstream writes `xh(i_v, k)` only and relies on
                    // `update_vars -> unpack_xh` (`hydro_vars.f90:226,331-335`),
                    // but `hydro_vars::set_vars` copies `v -> v_start` without
                    // unpacking `xh`, so `self.v` must stay synced here.
                    self.v[0] = v0;
                    for k in 1..nz {
                        let u_m1 = xh_mid[(k - 1) * mid_nvar + i_u_shifted];
                        let u_00 = xh_mid[k * mid_nvar + i_u_shifted];
                        let v_k = 0.5 * (u_m1 + u_00);
                        xh_mid[k * mid_nvar + i_v] = v_k;
                        self.v[k] = v_k;
                    }
                }
                self.xh =
                    shift_del_hydro_col(&xh_mid, nz, mid_nvar, i_u_shifted);
                self.xh_start = shift_del_hydro_col(
                    &xh_start_mid,
                    nz,
                    mid_nvar,
                    i_u_shifted,
                );
                self.with_internal_controls_diff(
                    "set_flags:u_flag:l149",
                    "star/private/set_flags.f90:146-150",
                    |c| c.u_flag = false,
                );
                // Equivalent to `del(s% xh_old)` (`set_flags.f90:149`); `u` and
                // `u_start` stay untouched as in `set_flags.f90:146-150`.
                if update_old {
                    self.u_old.fill(0.0);
                }
            } else {
                self.xh = shift_insert_hydro_col(&self.xh, nz, old_nvar, i_v);
                self.xh_start =
                    shift_insert_hydro_col(&self.xh_start, nz, old_nvar, i_v);
                self.v.fill(0.0);
            }
            self.v_center = 0.0;
            // Keeps `v_start` aligned with `insert(s% xh_start)` zeroing
            // `xh_start(i_v, :)` (`set_flags.f90:70,116`) before `set_vars`.
            self.v_start.fill(0.0);
            // Equivalent to `insert(s% xh_old)` (`set_flags.f90:87,111,116`).
            if update_old {
                self.v_old.fill(0.0);
            }
        } else {
            let i_v = self.layout.i_v.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "set_v_flag(false): missing layout.i_v",
                ))
            })?;
            self.xh = shift_del_hydro_col(&self.xh, nz, old_nvar, i_v);
            self.xh_start =
                shift_del_hydro_col(&self.xh_start, nz, old_nvar, i_v);
            // Equivalent to `del(s% xh_old)` (`set_flags.f90:54,101`); `v` and
            // `v_start` stay untouched as in `set_flags.f90:51-55`.
            if update_old {
                self.v_old.fill(0.0);
            }
        }

        self.with_internal_controls_diff(
            "set_flags:v_flag",
            "star/private/set_flags.f90",
            |c| c.v_flag = v_flag,
        );
        self.layout = new_layout;
        if self.layout.nvar_hydro != old_nvar || (v_flag && old_u_flag) {
            self.set_prev_mesh_species_or_nvar_hydro_changed(true);
        }
        // `set_var_info` sets `s% need_to_setvars = .true.` (`alloc.f90:2435`).
        self.aux.need_to_setvars = true;
        Ok(())
    }

    /// Toggles `controls.u_flag` by inserting or deleting the cell velocity
    /// column `i_u` in `xh` and `xh_start` (`star_set_u_flag`,
    /// `star/public/star_lib.f90:883-889`; `set_u_flag`,
    /// `star/private/set_flags.f90:122-219`), updates `layout`, and sets
    /// `aux.need_to_setvars = true` (`set_var_info`, `alloc.f90:2435`).
    ///
    /// Turning `u_flag` on inserts a zero column at `i_u`, which upstream's
    /// `set_var_info` places right after `i_v` when `v_flag` is also set
    /// (`alloc.f90:2301-2437`). With `v_flag` set, the cell velocities
    /// come from the face velocities, `u(k) = (v(k) + v(k+1))/2` and
    /// `u(nz) = (v(nz) + v_center)/2` (`set_flags.f90:165-171`), and then
    /// `set_v_flag(.false.)` removes the `v` column (`:184-186`, `:51-55`),
    /// leaving `v` and `v_start` untouched and zeroing `v_old` as
    /// [`Self::set_v_flag`] does. Without `v_flag` the column stays zero
    /// (`:172-176`). Upstream writes only `xh(i_u, :)` and relies on a later
    /// `unpack_xh`; as in [`Self::set_v_flag`], `self.u` is set to the same
    /// values here. `insert(s% xh_start)` zeroes the new `xh_start` column;
    /// `u_start` is left alone, as upstream never sets `s% u_start` here.
    /// `u_face_ad` and `P_face_ad` are filled with zeros (`:178-179`).
    ///
    /// Turning `u_flag` off deletes the `i_u` column and leaves `u` and
    /// `u_start` untouched (`:146-150`). In both directions `u_old` is
    /// zeroed when `generations > 1 && dq_old.len() == nz`, the `StarModel`
    /// equivalent of `del`/`insert(s% xh_old)` (`:149`, `:177`).
    ///
    /// # Errors
    /// Returns [`StarError::InvalidInput`] without modifying `self` when
    /// `xh`, `xh_start`, or the cell-velocity buffers do not match
    /// `nz` / `layout.nvar_hydro`, or when `layout.i_u` / `layout.i_v` is
    /// inconsistent with `controls`.
    pub fn set_u_flag(&mut self, u_flag: bool) -> Result<(), StarError> {
        if self.controls.u_flag == u_flag {
            return Ok(());
        }
        let nz = self.nz;
        let old_nvar = self.layout.nvar_hydro;
        let update_old = self.generations > 1 && self.dq_old.len() == nz;
        if self.xh.len() != nz * old_nvar
            || self.xh_start.len() != nz * old_nvar
        {
            return Err(StarError::InvalidInput(format!(
                "set_u_flag: xh/xh_start lengths ({}, {}) != nz ({nz}) * \
                 nvar_hydro ({old_nvar})",
                self.xh.len(),
                self.xh_start.len(),
            )));
        }
        if self.u.len() != nz
            || self.u_start.len() != nz
            || (update_old && self.u_old.len() != nz)
        {
            return Err(StarError::InvalidInput(format!(
                "set_u_flag: u-velocity vector lengths (u={}, u_start={}, \
                 u_old={}) must match nz ({nz})",
                self.u.len(),
                self.u_start.len(),
                self.u_old.len(),
            )));
        }
        let v_flag = self.controls.v_flag;
        if u_flag {
            if v_flag
                && (self.layout.i_v.is_none()
                    || self.v.len() != nz
                    || (update_old && self.v_old.len() != nz))
            {
                return Err(StarError::InvalidInput(String::from(
                    "set_u_flag(true): v_flag is set but layout.i_v or the \
                     v buffers do not match",
                )));
            }
            // `set_var_info` with both flags set: `i_u` follows `i_v`, or
            // `i_lum` without `v_flag`.
            let i_u = self.layout.i_v.map_or(self.layout.i_lum + 1, |i| i + 1);
            let mid_nvar = old_nvar + 1;
            let mut xh = shift_insert_hydro_col(&self.xh, nz, old_nvar, i_u);
            let mut xh_start =
                shift_insert_hydro_col(&self.xh_start, nz, old_nvar, i_u);
            if let (true, Some(i_v)) = (v_flag, self.layout.i_v) {
                for k in 0..nz {
                    let v_p1 = if k + 1 < nz {
                        xh[(k + 1) * mid_nvar + i_v]
                    } else {
                        self.v_center
                    };
                    xh[k * mid_nvar + i_u] =
                        0.5 * (xh[k * mid_nvar + i_v] + v_p1);
                }
            }
            for k in 0..nz {
                self.u[k] = xh[k * mid_nvar + i_u];
            }
            if update_old {
                self.u_old.fill(0.0);
            }
            self.aux.u_face_ad.clear();
            self.aux.u_face_ad.resize(nz, StarAdOrder1::ZERO);
            self.aux.p_face_ad.clear();
            self.aux.p_face_ad.resize(nz, StarAdOrder1::ZERO);
            if let (true, Some(i_v)) = (v_flag, self.layout.i_v) {
                // `set_v_flag(id, .false., ierr)` (`set_flags.f90:184-186`):
                // `del` the `v` column of `xh`, `xh_start` and `xh_old`.
                xh = shift_del_hydro_col(&xh, nz, mid_nvar, i_v);
                xh_start = shift_del_hydro_col(&xh_start, nz, mid_nvar, i_v);
                if update_old {
                    self.v_old.fill(0.0);
                }
                self.with_internal_controls_diff(
                    "set_flags:v_flag:l184",
                    "star/private/set_flags.f90:184-186",
                    |c| c.v_flag = false,
                );
            }
            self.xh = xh;
            self.xh_start = xh_start;
        } else {
            let i_u = self.layout.i_u.ok_or_else(|| {
                StarError::InvalidInput(String::from(
                    "set_u_flag(false): u_flag is set but layout.i_u is None",
                ))
            })?;
            self.xh = shift_del_hydro_col(&self.xh, nz, old_nvar, i_u);
            self.xh_start =
                shift_del_hydro_col(&self.xh_start, nz, old_nvar, i_u);
            if update_old {
                self.u_old.fill(0.0);
            }
        }
        self.with_internal_controls_diff(
            "set_flags:u_flag",
            "star/private/set_flags.f90",
            |c| c.u_flag = u_flag,
        );
        self.layout = VarLayout::with_flags(
            self.species,
            self.controls.v_flag,
            u_flag,
            self.controls.rsp2_flag,
            self.controls.rti_flag,
        )
        .with_w_div_wc(self.controls.w_div_wc_flag);
        if self.layout.nvar_hydro != old_nvar || (u_flag && v_flag) {
            self.set_prev_mesh_species_or_nvar_hydro_changed(true);
        }
        self.aux.need_to_setvars = true;
        Ok(())
    }
}

fn shift_del_hydro_col(
    xs: &[f64],
    nz: usize,
    old_nvar: usize,
    col: usize,
) -> Vec<f64> {
    let new_nvar = old_nvar - 1;
    let mut out = vec![0.0; nz * new_nvar];
    for k in 0..nz {
        let src = k * old_nvar;
        let dst = k * new_nvar;
        out[dst..(dst + col)].copy_from_slice(&xs[src..(src + col)]);
        out[(dst + col)..(dst + new_nvar)]
            .copy_from_slice(&xs[(src + col + 1)..(src + old_nvar)]);
    }
    out
}

fn shift_insert_hydro_col(
    xs: &[f64],
    nz: usize,
    old_nvar: usize,
    col: usize,
) -> Vec<f64> {
    let new_nvar = old_nvar + 1;
    let mut out = vec![0.0; nz * new_nvar];
    for k in 0..nz {
        let src = k * old_nvar;
        let dst = k * new_nvar;
        out[dst..(dst + col)].copy_from_slice(&xs[src..(src + col)]);
        out[(dst + col + 1)..(dst + new_nvar)]
            .copy_from_slice(&xs[(src + col)..(src + old_nvar)]);
    }
    out
}
