// SPDX-License-Identifier: GPL-3.0-or-later
//! Auxiliary start-of-step thermodynamic arrays, heating channels, turbulent
//! work/viscosity variables, rotational distortion factors, Rayleigh-Taylor
//! instability (RTI) profiles, and EOS composition partial derivatives on
//! [`crate::StarModel`] (`star_data_step_work.inc` and `star/private/alloc.f90`).

use crate::state::aux_hooks::{
    BinaryOtherTorqueHandle, OtherAdjustMltGradtFractionHandle,
    OtherAfterSolverSetmatrixHandle, OtherBeforeStructBurnMixHandle,
    OtherOvershootingSchemeHandle, OtherSolverMonitorHandle,
    OtherSurfacePtHandle, StarModelHookHandle, StepHistoryScalars,
    TidalDeformationHandle,
};
use crate::state::star_ad::{StarAdExt, StarAdOrder1};

/// Unset marker for [`HydroAuxState::pvsc_start`]: `s% Pvsc_start(k) = -1d99`
/// (`star/private/struct_burn_mix.f90:313`).
pub const PVSC_START_UNSET: f64 = -1.0e99;

/// Signalling NaN filled into real arrays by `set_nan` when
/// `fill_arrays_with_NaNs` is `.true.` (`utils/private/utils_nan_dp.f90:33`,
/// `star/private/alloc.f90:1756, 1785`).
pub(crate) const MESA_ALLOC_SNAN: f64 = f64::from_bits(0x7FF0_0000_0000_0001);

fn alloc_report_zone_array(
    nz: usize,
    fill_arrays_with_nans: bool,
    zero_when_allocate: bool,
) -> Vec<f64> {
    if fill_arrays_with_nans {
        vec![MESA_ALLOC_SNAN; nz]
    } else if zero_when_allocate {
        vec![0.0; nz]
    } else {
        Vec::new()
    }
}

const fn default_k_below_const_q() -> usize {
    1
}

const fn need_to_setvars_default() -> bool {
    true
}

/// A nonzero upstream `ierr` left by the solver (`HydroAuxState::solver_ierr`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum SolverIerr {
    /// The code upstream would hold.
    Known(i32),
    /// A nonzero code that SPYRES does not carry.
    Unknown,
}

/// Auxiliary hydrodynamic, thermodynamic, and heating state vectors for
/// `spyres-star` (`star_data_step_work.inc`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct HydroAuxState {
    /// Whether the model is currently in an initialization relaxation phase
    /// (`doing_relax` in `star_data_def.f90`).
    pub doing_relax: bool,
    /// Target of a running `do_relax_entropy`, whose
    /// `entropy_relax_other_energy` is installed as `other_energy`
    /// (`star/private/relax.f90:761`). `None` outside that relax.
    #[serde(skip)]
    pub relax_entropy: Option<crate::init::relax_entropy::RelaxEntropyTarget>,
    /// `doing_finish_load_model`: true while `finish_load_model` runs
    /// `set_vars` and the Brunt-Vaisala update
    /// (`star/private/read_model.f90:161-199`).
    #[serde(default)]
    pub doing_finish_load_model: bool,
    /// `need_to_setvars` (`star_data_step_work.inc`), as far as it is ported:
    /// `false` only after `relax_composition_adjust_model` has changed `xa`
    /// without asking for new variables, so the `set_vars_if_needed` calls
    /// before the solve and the solver's evaluation before its first
    /// iteration keep the microphysics from before the change
    /// (`star/private/evolve.f90:580-666`,
    /// `star/private/solver_support.f90:108-118`). Everywhere else the
    /// variables are recomputed whenever they are set, so it stays `true`.
    #[serde(default = "need_to_setvars_default")]
    pub need_to_setvars: bool,
    /// Rotational mixing coefficients and their inputs from the last
    /// `set_rotation_mixing_info` / `set_grads` (recomputed by every
    /// `set_mixing_info`, so not stored in photos).
    #[serde(skip)]
    pub rotmix: crate::rotation::mix_info::RotMixArrays,
    /// Spruit-Tayler start-of-step state for its time smoothing
    /// (`D_ST_start`, `prev_mesh_D_ST_start`, ...).
    #[serde(default)]
    pub st_start: crate::rotation::mix_info::StStartInfo,
    /// Whether the model is currently inside `do_struct_burn_mix`
    /// (`doing_struct_burn_mix` in `star_data_step_work.inc`).
    pub doing_struct_burn_mix: bool,
    /// `doing_solver_iterations`: set by `newt` around the call to `solver`
    /// (`star/private/struct_burn_mix.f90:788, 795`), which also turns the
    /// high-temperature rate warning off for that span (`:789-796`).
    #[serde(default)]
    pub doing_solver_iterations: bool,
    /// The upstream `ierr` the solver's evaluation or exit left
    /// (`eval_equations`, `star/private/solver_support.f90:89-163`, and the
    /// `ierr` `hydro_solver_step` returns, `star/private/struct_burn_mix.f90:571`):
    /// `None` for `ierr = 0`, `Some(SolverIerr::Known(code))` for a known nonzero code,
    /// `Some(SolverIerr::Unknown)` for a nonzero code SPYRES does not carry. Reset at each
    /// evaluation and at each solve.
    #[serde(default)]
    pub solver_ierr: Option<SolverIerr>,
    /// Set by the solver partials self-test before it perturbs the
    /// variables, so `set_vars_for_solver` skips `edit_lnR`
    /// (`doing_check_partials`, `star/private/star_solver.f90:654`,
    /// `star/private/solver_support.f90:1075`).
    #[serde(default)]
    pub doing_check_partials: bool,
    /// Current Newton iteration of the hydro solve (`solver_iter` in
    /// `star_data_step_work.inc`): `0` before the first iteration and outside
    /// the solver, set by `star_solver.f90:191,284,610` and reset to `0` by
    /// `struct_burn_mix.f90:207` and `evolve.f90:2009,2019`.
    #[serde(default)]
    pub solver_iter: usize,
    /// `s% solver_test_partials_val` and `s% solver_test_partials_dval_dx`:
    /// set by the EOS, opacity and network self-test hooks
    /// (`star/private/micro.f90:372-375`,
    /// `star/private/kap_support.f90:406-409, 501-504`,
    /// `star/private/net.f90:289-292`) and read by `solver_test_partials`
    /// when no equation is named (`star/private/star_solver.f90:1162-1190,
    /// 1567`). `star_handles` is static storage
    /// (`star_data/public/star_data_def.f90`) and no routine resets these,
    /// so they start at zero and keep the last value stored.
    #[serde(default)]
    pub solver_test_partials_val: f64,
    /// See `solver_test_partials_val`.
    #[serde(default)]
    pub solver_test_partials_dval_dx: f64,
    /// `s% solver_test_partials_var` and `s% solver_test_partials_dx_sink`,
    /// set in `do1_net` when `solver_test_net_partials`
    /// (`star/private/net.f90:212-225`); zero at start.
    #[serde(default)]
    pub solver_test_partials_var: i64,
    /// See `solver_test_partials_var`.
    #[serde(default)]
    pub solver_test_partials_dx_sink: i64,
    /// Cumulative count of `set_solver_vars` invocations (`num_solver_setvars`,
    /// `star/private/solver_support.f90:804`).
    #[serde(default)]
    pub num_solver_setvars: usize,
    /// Total integrated model energy $E_{\mathrm{tot}}$ in $\mathrm{erg}$
    /// (`total_energy` in `star_data_step_work.inc`).
    pub total_energy: f64,
    /// Total internal energy in $\mathrm{erg}$ on the new mesh at the start of
    /// the step (`total_internal_energy_old`, set by
    /// `eval_total_energy_integrals` at `evolve.f90:420-431` and read by
    /// `set_energy_eqn_scal`, `star_utils.f90:3693`). `None` until the step
    /// driver records it; upstream leaves it undefined until then (NaN only
    /// with `fill_arrays_with_NaNs`, `evolve.f90:62-65, 245`).
    #[serde(default)]
    pub total_internal_energy_start: Option<f64>,
    /// Cumulative global energy conservation error in $\mathrm{erg}$
    /// (`cumulative_energy_error` in `star_data_step_work.inc`).
    pub cumulative_energy_error: f64,
    /// Internal energy change from operator-split composition change at fixed
    /// $(\rho, T)$ (`non_epsnuc_energy_change_from_split_burn`).
    pub non_epsnuc_energy_change_from_split_burn: f64,
    /// Start-of-step specific heat at constant pressure $C_{P,\mathrm{start},k}$ (`Cp_start`).
    pub cp_start: Vec<f64>,
    /// Start-of-step adiabatic temperature gradient $\nabla_{\mathrm{ad,start},k}$ (`grada_start`).
    pub grada_start: Vec<f64>,
    /// Start-of-step temperature exponent $\chi_{T,\mathrm{start},k}$ (`chiT_start`).
    pub chi_t_start: Vec<f64>,
    /// Start-of-step density exponent $\chi_{\rho,\mathrm{start},k}$ (`chiRho_start`).
    pub chi_rho_start: Vec<f64>,
    /// Start-of-step specific heat at constant volume
    /// $C_{V,\mathrm{start},k}$ in $\mathrm{erg\,g^{-1}\,K^{-1}}$ (`Cv_start`).
    #[serde(default)]
    pub cv_start: Vec<f64>,
    /// Start-of-step internal energy density derivative
    /// $(\partial e/\partial\rho)_{T,\mathrm{start},k}$ in
    /// $\mathrm{erg\,cm^{3}\,g^{-2}}$ (`dE_dRho_start`).
    #[serde(default)]
    pub de_drho_start: Vec<f64>,
    /// Per-cell unscaled energy-equation residual `-dm(k) * dt * resid_ad`
    /// in $\mathrm{erg}$ (`ergs_error`, `star/private/hydro_energy.f90:114`).
    #[serde(default)]
    pub ergs_error: Vec<f64>,
    /// Per-face drag acceleration `dvdt_drag(k)` in $\mathrm{cm\,s^{-2}}$ as
    /// recorded by the last momentum-equation evaluation
    /// (`star/private/hydro_momentum.f90:400,424-427`,
    /// `star/private/hydro_eqns.f90:750-755`); output only.
    #[serde(default)]
    pub dvdt_drag: Vec<f64>,
    /// Per-cell composition term of `eps_grav`,
    /// `eps_grav_composition_term(k)` in $\mathrm{erg\,g^{-1}\,s^{-1}}$,
    /// as the last `eval_eps_grav` evaluation that computed it recorded it
    /// (`star/private/eps_grav.f90:374`); output only.
    #[serde(default)]
    pub eps_grav_composition_term: Vec<f64>,
    /// Per-face Levermore & Pomraning flux ratio `flux_limit_R(k)` as the
    /// last `dPrad/dm` temperature equation recorded it
    /// (`star/private/hydro_temperature.f90:111-118`); output only.
    #[serde(default)]
    pub flux_limit_r: Vec<f64>,
    /// Per-face flux limiter `flux_limit_lambda(k)`, recorded with
    /// [`Self::flux_limit_r`] (`hydro_temperature.f90:112-123`).
    #[serde(default)]
    pub flux_limit_lambda: Vec<f64>,
    /// Per-cell opacity multiplier `extra_opacity_factor(k)`: the
    /// `other_opacity_factor` hook's values under `use_other_opacity_factor`,
    /// else `opacity_factor` (`star/private/micro.f90:152-156`).
    #[serde(default)]
    pub extra_opacity_factor: Vec<f64>,
    /// Per-cell energy-equation terms in $\mathrm{erg\,g^{-1}\,s^{-1}}$
    /// as the last energy-equation evaluation stored them; output only.
    /// `dL_dm(k)` (`star/private/hydro_energy.f90:94`).
    #[serde(default)]
    pub dl_dm: Vec<f64>,
    /// `dwork_dm(k)` (`hydro_energy.f90:95`).
    #[serde(default)]
    pub dwork_dm: Vec<f64>,
    /// `energy_sources(k)` (`hydro_energy.f90:96`).
    #[serde(default)]
    pub energy_sources: Vec<f64>,
    /// `energy_others(k)` (`hydro_energy.f90:98`).
    #[serde(default)]
    pub energy_others: Vec<f64>,
    /// `dedt(k)`, zero in the `eps_grav` form (`hydro_energy.f90:465`).
    #[serde(default)]
    pub dedt: Vec<f64>,
    /// `dkedt(k)`, zero in the `eps_grav` form (`hydro_energy.f90:462`).
    #[serde(default)]
    pub dkedt: Vec<f64>,
    /// `dpedt(k)`, zero in the `eps_grav` form (`hydro_energy.f90:463`).
    #[serde(default)]
    pub dpedt: Vec<f64>,
    /// Per-cell drag heating `FdotV_drag_energy(k)` in
    /// $\mathrm{erg\,g^{-1}\,s^{-1}}$ as recorded by the last
    /// energy-equation evaluation (`star/private/hydro_energy.f90:281-299`);
    /// output only.
    #[serde(default)]
    pub fdotv_drag_energy: Vec<f64>,
    /// Fraction of Potekhin-Chabrier (`PC`) EOS in cell `k` (`eos_frac_PC`).
    pub eos_frac_pc: Vec<f64>,
    /// Opacity regime blend fractions `[lowT, highT, Type2, Compton]` per cell (`kap_frac_*`).
    #[serde(default)]
    pub kap_frac: Vec<[f64; 4]>,
    /// OP monochromatic opacity blend fraction per cell
    /// (`kap_frac_op_mono`, `star/private/kap_support.f90:258, 315, 450`).
    #[serde(default)]
    pub kap_frac_op_mono: Vec<f64>,
    /// Unscaled thermal neutrino channel losses `[plas, brem, phot, pair, reco]` per cell (`nonnucneu_*`).
    #[serde(default)]
    pub nonnucneu_channels: Vec<[f64; 5]>,
    /// Phase-transition latent heat density derivative (`latent_ddlnRho`).
    pub latent_ddlnrho: Vec<f64>,
    /// Phase-transition latent heat temperature derivative (`latent_ddlnT`).
    pub latent_ddlnt: Vec<f64>,
    /// Start-of-step `latent_ddlnRho` (`latent_ddlnRho_start`,
    /// `star/private/struct_burn_mix.f90:326`).
    #[serde(default)]
    pub latent_ddlnrho_start: Vec<f64>,
    /// Start-of-step `latent_ddlnT` (`latent_ddlnT_start`,
    /// `star/private/struct_burn_mix.f90:325`).
    #[serde(default)]
    pub latent_ddlnt_start: Vec<f64>,
    /// `zbar_start(k) = zbar(k)` from `save_start_values`
    /// (`star/private/struct_burn_mix.f90:322`), read by `get_kap` with
    /// `use_starting_composition_for_kap` (`star/private/micro.f90:589-591`).
    #[serde(default)]
    pub zbar_start: Vec<f64>,
    /// `eval_total_energy_integrals` at the end of `save_start_values`
    /// (`star/private/struct_burn_mix.f90:348-354`): the phase-2 start values
    /// `(total_internal_energy_start, total_gravitational_energy_start,
    /// total_radial_kinetic_energy_start,
    /// total_rotational_kinetic_energy_start, total_turbulent_energy_start,
    /// total_energy_start)` in erg. `None` until the first call; upstream
    /// leaves them undefined until then (NaN only with
    /// `fill_arrays_with_NaNs`, `star/private/evolve.f90:229-270`).
    #[serde(default)]
    pub total_energy_integrals_start: Option<[f64; 6]>,
    /// Composition partial derivatives $\partial\epsilon_{\mathrm{grav},k}/\partial X_{j,k}$
    /// (`d_eps_grav_dx`, `len = nz * species`).
    pub d_eps_grav_dx: Vec<f64>,
    /// Operator-split time-averaged nuclear energy rate $\bar{\epsilon}_{\mathrm{nuc},k}$
    /// (`burn_avg_epsnuc`).
    pub burn_avg_epsnuc: Vec<f64>,
    /// Operator-split 1-zone nuclear burn substep count per zone (`burn_num_iters`,
    /// `star/private/struct_burn_mix.f90:909` and `star/private/alloc.f90:1285`).
    #[serde(default)]
    pub burn_num_iters: Vec<usize>,
    /// Category-resolved nuclear energy generation rates (`eps_nuc_categories`,
    /// `len = nz`).
    pub eps_nuc_categories: Vec<[f64; spyres_chem::NUM_CATEGORIES]>,
    /// Extra specific heating rate $\epsilon_{\mathrm{extra},k}$ in $\mathrm{erg\,g^{-1}\,s^{-1}}$ (`extra_heat`).
    pub extra_heat: Vec<f64>,
    /// Partial derivative $\partial\epsilon_{\mathrm{extra},k}/\partial\ln\rho_k$ (`d_extra_heat_dlnd`).
    pub d_extra_heat_dlnd: Vec<f64>,
    /// Partial derivative $\partial\epsilon_{\mathrm{extra},k}/\partial\ln T_k$ (`d_extra_heat_dlnT`).
    pub d_extra_heat_dlnt: Vec<f64>,
    /// White-dwarf gravitational sedimentation heating $\epsilon_{\mathrm{WD,sed},k}$ (`eps_WD_sedimentation`).
    pub eps_wd_sedimentation: Vec<f64>,
    /// Element diffusion heating rate $\epsilon_{\mathrm{diff},k}$ (`eps_diffusion`).
    pub eps_diffusion: Vec<f64>,
    /// Convective premixing heating rate $\epsilon_{\mathrm{premix},k}$ (`eps_pre_mix`).
    pub eps_pre_mix: Vec<f64>,
    /// Crystallization phase-separation heating rate $\epsilon_{\mathrm{phase},k}$ (`eps_phase_separation`).
    pub eps_phase_separation: Vec<f64>,
    /// External irradiation specific heating rate $\epsilon_{\mathrm{irrad},k}$ (`irradiation_heat`).
    pub irradiation_heat: Vec<f64>,
    /// Turbulent energy work cell heating $E_{q,k}$ (`Eq_ad`).
    pub eq_ad: Vec<StarAdOrder1>,
    /// TDC face eddy-viscosity energy `Chi_ad` in erg, stored by
    /// `compute_Chi_div_w_face` (`star/private/tdc_hydro.f90:290-291`).
    #[serde(default)]
    pub chi_ad: Vec<StarAdOrder1>,
    /// Turbulent specific kinetic energy $e_{\mathrm{trb},k}$ in $\mathrm{erg\,g^{-1}}$ (`etrb`).
    pub etrb: Vec<f64>,
    /// Start-of-step turbulent specific kinetic energy $e_{\mathrm{trb,start},k}$ (`etrb_start`).
    pub etrb_start: Vec<f64>,
    /// Previous-step `RSP2` turbulent velocity $w_{\mathrm{old},k}$ (`xh_old(i_w,:)`) for step retry.
    pub et_rsp_old: Vec<f64>,
    /// Previous-step `RSP2` pressure scale height $H_{P,\mathrm{old},k}$ for step retry (`hp_face_old`).
    pub hp_face_old: Vec<f64>,
    /// Start-of-step adiabatic sound speed $c_{s,\mathrm{start},k}$ (`csound_start`).
    pub csound_start: Vec<f64>,
    /// Newton change of `lnR` this step, `solver_dx(i_lnR, k)` as
    /// `set_vars_for_solver` stores it before `edit_lnR` rewrites `lnR`
    /// (`dxh_lnR`, `star/private/solver_support.f90:1311`); zero after
    /// `unpack_xh` (`star/private/hydro_vars.f90:313`). Length `nz`.
    pub dxh_lnr: Vec<f64>,
    /// Newton change of `lnd` this step, `solver_dx(i_lnd, k)` as
    /// `set_vars_for_solver` stores it (`dxh_lnd`,
    /// `star/private/solver_support.f90:1328`); zero after `unpack_xh`
    /// (`star/private/hydro_vars.f90:301`). Length `nz`.
    pub dxh_lnd: Vec<f64>,
    /// Newton change of `lnT` this step, `solver_dx(i_lnT, k)` as
    /// `set_vars_for_solver` stores it (`dxh_lnT`,
    /// `star/private/solver_support.f90:1142`); zero after `unpack_xh`
    /// (`star/private/hydro_vars.f90:307`). Length `nz`.
    pub dxh_lnt: Vec<f64>,
    /// Newton change of face velocity `v` this step, `solver_dx(i_v, k)` as
    /// `set_vars_for_solver` stores it (`dxh_v`,
    /// `star/private/solver_support.f90:1232`); zero after `unpack_xh`
    /// (`star/private/hydro_vars.f90:334`). Length `nz`.
    #[serde(default)]
    pub dxh_v: Vec<f64>,
    /// Accumulated solver correction to `u` in this step (`s% dxh_u(k) =
    /// s% solver_dx(i_u,k)`, `star/private/solver_support.f90:1246`); zero
    /// after `unpack_xh` (`star/private/hydro_vars.f90:339`). Length `nz`.
    #[serde(default)]
    pub dxh_u: Vec<f64>,
    /// Accumulated solver correction to `alpha_RTI` in this step
    /// (`s% dxh_alpha_RTI(k) = s% solver_dx(i_alpha_RTI,k)`,
    /// `star/private/solver_support.f90:1260`); zero after `unpack_xh`
    /// (`star/private/hydro_vars.f90:344`). Length `nz`.
    #[serde(default)]
    pub dxh_alpha_rti: Vec<f64>,
    /// Start-of-step density $\rho_{\mathrm{start},k}$ in $\mathrm{g\,cm^{-3}}$
    /// (`rho_start`), latched from `rho` together with `lnd_start`
    /// (`star/private/hydro_vars.f90:720-723`). Length `nz`.
    #[serde(default)]
    pub rho_start: Vec<f64>,
    /// Start-of-step face radius $r_{\mathrm{start},k}$ in cm (`r_start`),
    /// latched from `r` together with `lnR_start`
    /// (`star/private/hydro_vars.f90:744`). Length `nz`.
    #[serde(default)]
    pub r_start: Vec<f64>,
    /// Start-of-step gravitational mass $m_{\mathrm{grav,start},k}$ in g
    /// (`m_grav_start`), set from `m_grav` in `save_start_values`
    /// (`star/private/struct_burn_mix.f90:329`). Length `nz`.
    #[serde(default)]
    pub m_grav_start: Vec<f64>,
    /// Start-of-step temperature $T_{\mathrm{start},k}$ in K (`T_start`),
    /// reset to `-1d99` by `reset_starting_vectors`
    /// (`star/private/star_utils.f90:1568`) and latched with `lnT_start` by
    /// `set_basic_vars` (`star/private/hydro_vars.f90:723-726`). Length `nz`.
    #[serde(default)]
    pub t_start: Vec<f64>,
    /// Face velocity of the work term `vc` in cm s^-1, set by `set_rv_info`
    /// (`star/private/star_utils.f90:2972-2985`). Length `nz`.
    #[serde(default)]
    pub vc: Vec<f64>,
    /// Start-of-step volumetric cell mid-radius $r_{\mathrm{mid,start},k}$ in cm
    /// (`rmid_start`), reset to `-1.0e99` in `reset_starting_vectors`
    /// (`star/private/star_utils.f90:1570`) and latched when
    /// `rmid_start[k] < 0.0` in `set_rmid`
    /// (`star/private/star_utils.f90:1046, 1061`). Length `nz`.
    #[serde(default)]
    pub rmid_start: Vec<f64>,
    /// RTI momentum diffusion source per unit mass (`dudt_RTI`,
    /// `star/private/hydro_riemann.f90:283`), a profile diagnostic.
    #[serde(default)]
    pub dudt_rti: Vec<f64>,
    /// $|\Delta u| + c_s$ per cell (`abs_du_plus_cs`), set by
    /// `set_abs_du_div_cs` when `set_hydro_vars` sets the mixing information
    /// (`star/private/star_utils.f90:1268-1325`, `hydro_vars.f90:555-563`)
    /// and read by `min_dr_div_cs` (`star_utils.f90:1488-1541`).
    #[serde(default)]
    pub abs_du_plus_cs: Vec<f64>,
    /// Smoothed $|\Delta u| / c_s$ per cell (`abs_du_div_cs`), set with
    /// `abs_du_plus_cs`.
    #[serde(default)]
    pub abs_du_div_cs: Vec<f64>,
    /// RTI energy diffusion term (`dedt_RTI`,
    /// `star/private/hydro_energy.f90:351`), a profile diagnostic.
    #[serde(default)]
    pub dedt_rti: Vec<f64>,
    /// Boost of `RTI_C` in `eta_RTI`, `C/RTI_C` (`boost_for_eta_RTI`,
    /// `star/private/mix_info.f90:2053`), a profile diagnostic.
    #[serde(default)]
    pub boost_for_eta_rti: Vec<f64>,
    /// RTI density kick added to `u_face` (`RTI_du_diffusion_kick`,
    /// `star/private/hydro_riemann.f90:341, 431`), a profile diagnostic.
    #[serde(default)]
    pub rti_du_diffusion_kick: Vec<f64>,
    /// Smoothed `dP/dr` of `set_dPdr_dRhodr_info` (`dPdr_info`,
    /// `star/private/mix_info.f90:2220`), a profile diagnostic.
    #[serde(default)]
    pub dpdr_info: Vec<f64>,
    /// Smoothed `drho/dr` of `set_dPdr_dRhodr_info` (`dRhodr_info`,
    /// `star/private/mix_info.f90:2221`), a profile diagnostic.
    #[serde(default)]
    pub drhodr_info: Vec<f64>,
    /// Start-of-step face convective velocity $v_{c,\mathrm{old},k}$ in $\mathrm{cm\,s^{-1}}$ (`mlt_vc_old`).
    pub mlt_vc_old: Vec<f64>,
    /// Whether `mlt_vc` holds valid convective velocities from the prior step (`have_mlt_vc`).
    pub have_mlt_vc: bool,
    /// Whether the loaded model file carried `j_rot` (`have_j_rot`,
    /// `star/private/read_model.f90:347`).
    pub have_j_rot: bool,
    /// Set when the star was loaded by a photo restart (the `restart` of
    /// `run1_star`, `star/job/run_star_support.f90:438-442`): the photo
    /// words of the run's output bookkeeping that `read_star_photo` read
    /// (`star/private/photo_in.f90:162-166, 196, 242-277`), for the LOGS
    /// writer to take over. Not part of a saved model.
    #[serde(skip)]
    pub restart_photo: Option<crate::io::photo_mesa_build::MesaPhotoContext>,
    /// Whether `load_restart_photo` was invoked for non-restart
    /// `load_saved_photo` rather than an outer `restart_photo` restart
    /// (`star/job/run_star_support.f90:482, 1621-1628`). Skipped in
    /// `FMPHOTO2` checkpoints.
    #[serde(skip)]
    pub loaded_from_saved_photo: bool,
    /// Run timing (`s% doing_timing`, `s% time_*`, `s% timing_num_*` and
    /// the `s% job%` step-loop clocks); terminal output only, not saved.
    #[serde(skip)]
    pub timing: crate::state::timing::StarTiming,
    /// The net `xa(:, :)` is still laid out in after `set_net` changed the
    /// star's isotopes: upstream's `set_net` does not reallocate `xa`
    /// (`star/private/net.f90:589-691`, `alloc.f90:154-216`), and
    /// `do_composition_fixup` maps it onto the new net
    /// (`star/private/adjust_xyz.f90:148`). `None` when `xa` follows the
    /// star's net. Not part of a saved model.
    #[serde(skip)]
    pub xa_net_before: Option<crate::micro::micro::XaNetLayout>,
    /// Whether MLT/TDC evaluations may overwrite `mlt_vc` (`okay_to_set_mlt_vc` in `evolve.f90:321`).
    pub okay_to_set_mlt_vc: bool,
    /// 1-based inner boundary zone index below constant-$q$ shell (`k_below_const_q`
    /// in `star/private/init.f90:383` and `star/private/adjust_mass.f90:828`).
    #[serde(default = "default_k_below_const_q")]
    pub k_below_const_q: usize,
    /// Constant-mass inner boundary zone index during mass adjustment (`k_const_mass`).
    pub k_const_mass: usize,
    /// Rayleigh-Taylor instability face kinematic diffusivity $\eta_{\mathrm{RTI},k}$ (`eta_RTI`).
    pub eta_rti: Vec<f64>,
    /// Surface hydrogen mass fraction stored by the last `do_report`
    /// (`s% surface_h1 = surface_avg_x(s,h1)`, `star/private/report.f90:260`),
    /// read by `set_RTI_mixing_info` (`star/private/mix_info.f90:2010`).
    /// `None` before the first report, when upstream's `surface_h1` is unset.
    #[serde(default)]
    pub report_surface_h1: Option<f64>,
    /// Central electron degeneracy stored by the last `do_report`
    /// (`s% center_degeneracy = center_value(s, s% eta)`,
    /// `star/private/report.f90:177`), read by `profile.f90:541`
    /// (`center_eta`), `history.f90:2061` (`center_degeneracy`), and
    /// `do_one_utils.f90:822` (`eta_center_limit`). `None` until the first
    /// `do_report` (`#1727`).
    #[serde(default)]
    pub center_degeneracy: Option<f64>,
    /// Stored time step in years (`s% time_step`, `star/private/report.f90:226`,
    /// `evolve.f90:1931, 2224, 2254`), read by `profile.f90:526` (`time_step`)
    /// and `history.f90:1414-1425`.
    #[serde(default)]
    pub time_step_yr: f64,
    /// Per-zone Mach number `s% v_div_csound(1:nz) = v/s% csound_face(k)`
    /// stored by the last `do_report` (`star/private/report.f90:301-323`),
    /// read by `profile_getval.f90:981-984` and `add_to_map`
    /// (`star/private/rsp.f90:546`). Empty until `do_report` unless
    /// `fill_arrays_with_NaNs` (`alloc.f90:753, 1756`) or `zero_when_allocate`
    /// (`alloc.f90:1758`) initializes it (`#1727`).
    #[serde(default)]
    pub v_div_csound: Vec<f64>,
    /// Per-zone acoustic step `s% dr_div_csound(1:nz) = dr/s% csound(k)`
    /// stored by the last `do_report` (`star/private/report.f90:286-299`),
    /// read by `profile_getval.f90:671-682` (`acoustic_depth`,
    /// `acoustic_radius`, `acoustic_r_div_R_phot`). Empty until `do_report`
    /// unless `fill_arrays_with_NaNs` (`alloc.f90:761, 1756`) or
    /// `zero_when_allocate` (`alloc.f90:1758`) initializes it (`#1727`).
    #[serde(default)]
    pub dr_div_csound: Vec<f64>,
    /// Start-of-step face pressure `Peos_face_start(k) = get_Peos_face_val(s,k)`
    /// in dyn cm^-2, stored by `save_start_values`
    /// (`star/private/struct_burn_mix.f90:300`).
    #[serde(default)]
    pub peos_face_start: Vec<f64>,
    /// Rayleigh-Taylor instability cell kinematic diffusivity $\eta_{\mathrm{mid,RTI},k}$ (`etamid_RTI`).
    pub etamid_rti: Vec<f64>,
    /// Rayleigh-Taylor instability Lagrangian diffusion coefficient $\sigma_{\mathrm{RTI},k}$ (`sig_RTI`).
    pub sig_rti: Vec<f64>,
    /// Rayleigh-Taylor instability cell-mid Lagrangian diffusion coefficient (`sigmid_RTI`).
    pub sigmid_rti: Vec<f64>,
    /// Rayleigh-Taylor baroclinic instability product $(\partial P/\partial r)(\partial\rho/\partial r)$ (`dPdr_dRhodr_info`).
    pub dpdr_drhodr_info: Vec<f64>,
    /// Rayleigh-Taylor instability growth source term (`source_plus_alpha_RTI`).
    pub source_plus_alpha_rti: Vec<f64>,
    /// Rayleigh-Taylor instability damping sink term (`source_minus_alpha_RTI`).
    pub source_minus_alpha_rti: Vec<f64>,
    /// Rayleigh-Taylor instability amplitude $\alpha_{\mathrm{RTI},k}$ (`alpha_RTI`).
    pub alpha_rti: Vec<f64>,
    /// Start-of-step Rayleigh-Taylor amplitude $\alpha_{\mathrm{RTI,start},k}$ (`alpha_RTI_start`).
    pub alpha_rti_start: Vec<f64>,
    /// The `alpha_RTI` slot of the solver variables, `s% xh(i_alpha_RTI,k)`.
    /// Upstream keeps it unclamped and derives
    /// `alpha_RTI(k) = max(0d0, xh(i_alpha_RTI,k))` from it (`unpack_xh`,
    /// `star/private/hydro_vars.f90:343`; `set_vars_for_solver`,
    /// `solver_support.f90:1259`), so it may be negative (or `NaN`, which
    /// `max` maps to 0) where `alpha_rti` is 0. Written where upstream
    /// writes `xh(i_alpha_RTI,:)` and moved with the cells; `pack_xh`
    /// copies it into `xh`. Length `nz`.
    #[serde(default)]
    pub alpha_rti_xh: Vec<f64>,
    /// `alpha_rti_xh` at the end of the previous step, the `alpha_RTI` row of
    /// `xh_old` (`xh_old = xh`, `star/private/evolve_support.f90:69-71`),
    /// restored on a retry or redo (`xh = xh_old`, `:186-188`). Length `nz`.
    #[serde(default)]
    pub alpha_rti_xh_old: Vec<f64>,
    /// Previous-step Rayleigh-Taylor amplitude $\alpha_{\mathrm{RTI,old},k}$ for step retry.
    pub alpha_rti_old: Vec<f64>,
    /// HLLC Riemann contact velocity $u_{\mathrm{face},k}$ with 3-cell AD partials (`u_face_ad`).
    pub u_face_ad: Vec<StarAdOrder1>,
    /// HLLC Riemann contact pressure $P_{\mathrm{face},k}$ with 3-cell AD partials (`P_face_ad`).
    pub p_face_ad: Vec<StarAdOrder1>,
    /// Start-of-step HLLC contact velocity $u_{\mathrm{face,start},k}$ (`u_face_start`).
    pub u_face_start: Vec<f64>,
    /// Start-of-step HLLC contact pressure $P_{\mathrm{face,start},k}$ (`P_face_start`, `-1` sentinel).
    pub p_face_start: Vec<f64>,
    /// Start-of-step artificial viscosity pressure $P_{\mathrm{vsc,start},k}$
    /// in $\mathrm{dyn\,cm^{-2}}$ (`Pvsc_start`). `save_start_values` sets
    /// the `-1d99` sentinel (`star/private/struct_burn_mix.f90:313`) and the
    /// first `get_Pvsc_ad` of the step replaces it with `Pvsc`
    /// (`star/private/star_utils.f90:3452-3468`).
    #[serde(default)]
    pub pvsc_start: Vec<f64>,
    /// Rotational velocity to critical velocity ratio $\omega_k / \omega_{\mathrm{crit},k}$ (`w_div_wc`).
    pub w_div_wc: Vec<f64>,
    /// Rotational pressure distortion correction factor $f_{P,\mathrm{rot},k}$ (`fp_rot`).
    pub fp_rot: Vec<f64>,
    /// Logarithmic radius derivative $\partial f_{P,\mathrm{rot},k} / \partial \ln r_k$ (`d_fp_rot_dlnR`).
    pub d_fp_rot_dlnr: Vec<f64>,
    /// Rotational temperature distortion correction factor $f_{T,\mathrm{rot},k}$ (`ft_rot`).
    pub ft_rot: Vec<f64>,
    /// Logarithmic radius derivative $\partial f_{T,\mathrm{rot},k} / \partial \ln r_k$ (`d_ft_rot_dlnR`).
    pub d_ft_rot_dlnr: Vec<f64>,
    /// $\partial f_{P,\mathrm{rot},k} / \partial |\omega/\omega_{\mathrm{crit}}|_k$,
    /// the `fp_rot(k)% d1Array(i_w_div_wc_00)` partial that `eval_fp_ft`
    /// sets only with `w_div_wc_flag` (`star/private/hydro_rotation.f90:799-804`);
    /// zero otherwise.
    #[serde(default)]
    pub d_fp_rot_dw_div_wc: Vec<f64>,
    /// `s% i_rot(k)% d1Array(i_w_div_wc_00)`, cm^2, set by `eval_i_rot`
    /// (`star/private/hydro_rotation.f90:222`) and the tidal blend.
    #[serde(default)]
    pub d_i_rot_dw_div_wc: Vec<f64>,
    /// The `s% *_avg_surf` scalars stored by `set_surf_avg_rotation_info`
    /// (`star/private/hydro_rotation.f90:588-739`).
    #[serde(default)]
    pub surf_avg_rot: crate::io::report::SurfAvgRotationInfo,
    /// $\partial f_{T,\mathrm{rot},k} / \partial |\omega/\omega_{\mathrm{crit}}|_k$
    /// (`ft_rot(k)% d1Array(i_w_div_wc_00)`, `hydro_rotation.f90:799-804`);
    /// zero without `w_div_wc_flag`.
    #[serde(default)]
    pub d_ft_rot_dw_div_wc: Vec<f64>,
    /// Polar radius of the Roche-deformed shell at face `k` in cm
    /// (`r_polar`, set by `set_rotation_info`,
    /// `star/private/hydro_rotation.f90:556-572`). Length `nz`.
    #[serde(default)]
    pub r_polar: Vec<f64>,
    /// Equatorial radius of the Roche-deformed shell at face `k` in cm
    /// (`r_equatorial`, set by `set_rotation_info`,
    /// `star/private/hydro_rotation.f90:556-572`). Length `nz`.
    #[serde(default)]
    pub r_equatorial: Vec<f64>,
    /// Face specific moment of inertia $i_{\mathrm{rot},k}$ in $\mathrm{cm^2}$ (`i_rot`).
    pub i_rot: Vec<f64>,
    /// Logarithmic radius derivative $\partial i_{\mathrm{rot},k} / \partial \ln r_k$ (`d_i_rot_dlnR`).
    pub d_i_rot_dlnr: Vec<f64>,
    /// Optional binary Roche tidal distortion hook (`use_tidal_deformation`).
    #[serde(skip)]
    pub tidal_deformation: Option<TidalDeformationHandle>,
    /// Non-rotational angular momentum viscosity $\nu_{\mathrm{AM,non-rot},k}$ in $\mathrm{cm^2\,s^{-1}}$ (`am_nu_non_rot`).
    pub am_nu_non_rot: Vec<f64>,
    /// Rotational angular momentum viscosity $\nu_{\mathrm{AM,rot},k}$ in $\mathrm{cm^2\,s^{-1}}$ (`am_nu_rot`).
    pub am_nu_rot: Vec<f64>,
    /// $\Omega$-gradient angular momentum viscosity $\nu_{\mathrm{AM},\Omega,k}$ in $\mathrm{cm^2\,s^{-1}}$ (`am_nu_omega`).
    pub am_nu_omega: Vec<f64>,
    /// $j$-gradient angular momentum viscosity $\nu_{\mathrm{AM},j,k}$ in $\mathrm{cm^2\,s^{-1}}$ (`am_nu_j`).
    pub am_nu_j: Vec<f64>,
    /// Cell-centered $\Omega$-gradient Lagrangian diffusion coefficient $\sigma_{\mathrm{AM},\Omega,k}$ (`am_sig_omega`).
    pub am_sig_omega: Vec<f64>,
    /// Cell-centered $j$-gradient Lagrangian diffusion coefficient $\sigma_{\mathrm{AM},j,k}$ (`am_sig_j`).
    pub am_sig_j: Vec<f64>,
    /// Extra specific angular momentum torque $\dot{j}_{\mathrm{extra},k}$ in $\mathrm{cm^2\,s^{-2}}$ (`extra_jdot`).
    pub extra_jdot: Vec<f64>,
    /// Face angular-momentum flux `j_flux(1:nz)` with its partials, set by
    /// `compute_j_fluxes_and_extra_jdot` when `j_rot_flag`
    /// (`star/private/hydro_vars.f90:633-638`,
    /// `star/private/hydro_rotation.f90:808-872`). Not part of a saved model.
    #[serde(skip)]
    pub j_flux: Vec<spyres_autodiff::AutoDiffRealStarOrder1>,
    /// `j_rot_start(1:nz)`, `i_rot_start(1:nz)` and
    /// `total_abs_angular_momentum`, set before the solve when `j_rot_flag`
    /// (`star/private/struct_burn_mix.f90:154-160`).
    #[serde(default)]
    pub j_rot_start: Vec<f64>,
    /// See [`Self::j_rot_start`].
    #[serde(default)]
    pub i_rot_start: Vec<f64>,
    /// See [`Self::j_rot_start`].
    #[serde(default)]
    pub total_abs_angular_momentum: f64,
    /// Extra angular acceleration $\dot{\Omega}_{\mathrm{extra},k}$ in $\mathrm{rad\,s^{-2}}$ (`extra_omegadot`).
    pub extra_omegadot: Vec<f64>,
    /// Implicit torque Jacobian partial $\partial\dot{j}_{\mathrm{extra},k}/\partial\Omega_{k-1}$ (`d_extra_jdot_domega_m1`).
    pub d_extra_jdot_domega_m1: Vec<f64>,
    /// Implicit torque Jacobian partial $\partial\dot{j}_{\mathrm{extra},k}/\partial\Omega_k$ (`d_extra_jdot_domega_00`).
    pub d_extra_jdot_domega_00: Vec<f64>,
    /// Implicit torque Jacobian partial $\partial\dot{j}_{\mathrm{extra},k}/\partial\Omega_{k+1}$ (`d_extra_jdot_domega_p1`).
    pub d_extra_jdot_domega_p1: Vec<f64>,
    /// Implicit torque Jacobian partial $\partial\dot{\Omega}_{\mathrm{extra},k}/\partial\Omega_{k-1}$ (`d_extra_omegadot_domega_m1`).
    pub d_extra_omegadot_domega_m1: Vec<f64>,
    /// Implicit torque Jacobian partial $\partial\dot{\Omega}_{\mathrm{extra},k}/\partial\Omega_k$ (`d_extra_omegadot_domega_00`).
    pub d_extra_omegadot_domega_00: Vec<f64>,
    /// Implicit torque Jacobian partial $\partial\dot{\Omega}_{\mathrm{extra},k}/\partial\Omega_{k+1}$ (`d_extra_omegadot_domega_p1`).
    pub d_extra_omegadot_domega_p1: Vec<f64>,
    /// Optional binary explicit torque hook (`binary_other_torque`).
    #[serde(skip)]
    pub binary_other_torque: Option<BinaryOtherTorqueHandle>,
    /// Optional binary implicit torque hook (`binary_other_torque_implicit`).
    #[serde(skip)]
    pub binary_other_torque_implicit: Option<BinaryOtherTorqueHandle>,
    /// Optional custom convective overshooting scheme (`other_overshooting_scheme`).
    #[serde(skip)]
    pub other_overshooting_scheme: Option<OtherOvershootingSchemeHandle>,
    /// Optional custom MLT `gradT` blend fraction hook (`other_adjust_mlt_gradT_fraction`).
    #[serde(skip)]
    pub other_adjust_mlt_gradt_fraction:
        Option<OtherAdjustMltGradtFractionHandle>,
    /// Optional custom effective gravitational constant hook (`other_cgrav`),
    /// called from `set_cgrav` (`star/private/hydro_vars.f90:763-776`).
    #[serde(skip)]
    pub other_cgrav: Option<StarModelHookHandle>,
    /// Optional custom `other_j_for_adjust_J_lost` hook, called from
    /// `adjust_J_lost` (`star/private/adjust_mass.f90:1497-1506`).
    #[serde(skip)]
    pub other_j_for_adjust_j_lost:
        Option<crate::state::aux_hooks::OtherJForAdjustJLostHandle>,
    /// Optional custom mixing-length `alpha_mlt` hook (`other_alpha_mlt`,
    /// `star/private/hydro_vars.f90:572-579`).
    #[serde(skip)]
    pub other_alpha_mlt: Option<StarModelHookHandle>,
    /// Optional custom `gradr_factor` hook (`other_gradr_factor`,
    /// `star/private/hydro_vars.f90:582-585`); `None` runs upstream's
    /// `null_other_gradr_factor` (`star/other/other_gradr_factor.f90:30-42`).
    #[serde(skip)]
    pub other_gradr_factor: Option<StarModelHookHandle>,
    /// Optional custom `other_energy_implicit` hook
    /// (`star/private/hydro_eqns.f90:141-149`); `None` runs upstream's
    /// `default_other_energy_implicit`, which does nothing
    /// (`star/other/other_energy_implicit.f90:30-43`).
    #[serde(skip)]
    pub other_energy_implicit: Option<StarModelHookHandle>,
    /// Optional custom `other_momentum_implicit` hook
    /// (`star/private/hydro_eqns.f90:151-159`); `None` runs upstream's
    /// `default_other_momentum_implicit`, which does nothing
    /// (`star/other/other_momentum_implicit.f90:30-40`).
    #[serde(skip)]
    pub other_momentum_implicit: Option<StarModelHookHandle>,
    /// Optional custom per-cell opacity factor hook (`other_opacity_factor`,
    /// `star/private/micro.f90:152-156`), which fills
    /// [`Self::extra_opacity_factor`].
    #[serde(skip)]
    pub other_opacity_factor: Option<StarModelHookHandle>,
    /// Optional custom screening hook (`other_screening`,
    /// `star/private/net.f90:79-82`).
    #[serde(skip)]
    pub other_screening:
        Option<crate::micro::other_hooks::OtherScreeningHandle>,
    /// Optional custom raw-rate hook (`other_rate_get`,
    /// `star/private/net.f90:754-757`).
    #[serde(skip)]
    pub other_rate_get: Option<crate::micro::other_hooks::OtherRateGetHandle>,
    /// Optional custom opacity hook (`other_kap_get`,
    /// `star/private/kap_support.f90:481-487`).
    #[serde(skip)]
    pub other_kap_get: Option<crate::micro::other_hooks::OtherKapGetHandle>,
    /// Optional `other_mlt_results` hook (`star/private/turb_support.f90:176-181`).
    /// The default `null_other_mlt_results` leaves its outputs unset.
    #[serde(skip)]
    pub other_mlt_results:
        Option<crate::state::aux_hooks::OtherMltResultsHandle>,
    /// Optional `other_eval_i_rot` hook, used by `set1_i_rot` when
    /// `use_other_eval_i_rot` (`star/private/hydro_rotation.f90:325-326`).
    #[serde(skip)]
    pub other_eval_i_rot: Option<crate::state::aux_hooks::OtherEvalIRotHandle>,
    /// Optional `other_eval_fp_ft` hook, used by `set_rotation_info` when
    /// `use_other_eval_fp_ft` (`star/private/hydro_rotation.f90:552-555`).
    #[serde(skip)]
    pub other_eval_fp_ft: Option<crate::state::aux_hooks::OtherEvalFpFtHandle>,
    /// Optional `other_accreting_state` hook
    /// (`star/private/eps_mdot.f90:571-574`); `None` is
    /// `null_other_accreting_state`.
    #[serde(skip)]
    pub other_accreting_state:
        Option<crate::mesh::eps_mdot::OtherAccretingStateHandle>,
    /// Optional `other_close_gaps` hook (`star/private/mix_info.f90:1082-1105`).
    /// Upstream installs no default (`other_close_gaps => null()`,
    /// `star_data/public/star_data_procedures.inc:131-132`).
    #[serde(skip)]
    pub other_close_gaps: Option<crate::state::aux_hooks::OtherCloseGapsHandle>,
    /// Optional `other_D_mix` hook (`star/private/mix_info.f90:276-279`);
    /// `None` is `null_other_D_mix`.
    #[serde(skip)]
    pub other_d_mix: Option<StarModelHookHandle>,
    /// Optional `other_am_mixing` hook (`star/private/mix_info.f90:1736-1739`);
    /// `None` is `null_other_am_mixing`, which only sets `ierr = 0`.
    #[serde(skip)]
    pub other_am_mixing: Option<StarModelHookHandle>,
    /// Optional `other_after_set_mixing_info` hook
    /// (`star/private/mix_info.f90:233-234`); `None` is
    /// `default_other_after_set_mixing_info`.
    #[serde(skip)]
    pub other_after_set_mixing_info: Option<StarModelHookHandle>,
    /// Optional `other_brunt` hook (`star/private/brunt.f90:59-60`); `None`
    /// is `default_other_brunt`.
    #[serde(skip)]
    pub other_brunt: Option<StarModelHookHandle>,
    /// Optional `other_brunt_smoothing` hook (`star/private/brunt.f90:85-86`);
    /// `None` is `null_other_brunt_smoothing`.
    #[serde(skip)]
    pub other_brunt_smoothing: Option<StarModelHookHandle>,
    /// Optional custom neutrino-loss hook (`other_neu`,
    /// `star/private/neu.f90:78-83`); `None` is `null_other_neu`.
    #[serde(skip)]
    pub other_neu: Option<crate::micro::other_hooks::OtherNeuHandle>,
    /// Optional `set_op_mono_factors` routine (`s% set_op_mono_factors`,
    /// `star/private/net.f90:676-683`); `None` is
    /// `default_set_op_mono_factors` (`:779-787`).
    #[serde(skip)]
    pub set_op_mono_factors:
        Option<crate::micro::other_hooks::SetOpMonoFactorsHandle>,
    /// `s% op_mono_factors` for the net they were set for
    /// ([`crate::micro::other_hooks::op_mono_factors`]).
    #[serde(skip)]
    pub op_mono_factors: Option<crate::micro::other_hooks::OpMonoFactors>,
    /// Optional custom outer-boundary `lnT_surf`/`lnP_surf` hook
    /// (`other_surface_PT`, `star/private/hydro_vars.f90:435-440`).
    #[serde(skip)]
    pub other_surface_pt: Option<OtherSurfacePtHandle>,
    /// Optional hook run at the start of `do_struct_burn_mix`
    /// (`other_before_struct_burn_mix`,
    /// `star/private/struct_burn_mix.f90:64-67`).
    #[serde(skip)]
    pub other_before_struct_burn_mix: Option<OtherBeforeStructBurnMixHandle>,
    /// Optional hook run after a converged solve and `do_mix_omega`
    /// (`other_after_struct_burn_mix`,
    /// `star/private/struct_burn_mix.f90:204-205`).
    #[serde(skip)]
    pub other_after_struct_burn_mix:
        Option<crate::state::aux_hooks::OtherAfterStructBurnMixHandle>,
    /// Optional one-zone burner of the operator-split burn
    /// (`other_split_burn`, `star/private/struct_burn_mix.f90:1027-1052`).
    #[serde(skip)]
    pub other_split_burn: Option<crate::state::aux_hooks::OtherSplitBurnHandle>,
    /// Set when `other_before_struct_burn_mix` or
    /// `other_after_struct_burn_mix` returned `redo`, so the step driver
    /// redoes the step (`do_step_part2 = redo`,
    /// `star/private/evolve.f90:678-680`); cleared by the driver.
    #[serde(skip)]
    pub struct_burn_mix_redo: bool,
    /// Largest weighted species correction per cell of the last `sizeB`
    /// (`max_abs_xa_corr(k)`, `star/private/solver_support.f90:498`).
    #[serde(skip)]
    pub max_abs_xa_corr: Vec<f64>,
    /// Optional custom explicit momentum source hook (`other_momentum`,
    /// `star/private/hydro_vars.f90:249-256`).
    #[serde(skip)]
    pub other_momentum: Option<StarModelHookHandle>,
    /// Optional hook invoked right after `eval_equations` in the solver
    /// (`other_after_solver_setmatrix`, `star/private/star_solver.f90:718`).
    #[serde(skip)]
    pub other_after_solver_setmatrix: Option<OtherAfterSolverSetmatrixHandle>,
    /// Optional per-iteration solver monitor hook (`other_solver_monitor`,
    /// `star/private/star_solver.f90:597-607`).
    #[serde(skip)]
    pub other_solver_monitor: Option<OtherSolverMonitorHandle>,
    /// Optional `other_eps_grav` hook (`star/private/eps_grav.f90:60-64`).
    #[serde(skip)]
    pub other_eps_grav: Option<crate::state::aux_hooks::OtherEpsGravHandle>,
    /// Optional `other_astero_freq_corr` hook
    /// (`astero/private/astero_support.f90:1276-1279`).
    #[serde(skip)]
    pub other_astero_freq_corr:
        Option<crate::state::aux_hooks::OtherAsteroFreqCorrHandle>,
    /// Optional `other_diffusion_factor` hook
    /// (`star/private/element_diffusion.f90:95-101`).
    #[serde(skip)]
    pub other_diffusion_factor:
        Option<crate::state::aux_hooks::OtherDiffusionFactorHandle>,
    /// Optional `other_diffusion` hook
    /// (`star/private/element_diffusion.f90:103-108`).
    #[serde(skip)]
    pub other_diffusion: Option<crate::state::aux_hooks::OtherDiffusionHandle>,
    /// Optional `other_diffusion_coefficients` hook
    /// (`star/private/diffusion_support.f90:427-430`).
    #[serde(skip)]
    pub other_diffusion_coefficients:
        Option<crate::state::aux_hooks::OtherDiffusionCoefficientsHandle>,
    /// Optional `other_kap_get_op_mono` hook
    /// (`star/private/kap_support.f90:392-397`).
    #[serde(skip)]
    pub other_kap_get_op_mono:
        Option<crate::micro::other_hooks::OtherKapGetOpMonoHandle>,
    /// Optional `other_net_get` hook (`star/private/net.f90:231-244`).
    #[serde(skip)]
    pub other_net_get: Option<crate::micro::other_hooks::OtherNetGetHandle>,
    /// Optional `other_net_derivs` hook (`star/private/net.f90:85-91`).
    #[serde(skip)]
    pub other_net_derivs:
        Option<crate::micro::other_hooks::OtherNetDerivsHandle>,
    /// Optional `other_eos` hook bundle (`eos/private/eosdt_eval.f90:256,299,345`).
    #[serde(skip)]
    pub other_eos: Option<crate::state::aux_hooks::OtherEosHooksHandle>,
    /// `&eos` flag `use_other_eos_component`.
    #[serde(default)]
    pub use_other_eos_component: bool,
    /// `&eos` flag `use_other_eos_results`.
    #[serde(default)]
    pub use_other_eos_results: bool,
    /// Optional `other_*_opacity` hook bundle (`kap/private/kap_eval.f90:145,175,726`).
    #[serde(skip)]
    pub other_kap_hooks: Option<crate::state::aux_hooks::OtherKapHooksHandle>,
    /// `&kap` flag `use_other_elect_cond_opacity`.
    #[serde(default)]
    pub use_other_elect_cond_opacity: bool,
    /// `&kap` flag `use_other_compton_opacity`.
    #[serde(default)]
    pub use_other_compton_opacity: bool,
    /// `&kap` flag `use_other_radiative_opacity`.
    #[serde(default)]
    pub use_other_radiative_opacity: bool,
    /// Optional `other_export_pulse_data` hook (`star/private/pulse.f90:67-71`).
    #[serde(skip)]
    pub other_export_pulse_data:
        Option<crate::state::aux_hooks::OtherExportPulseDataHandle>,
    /// Optional `other_get_pulse_data` hook (`star/private/pulse.f90:113-117`).
    #[serde(skip)]
    pub other_get_pulse_data:
        Option<crate::state::aux_hooks::OtherGetPulseDataHandle>,
    /// Optional `other_edit_pulse_data` hook (`star/private/pulse.f90:141-143`).
    #[serde(skip)]
    pub other_edit_pulse_data:
        Option<crate::state::aux_hooks::OtherEditPulseDataHandle>,
    /// Brunt-Väisälä composition buoyancy term $N_{\mu,k}^2$ in $\mathrm{s^{-2}}$ (`brunt_N2_composition_term`).
    pub brunt_n2_composition_term: Vec<f64>,
    /// Binomial-smoothed Ledoux composition buoyancy term $B_{\mathrm{smooth},k}$ (`smoothed_brunt_B`).
    pub smoothed_brunt_b: Vec<f64>,
    /// Baryonic mass correction factor per cell (`mass_correction`).
    pub mass_correction: Vec<f64>,
    /// Extra face gravitational acceleration $g_{\mathrm{extra},k}$ (`extra_grav`).
    pub extra_grav: Vec<StarAdOrder1>,
    /// Extra cell pressure $P_{\mathrm{extra},k}$ in
    /// $\mathrm{erg\,cm^{-3}}$ set by the `other_pressure` hook
    /// (`extra_pressure`, `star_data/public/star_data_step_work.inc:283`).
    pub extra_pressure: Vec<StarAdOrder1>,
    /// Turbulent viscosity face acceleration $U_{q,k}$ (`Uq_ad`).
    pub uq_ad: Vec<StarAdOrder1>,
    /// EOS specific internal energy composition partials $\partial\ln e_k/\partial X_{j,k}$
    /// (`dlnE_dxa_for_partials`, `len = nz * species`).
    pub dln_e_dxa_for_partials: Vec<f64>,
    /// EOS total pressure composition partials $\partial\ln P_{\mathrm{eos},k}/\partial X_{j,k}$
    /// (`dlnPeos_dxa_for_partials`, `len = nz * species`).
    pub dln_peos_dxa_for_partials: Vec<f64>,
    /// EOS composition partials `d_eos_dxa(i, j, k)` of `lnPgas` (`i = 1`)
    /// and `lnE` (`i = 2`), MESA's column-major order per cell
    /// (`len = nz * species * 2`, `star/private/micro.f90:361,400`);
    /// output only.
    #[serde(default)]
    pub d_eos_dxa: Vec<f64>,
    /// `Cv_for_partials(k) = d_dlnT(i_lnE)*energy/T` in
    /// $\mathrm{erg\,g^{-1}\,K^{-1}}$ (`star/private/micro.f90:500`);
    /// output only.
    #[serde(default)]
    pub cv_for_partials: Vec<f64>,
    /// `dE_drho_for_partials(k) = d_dlnd(i_lnE)*energy/rho`
    /// (`star/private/micro.f90:499`); output only.
    #[serde(default)]
    pub de_drho_for_partials: Vec<f64>,
    /// `dS_drho_for_partials(k) = d_dlnd(i_lnS)*entropy/rho`
    /// (`star/private/micro.f90:501`); output only.
    #[serde(default)]
    pub ds_drho_for_partials: Vec<f64>,
    /// `dS_dT_for_partials(k) = d_dlnT(i_lnS)*entropy/T`
    /// (`star/private/micro.f90:502`); output only.
    #[serde(default)]
    pub ds_dt_for_partials: Vec<f64>,
    /// Thermal expansion coefficient `QQ(k) = chiT/(rho*T*chiRho)` in
    /// $\mathrm{K^{-1}}$ (`star/private/micro.f90:508`); output only.
    #[serde(default)]
    pub qq: Vec<f64>,
    /// Radial Stellar Pulsation (`RSP` / `RSP2`) zone arrays and cycle state.
    pub rsp: crate::rsp::def::RspState,
    /// Previous-step rotational angular velocity $\Omega_{\mathrm{old},k}$ (`omega_old`).
    pub omega_old: Vec<f64>,
    /// The two `omega` storages that upstream's remesh alternates between
    /// (the star's own and `other_star_info`'s), at their allocated capacity
    /// ([`crate::rotation::recycled_omega`], `star/private/adjust_mesh.f90:302-319`,
    /// `star/private/alloc.f90:1444-1460`). `adjust1_omega` reads
    /// `s% omega(k)` in the tidal blend before it sets it
    /// (`star/private/mesh_adjust.f90:2101-2103`). A retry neither remeshes
    /// nor swaps (`star/private/evolve.f90:2176-2277`), so this is kept out
    /// of [`crate::PrimaryStateBuffer`] and of `restore_from_old`; photos do
    /// not carry `other_star_info` either. See `#796`.
    #[serde(skip)]
    pub remesh_omega_storage:
        crate::rotation::recycled_omega::RecycledOmegaStorage,
    /// Previous-step specific angular momentum $j_{\mathrm{rot,old},k}$ (`j_rot_old`).
    pub j_rot_old: Vec<f64>,
    /// Previous-step mass-change heating rate $\epsilon_{\dot{M},\mathrm{old},k}$ for step retry.
    pub eps_mdot_old: Vec<f64>,
    /// Start-of-step outermost-zone Rosseland opacity $\kappa_{\mathrm{start},1}$
    /// (`s% opacity_start(1)` in `star/private/atm_support.f90:303`) used as the
    /// initial guess for `'iterated'` $T(\tau)$ atmospheres during solver iterations.
    #[serde(default)]
    pub opacity_start_surf: f64,
    /// Per-face sticky radiative latch (`fixed_gradr_for_rest_of_solver_iters` in `turb_info.f90:56-61`).
    pub fixed_gradr_sticky: Vec<bool>,
    /// Mass-weighted composition of mass removed on the active `delta_m < 0`
    /// step (`xa_removed`, `star/private/adjust_mass.f90:292-314`).
    #[serde(default)]
    pub xa_removed: Vec<f64>,
    /// Auxiliary mixing, MLT, convective-boundary, and Brunt-smoothing state.
    pub mixing: crate::mix::mixing_state::MixingAuxState,
    /// Per-step scalar history, solver/substep counters, and retry-hold state.
    pub step_hist: StepHistoryScalars,
    /// White-dwarf solid-core boundary mass in grams (`crystal_core_boundary_mass`
    /// in `star/private/phase_separation.f90:70, 121` and `mesh_plan.f90:965`).
    pub crystal_core_boundary_mass: f64,
    /// Outer mass coordinate mixed by phase separation in grams
    /// (`phase_sep_mixing_mass` in `phase_separation.f90:66, 226` and
    /// `turb_info.f90:154`).
    pub phase_sep_mixing_mass: f64,
    /// Cumulative element diffusion invocations (`diffusion_call_number`).
    pub diffusion_call_number: usize,
    /// Element diffusion velocities per species and face (`edv`, cm/s,
    /// `len = nz * species`).
    pub edv: Vec<f64>,
    /// Per-species extra element-diffusion multipliers (`extra_diffusion_factor`,
    /// `len = nz * species`), populated when `use_other_diffusion_factor` is
    /// enabled (`star_data/public/star_data_step_work.inc:463`,
    /// `star/private/diffusion_support.f90:119`).
    #[serde(default)]
    pub extra_diffusion_factor: Vec<f64>,
    /// Face ambipolar electric field from element diffusion (`E_field`,
    /// statV/cm, `len = nz`).
    pub e_field: Vec<f64>,
    /// Face gravitational field from element diffusion
    /// (`g_field_element_diffusion`, cm/s^2, `len = nz`).
    pub g_field_element_diffusion: Vec<f64>,
    /// Species self-diffusion coefficients (`diffusion_D_self`, cm^2/s,
    /// `len = nz * species`).
    pub diffusion_d_self: Vec<f64>,
    /// Species typical ionic charges (`typical_charge`, `len = nz * species`).
    pub typical_charge: Vec<f64>,
    /// Species radiative-levitation velocities (`v_rad`, cm/s,
    /// `len = nz * species`).
    pub v_rad: Vec<f64>,
    /// Species radiative accelerations (`g_rad`, cm/s^2, `len = nz * species`).
    pub g_rad: Vec<f64>,
    /// Per-step species abundance changes from element diffusion
    /// (`diffusion_dX`, `len = nz * species`).
    pub diffusion_dx: Vec<f64>,
    /// Cumulative mesh adjustment invocations (`mesh_call_number`).
    pub mesh_call_number: usize,
    /// Cumulative `remesh_split_merge` split count (`num_hydro_splits`).
    pub num_hydro_splits: usize,
    /// Cumulative `remesh_split_merge` merge count (`num_hydro_merges`).
    pub num_hydro_merges: usize,
    /// Last `do_mesh_adjust` relative internal-energy conservation residual (`mesh_adjust_IE_conservation`).
    pub mesh_adjust_ie_conservation: f64,
    /// Last `do_mesh_adjust` relative potential-energy conservation residual (`mesh_adjust_PE_conservation`).
    pub mesh_adjust_pe_conservation: f64,
    /// Last `do_mesh_adjust` relative kinetic-energy conservation residual (`mesh_adjust_KE_conservation`).
    pub mesh_adjust_ke_conservation: f64,
    /// Last `do_mesh_adjust` relative turbulent-energy conservation residual (`mesh_adjust_Eturb_conservation`).
    pub mesh_adjust_eturb_conservation: f64,
    /// Optional custom mesh spacing functions callback (`use_other_mesh_functions`).
    #[serde(skip)]
    pub other_mesh_functions:
        Option<crate::mesh::functions::OtherMeshFunctionsHandle>,
    /// Optional custom local mesh multiplier callback (`use_other_mesh_delta_coeff_factor`).
    #[serde(skip)]
    pub other_mesh_delta_coeff_factor:
        Option<crate::mesh::support::OtherMeshDeltaCoeffFactorHandle>,
    /// Ephemeral planned mesh cache bridging `plan_mesh` and `remap_onto_dq`.
    #[serde(skip)]
    pub(crate) planned_mesh: crate::mesh::adjust::PlannedMeshSlot,
    /// Per-model 2-slot microphysics cache (never duplicated on clone).
    #[serde(skip)]
    pub micro_cache: crate::micro::cache::MicrophysicsCache,
    /// Whether non-`RSP` evolution (`get_burn_zone_info`, `report.f90:374`) or a
    /// non-`RSP` `.mod` load has populated/carried non-`RSP` burning-zone state;
    /// if `rsp_flag` is later active via `change_rsp_flag`, reading `burn_zone_mass`
    /// is unmeasured (`#169`, `#822`, `#991`).
    #[serde(skip)]
    pub burn_zone_mass_non_rsp_computed: bool,
    /// `s% rate_factors` as `set_rate_factors` stored them at the last
    /// `set_net`, with the net definition they belong to
    /// (`star/job/run_star_support.f90:1476-1527`).
    #[serde(skip)]
    pub rate_factors: Option<(u64, Vec<f64>)>,
    /// Case/search directory used when the model's current net was resolved so
    /// subsequent `resolve_model_net` calls outside `NetSearchDirGuard`
    /// hit the same `NET_CACHE` entry rather than redefining `model.net_definition`.
    ///
    /// Skipped in `.photo` serialization so `FMPHOTO2` bytes remain free of
    /// host paths (`None` after [`crate::io::model_io::load_photo_bytes`]);
    /// `crate::init::restart::load_restart_photo` restores it via
    /// `set_net(..., Some(&bundle.case_dir))` and
    /// [`crate::inlist::runner::verify_photo_restart_parity`] preserves it
    /// from the continued model.
    #[serde(skip)]
    pub net_search_dir: Option<std::path::PathBuf>,
    /// Developer debugging profile columns `s% profile_extra(nz, 1..=100)`
    /// (`star_data/public/star_data_def.f90:96`, `max_num_profile_extras = 100`
    /// at `star_data/public/star_data_def.inc:384`). Stored lazily per
    /// 1-based slot so unset runs allocate nothing and unset slots remain empty
    /// (`#169`, `#2009`).
    #[serde(skip)]
    pub profile_extra: Vec<Vec<f64>>,
    /// Column names `s% profile_extra_name(1..=100)`
    /// (`star_data/public/star_data_def.f90:97`, initialized to
    /// `profile_extra_<N>` at `star/private/init.f90:396-405`).
    #[serde(skip)]
    pub profile_extra_name: Vec<String>,
}

impl HydroAuxState {
    /// Allocates a default-initialized [`HydroAuxState`] for `nz` zones and
    /// `species` nuclear isotopes.
    #[must_use]
    pub fn new(nz: usize, species: usize) -> Self {
        Self {
            doing_relax: false,
            relax_entropy: None,
            doing_finish_load_model: false,
            need_to_setvars: true,
            rotmix: crate::rotation::mix_info::RotMixArrays::default(),
            st_start: crate::rotation::mix_info::StStartInfo::default(),
            doing_struct_burn_mix: false,
            doing_solver_iterations: false,
            solver_ierr: None,
            doing_check_partials: false,
            solver_iter: 0,
            solver_test_partials_val: 0.0,
            solver_test_partials_dval_dx: 0.0,
            solver_test_partials_var: 0,
            solver_test_partials_dx_sink: 0,
            num_solver_setvars: 0,
            total_energy: 0.0,
            total_internal_energy_start: None,
            cumulative_energy_error: 0.0,
            non_epsnuc_energy_change_from_split_burn: 0.0,
            cp_start: vec![0.0; nz],
            grada_start: vec![0.0; nz],
            chi_t_start: vec![0.0; nz],
            chi_rho_start: vec![0.0; nz],
            cv_start: vec![0.0; nz],
            de_drho_start: vec![0.0; nz],
            ergs_error: vec![0.0; nz],
            dvdt_drag: vec![0.0; nz],
            eps_grav_composition_term: vec![0.0; nz],
            flux_limit_r: vec![0.0; nz],
            flux_limit_lambda: vec![0.0; nz],
            extra_opacity_factor: vec![1.0; nz],
            dl_dm: vec![0.0; nz],
            dwork_dm: vec![0.0; nz],
            energy_sources: vec![0.0; nz],
            energy_others: vec![0.0; nz],
            dedt: vec![0.0; nz],
            dkedt: vec![0.0; nz],
            dpedt: vec![0.0; nz],
            fdotv_drag_energy: vec![0.0; nz],
            eos_frac_pc: vec![0.0; nz],
            kap_frac: vec![[0.0; 4]; nz],
            kap_frac_op_mono: vec![0.0; nz],
            nonnucneu_channels: vec![[0.0; 5]; nz],
            latent_ddlnrho: vec![0.0; nz],
            latent_ddlnt: vec![0.0; nz],
            latent_ddlnrho_start: vec![0.0; nz],
            latent_ddlnt_start: vec![0.0; nz],
            zbar_start: vec![0.0; nz],
            total_energy_integrals_start: None,
            d_eps_grav_dx: vec![0.0; nz * species],
            burn_avg_epsnuc: vec![0.0; nz],
            burn_num_iters: vec![0; nz],
            eps_nuc_categories: vec![[0.0; spyres_chem::NUM_CATEGORIES]; nz],
            extra_heat: vec![0.0; nz],
            d_extra_heat_dlnd: vec![0.0; nz],
            d_extra_heat_dlnt: vec![0.0; nz],
            eps_wd_sedimentation: vec![0.0; nz],
            eps_diffusion: vec![0.0; nz],
            eps_pre_mix: vec![0.0; nz],
            eps_phase_separation: vec![0.0; nz],
            irradiation_heat: vec![0.0; nz],
            eq_ad: vec![StarAdOrder1::ZERO; nz],
            chi_ad: vec![StarAdOrder1::ZERO; nz],
            etrb: vec![0.0; nz],
            etrb_start: vec![0.0; nz],
            et_rsp_old: vec![0.0; nz],
            hp_face_old: vec![0.0; nz],
            csound_start: vec![0.0; nz],
            dxh_lnr: vec![0.0; nz],
            dxh_lnd: vec![0.0; nz],
            dxh_lnt: vec![0.0; nz],
            dxh_v: vec![0.0; nz],
            dxh_u: vec![0.0; nz],
            dxh_alpha_rti: vec![0.0; nz],
            rho_start: vec![-1.0e99; nz],
            m_grav_start: vec![0.0; nz],
            t_start: vec![-1.0e99; nz],
            vc: vec![0.0; nz],
            r_start: vec![-1.0e99; nz],
            rmid_start: vec![-1.0e99; nz],
            dudt_rti: vec![0.0; nz],
            abs_du_plus_cs: vec![1.0e99; nz],
            abs_du_div_cs: vec![1.0e99; nz],
            dedt_rti: vec![0.0; nz],
            boost_for_eta_rti: vec![0.0; nz],
            rti_du_diffusion_kick: vec![0.0; nz],
            dpdr_info: vec![0.0; nz],
            drhodr_info: vec![0.0; nz],
            mlt_vc_old: vec![0.0; nz],
            have_mlt_vc: false,
            have_j_rot: false,
            restart_photo: None,
            loaded_from_saved_photo: false,
            timing: crate::state::timing::StarTiming::default(),
            xa_net_before: None,
            // `okay_to_set_mlt_vc = .false.  ! not until have set mlt_cv_old`
            // (`set_starting_star_data`, `star/private/init.f90:541`).
            okay_to_set_mlt_vc: false,
            k_below_const_q: 1,
            k_const_mass: 0,
            eta_rti: vec![0.0; nz],
            report_surface_h1: None,
            center_degeneracy: None,
            time_step_yr: 0.0,
            v_div_csound: Vec::new(),
            dr_div_csound: Vec::new(),
            peos_face_start: Vec::new(),
            etamid_rti: vec![0.0; nz],
            sig_rti: vec![0.0; nz],
            sigmid_rti: vec![0.0; nz],
            dpdr_drhodr_info: vec![0.0; nz],
            source_plus_alpha_rti: vec![0.0; nz],
            source_minus_alpha_rti: vec![0.0; nz],
            alpha_rti: vec![0.0; nz],
            alpha_rti_start: vec![0.0; nz],
            alpha_rti_old: vec![0.0; nz],
            alpha_rti_xh: vec![0.0; nz],
            alpha_rti_xh_old: vec![0.0; nz],
            u_face_ad: vec![StarAdOrder1::ZERO; nz],
            p_face_ad: vec![StarAdOrder1::ZERO; nz],
            u_face_start: vec![0.0; nz],
            p_face_start: vec![-1.0; nz],
            pvsc_start: vec![PVSC_START_UNSET; nz],
            w_div_wc: vec![0.0; nz],
            fp_rot: vec![1.0; nz],
            d_fp_rot_dlnr: vec![0.0; nz],
            ft_rot: vec![1.0; nz],
            d_ft_rot_dlnr: vec![0.0; nz],
            d_fp_rot_dw_div_wc: vec![0.0; nz],
            d_i_rot_dw_div_wc: vec![0.0; nz],
            surf_avg_rot: crate::io::report::SurfAvgRotationInfo::default(),
            d_ft_rot_dw_div_wc: vec![0.0; nz],
            r_polar: vec![0.0; nz],
            r_equatorial: vec![0.0; nz],
            i_rot: vec![0.0; nz],
            d_i_rot_dlnr: vec![0.0; nz],
            tidal_deformation: None,
            am_nu_non_rot: vec![0.0; nz],
            am_nu_rot: vec![0.0; nz],
            am_nu_omega: vec![0.0; nz],
            am_nu_j: vec![0.0; nz],
            am_sig_omega: vec![0.0; nz],
            am_sig_j: vec![0.0; nz],
            extra_jdot: vec![0.0; nz],
            j_flux: Vec::new(),
            j_rot_start: Vec::new(),
            i_rot_start: Vec::new(),
            total_abs_angular_momentum: 0.0,
            extra_omegadot: vec![0.0; nz],
            d_extra_jdot_domega_m1: vec![0.0; nz],
            d_extra_jdot_domega_00: vec![0.0; nz],
            d_extra_jdot_domega_p1: vec![0.0; nz],
            d_extra_omegadot_domega_m1: vec![0.0; nz],
            d_extra_omegadot_domega_00: vec![0.0; nz],
            d_extra_omegadot_domega_p1: vec![0.0; nz],
            binary_other_torque: None,
            binary_other_torque_implicit: None,
            other_overshooting_scheme: None,
            other_adjust_mlt_gradt_fraction: None,
            other_cgrav: None,
            other_j_for_adjust_j_lost: None,
            other_alpha_mlt: None,
            other_gradr_factor: None,
            other_energy_implicit: None,
            other_momentum_implicit: None,
            other_opacity_factor: None,
            other_screening: None,
            other_rate_get: None,
            other_kap_get: None,
            other_neu: None,
            other_brunt: None,
            other_close_gaps: None,
            other_accreting_state: None,
            other_mlt_results: None,
            other_eval_i_rot: None,
            other_eval_fp_ft: None,
            other_d_mix: None,
            other_am_mixing: None,
            other_after_set_mixing_info: None,
            other_brunt_smoothing: None,
            set_op_mono_factors: None,
            op_mono_factors: None,
            other_surface_pt: None,
            other_before_struct_burn_mix: None,
            other_after_struct_burn_mix: None,
            other_split_burn: None,
            struct_burn_mix_redo: false,
            max_abs_xa_corr: vec![0.0; nz],
            other_momentum: None,
            other_after_solver_setmatrix: None,
            other_solver_monitor: None,
            other_eps_grav: None,
            other_astero_freq_corr: None,
            other_diffusion_factor: None,
            other_diffusion: None,
            other_diffusion_coefficients: None,
            other_kap_get_op_mono: None,
            other_net_get: None,
            other_net_derivs: None,
            other_eos: None,
            use_other_eos_component: false,
            use_other_eos_results: false,
            other_kap_hooks: None,
            use_other_elect_cond_opacity: false,
            use_other_compton_opacity: false,
            use_other_radiative_opacity: false,
            other_export_pulse_data: None,
            other_get_pulse_data: None,
            other_edit_pulse_data: None,
            brunt_n2_composition_term: vec![0.0; nz],
            smoothed_brunt_b: vec![0.0; nz],
            mass_correction: vec![1.0; nz],
            extra_grav: vec![StarAdOrder1::ZERO; nz],
            extra_pressure: vec![StarAdOrder1::ZERO; nz],
            uq_ad: vec![StarAdOrder1::ZERO; nz],
            dln_e_dxa_for_partials: vec![0.0; nz * species],
            dln_peos_dxa_for_partials: vec![0.0; nz * species],
            d_eos_dxa: vec![0.0; nz * species * 2],
            cv_for_partials: vec![0.0; nz],
            de_drho_for_partials: vec![0.0; nz],
            ds_drho_for_partials: vec![0.0; nz],
            ds_dt_for_partials: vec![0.0; nz],
            qq: vec![0.0; nz],
            rsp: crate::rsp::def::RspState::new(nz),
            omega_old: vec![0.0; nz],
            remesh_omega_storage:
                crate::rotation::recycled_omega::RecycledOmegaStorage::default(),
            j_rot_old: vec![0.0; nz],
            eps_mdot_old: vec![0.0; nz],
            opacity_start_surf: 0.0,
            fixed_gradr_sticky: vec![false; nz],
            xa_removed: vec![0.0; species],
            mixing: crate::mix::mixing_state::MixingAuxState::new(nz),
            step_hist: StepHistoryScalars::default(),
            crystal_core_boundary_mass: -1.0,
            phase_sep_mixing_mass: -1.0,
            diffusion_call_number: 0,
            edv: vec![0.0; nz * species],
            extra_diffusion_factor: vec![0.0; nz * species],
            e_field: vec![0.0; nz],
            g_field_element_diffusion: vec![0.0; nz],
            diffusion_d_self: vec![0.0; nz * species],
            typical_charge: vec![0.0; nz * species],
            v_rad: vec![0.0; nz * species],
            g_rad: vec![0.0; nz * species],
            diffusion_dx: vec![0.0; nz * species],
            mesh_call_number: 0,
            num_hydro_splits: 0,
            num_hydro_merges: 0,
            mesh_adjust_ie_conservation: 0.0,
            mesh_adjust_pe_conservation: 0.0,
            mesh_adjust_ke_conservation: 0.0,
            mesh_adjust_eturb_conservation: 0.0,
            other_mesh_functions: None,
            other_mesh_delta_coeff_factor: None,
            planned_mesh: crate::mesh::adjust::PlannedMeshSlot::default(),
            micro_cache: crate::micro::cache::MicrophysicsCache::default(),
            burn_zone_mass_non_rsp_computed: false,
            rate_factors: None,
            net_search_dir: None,
            profile_extra: Vec::new(),
            profile_extra_name: Vec::new(),
        }
    }

    /// Resizes all zone- and species-indexed arrays to `(nz, species)`.
    pub fn resize(&mut self, nz: usize, species: usize) {
        for v in [
            &mut self.cp_start,
            &mut self.grada_start,
            &mut self.chi_t_start,
            &mut self.chi_rho_start,
            &mut self.cv_start,
            &mut self.de_drho_start,
            &mut self.ergs_error,
            &mut self.eos_frac_pc,
            &mut self.latent_ddlnrho,
            &mut self.latent_ddlnt,
            &mut self.latent_ddlnrho_start,
            &mut self.latent_ddlnt_start,
            &mut self.zbar_start,
            &mut self.burn_avg_epsnuc,
            &mut self.extra_heat,
            &mut self.d_extra_heat_dlnd,
            &mut self.d_extra_heat_dlnt,
            &mut self.eps_wd_sedimentation,
            &mut self.eps_diffusion,
            &mut self.eps_pre_mix,
            &mut self.eps_phase_separation,
            &mut self.irradiation_heat,
            &mut self.etrb,
            &mut self.etrb_start,
            &mut self.et_rsp_old,
            &mut self.hp_face_old,
            &mut self.csound_start,
            &mut self.dxh_v,
            &mut self.dxh_u,
            &mut self.dxh_alpha_rti,
            &mut self.dudt_rti,
            &mut self.abs_du_plus_cs,
            &mut self.abs_du_div_cs,
            &mut self.dedt_rti,
            &mut self.boost_for_eta_rti,
            &mut self.rti_du_diffusion_kick,
            &mut self.dpdr_info,
            &mut self.drhodr_info,
            &mut self.mlt_vc_old,
            &mut self.eta_rti,
            &mut self.etamid_rti,
            &mut self.sig_rti,
            &mut self.sigmid_rti,
            &mut self.dpdr_drhodr_info,
            &mut self.source_plus_alpha_rti,
            &mut self.source_minus_alpha_rti,
            &mut self.alpha_rti,
            &mut self.alpha_rti_start,
            &mut self.alpha_rti_old,
            &mut self.alpha_rti_xh,
            &mut self.alpha_rti_xh_old,
            &mut self.u_face_start,
            &mut self.w_div_wc,
            &mut self.d_fp_rot_dlnr,
            &mut self.d_ft_rot_dlnr,
            &mut self.d_fp_rot_dw_div_wc,
            &mut self.d_i_rot_dw_div_wc,
            &mut self.d_ft_rot_dw_div_wc,
            &mut self.r_polar,
            &mut self.r_equatorial,
            &mut self.i_rot,
            &mut self.d_i_rot_dlnr,
            &mut self.am_nu_non_rot,
            &mut self.am_nu_rot,
            &mut self.am_nu_omega,
            &mut self.am_nu_j,
            &mut self.am_sig_omega,
            &mut self.am_sig_j,
            &mut self.extra_jdot,
            &mut self.extra_omegadot,
            &mut self.d_extra_jdot_domega_m1,
            &mut self.d_extra_jdot_domega_00,
            &mut self.d_extra_jdot_domega_p1,
            &mut self.d_extra_omegadot_domega_m1,
            &mut self.d_extra_omegadot_domega_00,
            &mut self.d_extra_omegadot_domega_p1,
            &mut self.brunt_n2_composition_term,
            &mut self.smoothed_brunt_b,
            &mut self.omega_old,
            &mut self.j_rot_old,
            &mut self.eps_mdot_old,
            &mut self.e_field,
            &mut self.g_field_element_diffusion,
            &mut self.extra_opacity_factor,
            &mut self.max_abs_xa_corr,
        ] {
            v.resize(nz, 0.0);
        }
        self.p_face_start.resize(nz, -1.0);
        self.rho_start.resize(nz, -1.0e99);
        self.r_start.resize(nz, -1.0e99);
        self.m_grav_start.resize(nz, 0.0);
        self.t_start.resize(nz, -1.0e99);
        self.vc.resize(nz, 0.0);
        self.rmid_start.resize(nz, -1.0e99);
        self.pvsc_start.resize(nz, PVSC_START_UNSET);
        for v in [
            &mut self.fp_rot,
            &mut self.ft_rot,
            &mut self.mass_correction,
        ] {
            v.resize(nz, 1.0);
        }
        for ad in [
            &mut self.eq_ad,
            &mut self.chi_ad,
            &mut self.extra_grav,
            &mut self.extra_pressure,
            &mut self.uq_ad,
            &mut self.u_face_ad,
            &mut self.p_face_ad,
        ] {
            ad.resize(nz, StarAdOrder1::ZERO);
        }
        let n_sp = nz * species;
        self.kap_frac.resize(nz, [0.0; 4]);
        self.kap_frac_op_mono.resize(nz, 0.0);
        self.nonnucneu_channels.resize(nz, [0.0; 5]);
        self.eps_nuc_categories
            .resize(nz, [0.0; spyres_chem::NUM_CATEGORIES]);
        self.d_eps_grav_dx.resize(n_sp, 0.0);
        self.dln_e_dxa_for_partials.resize(n_sp, 0.0);
        self.dln_peos_dxa_for_partials.resize(n_sp, 0.0);
        self.edv.resize(n_sp, 0.0);
        self.extra_diffusion_factor.resize(n_sp, 0.0);
        self.diffusion_d_self.resize(n_sp, 0.0);
        self.typical_charge.resize(n_sp, 0.0);
        self.v_rad.resize(n_sp, 0.0);
        self.g_rad.resize(n_sp, 0.0);
        self.diffusion_dx.resize(n_sp, 0.0);
        self.burn_num_iters.resize(nz, 0);
        self.fixed_gradr_sticky.resize(nz, false);
        self.xa_removed.resize(species, 0.0);
        for col in &mut self.profile_extra {
            if !col.is_empty() {
                col.resize(nz, 0.0);
            }
        }
        self.mixing.resize(nz);
        self.rsp.resize(nz);
    }

    /// Initializes `v_div_csound` and `dr_div_csound` per `alloc.f90:753,
    /// 761, 1466-1469, 1753-1759`.
    pub(crate) fn init_report_zone_arrays(
        &mut self,
        nz: usize,
        fill_arrays_with_nans: bool,
        zero_when_allocate: bool,
    ) {
        self.v_div_csound = alloc_report_zone_array(
            nz,
            fill_arrays_with_nans,
            zero_when_allocate,
        );
        self.dr_div_csound = alloc_report_zone_array(
            nz,
            fill_arrays_with_nans,
            zero_when_allocate,
        );
    }

    /// Grows `v_div_csound` and `dr_div_csound` on mesh expansion per
    /// `do_reallocate` (`star/private/alloc.f90:1771-1794`), never zero-filling
    /// when `zero_when_allocate` is false.
    pub(crate) fn resize_report_zone_arrays(
        &mut self,
        nz: usize,
        fill_arrays_with_nans: bool,
        zero_when_allocate: bool,
    ) {
        for v in [&mut self.v_div_csound, &mut self.dr_div_csound] {
            if fill_arrays_with_nans {
                if nz > v.len() {
                    v.resize(nz, MESA_ALLOC_SNAN);
                }
            } else if zero_when_allocate && nz > v.len() {
                v.resize(nz, 0.0);
            }
        }
    }

    /// Snapshots start-of-step thermodynamic and turbulent velocity arrays.
    pub fn save_start(
        &mut self,
        cp: &[f64],
        cv: &[f64],
        de_drho: &[f64],
        grada: &[f64],
        chi_t: &[f64],
        chi_rho: &[f64],
        csound: &[f64],
        _mlt_vc: &[f64],
    ) {
        self.cp_start.clone_from_slice(cp);
        self.cv_start.clone_from_slice(cv);
        self.de_drho_start.clone_from_slice(de_drho);
        self.grada_start.clone_from_slice(grada);
        self.chi_t_start.clone_from_slice(chi_t);
        self.chi_rho_start.clone_from_slice(chi_rho);
        self.csound_start.clone_from_slice(csound);
        // `s% latent_ddlnT_start(k) = s% latent_ddlnT(k)` and
        // `s% latent_ddlnRho_start(k) = s% latent_ddlnRho(k)`
        // (`star/private/struct_burn_mix.f90:325-326`).
        self.latent_ddlnt_start.clone_from(&self.latent_ddlnt);
        self.latent_ddlnrho_start.clone_from(&self.latent_ddlnrho);
        self.etrb_start.clone_from(&self.etrb);
        self.alpha_rti_start.clone_from(&self.alpha_rti);
    }
}

impl super::model::StarModel {
    /// Returns whether `species`, `nvar_hydro`, or `change_net` changed since
    /// `prev_mesh_*` was captured at the start of the current step
    /// (`s% prev_mesh_species_or_nvar_hydro_changed`).
    #[must_use]
    pub fn prev_mesh_species_or_nvar_hydro_changed(&self) -> bool {
        self.aux.step_hist.prev_mesh_species_or_nvar_hydro_changed
    }

    /// Sets `s% prev_mesh_species_or_nvar_hydro_changed`.
    pub fn set_prev_mesh_species_or_nvar_hydro_changed(
        &mut self,
        changed: bool,
    ) {
        self.aux.step_hist.prev_mesh_species_or_nvar_hydro_changed = changed;
    }

    /// Returns the number of extra profile columns stored on `self`
    /// (`s% num_extra_profile_cols`).
    #[must_use]
    pub fn num_extra_profile_cols(&self) -> usize {
        self.aux
            .step_hist
            .num_extra_profile_cols
            .min(self.aux.step_hist.extra_profile_col_names.len())
            .min(self.aux.step_hist.extra_profile_col_vals.len())
    }

    /// Returns the stored extra profile column names (`s% extra_profile_col_names`).
    #[must_use]
    pub fn extra_profile_col_names(&self) -> &[String] {
        let n = self.num_extra_profile_cols();
        &self.aux.step_hist.extra_profile_col_names[..n]
    }

    /// Returns the stored extra profile column values (`s% extra_profile_col_vals`).
    #[must_use]
    pub fn extra_profile_col_vals(&self) -> &[Vec<f64>] {
        let n = self.num_extra_profile_cols();
        &self.aux.step_hist.extra_profile_col_vals[..n]
    }

    /// Clears stored `pgstar` extra profile columns (`num_extra_profile_cols = 0`).
    pub fn clear_extra_profile_cols(&mut self) {
        self.aux.step_hist.num_extra_profile_cols = 0;
        self.aux.step_hist.extra_profile_col_names.clear();
        self.aux.step_hist.extra_profile_col_vals.clear();
    }

    /// Stores extra profile columns on `self` (`s% num_extra_profile_cols`,
    /// `extra_profile_col_names`, `extra_profile_col_vals`).
    ///
    /// Clears stored columns first; succeeds with `0` stored columns when
    /// `cols` is empty.
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError::InvalidInput`] (leaving stored
    /// columns cleared) if any column's zone count mismatches `self.nz`.
    pub fn set_extra_profile_cols(
        &mut self,
        cols: Vec<(String, Vec<f64>)>,
    ) -> Result<(), crate::controls::StarError> {
        self.clear_extra_profile_cols();
        if let Some((name, vals)) =
            cols.iter().find(|(_, vals)| vals.len() != self.nz)
        {
            return Err(crate::controls::StarError::InvalidInput(format!(
                "set_extra_profile_cols: column '{}' has {} zones, expected {}",
                name.trim(),
                vals.len(),
                self.nz
            )));
        }
        if cols.is_empty() {
            return Ok(());
        }
        let n = cols.len();
        self.aux.step_hist.extra_profile_col_names.reserve(n);
        self.aux.step_hist.extra_profile_col_vals.reserve(n);
        for (name, vals) in cols {
            self.aux.step_hist.extra_profile_col_names.push(name);
            self.aux.step_hist.extra_profile_col_vals.push(vals);
        }
        self.aux.step_hist.num_extra_profile_cols = n;
        Ok(())
    }

    /// Evaluates `extras.extra_profile_columns(self)` and updates the stored
    /// `pgstar` extra profile columns, matching MESA `onScreen_Plots`
    /// (`star/private/pgstar_full.f90:1390-1409`).
    ///
    /// Always resets `num_extra_profile_cols = 0` first and clears on error
    /// (`ierr /= 0` in MESA leaves `num_extra_profile_cols = 0`).
    pub fn update_pgstar_extra_profile_cols(
        &mut self,
        extras: &dyn crate::inlist::runner::StarExtras,
    ) {
        self.clear_extra_profile_cols();
        if let Ok(cols) = extras.extra_profile_columns(self) {
            let _ = self.set_extra_profile_cols(cols);
        }
    }

    /// Returns borrowed `(names, vals)` slices for the stored extra profile
    /// columns, suitable for `get_profile_id` / `get_profile_val` /
    /// `rsp_after_step_map`.
    #[must_use]
    pub fn stored_extra_profile_columns(&self) -> (Vec<&str>, Vec<&[f64]>) {
        let n = self.num_extra_profile_cols();
        let names = self.aux.step_hist.extra_profile_col_names[..n]
            .iter()
            .map(|s| s.trim())
            .collect();
        let vals = self.aux.step_hist.extra_profile_col_vals[..n]
            .iter()
            .map(Vec::as_slice)
            .collect();
        (names, vals)
    }

    /// Sets 1-based `s% profile_extra(:, slot_1based)` (`1..=100`) on `self`
    /// (`star_data/public/star_data_def.f90:96`,
    /// `star_data/public/star_data_def.inc:384`).
    ///
    /// Untouched slots remain empty so reading an unset `extra N` column
    /// still returns an explicit error (`#169`, `#2009`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError::InvalidInput`] if `slot_1based`
    /// is outside `1..=MAX_NUM_PROFILE_EXTRAS` or `vals.len() != self.nz`.
    pub fn set_profile_extra(
        &mut self,
        slot_1based: usize,
        vals: Vec<f64>,
    ) -> Result<(), crate::controls::StarError> {
        let max_slots = crate::io::profile::columns::MAX_NUM_PROFILE_EXTRAS;
        if slot_1based == 0 || slot_1based > max_slots {
            return Err(crate::controls::StarError::InvalidInput(format!(
                "set_profile_extra: slot {slot_1based} is outside 1..={max_slots} \
                 (star_data/public/star_data_def.inc:384)"
            )));
        }
        if vals.len() != self.nz {
            return Err(crate::controls::StarError::InvalidInput(format!(
                "set_profile_extra: slot {slot_1based} has {} zones, expected {}",
                vals.len(),
                self.nz
            )));
        }
        if self.aux.profile_extra.len() < slot_1based {
            self.aux.profile_extra.resize_with(slot_1based, Vec::new);
        }
        self.aux.profile_extra[slot_1based - 1] = vals;
        Ok(())
    }

    /// Sets 1-based `s% profile_extra_name(slot_1based)` (`1..=100`) on `self`
    /// (`star_data/public/star_data_def.f90:97`).
    ///
    /// # Errors
    /// Returns [`crate::controls::StarError::InvalidInput`] if `slot_1based`
    /// is outside `1..=MAX_NUM_PROFILE_EXTRAS`.
    pub fn set_profile_extra_name(
        &mut self,
        slot_1based: usize,
        name: String,
    ) -> Result<(), crate::controls::StarError> {
        let max_slots = crate::io::profile::columns::MAX_NUM_PROFILE_EXTRAS;
        if slot_1based == 0 || slot_1based > max_slots {
            return Err(crate::controls::StarError::InvalidInput(format!(
                "set_profile_extra_name: slot {slot_1based} is outside 1..={max_slots} \
                 (star_data/public/star_data_def.inc:384)"
            )));
        }
        if self.aux.profile_extra_name.len() < slot_1based {
            self.aux
                .profile_extra_name
                .resize_with(slot_1based, String::new);
        }
        self.aux.profile_extra_name[slot_1based - 1] = name;
        Ok(())
    }
}
