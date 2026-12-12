// SPDX-License-Identifier: GPL-3.0-or-later
//! Atmosphere/energy option enums, solver failure diagnostics (`StarError`,
//! `StepFailureInfo`), and Henyey variable/equation layouts (`VarLayout`).

use std::fmt;

use spyres_atm::{
    ATM_T_TAU_EDDINGTON, ATM_T_TAU_KRISHNA_SWAMY, ATM_T_TAU_SOLAR_HOPF,
    ATM_T_TAU_TRAMPEDACH_SOLAR,
};

/// Atmosphere boundary condition option (`atm_option` in `star_controls.inc`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum AtmOption {
    /// Grey $T(\tau)$ relation (`'T_tau'`).
    TTau,
    /// Tabulated atmosphere (`'table'`).
    Table,
    /// Irradiated grey atmosphere (`'irradiated_grey'`, Guillot & Havel 2011;
    /// `star/defaults/controls.defaults:4292-4297`, `star/private/atm_support.f90:93-100`).
    IrradiatedGrey,
    /// Trivial atmosphere at fixed `atm_fixed_Teff` (`'fixed_Teff'`,
    /// `star/private/hydro_vars.f90:864-879`).
    FixedTeff,
    /// Trivial atmosphere at fixed `atm_fixed_Tsurf` (`'fixed_Tsurf'`,
    /// `star/private/hydro_vars.f90:881-896`).
    FixedTsurf,
    /// Trivial atmosphere at fixed `atm_fixed_Psurf` (`'fixed_Psurf'`,
    /// `star/private/hydro_vars.f90:898-937`).
    FixedPsurf,
    /// Trivial atmosphere at fixed `atm_fixed_Psurf` and `atm_fixed_Tsurf`
    /// (`'fixed_Psurf_and_Tsurf'`, `star/private/hydro_vars.f90:939-950`).
    FixedPsurfAndTsurf,
}

impl AtmOption {
    /// The `atm_option` string (`star/defaults/controls.defaults`).
    #[must_use]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::TTau => "T_tau",
            Self::Table => "table",
            Self::IrradiatedGrey => "irradiated_grey",
            Self::FixedTeff => "fixed_Teff",
            Self::FixedTsurf => "fixed_Tsurf",
            Self::FixedPsurf => "fixed_Psurf",
            Self::FixedPsurfAndTsurf => "fixed_Psurf_and_Tsurf",
        }
    }

    /// The `fixed_*` trivial-atmosphere options, which `get_surf_PT` handles
    /// itself and follows with the `Pextra` term
    /// (`star/private/hydro_vars.f90:862-950, 989-1013`).
    #[must_use]
    pub const fn is_fixed(self) -> bool {
        matches!(
            self,
            Self::FixedTeff
                | Self::FixedTsurf
                | Self::FixedPsurf
                | Self::FixedPsurfAndTsurf
        )
    }
}

/// Grey $T(\tau)$ relation identifier (`atm_T_tau_relation` in `star_controls.inc`).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum AtmTTauRelation {
    /// Eddington grey $T^4 = \tfrac{3}{4} T_{\mathrm{eff}}^4 (\tau + 2/3)$ (`'Eddington'`).
    Eddington,
    /// Solar Hopf relation (`'solar_Hopf'`).
    SolarHopf,
    /// Krishna Swamy (1966) empirical relation (`'Krishna_Swamy'`).
    KrishnaSwamy,
    /// Trampedach et al. (2014) 3D radiation-hydrodynamics relation (`'Trampedach_solar'`).
    TrampedachSolar,
}

impl AtmTTauRelation {
    /// Returns the `spyres-atm` integer relation ID (`ATM_T_TAU_*`).
    #[must_use]
    pub const fn id(self) -> i32 {
        match self {
            Self::Eddington => ATM_T_TAU_EDDINGTON,
            Self::SolarHopf => ATM_T_TAU_SOLAR_HOPF,
            Self::KrishnaSwamy => ATM_T_TAU_KRISHNA_SWAMY,
            Self::TrampedachSolar => ATM_T_TAU_TRAMPEDACH_SOLAR,
        }
    }
}

/// Grey $T(\tau)$ atmosphere opacity prescription (`atm_T_tau_opacity` in
/// `star/defaults/controls.defaults:4440` and `star/private/atm_support.f90:278-341`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum AtmTTauOpacity {
    /// Constant opacity equal to outer-cell `opacity[0]` (`'fixed'`).
    #[default]
    Fixed,
    /// Uniform atmosphere opacity iterated to consistency with EOS and kap (`'iterated'`).
    Iterated,
    /// Depth-varying opacity integrated inward via `dopri5` (`'varying'`).
    Varying,
}

/// Thermal opacity treatment for `atm_option = 'irradiated_grey'`
/// (`atm_irradiated_opacity` in `star/defaults/controls.defaults:4524-4540`
/// and `star/private/atm_support.f90:790-826`).
#[derive(
    Debug,
    Clone,
    Copy,
    Default,
    PartialEq,
    Eq,
    serde::Serialize,
    serde::Deserialize,
)]
pub enum AtmIrradiatedOpacity {
    /// Uniform opacity fixed to `opacity_start[0]` / `opacity[0]` (`'fixed'`).
    #[default]
    Fixed,
    /// Uniform thermal opacity iterated to consistency with EOS and kap (`'iterated'`).
    Iterated,
}

/// Structured diagnostic payload returned inside [`StarError::StepFailure`].
#[derive(Debug, Clone, PartialEq)]
pub struct StepFailureInfo {
    /// Stellar `model_number` being attempted or evaluated.
    pub model_number: usize,
    /// Zero-based zone index holding the maximum residual or failing condition.
    pub zone: Option<usize>,
    /// Name of the equation holding the maximum residual.
    pub equation: Option<String>,
    /// Name of the paired solver variable at `zone`.
    pub variable: Option<String>,
    /// Signed offending residual or diagnostic value.
    pub value: Option<f64>,
    /// L2 residual norm across all solver equations.
    pub residual_norm: f64,
    /// L-infinity maximum absolute residual across solver equations.
    pub max_residual: f64,
    /// L2 scaled correction norm across solver variables.
    pub correction_norm: f64,
    /// L-infinity maximum scaled correction.
    pub max_correction: f64,
    /// Attempted timestep $\Delta t$ in seconds.
    pub dt: f64,
    /// Number of Newton iterations completed before failure.
    pub iterations: usize,
    /// Retry attempt count recorded when step retries are exhausted.
    pub retries: usize,
    /// Reason recorded for the retry or step rejection.
    pub retry_reason: String,
    /// Concise summary of the failure site and cause.
    pub detail: String,
    /// `true` when the step gave up because `retry_cnt` passed `retry_limit`:
    /// `prepare_to_retry` returns `terminate` (`star/private/evolve.f90:2214-2217`)
    /// and the evolve loop ends with `ierr = 0` instead of raising an error.
    pub retry_limit_exhausted: bool,
}

impl fmt::Display for StepFailureInfo {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "model={} dt={:.3e} s iters={} retries={}",
            self.model_number, self.dt, self.iterations, self.retries
        )?;
        if let Some(zone) = self.zone {
            write!(f, " zone={zone}")?;
        }
        if let Some(ref eq) = self.equation {
            write!(f, " eq={eq}")?;
        }
        if let Some(ref var) = self.variable {
            write!(f, " var={var}")?;
        }
        if let Some(val) = self.value {
            write!(f, " val={val:.3e}")?;
        }
        write!(
            f,
            " rnorm={:.3e} rmax={:.3e} cnorm={:.3e} cmax={:.3e}",
            self.residual_norm,
            self.max_residual,
            self.correction_norm,
            self.max_correction
        )?;
        if !self.retry_reason.is_empty() {
            write!(f, " retry_reason={}", self.retry_reason)?;
        }
        if !self.detail.is_empty() {
            write!(f, ": {}", self.detail)?;
        }
        Ok(())
    }
}

/// Error conditions returned by `spyres-star` routines.
#[derive(Debug, Clone, PartialEq)]
pub enum StarError {
    /// Invalid configuration or input dimension.
    InvalidInput(String),
    /// Failure during ZAMS or `.mod`/`.photo` file parsing or serialization.
    IoError(String),
    /// Microphysics (EOS, opacity, reaction network, or atmosphere) failure.
    MicrophysicsError(String),
    /// Non-convergence in root-finding or Henyey Newton-Raphson solver.
    ConvergenceFailure(String),
    /// Structured Newton-step or retry-cascade failure with diagnostics.
    StepFailure(Box<StepFailureInfo>),
    /// Controlled runtime termination (e.g. timestep controller limit).
    Terminated {
        /// Active stellar model number when termination triggered.
        model_number: usize,
        /// Termination code or reason string.
        reason: String,
    },
}

impl StarError {
    /// Returns `true` for errors that may recover under a smaller timestep or
    /// outer retry, and `false` for non-retriable input, I/O, or termination
    /// errors (`#150`).
    #[must_use]
    pub const fn is_retriable(&self) -> bool {
        !matches!(
            self,
            Self::InvalidInput(_) | Self::IoError(_) | Self::Terminated { .. }
        )
    }
}

impl fmt::Display for StarError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(msg) => write!(f, "invalid star input: {msg}"),
            Self::IoError(msg) => write!(f, "star model I/O error: {msg}"),
            Self::MicrophysicsError(msg) => {
                write!(f, "star microphysics error: {msg}")
            }
            Self::ConvergenceFailure(msg) => {
                write!(f, "star solver convergence failure: {msg}")
            }
            Self::StepFailure(info) => write!(f, "star step failed: {info}"),
            Self::Terminated {
                model_number,
                reason,
            } => write!(f, "star terminated at model {model_number}: {reason}"),
        }
    }
}

impl std::error::Error for StarError {}

/// Energy conservation equation formulation (`energy_eqn_option` in MESA).
#[derive(
    Debug, Clone, Copy, PartialEq, Eq, serde::Serialize, serde::Deserialize,
)]
pub enum EnergyEqnOption {
    /// Total energy conservation $de/dt + P\,d(1/\rho)/dt$ (`'dedt'`).
    Dedt,
    /// Gravitational energy form $\epsilon_{\mathrm{grav}} = -T\,ds/dt$ (`'eps_grav'`).
    EpsGrav,
}

/// Dynamic hydrodynamic variable and equation slot layout (`set_var_info` in
/// `star/private/alloc.f90:2002-2110`).
///
/// All indices are 0-based into per-zone slices of length `nvar_hydro` or
/// `nvar_total = nvar_hydro + species`.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct VarLayout {
    /// Cell-centered $\ln\rho$ variable slot (`0`, Fortran `1`).
    pub i_lnd: usize,
    /// Cell-centered $\ln T$ variable slot (`1`, Fortran `2`).
    pub i_lnt: usize,
    /// Face-centered $\ln R$ variable slot (`2`, Fortran `3`).
    pub i_lnr: usize,
    /// Face-centered luminosity $L$ variable slot (`3`, Fortran `4`).
    pub i_lum: usize,
    /// Optional face-centered velocity $v$ variable slot (`v_flag`).
    pub i_v: Option<usize>,
    /// Optional cell-centered Riemann velocity $u$ variable slot (`u_flag`).
    pub i_u: Option<usize>,
    /// Optional cell-centered turbulent velocity $w = \sqrt{e_t}$ variable slot (`RSP2_flag`).
    pub i_w: Option<usize>,
    /// Optional face-centered pressure scale height $H_P$ variable slot (`RSP2_flag`).
    pub i_hp: Option<usize>,
    /// Optional cell-centered Rayleigh-Taylor instability amplitude $\alpha_{\mathrm{RTI}}$ slot (`RTI_flag`).
    pub i_alpha_rti: Option<usize>,
    /// Optional face-centered $\omega/\omega_{\mathrm{crit}}$ slot
    /// (`i_w_div_wc`, `w_div_wc_flag`; `star/private/alloc.f90:2359-2363`).
    #[serde(default)]
    pub i_w_div_wc: Option<usize>,
    /// Optional cell-centered specific angular momentum $j_{\mathrm{rot}}$
    /// slot (`i_j_rot`, `j_rot_flag`; `star/private/alloc.f90:2365-2369`).
    #[serde(default)]
    pub i_j_rot: Option<usize>,
    /// Number of hydrodynamic variables per zone (`4` in hydrostatic mode, `5`
    /// with velocity, `6` with velocity + `RTI_flag`, `7` with velocity + `RSP2_flag`).
    pub nvar_hydro: usize,
    /// Number of nuclear network species (`species`).
    pub species: usize,
    /// Total coupled solver variables per zone (`nvar_hydro + species`).
    pub nvar_total: usize,
    /// Temperature gradient / surface $T$ equation slot (`i_equL`).
    pub i_equ_l: usize,
    /// Momentum / hydrostatic / surface $P$ equation slot (`i_dv_dt`).
    pub i_dv_dt: usize,
    /// Continuity / volume-radius equation slot (`i_dlnd_dt`).
    pub i_dlnd_dt: usize,
    /// Energy conservation equation slot (`i_dlnE_dt`).
    pub i_dlne_dt: usize,
    /// Optional radius-velocity kinematic equation slot (`i_dlnR_dt`).
    pub i_dlnr_dt: Option<usize>,
    /// Optional `RSP2` turbulent energy equation slot (`i_turbulent_energy`).
    pub i_turbulent_energy: Option<usize>,
    /// Optional `RSP2` pressure scale height algebraic equation slot (`i_equ_Hp`).
    pub i_equ_hp: Option<usize>,
    /// Optional Rayleigh-Taylor amplitude transport equation slot (`i_dalpha_RTI_dt`).
    pub i_dalpha_rti_dt: Option<usize>,
    /// Optional $\omega/\omega_{\mathrm{crit}}$ algebraic equation slot
    /// (`i_equ_w_div_wc = i_w_div_wc`, `star/private/alloc.f90:2394`).
    #[serde(default)]
    pub i_equ_w_div_wc: Option<usize>,
    /// Optional $j_{\mathrm{rot}}$ equation slot
    /// (`i_dj_rot_dt = i_j_rot`, `star/private/alloc.f90:2395`).
    #[serde(default)]
    pub i_dj_rot_dt: Option<usize>,
}

impl VarLayout {
    /// Constructs the variable and equation layout for `(species, v_flag, u_flag)`
    /// matching `set_var_info` in `star/private/alloc.f90:2301-2437`.
    #[must_use]
    pub const fn new(species: usize, v_flag: bool, u_flag: bool) -> Self {
        Self::with_flags(species, v_flag, u_flag, false, false)
    }

    /// Constructs the variable and equation layout including optional `RSP2`
    /// coupled `(w, Hp)` variables (`star/private/alloc.f90:2347-2405`).
    #[must_use]
    pub const fn with_rsp2(
        species: usize,
        v_flag: bool,
        u_flag: bool,
        rsp2_flag: bool,
    ) -> Self {
        Self::with_flags(species, v_flag, u_flag, rsp2_flag, false)
    }

    /// Constructs the full variable and equation layout including optional
    /// `RSP2` `(w, Hp)` and `RTI` `alpha_RTI` variables
    /// (`star/private/alloc.f90:2342-2426`).
    #[must_use]
    pub const fn with_flags(
        species: usize,
        v_flag: bool,
        u_flag: bool,
        rsp2_flag: bool,
        rti_flag: bool,
    ) -> Self {
        let i_lnd = 0;
        let i_lnt = 1;
        let i_lnr = 2;
        let i_lum = 3;
        let mut nvar_hydro = 4;
        let i_v = if v_flag {
            let idx = nvar_hydro;
            nvar_hydro += 1;
            Some(idx)
        } else {
            None
        };
        // `if (s% u_flag) then i_u = ...` independently of `v_flag`
        // (`star/private/alloc.f90:2329-2333`).
        let i_u = if u_flag {
            let idx = nvar_hydro;
            nvar_hydro += 1;
            Some(idx)
        } else {
            None
        };
        // `RTI_flag` is numbered before the `RSP` and `RSP2` variables
        // (`star/private/alloc.f90:2335-2357`). The `RSP` variables
        // (`i_Et_RSP`, `i_erad_RSP`, `i_Fr_RSP`) belong to the separate RSP
        // solver here.
        let i_alpha_rti = if rti_flag {
            let ia = nvar_hydro;
            nvar_hydro += 1;
            Some(ia)
        } else {
            None
        };
        let (i_w, i_hp) = if rsp2_flag {
            let iw = nvar_hydro;
            let ihp = nvar_hydro + 1;
            nvar_hydro += 2;
            (Some(iw), Some(ihp))
        } else {
            (None, None)
        };
        let has_vel = v_flag || u_flag;
        let (i_equ_l, i_dv_dt, i_dlnd_dt, i_dlne_dt, i_dlnr_dt) = if has_vel {
            (i_lum, 4, i_lnd, i_lnt, Some(i_lnr))
        } else {
            (i_lnd, i_lnt, i_lnr, i_lum, None)
        };
        Self {
            i_lnd,
            i_lnt,
            i_lnr,
            i_lum,
            i_v,
            i_u,
            i_w,
            i_hp,
            i_alpha_rti,
            i_w_div_wc: None,
            i_j_rot: None,
            nvar_hydro,
            species,
            nvar_total: nvar_hydro + species,
            i_equ_l,
            i_dv_dt,
            i_dlnd_dt,
            i_dlne_dt,
            i_dlnr_dt,
            i_turbulent_energy: i_w,
            i_equ_hp: i_hp,
            i_dalpha_rti_dt: i_alpha_rti,
            i_equ_w_div_wc: None,
            i_dj_rot_dt: None,
        }
    }

    /// Appends the `w_div_wc` variable and its equation when `w_div_wc_flag`
    /// is set. Upstream numbers it after the `RTI` and `RSP2` variables
    /// (`star/private/alloc.f90:2359-2363`) and pairs the equation with it
    /// (`i_equ_w_div_wc = i_w_div_wc`, `alloc.f90:2394`). Call it before
    /// [`Self::with_j_rot`], which numbers `j_rot` after it.
    #[must_use]
    pub const fn with_w_div_wc(mut self, w_div_wc_flag: bool) -> Self {
        if w_div_wc_flag && self.i_w_div_wc.is_none() && self.i_j_rot.is_none()
        {
            let idx = self.nvar_hydro;
            self.i_w_div_wc = Some(idx);
            self.i_equ_w_div_wc = Some(idx);
            self.nvar_hydro += 1;
            self.nvar_total = self.nvar_hydro + self.species;
        }
        self
    }

    /// Appends the `j_rot` variable and its equation when `j_rot_flag` is
    /// set, after every other hydro variable
    /// (`star/private/alloc.f90:2365-2369`, `i_dj_rot_dt = i_j_rot`,
    /// `alloc.f90:2395`).
    #[must_use]
    pub const fn with_j_rot(mut self, j_rot_flag: bool) -> Self {
        if j_rot_flag && self.i_j_rot.is_none() {
            let idx = self.nvar_hydro;
            self.i_j_rot = Some(idx);
            self.i_dj_rot_dt = Some(idx);
            self.nvar_hydro += 1;
            self.nvar_total = self.nvar_hydro + self.species;
        }
        self
    }

    /// Builds the layout implied by `controls` for `species` isotopes:
    /// [`Self::with_flags`] followed by [`Self::with_w_div_wc`]
    /// (`set_var_info`, `star/private/alloc.f90:2301-2437`).
    #[must_use]
    pub fn from_controls(
        species: usize,
        controls: &crate::controls::StarControls,
    ) -> Self {
        Self::with_flags(
            species,
            controls.v_flag,
            controls.u_flag,
            controls.rsp2_flag,
            controls.rti_flag,
        )
        .with_w_div_wc(controls.w_div_wc_flag)
        .with_j_rot(controls.j_rot_flag)
    }

    /// Returns the solver variable index (`0..nvar_total`) for species `j`
    /// (`0..species`).
    #[must_use]
    #[inline]
    pub const fn chem_var_index(&self, j: usize) -> usize {
        self.nvar_hydro + j
    }

    /// Returns the number of coupled variables per zone (`nvar_total` when
    /// `include_chem` is true, or `nvar_hydro` otherwise).
    #[must_use]
    #[inline]
    pub const fn nvar(&self, include_chem: bool) -> usize {
        if include_chem {
            self.nvar_total
        } else {
            self.nvar_hydro
        }
    }

    /// Returns the MESA equation slot name for 0-based equation `equ_idx`:
    /// upstream's `s% nameofequ` (`star/private/alloc.f90:2416-2430`) and
    /// `'equ_' // chem name` for species (`alloc.f90:2458`).
    ///
    /// With `u_flag` and no `v_flag` the momentum slot is upstream's
    /// `i_du_dt = i_u` and `i_dv_dt = i_v = 0` (`alloc.f90:2377-2378`), so it
    /// is named `du_dt`.
    #[must_use]
    pub fn equation_name(
        &self,
        equ_idx: usize,
        iso_names: &[String],
    ) -> String {
        if equ_idx == self.i_equ_l {
            return String::from("equL");
        }
        if equ_idx == self.i_dv_dt {
            if self.i_v.is_none() && self.i_u.is_some() {
                return String::from("du_dt");
            }
            return String::from("dv_dt");
        }
        if equ_idx == self.i_dlnd_dt {
            return String::from("dlnd_dt");
        }
        if equ_idx == self.i_dlne_dt {
            return String::from("dlnE_dt");
        }
        if self.i_dlnr_dt == Some(equ_idx) {
            return String::from("dlnR_dt");
        }
        if self.i_turbulent_energy == Some(equ_idx) {
            return String::from("detrb_dt");
        }
        if self.i_equ_hp == Some(equ_idx) {
            return String::from("equ_Hp");
        }
        if self.i_dalpha_rti_dt == Some(equ_idx) {
            return String::from("dalpha_RTI_dt");
        }
        if self.i_equ_w_div_wc == Some(equ_idx) {
            return String::from("equ_w_div_wc");
        }
        if self.i_dj_rot_dt == Some(equ_idx) {
            return String::from("dj_rot_dt");
        }
        if equ_idx >= self.nvar_hydro {
            let j = equ_idx - self.nvar_hydro;
            return iso_names.get(j).map_or_else(
                || format!("equ_chem_{j}"),
                |name| format!("equ_{name}"),
            );
        }
        format!("equ_{equ_idx}")
    }

    /// Returns the MESA solver variable name for 0-based slot `var_idx`.
    #[must_use]
    pub fn variable_name(
        &self,
        var_idx: usize,
        iso_names: &[String],
    ) -> String {
        if var_idx == self.i_lnd {
            return String::from("lnd");
        }
        if var_idx == self.i_lnt {
            return String::from("lnT");
        }
        if var_idx == self.i_lnr {
            return String::from("lnR");
        }
        if var_idx == self.i_lum {
            return String::from("L");
        }
        if self.i_v == Some(var_idx) {
            return String::from("v");
        }
        if self.i_u == Some(var_idx) {
            return String::from("u");
        }
        if self.i_w == Some(var_idx) {
            return String::from("w");
        }
        if self.i_hp == Some(var_idx) {
            return String::from("Hp");
        }
        if self.i_alpha_rti == Some(var_idx) {
            return String::from("alpha_RTI");
        }
        if self.i_w_div_wc == Some(var_idx) {
            return String::from("w_div_wc");
        }
        if self.i_j_rot == Some(var_idx) {
            return String::from("j_rot");
        }
        if var_idx >= self.nvar_hydro {
            let j = var_idx - self.nvar_hydro;
            return iso_names
                .get(j)
                .cloned()
                .unwrap_or_else(|| format!("chem_{j}"));
        }
        format!("var_{var_idx}")
    }

    /// Returns the physical solver variable name paired with 0-based equation
    /// slot `equ_idx` (accounting for hydrostatic bandwidth reordering in
    /// `alloc.f90:2372-2386`).
    #[must_use]
    pub fn paired_variable_name(
        &self,
        equ_idx: usize,
        iso_names: &[String],
    ) -> String {
        let has_vel = self.i_v.is_some() || self.i_u.is_some();
        if has_vel {
            if equ_idx == self.i_dlnd_dt {
                return String::from("lnd");
            }
            if equ_idx == self.i_dlne_dt {
                return String::from("lnT");
            }
            if self.i_dlnr_dt == Some(equ_idx) {
                return String::from("lnR");
            }
            if equ_idx == self.i_equ_l {
                return String::from("L");
            }
            if equ_idx == self.i_dv_dt {
                let vel = if self.i_v.is_some() { "v" } else { "u" };
                return String::from(vel);
            }
        } else {
            if equ_idx == self.i_dv_dt {
                return String::from("lnd");
            }
            if equ_idx == self.i_equ_l {
                return String::from("lnT");
            }
            if equ_idx == self.i_dlnd_dt {
                return String::from("lnR");
            }
            if equ_idx == self.i_dlne_dt {
                return String::from("L");
            }
        }
        if self.i_turbulent_energy == Some(equ_idx) {
            return String::from("w");
        }
        if self.i_equ_hp == Some(equ_idx) {
            return String::from("Hp");
        }
        if self.i_dalpha_rti_dt == Some(equ_idx) {
            return String::from("alpha_RTI");
        }
        if self.i_equ_w_div_wc == Some(equ_idx) {
            return String::from("w_div_wc");
        }
        if self.i_dj_rot_dt == Some(equ_idx) {
            return String::from("j_rot");
        }
        if equ_idx >= self.nvar_hydro {
            let j = equ_idx - self.nvar_hydro;
            return iso_names
                .get(j)
                .cloned()
                .unwrap_or_else(|| format!("chem_{j}"));
        }
        format!("var_{equ_idx}")
    }
}
