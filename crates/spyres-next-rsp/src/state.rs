// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate nonlinear `RSP` evolving state, pre-allocated step workspace
//! (zero heap allocations per step), and run/step report types (`#2407`).
//!
//! # Grid Conventions
//! - [`RspState`] stores shell arrays in MESA's 0-based surface-to-center
//!   layout (`0..nz`, where `k = nz - i`).
//! - [`RspHydWork`] stores 1-based center-to-surface Smolec partial arrays
//!   (`len = nz + 2`, active indices `1..=nz`), except `w` which is 0-based
//!   (`0..nz`).

use crate::envelope::{EnvelopeGrid, EnvelopeModel};
use crate::micro::MicroOut;

/// Unknowns per `RSP` shell (`T, w, e_r, F_r, R`).
pub const NV: usize = 5;
/// Jacobian band column count (`2 * 2 * NV + 1 = 21`).
pub const LD_HD: usize = 21;
/// 1-based diagonal column in `hd` (`11`).
pub const HD_DIAG: usize = 11;
/// Banded LU storage row count (`2 * kl + ku + 1 = 31` for `kl = ku = 10`).
pub const LD_ABB: usize = 31;

/// Evolving nonlinear `RSP` envelope state in 0-based surface-to-center
/// indexing (`0..nz`), including start-of-step snapshots for retries and
/// cycle/energy conservation scalars.
#[derive(Debug, Clone)]
#[allow(clippy::doc_markdown)]
pub struct RspState {
    /// Active envelope shell count `nz`.
    pub nz: usize,
    /// 1-based inner nonturbulent boundary `IBOTOM`.
    pub ibotom: usize,
    /// Total stellar mass $M_\star$ (`g`).
    pub mstar: f64,
    /// Envelope mass $M_\star - M_{\mathrm{center}}$ (`g`).
    pub xmstar: f64,
    /// Inner boundary enclosed mass $M_{\mathrm{center}}$ (`g`).
    pub m_center: f64,
    /// Inner boundary radius $R_{\mathrm{center}}$ (`cm`).
    pub r_center: f64,
    /// Inner boundary radius snapshot at start of step (`cm`).
    pub r_center_start: f64,
    /// Inner boundary velocity $v_{\mathrm{center}}$ (`cm s^-1`).
    pub v_center: f64,
    /// Inner boundary luminosity $L_{\mathrm{center}}$ (`erg s^-1`).
    pub l_center: f64,
    /// Base optical depth at photosphere ($\tau_{\mathrm{base}}$).
    pub tau_base: f64,
    /// Surface optical-depth scaling factor ($\tau_{\mathrm{factor}}$).
    pub tau_factor: f64,
    /// Equilibrium / instantaneous effective temperature $T_{\mathrm{eff}}$ (`K`).
    pub teff: f64,
    /// Surface boundary pressure $P_{\mathrm{surf}}$ (`dyn cm^-2`).
    pub psurf: f64,
    /// Current surface Eddington factor $g_{\mathrm{Edd}}$.
    pub g_edd: f64,
    /// Minimum shell index (1-based) where turbulent flux is active.
    pub min_k_for_turbulent_flux: usize,
    /// Current simulation time (`s`).
    pub time_sec: f64,
    /// Simulation time at start of step (`s`).
    pub time_old_sec: f64,
    /// Current timestep (`s`).
    pub dt: f64,
    /// Step counter (1-based after first step).
    pub model_number: usize,
    /// Intra-cycle step counter.
    pub id_step: usize,
    /// Cumulative solver iterations.
    pub total_iters: usize,
    /// Cumulative step-halving retries.
    pub total_retries: usize,
    /// Whether `LINA` velocities have been seeded.
    pub have_set_velocities: bool,
    /// True only on the step that seeded velocities.
    pub just_set_velocities: bool,

    // Cycle statistics & extrema (`star/private/rsp.f90:765-1028`).
    /// Completed nonlinear pulsation cycles.
    pub num_periods: usize,
    /// Linear pulsation period from `LINA` (`s`).
    pub period_lin: f64,
    /// Most recent nonlinear pulsation period (`s`).
    pub period: f64,
    /// Peak-to-peak radial amplitude $\Delta R$ (`R_sun`).
    pub delta_r: f64,
    /// Peak-to-peak bolometric magnitude amplitude $\Delta M_{\mathrm{bol}}$.
    pub delta_mag: f64,
    /// Instantaneous cycle energy growth rate.
    pub grekm: f64,
    /// Exponentially smoothed $|{\tt grekm}|$.
    pub grekm_avg_abs: f64,
    /// Current cycle max/min surface radius (`R_sun`).
    pub rmax: f64,
    /// Current cycle min surface radius (`R_sun`).
    pub rmin: f64,
    /// Current cycle max/min surface luminosity (`L_sun`).
    pub lmax: f64,
    /// Current cycle min surface luminosity (`L_sun`).
    pub lmin: f64,
    /// Current cycle peak kinetic energy (`erg`).
    pub ekmax: f64,
    /// Previous cycle peak kinetic energy (`erg`).
    pub ekmaxl: f64,
    /// Current cycle minimum kinetic energy (`erg`).
    pub ekmin: f64,
    /// Kinetic energy amplitude `ekmax - ekmin` (`erg`).
    pub ekdel: f64,
    /// Current cycle peak surface Mach number.
    pub vmax: f64,
    /// Previous/current surface velocity for zero-crossing detection (`cm s^-1`).
    pub un: f64,
    /// Previous step surface velocity (`cm s^-1`).
    pub ull: f64,
    /// Previous step time for crossing interpolation (`s`).
    pub te_start: f64,
    /// Last interpolated crossing time (`s`).
    pub t0: f64,
    /// Time of previous cycle start crossing (`s`).
    pub tt1: f64,
    /// Whether the first crossing has been seen (`0` or `1`).
    pub first: i32,
    /// Whether the current step completed a cycle (`0` or `1`).
    pub inside: i32,

    // Energy conservation scalars.
    /// Thermal energy integral (`erg`).
    pub ethe: f64,
    /// Gravitational energy integral (`erg`).
    pub egrv: f64,
    /// Kinetic energy integral (`erg`).
    pub ekin: f64,
    /// Convective/turbulent energy integral (`erg`).
    pub econ: f64,
    /// Total energy integral (`erg`).
    pub etot: f64,
    /// Total energy at start of step (`erg`).
    pub total_energy_old: f64,
    /// Cumulative energy conservation error (`erg`).
    pub cumulative_energy_error: f64,
    /// Single-step relative energy error.
    pub rel_e_err: f64,
    /// Running cumulative relative energy error.
    pub rel_run_e_err: f64,

    // Fixed mass geometry (`len = nz`, 0-based surface-to-center).
    /// Enclosed mass at outer face (`g`).
    pub m: Vec<f64>,
    /// Shell mass (`g`).
    pub dm: Vec<f64>,
    /// Face control-volume mass (`g`).
    pub dm_bar: Vec<f64>,
    /// Cell midpoint radius (`cm`).
    pub rmid: Vec<f64>,

    // Evolving fields (`len = nz`).
    /// Temperature (`K`).
    pub t: Vec<f64>,
    /// Outer face radius (`cm`).
    pub r: Vec<f64>,
    /// Outer face velocity (`cm s^-1`).
    pub v: Vec<f64>,
    /// Density (`g cm^-3`).
    pub rho: Vec<f64>,
    /// Specific volume (`cm^3 g^-1`).
    pub vol: Vec<f64>,
    /// Gas pressure (`dyn cm^-2`).
    pub pgas: Vec<f64>,
    /// Radiation pressure (`dyn cm^-2`).
    pub prad: Vec<f64>,
    /// Artificial-viscosity pressure (`dyn cm^-2`).
    pub pvsc: Vec<f64>,
    /// Specific gas energy (`erg g^-1`).
    pub egas: Vec<f64>,
    /// Specific radiation energy (`erg g^-1`).
    pub erad: Vec<f64>,
    /// Specific turbulent energy (`erg g^-1`).
    pub et: Vec<f64>,
    /// Specific heat $c_P$ (`erg g^-1 K^-1`).
    pub cp: Vec<f64>,
    /// Thermal expansion coefficient $Q$ (`K^-1`).
    pub qq: Vec<f64>,
    /// Rosseland mean opacity (`cm^2 g^-1`).
    pub opacity: Vec<f64>,
    /// Sound speed (`cm s^-1`).
    pub csound: Vec<f64>,
    /// Face total luminosity (`erg s^-1`).
    pub lum: Vec<f64>,
    /// Face radiative flux (`erg cm^-2 s^-1`).
    pub fr: Vec<f64>,
    /// Face convective luminosity (`erg s^-1`).
    pub lc: Vec<f64>,
    /// Face turbulent luminosity (`erg s^-1`).
    pub lt: Vec<f64>,
    /// Zone Eddington factor $f_{\mathrm{Edd}}$.
    pub f_edd: Vec<f64>,
    /// Turbulent pressure (`dyn cm^-2`).
    pub ptrb: Vec<f64>,
    /// Eddy viscosity $\chi$.
    pub chi: Vec<f64>,
    /// Shear dissipation $E_q$.
    pub eq: Vec<f64>,
    /// Turbulent source-minus-sink coupling.
    pub coupl: Vec<f64>,
    /// Face pressure scale height (`cm`).
    pub hp_face: Vec<f64>,
    /// Face superadiabatic gradient (dimensionless).
    pub y_face: Vec<f64>,
    /// Face turbulent flux source $\Pi$.
    pub pii_face: Vec<f64>,

    // Start-of-step snapshots (`len = nz`).
    /// Temperature snapshot (`K`).
    pub t_start: Vec<f64>,
    /// Radius snapshot (`cm`).
    pub r_start: Vec<f64>,
    /// Gas pressure snapshot (`dyn cm^-2`).
    pub pgas_start: Vec<f64>,
    /// Radiation pressure snapshot (`dyn cm^-2`).
    pub prad_start: Vec<f64>,
    /// Artificial-viscosity pressure snapshot (`dyn cm^-2`).
    pub pvsc_start: Vec<f64>,
    /// Specific volume snapshot (`cm^3 g^-1`).
    pub vol_start: Vec<f64>,
    /// Sound speed snapshot (`cm s^-1`).
    pub csound_start: Vec<f64>,
    /// Opacity snapshot (`cm^2 g^-1`).
    pub opacity_start: Vec<f64>,
    /// Gas energy snapshot (`erg g^-1`).
    pub egas_start: Vec<f64>,
    /// Radiation energy snapshot (`erg g^-1`).
    pub erad_start: Vec<f64>,
    /// Turbulent speed snapshot $w = \sqrt{e_t}$ (`cm s^-1`).
    pub w_start: Vec<f64>,
    /// Turbulent pressure snapshot (`dyn cm^-2`).
    pub ptrb_start: Vec<f64>,
    /// Eddy viscosity snapshot.
    pub chi_start: Vec<f64>,
    /// Velocity snapshot (`cm s^-1`).
    pub v_start: Vec<f64>,
    /// Radiative flux snapshot (`erg cm^-2 s^-1`).
    pub fr_start: Vec<f64>,
    /// Convective luminosity snapshot (`erg s^-1`).
    pub lc_start: Vec<f64>,
    /// Turbulent luminosity snapshot (`erg s^-1`).
    pub lt_start: Vec<f64>,
    /// Turbulent coupling snapshot.
    pub coupl_start: Vec<f64>,
    /// Total luminosity snapshot (`erg s^-1`).
    pub lum_start: Vec<f64>,
}

impl RspState {
    /// Initializes an evolving [`RspState`] from a finalized [`EnvelopeModel`].
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn from_envelope(env: &EnvelopeModel) -> Self {
        let nz = env.nz;
        let w_init: Vec<f64> =
            env.et.iter().map(|e| e.max(0.0).sqrt()).collect();
        let zero = vec![0.0_f64; nz];
        Self {
            nz,
            ibotom: env.ibotom,
            mstar: env.mstar,
            xmstar: env.xmstar,
            m_center: env.m_center,
            r_center: env.r_center,
            r_center_start: env.r_center,
            v_center: 0.0,
            l_center: env.l_center,
            tau_base: 2.0 / 3.0,
            tau_factor: 1.0e-3 / (2.0 / 3.0),
            teff: env.teff,
            psurf: env.psurf,
            g_edd: 0.5,
            min_k_for_turbulent_flux: 0,
            time_sec: 0.0,
            time_old_sec: 0.0,
            dt: 0.0,
            model_number: 0,
            id_step: 0,
            total_iters: 0,
            total_retries: 0,
            have_set_velocities: false,
            just_set_velocities: false,
            num_periods: 0,
            period_lin: 0.0,
            period: 0.0,
            delta_r: 0.0,
            delta_mag: 0.0,
            grekm: 0.0,
            grekm_avg_abs: 0.0,
            rmax: -1.0e50,
            rmin: 1.0e50,
            lmax: -1.0e50,
            lmin: 1.0e50,
            ekmax: -10.0e50,
            ekmaxl: 0.0,
            ekmin: 10.0e50,
            ekdel: 0.0,
            vmax: 0.0,
            un: 0.0,
            ull: 0.0,
            te_start: 0.0,
            t0: 0.0,
            tt1: 0.0,
            first: 0,
            inside: 0,
            ethe: 0.0,
            egrv: 0.0,
            ekin: 0.0,
            econ: 0.0,
            etot: 0.0,
            total_energy_old: 0.0,
            cumulative_energy_error: 0.0,
            rel_e_err: 0.0,
            rel_run_e_err: 0.0,
            m: env.m.clone(),
            dm: env.dm.clone(),
            dm_bar: env.dm_bar.clone(),
            rmid: env.rmid.clone(),
            t: env.t.clone(),
            r: env.r.clone(),
            v: env.v.clone(),
            rho: env.rho.clone(),
            vol: env.vol.clone(),
            pgas: env.pgas.clone(),
            prad: env.prad.clone(),
            pvsc: zero.clone(),
            egas: env.egas.clone(),
            erad: env.erad.clone(),
            et: env.et.clone(),
            cp: env.cp.clone(),
            qq: env.qq.clone(),
            opacity: env.op.clone(),
            csound: env.csnd.clone(),
            lum: env.l.clone(),
            fr: env.fr.clone(),
            lc: env.lc.clone(),
            lt: zero.clone(),
            f_edd: vec![crate::envelope::F_EDD_ISOTROPIC; nz],
            ptrb: zero.clone(),
            chi: zero.clone(),
            eq: zero.clone(),
            coupl: zero.clone(),
            hp_face: env.hp_face.clone(),
            y_face: env.y_face.clone(),
            pii_face: zero.clone(),
            t_start: env.t.clone(),
            r_start: env.r.clone(),
            pgas_start: env.pgas.clone(),
            prad_start: env.prad.clone(),
            pvsc_start: zero.clone(),
            vol_start: env.vol.clone(),
            csound_start: env.csnd.clone(),
            opacity_start: env.op.clone(),
            egas_start: env.egas.clone(),
            erad_start: env.erad.clone(),
            w_start: w_init,
            ptrb_start: zero.clone(),
            chi_start: zero.clone(),
            v_start: env.v.clone(),
            fr_start: env.fr.clone(),
            lc_start: env.lc.clone(),
            lt_start: zero.clone(),
            coupl_start: zero,
            lum_start: env.l.clone(),
        }
    }

    /// Snapshots current evolving arrays into `*_start` before a step.
    pub fn save_start_vars(&mut self, w: &[f64]) {
        self.r_center_start = self.r_center;
        self.t_start.copy_from_slice(&self.t);
        self.r_start.copy_from_slice(&self.r);
        self.pgas_start.copy_from_slice(&self.pgas);
        self.prad_start.copy_from_slice(&self.prad);
        self.pvsc_start.copy_from_slice(&self.pvsc);
        self.vol_start.copy_from_slice(&self.vol);
        self.csound_start.copy_from_slice(&self.csound);
        self.opacity_start.copy_from_slice(&self.opacity);
        self.egas_start.copy_from_slice(&self.egas);
        self.erad_start.copy_from_slice(&self.erad);
        self.w_start.copy_from_slice(&w[..self.nz]);
        self.ptrb_start.copy_from_slice(&self.ptrb);
        self.chi_start.copy_from_slice(&self.chi);
        self.v_start.copy_from_slice(&self.v);
        self.fr_start.copy_from_slice(&self.fr);
        self.lc_start.copy_from_slice(&self.lc);
        self.lt_start.copy_from_slice(&self.lt);
        self.coupl_start.copy_from_slice(&self.coupl);
        self.lum_start.copy_from_slice(&self.lum);
    }

    /// Restores evolving arrays from `*_start` after a failed `HYD` try.
    pub fn restore_start_vars(&mut self, w: &mut [f64]) {
        self.r_center = self.r_center_start;
        self.t.copy_from_slice(&self.t_start);
        self.r.copy_from_slice(&self.r_start);
        self.pgas.copy_from_slice(&self.pgas_start);
        self.prad.copy_from_slice(&self.prad_start);
        self.pvsc.copy_from_slice(&self.pvsc_start);
        self.vol.copy_from_slice(&self.vol_start);
        self.csound.copy_from_slice(&self.csound_start);
        self.opacity.copy_from_slice(&self.opacity_start);
        self.egas.copy_from_slice(&self.egas_start);
        self.erad.copy_from_slice(&self.erad_start);
        w[..self.nz].copy_from_slice(&self.w_start);
        for (et_k, &w_k) in self.et.iter_mut().zip(&self.w_start) {
            *et_k = w_k * w_k;
        }
        self.ptrb.copy_from_slice(&self.ptrb_start);
        self.chi.copy_from_slice(&self.chi_start);
        self.v.copy_from_slice(&self.v_start);
        self.lum.copy_from_slice(&self.lum_start);
        self.fr.copy_from_slice(&self.fr_start);
        self.lc.copy_from_slice(&self.lc_start);
        self.lt.copy_from_slice(&self.lt_start);
        self.coupl.copy_from_slice(&self.coupl_start);
    }

    /// Copies current state into a 1-based center-to-surface [`EnvelopeGrid`].
    #[must_use]
    pub fn to_env_grid(&self) -> EnvelopeGrid {
        let nzn = self.nz;
        let mut grid = EnvelopeGrid::new(nzn);
        grid.m[0] = self.m_center;
        grid.r[0] = self.r_center;
        for i in 1..=nzn {
            let k0 = nzn - i;
            grid.m[i] = self.m[k0];
            grid.dm[i] = self.dm[k0];
            grid.dm_bar[i] = self.dm_bar[k0];
            grid.r[i] = self.r[k0];
            grid.vol[i] = self.vol[k0];
            grid.t[i] = self.t[k0];
            grid.et[i] = self.et[k0];
            grid.e[i] = self.egas[k0] + self.erad[k0];
            grid.p[i] = self.pgas[k0] + self.prad[k0];
            grid.lr[i] =
                4.0 * spyres_const::PI * self.r[k0] * self.r[k0] * self.fr[k0];
            grid.lc[i] = self.lc[k0];
            grid.hp_face[i] = self.hp_face[k0];
            grid.y_face[i] = self.y_face[k0];
            grid.k[i] = self.opacity[k0];
            grid.cps[i] = self.cp[k0];
            grid.qqs[i] = self.qq[k0];
        }
        grid
    }
}

/// Pre-allocated `HYD` partial-derivative workspace (`w` 0-based `0..nz` plus
/// 104 Smolec 1-based arrays of length `nz + 2`).
#[derive(Debug, Clone)]
#[allow(clippy::doc_markdown, missing_docs)]
pub struct RspHydWork {
    pub nzn: usize,
    pub w: Vec<f64>,
    pub dvol_dr_in: Vec<f64>,
    pub dvol_dr_00: Vec<f64>,
    pub d_pg_dvol: Vec<f64>,
    pub d_pg_dt: Vec<f64>,
    pub d_pg_dr_00: Vec<f64>,
    pub d_pg_dr_in: Vec<f64>,
    pub d_egas_dvol: Vec<f64>,
    pub d_egas_dt: Vec<f64>,
    pub d_egas_dr_00: Vec<f64>,
    pub d_egas_dr_in: Vec<f64>,
    pub dcp_dvol: Vec<f64>,
    pub dcp_dt: Vec<f64>,
    pub dcp_dr_00: Vec<f64>,
    pub dcp_dr_in: Vec<f64>,
    pub dqq_dvol: Vec<f64>,
    pub dqq_dt: Vec<f64>,
    pub dqq_dr_00: Vec<f64>,
    pub dqq_dr_in: Vec<f64>,
    pub dk_dvol: Vec<f64>,
    pub dk_dt: Vec<f64>,
    pub dk_dr_00: Vec<f64>,
    pub dk_dr_in: Vec<f64>,
    pub d_pr_der: Vec<f64>,
    pub d_pr_dvol: Vec<f64>,
    pub d_pr_dr_00: Vec<f64>,
    pub d_pr_dr_in: Vec<f64>,
    pub dhp_dvol_00: Vec<f64>,
    pub dhp_dvol_out: Vec<f64>,
    pub dhp_dr_in: Vec<f64>,
    pub dhp_dr_00: Vec<f64>,
    pub dhp_dr_out: Vec<f64>,
    pub dhp_dt_00: Vec<f64>,
    pub dhp_dt_out: Vec<f64>,
    pub dhp_der_00: Vec<f64>,
    pub dhp_der_out: Vec<f64>,
    pub dy_dr_00: Vec<f64>,
    pub dy_dr_in: Vec<f64>,
    pub dy_dr_out: Vec<f64>,
    pub dy_dvol_00: Vec<f64>,
    pub dy_dvol_out: Vec<f64>,
    pub dy_dt_00: Vec<f64>,
    pub dy_dt_out: Vec<f64>,
    pub dy_der_00: Vec<f64>,
    pub dy_der_out: Vec<f64>,
    pub dpii_dr_00: Vec<f64>,
    pub dpii_dr_in: Vec<f64>,
    pub dpii_dr_out: Vec<f64>,
    pub dpii_dvol_00: Vec<f64>,
    pub dpii_dvol_out: Vec<f64>,
    pub dpii_dt_00: Vec<f64>,
    pub dpii_dt_out: Vec<f64>,
    pub dpii_der_00: Vec<f64>,
    pub dpii_der_out: Vec<f64>,
    pub d_pvsc_dvol: Vec<f64>,
    pub d_pvsc_dt: Vec<f64>,
    pub d_pvsc_der: Vec<f64>,
    pub d_pvsc_dr_in: Vec<f64>,
    pub d_pvsc_dr_00: Vec<f64>,
    pub dptrb_dvol_00: Vec<f64>,
    pub dptrb_dw_00: Vec<f64>,
    pub dptrb_dr_00: Vec<f64>,
    pub dptrb_dr_in: Vec<f64>,
    pub dchi_dvol_out: Vec<f64>,
    pub dchi_dvol_00: Vec<f64>,
    pub dchi_dvol_in: Vec<f64>,
    pub dchi_dt_out: Vec<f64>,
    pub dchi_dt_00: Vec<f64>,
    pub dchi_dt_in: Vec<f64>,
    pub dchi_der_out: Vec<f64>,
    pub dchi_der_00: Vec<f64>,
    pub dchi_der_in: Vec<f64>,
    pub dchi_dw_00: Vec<f64>,
    pub dchi_dr_out: Vec<f64>,
    pub dchi_dr_00: Vec<f64>,
    pub dchi_dr_in: Vec<f64>,
    pub dchi_dr_in2: Vec<f64>,
    pub deq_dvol_out: Vec<f64>,
    pub deq_dvol_00: Vec<f64>,
    pub deq_dvol_in: Vec<f64>,
    pub deq_dr_out: Vec<f64>,
    pub deq_dr_00: Vec<f64>,
    pub deq_dr_in: Vec<f64>,
    pub deq_dr_in2: Vec<f64>,
    pub deq_dt_out: Vec<f64>,
    pub deq_dt_00: Vec<f64>,
    pub deq_dt_in: Vec<f64>,
    pub deq_der_out: Vec<f64>,
    pub deq_der_00: Vec<f64>,
    pub deq_der_in: Vec<f64>,
    pub deq_dw_00: Vec<f64>,
    pub dc_dr_00: Vec<f64>,
    pub dc_dr_out: Vec<f64>,
    pub dc_dr_in: Vec<f64>,
    pub dc_dr_in2: Vec<f64>,
    pub dc_dvol_00: Vec<f64>,
    pub dc_dvol_out: Vec<f64>,
    pub dc_dvol_in: Vec<f64>,
    pub dc_dt_00: Vec<f64>,
    pub dc_dt_out: Vec<f64>,
    pub dc_dt_in: Vec<f64>,
    pub dc_der_00: Vec<f64>,
    pub dc_der_out: Vec<f64>,
    pub dc_der_in: Vec<f64>,
    pub dc_dw_00: Vec<f64>,
}

impl RspHydWork {
    /// Allocates zero-initialized partial-derivative arrays for `nzn` shells.
    #[must_use]
    #[allow(clippy::too_many_lines)]
    pub fn new(nzn: usize) -> Self {
        let sz = nzn + 2;
        Self {
            nzn,
            w: vec![0.0; nzn],
            dvol_dr_in: vec![0.0; sz],
            dvol_dr_00: vec![0.0; sz],
            d_pg_dvol: vec![0.0; sz],
            d_pg_dt: vec![0.0; sz],
            d_pg_dr_00: vec![0.0; sz],
            d_pg_dr_in: vec![0.0; sz],
            d_egas_dvol: vec![0.0; sz],
            d_egas_dt: vec![0.0; sz],
            d_egas_dr_00: vec![0.0; sz],
            d_egas_dr_in: vec![0.0; sz],
            dcp_dvol: vec![0.0; sz],
            dcp_dt: vec![0.0; sz],
            dcp_dr_00: vec![0.0; sz],
            dcp_dr_in: vec![0.0; sz],
            dqq_dvol: vec![0.0; sz],
            dqq_dt: vec![0.0; sz],
            dqq_dr_00: vec![0.0; sz],
            dqq_dr_in: vec![0.0; sz],
            dk_dvol: vec![0.0; sz],
            dk_dt: vec![0.0; sz],
            dk_dr_00: vec![0.0; sz],
            dk_dr_in: vec![0.0; sz],
            d_pr_der: vec![0.0; sz],
            d_pr_dvol: vec![0.0; sz],
            d_pr_dr_00: vec![0.0; sz],
            d_pr_dr_in: vec![0.0; sz],
            dhp_dvol_00: vec![0.0; sz],
            dhp_dvol_out: vec![0.0; sz],
            dhp_dr_in: vec![0.0; sz],
            dhp_dr_00: vec![0.0; sz],
            dhp_dr_out: vec![0.0; sz],
            dhp_dt_00: vec![0.0; sz],
            dhp_dt_out: vec![0.0; sz],
            dhp_der_00: vec![0.0; sz],
            dhp_der_out: vec![0.0; sz],
            dy_dr_00: vec![0.0; sz],
            dy_dr_in: vec![0.0; sz],
            dy_dr_out: vec![0.0; sz],
            dy_dvol_00: vec![0.0; sz],
            dy_dvol_out: vec![0.0; sz],
            dy_dt_00: vec![0.0; sz],
            dy_dt_out: vec![0.0; sz],
            dy_der_00: vec![0.0; sz],
            dy_der_out: vec![0.0; sz],
            dpii_dr_00: vec![0.0; sz],
            dpii_dr_in: vec![0.0; sz],
            dpii_dr_out: vec![0.0; sz],
            dpii_dvol_00: vec![0.0; sz],
            dpii_dvol_out: vec![0.0; sz],
            dpii_dt_00: vec![0.0; sz],
            dpii_dt_out: vec![0.0; sz],
            dpii_der_00: vec![0.0; sz],
            dpii_der_out: vec![0.0; sz],
            d_pvsc_dvol: vec![0.0; sz],
            d_pvsc_dt: vec![0.0; sz],
            d_pvsc_der: vec![0.0; sz],
            d_pvsc_dr_in: vec![0.0; sz],
            d_pvsc_dr_00: vec![0.0; sz],
            dptrb_dvol_00: vec![0.0; sz],
            dptrb_dw_00: vec![0.0; sz],
            dptrb_dr_00: vec![0.0; sz],
            dptrb_dr_in: vec![0.0; sz],
            dchi_dvol_out: vec![0.0; sz],
            dchi_dvol_00: vec![0.0; sz],
            dchi_dvol_in: vec![0.0; sz],
            dchi_dt_out: vec![0.0; sz],
            dchi_dt_00: vec![0.0; sz],
            dchi_dt_in: vec![0.0; sz],
            dchi_der_out: vec![0.0; sz],
            dchi_der_00: vec![0.0; sz],
            dchi_der_in: vec![0.0; sz],
            dchi_dw_00: vec![0.0; sz],
            dchi_dr_out: vec![0.0; sz],
            dchi_dr_00: vec![0.0; sz],
            dchi_dr_in: vec![0.0; sz],
            dchi_dr_in2: vec![0.0; sz],
            deq_dvol_out: vec![0.0; sz],
            deq_dvol_00: vec![0.0; sz],
            deq_dvol_in: vec![0.0; sz],
            deq_dr_out: vec![0.0; sz],
            deq_dr_00: vec![0.0; sz],
            deq_dr_in: vec![0.0; sz],
            deq_dr_in2: vec![0.0; sz],
            deq_dt_out: vec![0.0; sz],
            deq_dt_00: vec![0.0; sz],
            deq_dt_in: vec![0.0; sz],
            deq_der_out: vec![0.0; sz],
            deq_der_00: vec![0.0; sz],
            deq_der_in: vec![0.0; sz],
            deq_dw_00: vec![0.0; sz],
            dc_dr_00: vec![0.0; sz],
            dc_dr_out: vec![0.0; sz],
            dc_dr_in: vec![0.0; sz],
            dc_dr_in2: vec![0.0; sz],
            dc_dvol_00: vec![0.0; sz],
            dc_dvol_out: vec![0.0; sz],
            dc_dvol_in: vec![0.0; sz],
            dc_dt_00: vec![0.0; sz],
            dc_dt_out: vec![0.0; sz],
            dc_dt_in: vec![0.0; sz],
            dc_der_00: vec![0.0; sz],
            dc_der_out: vec![0.0; sz],
            dc_der_in: vec![0.0; sz],
            dc_dw_00: vec![0.0; sz],
        }
    }

    /// Recomputes `w_k = sqrt(e_{t,k})` in place for `0..nzn`.
    pub fn load_w_from_et(&mut self, et: &[f64]) {
        for (wk, &etk) in self.w.iter_mut().zip(et.iter().take(self.nzn)) {
            *wk = etk.sqrt();
        }
    }
}

/// Pre-allocated banded Newton linear-system buffers (`n = 5 * nz + 1`,
/// `kl = ku = 10`, `ldab = 31`).
#[derive(Debug, Clone)]
pub struct HydBand {
    /// Linear system dimension `5 * nzn + 1`.
    pub n: usize,
    /// 1-based RHS (`-residual`) on input, Newton correction `DX` on output.
    pub hr: Vec<f64>,
    /// 1-based banded Jacobian `hd[row][col_band]` (`col = 1..=21`).
    pub hd: Vec<[f64; LD_HD + 1]>,
    /// Column-major LAPACK band matrix storage (`ab[col_0 * LD_ABB + row_0]`,
    /// stride 1 down columns, `len = LD_ABB * n`).
    pub ab: Vec<f64>,
    /// 0-based pivot row indices for `dgbtrf_col_fast`/`dgbtrs_col_fast`
    /// (`len = n`).
    pub ipiv: Vec<usize>,
}

impl HydBand {
    /// Allocates banded Newton buffers for `nzn` envelope shells.
    #[must_use]
    pub fn new(nzn: usize) -> Self {
        let n = NV * nzn + 1;
        Self {
            n,
            hr: vec![0.0; n + 1],
            hd: vec![[0.0; LD_HD + 1]; n + 1],
            ab: vec![0.0; LD_ABB * n],
            ipiv: vec![0; n],
        }
    }

    /// Returns 1-based equation indices `(it, iw, ie, il, ir)` for shell `i`
    /// (`1..=nzn`).
    #[inline]
    #[must_use]
    pub const fn row_indices(i: usize) -> (usize, usize, usize, usize, usize) {
        let base = NV * (i - 1);
        (2 + base, 3 + base, 4 + base, 5 + base, 6 + base)
    }
}

/// Optional wall-clock phase timings (nanoseconds) accumulated when enabled on
/// [`RspWorkspace`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct HydTimings {
    /// Specific volume computation inside `eval_vars` (`ns`).
    pub eval_vars_vol_ns: u64,
    /// Parallel EOS + opacity evaluation and scatter inside `eval_vars` (`ns`).
    pub eval_vars_micro_ns: u64,
    /// Face, viscosity, and turbulence passes inside `eval_vars` (`ns`).
    pub eval_vars_turb_ns: u64,
    /// Nonlinear residual and Jacobian assembly in `eval_eqns` (`ns`).
    pub eval_eqns_ns: u64,
    /// Banded matrix packing before LU factorization (`ns`).
    pub pack_ab_ns: u64,
    /// Banded LU factorization via `dgbtrf` (`ns`).
    pub dgbtrf_ns: u64,
    /// Banded triangular solve via `dgbtrs` (`ns`).
    pub dgbtrs_ns: u64,
    /// Under-relaxed Newton correction update (`ns`).
    pub apply_corr_ns: u64,
    /// Post-step `copy_results`, `teff`, energy, and cycle stats (`ns`).
    pub post_step_ns: u64,
}

/// Reusable per-run `RSP` step workspace (zero per-step heap allocations).
#[derive(Debug, Clone)]
pub struct RspWorkspace {
    /// Reusable shell temperature $T$ buffer (`K`, `len = nzn`).
    pub t_buf: Vec<f64>,
    /// Reusable shell specific-volume $V = 1/\rho$ buffer (`cm^3 g^-1`, `len = nzn`).
    pub vol_buf: Vec<f64>,
    /// Reusable shell microphysics output buffer (`len = nzn`).
    pub micro_out: Vec<MicroOut>,
    /// Partial-derivative workspace.
    pub hyd: RspHydWork,
    /// Banded Newton linear-system buffers.
    pub band: HydBand,
    /// Optional per-phase timings and route counters (`None` = zero overhead).
    pub timings: Option<HydTimings>,
}

impl RspWorkspace {
    /// Allocates all reusable buffers for `nzn` shells.
    #[must_use]
    pub fn new(nzn: usize) -> Self {
        Self {
            t_buf: vec![0.0; nzn],
            vol_buf: vec![0.0; nzn],
            micro_out: vec![MicroOut::default(); nzn],
            hyd: RspHydWork::new(nzn),
            band: HydBand::new(nzn),
            timings: None,
        }
    }
}

/// Diagnostics returned by a single nonlinear `HYD` step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StepReport {
    /// Step number (`1..`).
    pub model_number: usize,
    /// Accepted Newton iterations.
    pub iters: usize,
    /// Step-halving retries taken.
    pub retries: usize,
    /// Accepted timestep (`s`).
    pub dt: f64,
    /// Simulation time at end of step (`s`).
    pub time_sec: f64,
    /// Effective temperature at end of step (`K`).
    pub teff: f64,
    /// Single-step relative energy error.
    pub rel_e_err: f64,
    /// Cumulative relative energy error.
    pub rel_run_e_err: f64,
    /// Completed pulsation cycles so far.
    pub num_periods: usize,
}

/// Summary returned after running to a target cycle or step limit.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RunReport {
    /// Total accepted steps.
    pub steps: usize,
    /// Total Newton iterations.
    pub total_iters: usize,
    /// Total step-halving retries.
    pub total_retries: usize,
    /// Completed pulsation cycles.
    pub num_periods: usize,
    /// Most recent nonlinear period (`s`).
    pub period_sec: f64,
    /// Smoothed amplitude growth rate.
    pub growth: f64,
    /// Surface radius amplitude (`R_sun`).
    pub delta_r: f64,
    /// Bolometric magnitude amplitude (`mag`).
    pub delta_mag: f64,
    /// Final cumulative relative energy error.
    pub rel_run_e_err: f64,
    /// Final single-step relative energy error.
    pub rel_e_err: f64,
}
