// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate static nonlinear Radial Stellar Pulsation (`RSP`) envelope
//! builder (`STAH`, `RELAX_ENV`, `cleanup_for_LINA`, `finish_build_rsp_model`,
//! and `set_star_vars_rsp`, `#2407`).
//!
//! Uses [`crate::params::RspParams`] and [`crate::micro::RspMicro`] with zero
//! dependency on `spyres-star`. Linear non-adiabatic (`LINA`) mode analysis and
//! the nonlinear `HYD` timestepper live in sibling modules.
//!
//! # Grid Conventions
//! - Internal construction ([`EnvelopeGrid`]) uses Smolec's 1-based
//!   center-to-surface indexing (`1..=nzn`, outer face of shell `i` at `r[i]`).
//! - The finalized [`EnvelopeModel`] uses MESA's 0-based surface-to-center
//!   indexing (`0..nz`, where `k = nz - i`).

mod finalize;
mod relax_env;
mod relax_turb;
mod stah;

use std::fmt;

use spyres_const::{
    BOLTZ_SIGMA, CRAD, L_SUN, M_SUN, PI, R_SUN, STANDARD_CGRAV,
};
use spyres_math::Quad;

use crate::micro::{MicroOut, RspMicro, RspMicroError};
use crate::params::RspParams;

/// Isotropic Eddington factor $f_{\mathrm{Edd}} = 1/3$
/// (`star/private/rsp_def.f90:33`).
pub const F_EDD_ISOTROPIC: f64 = 1.0 / 3.0;

/// Maximum static/nonlinear `RSP` zone capacity (`MAX_NZN = 1501` in
/// `star/private/rsp_def.f90:31`).
pub const MAX_RSP_NZN: usize = 1501;

/// Errors returned by [`build_envelope`] and its building blocks.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EnvelopeError {
    /// Invalid parameters, unsupported option, or out-of-range index.
    InvalidInput(String),
    /// Microphysics or EOS-inversion error propagated from [`RspMicro`].
    Micro(String),
    /// Root-finding, `STAH`, or `RELAX_ENV` convergence failure.
    ConvergenceFailure(String),
}

impl fmt::Display for EnvelopeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "RSP envelope input: {m}"),
            Self::Micro(m) => write!(f, "RSP envelope microphysics: {m}"),
            Self::ConvergenceFailure(m) => {
                write!(f, "RSP envelope convergence: {m}")
            }
        }
    }
}

impl std::error::Error for EnvelopeError {}

impl From<RspMicroError> for EnvelopeError {
    fn from(e: RspMicroError) -> Self {
        Self::Micro(e.to_string())
    }
}

/// Derived physical and turbulence constants matching `init_def`
/// (`star/private/rsp_def.f90:141-246`).
#[derive(Debug, Clone, Copy, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct DerivedConsts {
    /// $4\pi$.
    pub p4: f64,
    /// $4\pi / 3$.
    pub p43: f64,
    /// CGS gravitational constant $G$ ($\mathrm{cm^3\,g^{-1}\,s^{-2}}$).
    pub g: f64,
    /// Stefan-Boltzmann constant $\sigma_{\mathrm{SB}}$
    /// ($\mathrm{erg\,cm^{-2}\,s^{-1}\,K^{-4}}$).
    pub sig: f64,
    /// Solar luminosity $L_\odot$ ($\mathrm{erg\,s^{-1}}$).
    pub sunl: f64,
    /// Solar mass $M_\odot$ ($\mathrm{g}$).
    pub sunm: f64,
    /// Solar radius $R_\odot$ ($\mathrm{cm}$).
    pub sunr: f64,
    /// Radiative diffusion prefactor $C_L = \frac{4}{3}(4\pi)^2\sigma$.
    pub cl: f64,
    /// Mixing-length parameter $\alpha$.
    pub alfa: f64,
    /// Scaled turbulent pressure coefficient $\frac{2}{3}\alpha_p$.
    pub alfap: f64,
    /// Eddy-viscosity coefficient $\alpha_m$.
    pub alfam: f64,
    /// Turbulent kinetic-flux coefficient $\alpha_t$.
    pub alfat: f64,
    /// Scaled source coefficient $\frac{1}{2}\sqrt{2/3}\,\alpha_s$.
    pub alfas: f64,
    /// Scaled convective-flux coefficient $\frac{1}{2}\sqrt{2/3}\,\alpha_c$.
    pub alfac: f64,
    /// Scaled Kuhfuss dissipation coefficient $\frac{8}{3}\sqrt{2/3}\,\alpha_d$.
    pub cede: f64,
    /// Scaled radiative loss coefficient $2\sqrt{3}\,\gamma_r$.
    pub gammar: f64,
    /// Flux-limiter velocity scale (`0` when `alfa == 0`,
    /// $\mathrm{cm\,s^{-1}}$).
    pub efl0: f64,
    /// 1-based inner nonturbulent zone boundary
    /// Artificial viscosity $C_q$.
    pub cq: f64,
    /// Artificial-viscosity Mach threshold $z_{\mathrm{sh}}$.
    pub zsh: f64,
    /// End-of-step pressure time weight $\theta$.
    pub theta: f64,
    /// $1 - \theta$.
    pub theta1: f64,
    /// Turbulent-pressure time weight $\theta_t$.
    pub thetat: f64,
    /// $1 - \theta_t$.
    pub thetat1: f64,
    /// Artificial-viscosity time weight $\theta_q$.
    pub thetaq: f64,
    /// $1 - \theta_q$.
    pub thetaq1: f64,
    /// Radiation-energy time weight $\theta_e$.
    pub thetae: f64,
    /// $1 - \theta_e$.
    pub thetae1: f64,
    /// Eddy-viscosity time weight $\theta_u$.
    pub thetau: f64,
    /// $1 - \theta_u$.
    pub thetau1: f64,
    /// Radiative luminosity time weight $w_r$.
    pub wtr: f64,
    /// $1 - w_r$.
    pub wtr1: f64,
    /// Convective luminosity time weight $w_c$.
    pub wtc: f64,
    /// $1 - w_c$.
    pub wtc1: f64,
    /// Turbulent luminosity time weight $w_t$.
    pub wtt: f64,
    /// $1 - w_t$.
    pub wtt1: f64,
    /// Turbulent source/sink time weight $\gamma$.
    pub gam: f64,
    /// $1 - \gamma$.
    pub gam1: f64,
    /// `IBOTOM = floor(nz / nz_div_ibotom)`.
    pub ibotom: usize,
}

impl DerivedConsts {
    /// Computes derived Smolec & Moskalik (2008) constants from `params` and
    /// zone count `nz`.
    #[must_use]
    #[allow(
        clippy::cast_possible_truncation,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub fn from_params(params: &RspParams, nz: usize) -> Self {
        let p4 = 4.0 * PI;
        let sqrt_2_div_3 = (2.0_f64 / 3.0).sqrt();
        let t = &params.turb;
        let ibotom = if t.nz_div_ibotom > 0.0 {
            ((nz as f64) / t.nz_div_ibotom) as usize
        } else {
            0
        };
        Self {
            p4,
            p43: p4 / 3.0,
            g: STANDARD_CGRAV,
            sig: BOLTZ_SIGMA,
            sunl: L_SUN,
            sunm: M_SUN,
            sunr: R_SUN,
            cl: 4.0 * p4 * p4 * BOLTZ_SIGMA / 3.0,
            alfa: t.alfa,
            alfap: t.alfap * 2.0 / 3.0,
            alfam: t.alfam,
            alfat: t.alfat,
            alfas: t.alfas * 0.5 * sqrt_2_div_3,
            alfac: t.alfac * 0.5 * sqrt_2_div_3,
            cede: t.alfad * (8.0 / 3.0) * sqrt_2_div_3,
            gammar: t.gammar * 2.0 * 3.0_f64.sqrt(),
            efl0: if t.alfa == 0.0 { 0.0 } else { t.efl0 },
            cq: t.cq,
            zsh: t.zsh,
            theta: t.theta,
            theta1: 1.0 - t.theta,
            thetat: t.thetat,
            thetat1: 1.0 - t.thetat,
            thetaq: t.thetaq,
            thetaq1: 1.0 - t.thetaq,
            thetae: t.thetae,
            thetae1: 1.0 - t.thetae,
            thetau: t.thetau,
            thetau1: 1.0 - t.thetau,
            wtr: t.wtr,
            wtr1: 1.0 - t.wtr,
            wtc: t.wtc,
            wtc1: 1.0 - t.wtc,
            wtt: t.wtt,
            wtt1: 1.0 - t.wtt,
            gam: t.gam,
            gam1: 1.0 - t.gam,
            ibotom,
        }
    }

    /// Restores user time-centering weights (`turn_on_time_weighting`,
    /// `star/private/rsp_def.f90:212-232`).
    pub fn turn_on_time_weighting(&mut self, params: &RspParams) {
        let t = &params.turb;
        self.theta = t.theta;
        self.theta1 = 1.0 - t.theta;
        self.thetat = t.thetat;
        self.thetat1 = 1.0 - t.thetat;
        self.thetaq = t.thetaq;
        self.thetaq1 = 1.0 - t.thetaq;
        self.thetae = t.thetae;
        self.thetae1 = 1.0 - t.thetae;
        self.thetau = t.thetau;
        self.thetau1 = 1.0 - t.thetau;
        self.wtr = t.wtr;
        self.wtr1 = 1.0 - t.wtr;
        self.wtc = t.wtc;
        self.wtc1 = 1.0 - t.wtc;
        self.wtt = t.wtt;
        self.wtt1 = 1.0 - t.wtt;
        self.gam = t.gam;
        self.gam1 = 1.0 - t.gam;
    }

    /// Forces backward-Euler fully implicit weights (`1.0` / `0.0`,
    /// `star/private/rsp_def.f90:189-209`).
    pub fn turn_off_time_weighting(&mut self) {
        self.theta = 1.0;
        self.theta1 = 0.0;
        self.thetat = 1.0;
        self.thetat1 = 0.0;
        self.thetaq = 1.0;
        self.thetaq1 = 0.0;
        self.thetae = 1.0;
        self.thetae1 = 0.0;
        self.thetau = 1.0;
        self.thetau1 = 0.0;
        self.wtr = 1.0;
        self.wtr1 = 0.0;
        self.wtc = 1.0;
        self.wtc1 = 0.0;
        self.wtt = 1.0;
        self.wtt1 = 0.0;
        self.gam = 1.0;
        self.gam1 = 0.0;
    }
}

/// Validates `IBOTOM = nz / nz_div_ibotom` fits in a non-negative `i32`
/// (`star/private/rsp_def.f90:245`).
fn check_ibotom(params: &RspParams, nz: usize) -> Result<usize, EnvelopeError> {
    #[allow(clippy::cast_precision_loss)]
    let q = (nz as f64) / params.turb.nz_div_ibotom;
    if q.is_finite() && (0.0..2_147_483_648.0).contains(&q) {
        #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
        Ok(q as usize)
    } else {
        Err(EnvelopeError::InvalidInput(format!(
            "IBOTOM = {nz}/{} is not a representable non-negative integer",
            params.turb.nz_div_ibotom
        )))
    }
}

/// Marsaglia & Zaman (1987) `RANMAR` uniform generator matching MESA's
/// `init_random` and `rand(s)` (`ijkl = 54217137`,
/// `star/private/star_utils.f90:3487-3535`).
#[derive(Debug, Clone, PartialEq)]
pub struct MesaRanmar {
    u: [f64; 98],
    c: f64,
    cd: f64,
    cm: f64,
    i97: usize,
    j97: usize,
}

impl Default for MesaRanmar {
    fn default() -> Self {
        Self::new()
    }
}

impl MesaRanmar {
    /// Initializes `RANMAR` with MESA's fixed seed `ijkl = 54217137`.
    #[must_use]
    #[allow(clippy::many_single_char_names)]
    pub fn new() -> Self {
        let ijkl: i64 = 54_217_137;
        let ij = ijkl / 30_082;
        let kl = ijkl - 30_082 * ij;
        let mut i = ((ij / 177) % 177) + 2;
        let mut j = (ij % 177) + 2;
        let mut k = ((kl / 169) % 178) + 1;
        let mut l = kl % 169;
        let mut u = [0.0_f64; 98];
        for slot in u.iter_mut().take(98).skip(1) {
            let mut x = 0.0_f64;
            let mut t = 0.5_f64;
            for _ in 1..=24 {
                let m = (((i * j) % 179) * k) % 179;
                i = j;
                j = k;
                k = m;
                l = (53 * l + 1) % 169;
                if ((l * m) % 64) >= 32 {
                    x += t;
                }
                t *= 0.5;
            }
            *slot = x;
        }
        Self {
            u,
            c: 362_436.0 / 16_777_216.0,
            cd: 7_654_321.0 / 16_777_216.0,
            cm: 16_777_213.0 / 16_777_216.0,
            i97: 97,
            j97: 33,
        }
    }

    /// Draws the next uniform deviate in $[0, 1)$.
    ///
    /// # Errors
    /// Returns [`EnvelopeError::InvalidInput`] if internal indices are outside
    /// `1..=97`.
    pub fn next_f64(&mut self) -> Result<f64, EnvelopeError> {
        for (name, idx) in [("rand_i97", self.i97), ("rand_j97", self.j97)] {
            if !(1..=97).contains(&idx) {
                return Err(EnvelopeError::InvalidInput(format!(
                    "rand: {name} = {idx} outside 1..=97"
                )));
            }
        }
        let mut uni = self.u[self.i97] - self.u[self.j97];
        if uni < 0.0 {
            uni += 1.0;
        }
        self.u[self.i97] = uni;
        self.i97 = if self.i97 == 1 { 97 } else { self.i97 - 1 };
        self.j97 = if self.j97 == 1 { 97 } else { self.j97 - 1 };
        self.c -= self.cd;
        if self.c < 0.0 {
            self.c += self.cm;
        }
        uni -= self.c;
        if uni < 0.0 {
            uni += 1.0;
        }
        Ok(uni)
    }
}

/// Evaluates `q1 * (r_out^3 - r_in^3)` in 106-bit double-double (`Quad`),
/// eliminating thin-shell cancellation (`star/private/rsp_step.f90:762-771`).
#[must_use]
pub(crate) fn vol_shell_qp(t1: f64, r_out: f64, r_in: f64) -> f64 {
    let q1 = Quad::from_f64(t1);
    let q2 = Quad::from_f64(r_out);
    let q3 = Quad::from_f64(r_in);
    (q1 * (q2.powi(3) - q3.powi(3))).to_f64()
}

/// Combined gas + radiation EOS and opacity outputs matching `mesa_eos_kap`
/// (`star/private/rsp_lina.f90:1170-1204`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
pub(super) struct TotalEosKap {
    pub(super) p: f64,
    pub(super) dpv: f64,
    pub(super) dpt: f64,
    pub(super) e: f64,
    pub(super) dev: f64,
    pub(super) det: f64,
    pub(super) cp: f64,
    pub(super) cpv: f64,
    pub(super) cpt: f64,
    pub(super) qq: f64,
    pub(super) qqv: f64,
    pub(super) qqt: f64,
    pub(super) op: f64,
    pub(super) opv: f64,
    pub(super) opt: f64,
}

impl From<MicroOut> for TotalEosKap {
    fn from(o: MicroOut) -> Self {
        Self {
            p: o.pgas + o.prad,
            dpv: o.d_pg_dv,
            dpt: o.d_pg_dt + o.d_pr_dt,
            e: o.egas + o.erad,
            dev: o.d_egas_dv + o.d_erad_dv,
            det: o.d_egas_dt + o.d_erad_dt,
            cp: o.cp,
            cpv: o.cpv,
            cpt: o.cpt,
            qq: o.q,
            qqv: o.qv,
            qqt: o.qt,
            op: o.op,
            opv: o.opv,
            opt: o.opt,
        }
    }
}

pub(super) fn eval_total_eos_kap(
    micro: &RspMicro,
    t: f64,
    vol: f64,
) -> Result<TotalEosKap, EnvelopeError> {
    if spyres_utils::is_bad(t + vol) {
        return Err(EnvelopeError::InvalidInput(format!(
            "bad (t={t}, vol={vol}) in mesa_eos_kap"
        )));
    }
    Ok(TotalEosKap::from(micro.eval_t_v(t, vol)?))
}

/// Solves $P(T, V) = P_{\mathrm{target}}$ for specific volume $V = 1/\rho$
/// ($\mathrm{cm^3\,g^{-1}}$), matching `EOP` in
/// `star/private/rsp_relax_env.f90:36-124`.
pub(super) fn eop(
    micro: &RspMicro,
    t: f64,
    p: f64,
) -> Result<(f64, TotalEosKap), EnvelopeError> {
    if p <= 0.0 {
        return Err(EnvelopeError::Micro(
            "NEGATIVE OR ZERO PRESSURE IN EOP".to_owned(),
        ));
    }
    let prad = CRAD * t * t * t * t / 3.0;
    if p <= prad {
        return Err(EnvelopeError::Micro(format_eop_prad_error(
            p,
            prad,
            t,
            micro.kap_density_factor(),
        )));
    }
    let rho_guess = micro.gamma_rho_of_pt(p, t)?;
    let rho = micro.rho_of_pt(p, t, rho_guess)?;
    let mut vol = 1.0 / rho;
    let mut i = 0_u32;
    loop {
        i += 1;
        let out = eval_total_eos_kap(micro, t, vol)?;
        if i > 25 {
            return Err(EnvelopeError::ConvergenceFailure(format!(
                "NO CONVERGENCE IN EOP; T,P= {t} {p}"
            )));
        }
        let f2 = out.p / p - 1.0;
        vol -= f2 * p / out.dpv;
        if spyres_utils::is_bad(vol) {
            return Err(EnvelopeError::ConvergenceFailure(format!(
                "EOP bad V={vol} at T={t}, P={p}"
            )));
        }
        if f2.abs() < 5.0e-13 {
            return Ok((vol, out));
        }
    }
}

/// 1-based center-to-surface (`1..=nzn`) Smolec envelope grid
/// (`star/private/rsp_build.f90:70-76`). All arrays have length `nzn + 2` with
/// active shells at indices `1..=nzn`.
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct EnvelopeGrid {
    /// Active zone count `NZN` (may decrease if `T_inner` is reached early).
    pub nzn: usize,
    /// Enclosed mass $M_i$ at outer face of zone $i$ ($\mathrm{g}$).
    pub m: Vec<f64>,
    /// Zone mass $\Delta m_i$ ($\mathrm{g}$).
    pub dm: Vec<f64>,
    /// Face control-volume mass $\overline{\Delta m}_i$ ($\mathrm{g}$).
    pub dm_bar: Vec<f64>,
    /// Outer face radius $R_i$ ($\mathrm{cm}$).
    pub r: Vec<f64>,
    /// Zone specific volume $V_i = 1/\rho_i$ ($\mathrm{cm^3\,g^{-1}}$).
    pub vol: Vec<f64>,
    /// Zone temperature $T_i$ ($\mathrm{K}$).
    pub t: Vec<f64>,
    /// Zone specific turbulent energy $e_{t,i} = w_i^2$ ($\mathrm{erg\,g^{-1}}$).
    pub et: Vec<f64>,
    /// Zone total specific internal energy $e_i$ ($\mathrm{erg\,g^{-1}}$).
    pub e: Vec<f64>,
    /// Zone total pressure $P_i = P_{\mathrm{gas}} + P_{\mathrm{rad}}$
    /// ($\mathrm{dyn\,cm^{-2}}$).
    pub p: Vec<f64>,
    /// Face radiative luminosity $L_{r,i}$ ($\mathrm{erg\,s^{-1}}$).
    pub lr: Vec<f64>,
    /// Face convective luminosity $L_{c,i}$ ($\mathrm{erg\,s^{-1}}$).
    pub lc: Vec<f64>,
    /// Face pressure scale height $H_{p,i}$ ($\mathrm{cm}$).
    pub hp_face: Vec<f64>,
    /// Face superadiabatic gradient $Y_i$ (dimensionless).
    pub y_face: Vec<f64>,
    /// Zone Rosseland opacity $\kappa_i$ ($\mathrm{cm^2\,g^{-1}}$).
    pub k: Vec<f64>,
    /// Zone specific heat $C_{P,i}$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub cps: Vec<f64>,
    /// Zone thermal expansion coefficient $Q_i$ ($\mathrm{K^{-1}}$).
    pub qqs: Vec<f64>,
}

impl EnvelopeGrid {
    /// Allocates zero-initialized 1-based (`0..=nzn + 1`) vectors for `nzn`
    /// zones.
    #[must_use]
    pub fn new(nzn: usize) -> Self {
        let len = nzn + 2;
        Self {
            nzn,
            m: vec![0.0; len],
            dm: vec![0.0; len],
            dm_bar: vec![0.0; len],
            r: vec![0.0; len],
            vol: vec![0.0; len],
            t: vec![0.0; len],
            et: vec![0.0; len],
            e: vec![0.0; len],
            p: vec![0.0; len],
            lr: vec![0.0; len],
            lc: vec![0.0; len],
            hp_face: vec![0.0; len],
            y_face: vec![0.0; len],
            k: vec![0.0; len],
            cps: vec![0.0; len],
            qqs: vec![0.0; len],
        }
    }
}

/// Finalized static hydrostatic `RSP` envelope model in MESA's 0-based
/// surface-to-center indexing (`0..nz`).
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct EnvelopeModel {
    /// Active zone count `nz`.
    pub nz: usize,
    /// 1-based inner nonturbulent boundary `IBOTOM = floor(nz / nz_div_ibotom)`.
    pub ibotom: usize,
    /// Total stellar mass $M_\star$ ($\mathrm{g}$).
    pub mstar: f64,
    /// Envelope mass $M_{\mathrm{env}} = M_\star - M_{\mathrm{center}}$
    /// ($\mathrm{g}$).
    pub xmstar: f64,
    /// Enclosed core mass $M_{\mathrm{center}}$ ($\mathrm{g}$).
    pub m_center: f64,
    /// Inner boundary radius $R_{\mathrm{center}}$ ($\mathrm{cm}$).
    pub r_center: f64,
    /// Inner boundary luminosity $L_{\mathrm{center}}$ ($\mathrm{erg\,s^{-1}}$).
    pub l_center: f64,
    /// Equilibrium effective temperature $T_{\mathrm{eff}}$ ($\mathrm{K}$).
    pub teff: f64,
    /// Surface boundary pressure $P_{\mathrm{surf}}$ ($\mathrm{dyn\,cm^{-2}}$).
    pub psurf: f64,
    /// Surface pressure computed from the atmosphere boundary condition
    /// ($\mathrm{dyn\,cm^{-2}}$).
    pub psurf_from_atm: f64,
    /// Advanced `RANMAR` state after `RELAX_ENV`.
    pub rng: MesaRanmar,
    /// Enclosed mass $M_k$ at outer face of shell $k$ (`len = nz`,
    /// $\mathrm{g}$).
    pub m: Vec<f64>,
    /// Shell mass $\Delta m_k$ (`len = nz`, $\mathrm{g}$).
    pub dm: Vec<f64>,
    /// Face control-volume mass $\overline{\Delta m}_k$ (`len = nz`,
    /// $\mathrm{g}$).
    pub dm_bar: Vec<f64>,
    /// Outer face radius $R_k$ (`len = nz`, $\mathrm{cm}$).
    pub r: Vec<f64>,
    /// Cell midpoint radius $R_{\mathrm{mid},k}$ (`len = nz`, $\mathrm{cm}$).
    pub rmid: Vec<f64>,
    /// Outer face velocity $v_k$ (`len = nz`, $\mathrm{cm\,s^{-1}}$; zero
    /// prior to `LINA` kick).
    pub v: Vec<f64>,
    /// Shell density $\rho_k$ (`len = nz`, $\mathrm{g\,cm^{-3}}$).
    pub rho: Vec<f64>,
    /// Shell specific volume $V_k = 1/\rho_k$ (`len = nz`,
    /// $\mathrm{cm^3\,g^{-1}}$).
    pub vol: Vec<f64>,
    /// Shell temperature $T_k$ (`len = nz`, $\mathrm{K}$).
    pub t: Vec<f64>,
    /// Shell total pressure $P_k = P_{\mathrm{gas},k} + P_{\mathrm{rad},k}$
    /// (`len = nz`, $\mathrm{dyn\,cm^{-2}}$).
    pub p: Vec<f64>,
    /// Shell gas pressure $P_{\mathrm{gas},k}$ (`len = nz`,
    /// $\mathrm{dyn\,cm^{-2}}$).
    pub pgas: Vec<f64>,
    /// Shell radiation pressure $P_{\mathrm{rad},k}$ (`len = nz`,
    /// $\mathrm{dyn\,cm^{-2}}$).
    pub prad: Vec<f64>,
    /// Shell total specific internal energy $e_k$ (`len = nz`,
    /// $\mathrm{erg\,g^{-1}}$).
    pub e: Vec<f64>,
    /// Shell specific gas internal energy $e_{\mathrm{gas},k}$ (`len = nz`,
    /// $\mathrm{erg\,g^{-1}}$).
    pub egas: Vec<f64>,
    /// Shell specific radiation energy $e_{\mathrm{rad},k}$ (`len = nz`,
    /// $\mathrm{erg\,g^{-1}}$).
    pub erad: Vec<f64>,
    /// Shell specific turbulent energy $e_{t,k} = w_k^2$ (`len = nz`,
    /// $\mathrm{erg\,g^{-1}}$).
    pub et: Vec<f64>,
    /// Face total luminosity $L_k = L_{r,k} + L_{c,k}$ (`len = nz`,
    /// $\mathrm{erg\,s^{-1}}$).
    pub l: Vec<f64>,
    /// Face radiative luminosity $L_{r,k}$ (`len = nz`,
    /// $\mathrm{erg\,s^{-1}}$).
    pub lr: Vec<f64>,
    /// Face convective luminosity $L_{c,k}$ (`len = nz`,
    /// $\mathrm{erg\,s^{-1}}$).
    pub lc: Vec<f64>,
    /// Face radiative flux $F_{r,k} = L_{r,k} / (4\pi R_k^2)$ (`len = nz`,
    /// $\mathrm{erg\,cm^{-2}\,s^{-1}}$).
    pub fr: Vec<f64>,
    /// Shell Rosseland mean opacity $\kappa_k$ (`len = nz`,
    /// $\mathrm{cm^2\,g^{-1}}$).
    pub op: Vec<f64>,
    /// Shell specific heat at constant pressure $C_{P,k}$ (`len = nz`,
    /// $\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub cp: Vec<f64>,
    /// Shell thermal expansion coefficient $Q_k$ (`len = nz`,
    /// $\mathrm{K^{-1}}$).
    pub qq: Vec<f64>,
    /// Shell adiabatic sound speed $c_{s,k}$ (`len = nz`,
    /// $\mathrm{cm\,s^{-1}}$).
    pub csnd: Vec<f64>,
    /// Face pressure scale height $H_{p,k}$ (`len = nz`, $\mathrm{cm}$).
    pub hp_face: Vec<f64>,
    /// Face superadiabatic gradient $Y_k$ (`len = nz`, dimensionless).
    pub y_face: Vec<f64>,
}

/// Scalar boundary outputs tracked while building an [`EnvelopeModel`].
#[derive(Debug, Clone, Copy, Default)]
pub(super) struct BuildScalars {
    pub(super) mstar: f64,
    pub(super) xmstar: f64,
    pub(super) m_center: f64,
    pub(super) r_center: f64,
    pub(super) l_center: f64,
    pub(super) psurf_from_atm: f64,
}

/// Builds a complete static hydrostatic `RSP` envelope model via `STAH`,
/// optional `RELAX_ENV`, `cleanup_for_LINA`, `finish_build_rsp_model`,
/// `set_star_vars_rsp`, and an initial shell EOS/opacity pass matching frozen
/// `spyres_star::rsp::build::build_rsp_envelope_model` (excluding `do_LINA`
/// and velocity kick, deferred to M2).
///
/// # Errors
/// Returns [`EnvelopeError`] if `nz` exceeds [`MAX_RSP_NZN`], `ibotom` is
/// unrepresentable, `use_atm_grey_with_kap_for_psurf` is enabled, microphysics
/// fails, or `STAH`/`RELAX_ENV` fails to converge.
pub fn build_envelope(
    params: &RspParams,
    micro: &RspMicro,
) -> Result<EnvelopeModel, EnvelopeError> {
    if params.nz > MAX_RSP_NZN {
        return Err(EnvelopeError::InvalidInput(format!(
            "RSP nz ({}) > MAX_RSP_NZN ({MAX_RSP_NZN})",
            params.nz
        )));
    }
    if params.nz < 2 {
        return Err(EnvelopeError::InvalidInput(format!(
            "RSP nz must be >= 2, got {}",
            params.nz
        )));
    }
    check_ibotom(params, params.nz)?;

    let dc_init = DerivedConsts::from_params(params, params.nz);
    let mut scalars = BuildScalars::default();
    let mut grid = stah::stah(params, micro, &dc_init, &mut scalars)?;
    let dc = DerivedConsts::from_params(params, grid.nzn);

    let mut rng = MesaRanmar::new();
    if params.relax_initial_model {
        relax_env::relax_env(
            params,
            micro,
            &dc,
            &mut rng,
            &mut grid,
            &mut scalars,
        )?;
    }

    finalize::cleanup_grid(&dc, &mut scalars, &mut grid)?;
    finalize::finalize_envelope(params, micro, &dc, &mut scalars, rng, &grid)
}

fn format_eop_prad_error(
    p: f64,
    prad: f64,
    t: f64,
    kap_density_factor: f64,
) -> String {
    format!(
        "EOP P <= Prad: P={p:e} <= Prad={prad:e} at T={t:e} \
         (RSP_kap_density_factor={kap_density_factor:e})"
    )
}

#[cfg(test)]
mod tests {
    use super::format_eop_prad_error;

    #[test]
    fn eop_prad_error_names_p_prad_t_and_kap_density_factor() {
        let msg = format_eop_prad_error(1.0e4, 2.0e4, 1.5e5, 0.5);
        for needle in [
            "EOP P <= Prad",
            "P=1e4",
            "Prad=2e4",
            "T=1.5e5",
            "RSP_kap_density_factor=5e-1",
        ] {
            assert!(msg.contains(needle), "missing {needle} in {msg}");
        }
    }
}
