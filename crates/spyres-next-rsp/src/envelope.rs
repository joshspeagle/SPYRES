// SPDX-License-Identifier: GPL-3.0-or-later
//! Clean-slate static nonlinear Radial Stellar Pulsation (`RSP`) envelope
//! builder (`STAH`, `RELAX_ENV`, `cleanup_for_LINA`, `finish_build_rsp_model`,
//! and `set_star_vars_rsp`, `#2407`).
//!
//! Uses [`crate::params::RspParams`] and [`crate::micro::RspMicro`] with zero
//! dependency on `spyres-star`. Linear non-adiabatic (`LINA`) mode analysis and
//! the nonlinear `HYD` timestepper are deferred to subsequent milestones.
//!
//! # Grid Conventions
//! - Internal construction ([`EnvelopeGrid`]) uses Smolec's 1-based
//!   center-to-surface indexing (`1..=nzn`, outer face of shell `i` at `r[i]`).
//! - The finalized [`EnvelopeModel`] uses MESA's 0-based surface-to-center
//!   indexing (`0..nz`, where `k = nz - i`).

use std::fmt;

use spyres_const::{
    BOLTZ_SIGMA, CRAD, L_SUN, M_SUN, PI, R_SUN, STANDARD_CGRAV,
};
use spyres_math::Quad;
use spyres_mtx::{dgbtrf, dgbtrs};
use spyres_num::{eval_brent_safe_zero, NumError};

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
            ibotom,
        }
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
fn vol_shell_qp(t1: f64, r_out: f64, r_in: f64) -> f64 {
    let q1 = Quad::from_f64(t1);
    let q2 = Quad::from_f64(r_out);
    let q3 = Quad::from_f64(r_in);
    (q1 * (q2.powi(3) - q3.powi(3))).to_f64()
}

/// Combined gas + radiation EOS and opacity outputs matching `mesa_eos_kap`
/// (`star/private/rsp_lina.f90:1170-1204`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
struct TotalEosKap {
    p: f64,
    dpv: f64,
    dpt: f64,
    e: f64,
    dev: f64,
    det: f64,
    cp: f64,
    cpv: f64,
    cpt: f64,
    qq: f64,
    qqv: f64,
    qqt: f64,
    op: f64,
    opv: f64,
    opt: f64,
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

fn eval_total_eos_kap(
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
fn eop(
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
        return Err(EnvelopeError::Micro(format!(
            "EOP P <= Prad: {p} {prad} {t}"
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
struct BuildScalars {
    mstar: f64,
    xmstar: f64,
    m_center: f64,
    r_center: f64,
    l_center: f64,
    psurf_from_atm: f64,
}

/// Initial outer zone mass $\Delta m_N$ and inner geometric growth ratio $H$
/// (`ZNVAR` in `star/private/rsp_build.f90:839-919`).
#[allow(clippy::doc_markdown, clippy::many_single_char_names)]
fn znvar(
    micro: &RspMicro,
    dc: &DerivedConsts,
    l: f64,
    te: f64,
    mx: f64,
) -> Result<(f64, f64), EnvelopeError> {
    let h = 1.02_f64;
    let t0 = spyres_math::pow(0.5_f64, 0.25) * te;
    let r = (l / (4.0 * PI * dc.sig)).sqrt() / (te * te);
    let dtau = 0.003_f64;
    let x = micro.composition().x;
    let kap0 = if t0 < 4700.0 {
        1.0e-3
    } else if t0 > 5100.0 {
        1.0e-2 * (1.0 + x)
    } else {
        let a = (t0 - 4700.0) / 400.0;
        a * 1.0e-2 * (1.0 + x) + (1.0 - a) * 1.0e-3
    };
    let g_m_dtau_div_r2 = dc.g * mx * dtau / (r * r);
    let prad = CRAD * spyres_math::pow4(t0) / 3.0;
    let p_init = g_m_dtau_div_r2 / kap0 + prad;
    let (mut v, _) = eop(micro, t0, p_init)?;
    let mut kap = kap0;
    for _ in 1..=25 {
        let out = eval_total_eos_kap(micro, t0, v)?;
        kap = out.op;
        let residual = out.p - (prad + g_m_dtau_div_r2 / kap);
        if residual.abs() < 1.0e-6 * out.p {
            break;
        }
        let d_res_dlnv =
            out.dpv * v + g_m_dtau_div_r2 * (out.opv * v) / (kap * kap);
        v = spyres_math::exp(spyres_math::log(v) - residual / d_res_dlnv);
    }
    Ok((h, 4.0 * PI * spyres_math::pow2(r) * dtau / kap))
}

#[derive(Debug, Clone, Copy, Default)]
struct StahStepVars {
    e_0: f64,
    e_1: f64,
    t_0: f64,
    t_1: f64,
    t4_0: f64,
    t4_1: f64,
    v_0: f64,
    v_1: f64,
    p_0: f64,
    p_1: f64,
    qq_0: f64,
    qq_1: f64,
    cp_0: f64,
    cp_1: f64,
    op_0: f64,
    op_1: f64,
    r_1: f64,
    m_0: f64,
    dm_0: f64,
    dm_bar_0: f64,
    hp_0: f64,
    igr_0: f64,
    lc_0: f64,
    lr_0: f64,
    w_0: f64,
}

impl StahStepVars {
    fn cflux(&mut self, dc: &DerivedConsts, n: usize) {
        if dc.alfa == 0.0 {
            self.w_0 = 0.0;
            self.lc_0 = 0.0;
            return;
        }
        self.hp_0 = (self.r_1 * self.r_1) / (dc.g * self.m_0)
            * (self.p_0 * self.v_0 + self.p_1 * self.v_1)
            / 2.0;
        let pom = dc.p4 * (self.r_1 * self.r_1) * self.hp_0
            / self.dm_bar_0
            / (self.v_0 + self.v_1)
            * 2.0;
        self.igr_0 = pom
            * (f64::midpoint(self.qq_0 / self.cp_0, self.qq_1 / self.cp_1)
                * (self.p_1 - self.p_0)
                - (spyres_math::libm_log(self.t_1)
                    - spyres_math::libm_log(self.t_0)));
        let ff = (2.0_f64 / 3.0).sqrt()
            * 0.5
            * ((self.e_0 + self.p_0 * self.v_0) / self.t_0
                + (self.e_1 + self.p_1 * self.v_1) / self.t_1);
        let gg = dc.alfas
            * dc.alfa
            * f64::midpoint(self.cp_0, self.cp_1)
            * self.igr_0;
        let gpf = gg / ff;
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if n <= dc.ibotom || !(self.igr_0 > 0.0) {
            self.lc_0 = 0.0;
            self.w_0 = 0.0;
            return;
        }
        self.w_0 = (dc.alfa / dc.cede
            * ff
            * gpf
            * (self.t_0 * self.p_0 * self.qq_0 / self.cp_0
                + self.t_1 * self.p_1 * self.qq_1 / self.cp_1)
            * 0.5)
            .sqrt();
        let pii = ff * self.w_0 * gpf;
        self.lc_0 = dc.p4
            * (self.r_1 * self.r_1)
            * (self.t_0 / self.v_0 + self.t_1 / self.v_1)
            * 0.5
            * pii
            * (dc.alfac / dc.alfas);
    }

    fn eval_t_residual(
        &mut self,
        micro: &RspMicro,
        dc: &DerivedConsts,
        n: usize,
        l: f64,
    ) -> Result<f64, EnvelopeError> {
        let (v, out) = eop(micro, self.t_0, self.p_0)?;
        self.v_0 = v;
        (self.e_0, self.cp_0, self.qq_0, self.op_0) =
            (out.e, out.cp, out.qq, out.op);
        self.cflux(dc, n);
        let tt =
            4.0 * dc.sig * (dc.p4 * dc.p4) * spyres_math::powi_f90(self.r_1, 4)
                / (3.0 * self.dm_bar_0 * l);
        self.t4_0 = spyres_math::powi_f90(self.t_0, 4);
        self.lr_0 = tt * (self.t4_0 / self.op_0 - self.t4_1 / self.op_1)
            / (1.0
                - spyres_math::libm_log(self.op_0 / self.op_1)
                    / spyres_math::libm_log(self.t4_0 / self.t4_1))
            * l;
        Ok((self.lr_0 + self.lc_0) / l - 1.0)
    }
}

fn store_stah_zone(
    grid: &mut EnvelopeGrid,
    w_face: &mut [f64],
    s: &StahStepVars,
    n: usize,
) {
    grid.r[n] = s.r_1;
    grid.p[n] = s.p_0;
    grid.vol[n] = s.v_0;
    grid.e[n] = s.e_0;
    grid.t[n] = s.t_0;
    grid.k[n] = s.op_0;
    grid.m[n] = s.m_0;
    grid.dm[n] = s.dm_0;
    grid.dm_bar[n] = s.dm_bar_0;
    grid.hp_face[n] = s.hp_0;
    grid.y_face[n] = s.igr_0;
    grid.cps[n] = s.cp_0;
    grid.qqs[n] = s.qq_0;
    grid.lc[n] = s.lc_0;
    grid.lr[n] = s.lr_0;
    w_face[n] = s.w_0;
}

#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn solve_stah_zone_t(
    micro: &RspMicro,
    dc: &DerivedConsts,
    s: &mut StahStepVars,
    n: usize,
    l: f64,
) -> Result<bool, EnvelopeError> {
    let tmax = 0.99 * spyres_math::libm_pow(3.0 * s.p_0 / CRAD, 0.25);
    let lnt_min = spyres_math::log(s.t_1);
    let lnt_max = spyres_math::log(tmax);
    s.t_0 = spyres_math::exp(lnt_min);
    let r_min = s.eval_t_residual(micro, dc, n, l)?;
    s.t_0 = spyres_math::exp(lnt_max);
    let r_max = s.eval_t_residual(micro, dc, n, l)?;
    let mut residual_err: Option<EnvelopeError> = None;
    let root = eval_brent_safe_zero(
        lnt_min,
        lnt_max,
        1.0e-14,
        1.0e-5,
        1.0e-5,
        |lnt| {
            s.t_0 = spyres_math::exp(lnt);
            s.eval_t_residual(micro, dc, n, l).map_err(|e| {
                residual_err = Some(e);
                NumError::NonFiniteValue("STAH get_T")
            })
        },
        r_min,
        r_max,
    );
    let lnt = match root {
        Ok((lnt, _)) => lnt,
        Err(e) => {
            return Err(residual_err.unwrap_or_else(|| {
                EnvelopeError::ConvergenceFailure(format!(
                    "STAH get_T root find: {e}"
                ))
            }));
        }
    };
    s.t_0 = spyres_math::exp(lnt);
    let _ = s.eval_t_residual(micro, dc, n, l)?;
    s.t4_0 = spyres_math::pow4(s.t_0);

    loop {
        let (v, out) = eop(micro, s.t_0, s.p_0)?;
        s.v_0 = v;
        (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out.e, out.cp, out.qq, out.op);
        s.cflux(dc, n);
        if s.lc_0 < l {
            break;
        }
        s.t_0 -= 10.0 * (s.lc_0 / l);
        if s.t_0 <= 0.0 {
            return Err(EnvelopeError::ConvergenceFailure(
                "STAH T_0 <= 0 in Lc_loop1".to_owned(),
            ));
        }
        s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
    }

    let tt = 4.0 * dc.sig * (dc.p4 * dc.p4) * spyres_math::powi_f90(s.r_1, 4)
        / (3.0 * s.dm_bar_0 * l);
    s.lr_0 = tt * (s.t4_0 / s.op_0 - s.t4_1 / s.op_1)
        / (1.0
            - spyres_math::libm_log(s.op_0 / s.op_1)
                / spyres_math::libm_log(s.t4_0 / s.t4_1))
        * l;
    let mut f1 = (s.lr_0 + s.lc_0) / l - 1.0;
    let mut d = s.t4_0 / 1.0e3;
    for _ in 1..=10_000 {
        while (d / s.t4_0).abs() > 0.5 {
            d = 0.5 * s.t4_0 * d.signum();
        }
        s.t4_0 -= d;
        s.t_0 = s.t4_0.sqrt().sqrt();
        loop {
            let (v, out) = eop(micro, s.t_0, s.p_0)?;
            s.v_0 = v;
            (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out.e, out.cp, out.qq, out.op);
            s.cflux(dc, n);
            if s.lc_0 < l {
                break;
            }
            s.t_0 -= 10.0 * (s.lc_0 / l);
            if s.t_0 <= 0.0 {
                return Err(EnvelopeError::ConvergenceFailure(
                    "STAH T_0 <= 0 in Lc_loop".to_owned(),
                ));
            }
            s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
        }
        s.lr_0 = tt * (s.t4_0 / s.op_0 - s.t4_1 / s.op_1)
            / (1.0
                - spyres_math::libm_log(s.op_0 / s.op_1)
                    / spyres_math::libm_log(s.t4_0 / s.t4_1))
            * l;
        let f2 = (s.lr_0 + s.lc_0) / l - 1.0;
        #[allow(clippy::float_cmp)]
        if f2.abs() < 1.0e-10 || f2 == f1 {
            return Ok(true);
        }
        // Matches upstream `star/private/rsp_build.f90:772`
        // (`D = F2*(T4_0-T4_0)/(F2-F1)`), preserving exact bisection parity.
        #[allow(clippy::eq_op)]
        {
            d = f2 * (s.t4_0 - s.t4_0) / (f2 - f1);
        }
        f1 = f2;
    }
    Ok(false)
}

fn stah_failed(
    adjusting_dmn: bool,
    dmn_cnt: usize,
    ig: &mut usize,
    dmn: &mut f64,
    n: usize,
    igr_0: f64,
) -> Result<(), EnvelopeError> {
    if !adjusting_dmn || dmn_cnt > 1 || *ig > 54 {
        return Err(EnvelopeError::ConvergenceFailure(format!(
            "STAH: no convergence in STA inner loop at zone {n} (IGR = {igr_0})"
        )));
    }
    *ig += 1;
    *dmn *= 0.25;
    *dmn -= *dmn / 1.0e3;
    Ok(())
}

fn stah_change_nzn(
    grid: &mut EnvelopeGrid,
    w_face: &mut [f64],
    n: usize,
) -> usize {
    let nzn = grid.nzn - n;
    grid.nzn = nzn;
    for i in 1..=nzn {
        grid.r[i] = grid.r[i + n];
        grid.p[i] = grid.p[i + n];
        grid.vol[i] = grid.vol[i + n];
        grid.e[i] = grid.e[i + n];
        grid.t[i] = grid.t[i + n];
        grid.k[i] = grid.k[i + n];
        grid.m[i] = grid.m[i + n];
        grid.dm[i] = grid.dm[i + n];
        grid.dm_bar[i] = grid.dm_bar[i + n];
        grid.hp_face[i] = grid.hp_face[i + n];
        grid.y_face[i] = grid.y_face[i + n];
        grid.cps[i] = grid.cps[i + n];
        grid.qqs[i] = grid.qqs[i + n];
        grid.lc[i] = grid.lc[i + n];
        grid.lr[i] = grid.lr[i + n];
        w_face[i] = w_face[i + n];
    }
    nzn
}

/// Integrates the static hydrostatic `RSP` envelope (`STAH`,
/// `star/private/rsp_build.f90:301-836`).
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn stah(
    params: &RspParams,
    micro: &RspMicro,
    dc: &DerivedConsts,
    scalars: &mut BuildScalars,
) -> Result<EnvelopeGrid, EnvelopeError> {
    let mut nzn = params.nz;
    let mx = params.mass * dc.sunm;
    let l = params.lum * dc.sunl;
    let te = params.teff;
    let th0 = params.t_anchor;
    let tin = params.t_inner;
    let nzt = params.nz_outer;
    let fsub = params.dq_1_factor;
    let th0_tol = params.t_anchor_tolerance;
    let tin_tol = params.t_inner_tolerance;
    let max_outer_tries = params.max_outer_dm_tries;
    let max_inner_tries = params.max_inner_scale_tries;

    let (mut h, mut dmn) = znvar(micro, dc, l, te, mx)?;
    let mut dmn_cnt = 1_usize;
    let mut h_cnt = 1_usize;
    let mut adjusting_dmn = true;
    let (mut have_dmn_large, mut have_dmn_small) = (false, false);
    let (mut dmn_large, mut dmn_small) = (0.0_f64, 0.0_f64);
    let (mut have_h_large, mut have_h_small) = (false, false);
    let (mut h_large, mut h_small) = (0.0_f64, 0.0_f64);

    let mut grid = EnvelopeGrid::new(nzn);
    let mut w_face = vec![0.0_f64; nzn + 2];
    let mut s = StahStepVars {
        hp_0: f64::from_bits(0x7FF4_0000_0000_0000),
        igr_0: f64::from_bits(0x7FF4_0000_0000_0000),
        ..StahStepVars::default()
    };
    let mut ig = 0_usize;
    let mut n: usize;

    'top: loop {
        s.dm_0 = dmn * fsub;
        s.m_0 = mx;
        s.dm_bar_0 = 0.5 * s.dm_0;
        let we = spyres_math::powi_f90(te, 4);
        s.t4_0 = 0.5 * we;
        s.t_0 = spyres_math::pow(0.5_f64, 0.25) * te;
        s.r_1 = (l / (dc.p4 * dc.sig * we)).sqrt();
        let psurf = if params.use_atm_grey_with_kap_for_psurf {
            return Err(EnvelopeError::InvalidInput(
                "use_atm_grey_with_kap_for_psurf is not yet ported in \
                 spyres-next-rsp"
                    .to_owned(),
            ));
        } else if params.use_prad_for_psurf {
            CRAD * spyres_math::pow4(s.t_0) / 3.0
        } else {
            0.0
        };
        scalars.psurf_from_atm = psurf;
        s.p_0 = psurf
            + dc.g * s.m_0 * s.dm_bar_0
                / (dc.p4 * spyres_math::powi_f90(s.r_1, 4));
        let (v0, out0) = eop(micro, s.t_0, s.p_0)?;
        s.v_0 = v0;
        (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out0.e, out0.cp, out0.qq, out0.op);
        (s.w_0, s.lc_0, s.lr_0) = (0.0, 0.0, l);
        n = nzn;

        store_stah_zone(&mut grid, &mut w_face, &s, n);

        'zone: loop {
            s.r_1 = spyres_math::pow(
                spyres_math::pow3(s.r_1) - 3.0 * s.v_0 * s.dm_0 / dc.p4,
                1.0 / 3.0,
            );
            n -= 1;
            if n == 0 || s.t_0 >= tin {
                h_cnt += 1;
                let hh = if s.t_0 < tin {
                    h_small = h;
                    have_h_small = true;
                    if have_h_large {
                        f64::midpoint(h_large, h_small)
                    } else {
                        h * 1.05
                    }
                } else {
                    h_large = h;
                    have_h_large = true;
                    if have_h_small {
                        f64::midpoint(h_large, h_small)
                    } else {
                        h / 1.05
                    }
                };
                if n == 0 && (grid.t[1] - tin).abs() < tin * tin_tol {
                    let m_center_raw = s.m_0 - s.dm_0;
                    scalars.mstar = params.mass * dc.sunm;
                    scalars.xmstar = scalars.mstar - m_center_raw;
                    scalars.m_center = scalars.mstar - scalars.xmstar;
                    scalars.l_center = params.lum * dc.sunl;
                    scalars.r_center = s.r_1;
                    break 'top;
                }
                if h_cnt >= max_inner_tries {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "STAH failed to satisfy T_inner ({tin}) in \
                         {max_inner_tries} tries"
                    )));
                }
                let n1 = nzn - nzt + 1;
                s.r_1 = grid.r[n1];
                s.v_0 = grid.vol[n1];
                s.p_0 = grid.p[n1];
                s.t_0 = grid.t[n1];
                s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
                s.m_0 = grid.m[n1];
                s.dm_0 = grid.dm[n1];
                s.op_0 = grid.k[n1];
                s.hp_0 = grid.hp_face[n1];
                s.igr_0 = grid.y_face[n1];
                s.qq_0 = grid.qqs[n1];
                s.cp_0 = grid.cps[n1];
                s.lc_0 = grid.lc[n1];
                s.e_0 = grid.e[n1];
                n = n1;
                h = hh;
                continue 'zone;
            }

            (s.p_1, s.v_1, s.op_1, s.t4_1) = (s.p_0, s.v_0, s.op_0, s.t4_0);
            s.m_0 -= s.dm_0;
            let dml = s.dm_0;
            (s.cp_1, s.qq_1, s.t_1, s.e_1) =
                (s.cp_0, s.qq_0, s.t4_1.sqrt().sqrt(), s.e_0);
            if n == nzn - 1 {
                s.dm_0 = dmn;
            } else if s.t_1 > th0 {
                s.dm_0 *= h;
            }
            s.dm_bar_0 = f64::midpoint(s.dm_0, dml);
            s.p_0 = s.p_1
                + dc.g * s.m_0 * s.dm_bar_0
                    / (dc.p4 * spyres_math::powi_f90(s.r_1, 4));

            if !solve_stah_zone_t(micro, dc, &mut s, n, l)? {
                stah_failed(
                    adjusting_dmn,
                    dmn_cnt,
                    &mut ig,
                    &mut dmn,
                    n,
                    s.igr_0,
                )?;
                continue 'top;
            }

            s.t_0 = s.t4_0.sqrt().sqrt();
            let (vv, outv) = eop(micro, s.t_0, s.p_0)?;
            s.v_0 = vv;
            (s.e_0, s.cp_0, s.qq_0, s.op_0) =
                (outv.e, outv.cp, outv.qq, outv.op);
            if n != nzn {
                s.cflux(dc, n);
                if s.lc_0 >= l {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "STAH get_V: Lc_0 = {} >= L = {l} at N={n}",
                        s.lc_0
                    )));
                }
            }

            if (nzn - n + 1 == nzt || s.t_0 >= th0) && adjusting_dmn {
                if dmn_cnt >= max_outer_tries {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "STAH failed to satisfy T_anchor ({th0}) in \
                         {max_outer_tries} tries"
                    )));
                }
                dmn_cnt += 1;
                if s.t_0 < th0 {
                    dmn_small = dmn;
                    have_dmn_small = true;
                    dmn = if have_dmn_large {
                        f64::midpoint(dmn_large, dmn_small)
                    } else {
                        dmn * 2.0
                    };
                } else {
                    dmn_large = dmn;
                    have_dmn_large = true;
                    dmn = if have_dmn_small {
                        f64::midpoint(dmn_large, dmn_small)
                    } else {
                        dmn * 0.5
                    };
                }
                if nzn - n + 1 == nzt && (s.t_0 - th0).abs() < th0_tol * th0 {
                    adjusting_dmn = false;
                }
                continue 'top;
            }

            store_stah_zone(&mut grid, &mut w_face, &s, n);
        }
    }

    if n != 0 {
        nzn = stah_change_nzn(&mut grid, &mut w_face, n);
    }

    let efl02 = dc.efl0 * dc.efl0;
    grid.et[1] = efl02;
    for i in 2..=nzn {
        let et_i = (spyres_math::pow2(w_face[i]) * grid.dm[i]
            + spyres_math::pow2(w_face[i - 1]) * grid.dm[i - 1])
            / (grid.dm[i] + grid.dm[i - 1]);
        grid.et[i] = if et_i <= efl02 { efl02 } else { et_i };
    }
    Ok(grid)
}

/// Per-zone microphysical and volumetric chain-rule derivatives for
/// `RELAX_ENV`.
struct ZoneMicro {
    p: Vec<f64>,
    dpv: Vec<f64>,
    dp_dt_00: Vec<f64>,
    cps: Vec<f64>,
    cpv: Vec<f64>,
    dcp_dt_00: Vec<f64>,
    qqs: Vec<f64>,
    qqv: Vec<f64>,
    dqq_dt_00: Vec<f64>,
    k: Vec<f64>,
    dk_dv_00: Vec<f64>,
    dk_dt_00: Vec<f64>,
    dvr: Vec<f64>,
    dvrm: Vec<f64>,
    dp_dr_00: Vec<f64>,
    dp_dr_in: Vec<f64>,
    dcp_dr_00: Vec<f64>,
    dcp_dr_in: Vec<f64>,
    dqq_dr_00: Vec<f64>,
    dqq_dr_in: Vec<f64>,
}

impl ZoneMicro {
    fn new(nzn: usize) -> Self {
        let len = nzn + 2;
        Self {
            p: vec![0.0; len],
            dpv: vec![0.0; len],
            dp_dt_00: vec![0.0; len],
            cps: vec![0.0; len],
            cpv: vec![0.0; len],
            dcp_dt_00: vec![0.0; len],
            qqs: vec![0.0; len],
            qqv: vec![0.0; len],
            dqq_dt_00: vec![0.0; len],
            k: vec![0.0; len],
            dk_dv_00: vec![0.0; len],
            dk_dt_00: vec![0.0; len],
            dvr: vec![0.0; len],
            dvrm: vec![0.0; len],
            dp_dr_00: vec![0.0; len],
            dp_dr_in: vec![0.0; len],
            dcp_dr_00: vec![0.0; len],
            dcp_dr_in: vec![0.0; len],
            dqq_dr_00: vec![0.0; len],
            dqq_dr_in: vec![0.0; len],
        }
    }

    fn store(&mut self, i: usize, out: &TotalEosKap) {
        self.p[i] = out.p;
        self.dpv[i] = out.dpv;
        self.dp_dt_00[i] = out.dpt;
        self.cps[i] = out.cp;
        self.cpv[i] = out.cpv;
        self.dcp_dt_00[i] = out.cpt;
        self.qqs[i] = out.qq;
        self.qqv[i] = out.qqv;
        self.dqq_dt_00[i] = out.qqt;
        self.k[i] = out.op;
        self.dk_dv_00[i] = out.opv;
        self.dk_dt_00[i] = out.opt;
    }

    fn update_radial_chain(&mut self, i: usize) {
        self.dp_dr_00[i] = self.dpv[i] * self.dvr[i];
        self.dp_dr_in[i] = self.dpv[i] * self.dvrm[i];
        self.dcp_dr_00[i] = self.cpv[i] * self.dvr[i];
        self.dcp_dr_in[i] = self.cpv[i] * self.dvrm[i];
        self.dqq_dr_00[i] = self.qqv[i] * self.dvr[i];
        self.dqq_dr_in[i] = self.qqv[i] * self.dvrm[i];
    }
}

/// Turbulent source/sink, flux, and pressure partials used by `RELAX_ENV`.
struct RelaxTurbPartials {
    source: Vec<f64>,
    damp: Vec<f64>,
    dampr: Vec<f64>,
    dc_dr_in2: Vec<f64>,
    dc_dr_in: Vec<f64>,
    dc_dr_00: Vec<f64>,
    dc_dr_out: Vec<f64>,
    dc_dt_in: Vec<f64>,
    dc_dt_00: Vec<f64>,
    dc_dt_out: Vec<f64>,
    dc_dw_00: Vec<f64>,
    lc: Vec<f64>,
    dlcxm: Vec<f64>,
    dlcx0: Vec<f64>,
    dlcxp: Vec<f64>,
    dlcy0: Vec<f64>,
    dlcyp: Vec<f64>,
    dlcz0: Vec<f64>,
    dlczp: Vec<f64>,
    lt: Vec<f64>,
    dltxm: Vec<f64>,
    dltx0: Vec<f64>,
    dltxp: Vec<f64>,
    dlty0: Vec<f64>,
    dltyp: Vec<f64>,
    dltz0: Vec<f64>,
    dltzp: Vec<f64>,
    pturb: Vec<f64>,
    dptrb_dw_00: Vec<f64>,
    dptrb_dr_00: Vec<f64>,
    dptrb_dr_in: Vec<f64>,
}

impl RelaxTurbPartials {
    fn new(nzn: usize) -> Self {
        let len = nzn + 2;
        Self {
            source: vec![0.0; len],
            damp: vec![0.0; len],
            dampr: vec![0.0; len],
            dc_dr_in2: vec![0.0; len],
            dc_dr_in: vec![0.0; len],
            dc_dr_00: vec![0.0; len],
            dc_dr_out: vec![0.0; len],
            dc_dt_in: vec![0.0; len],
            dc_dt_00: vec![0.0; len],
            dc_dt_out: vec![0.0; len],
            dc_dw_00: vec![0.0; len],
            lc: vec![0.0; len],
            dlcxm: vec![0.0; len],
            dlcx0: vec![0.0; len],
            dlcxp: vec![0.0; len],
            dlcy0: vec![0.0; len],
            dlcyp: vec![0.0; len],
            dlcz0: vec![0.0; len],
            dlczp: vec![0.0; len],
            lt: vec![0.0; len],
            dltxm: vec![0.0; len],
            dltx0: vec![0.0; len],
            dltxp: vec![0.0; len],
            dlty0: vec![0.0; len],
            dltyp: vec![0.0; len],
            dltz0: vec![0.0; len],
            dltzp: vec![0.0; len],
            pturb: vec![0.0; len],
            dptrb_dw_00: vec![0.0; len],
            dptrb_dr_00: vec![0.0; len],
            dptrb_dr_in: vec![0.0; len],
        }
    }

    fn zero(&mut self) {
        for v in [
            &mut self.source,
            &mut self.damp,
            &mut self.dampr,
            &mut self.dc_dr_in2,
            &mut self.dc_dr_in,
            &mut self.dc_dr_00,
            &mut self.dc_dr_out,
            &mut self.dc_dt_in,
            &mut self.dc_dt_00,
            &mut self.dc_dt_out,
            &mut self.dc_dw_00,
            &mut self.lc,
            &mut self.dlcxm,
            &mut self.dlcx0,
            &mut self.dlcxp,
            &mut self.dlcy0,
            &mut self.dlcyp,
            &mut self.dlcz0,
            &mut self.dlczp,
            &mut self.lt,
            &mut self.dltxm,
            &mut self.dltx0,
            &mut self.dltxp,
            &mut self.dlty0,
            &mut self.dltyp,
            &mut self.dltz0,
            &mut self.dltzp,
            &mut self.pturb,
            &mut self.dptrb_dw_00,
            &mut self.dptrb_dr_00,
            &mut self.dptrb_dr_in,
        ] {
            v.fill(0.0);
        }
    }

    #[allow(
        clippy::too_many_arguments,
        clippy::too_many_lines,
        clippy::similar_names
    )]
    fn evaluate(
        &mut self,
        dc: &DerivedConsts,
        alfa: f64,
        alfap: f64,
        alfat: f64,
        efl02: f64,
        grid: &mut EnvelopeGrid,
        mc: &ZoneMicro,
        negflu: i32,
        iter_ii: usize,
    ) -> Result<(), EnvelopeError> {
        let nzn = grid.nzn;
        self.zero();
        if nzn == 0 {
            return Ok(());
        }
        grid.et[nzn] = 0.0;
        if dc.ibotom > nzn + 1 {
            return Err(EnvelopeError::InvalidInput(format!(
                "RSP turbulence partials with IBOTOM = {} > NZN+1 = {}",
                dc.ibotom,
                nzn + 1
            )));
        }
        grid.et[1..=dc.ibotom].fill(0.0);

        let len = nzn + 2;
        let mut hp_dr_in = vec![0.0_f64; len];
        let mut hp_dr_00 = vec![0.0_f64; len];
        let mut hp_dr_out = vec![0.0_f64; len];
        let mut hp_dt_00 = vec![0.0_f64; len];
        let mut hp_dt_out = vec![0.0_f64; len];
        for i in 1..nzn {
            let pom = grid.r[i] * grid.r[i] / (2.0 * dc.g * grid.m[i]);
            grid.hp_face[i] =
                pom * (mc.p[i] * grid.vol[i] + mc.p[i + 1] * grid.vol[i + 1]);
            hp_dr_in[i] =
                pom * (mc.p[i] * mc.dvrm[i] + grid.vol[i] * mc.dp_dr_in[i]);
            hp_dr_00[i] = 2.0 * grid.hp_face[i] / grid.r[i]
                + pom
                    * (mc.p[i] * mc.dvr[i]
                        + grid.vol[i] * mc.dp_dr_00[i]
                        + mc.p[i + 1] * mc.dvrm[i + 1]
                        + grid.vol[i + 1] * mc.dp_dr_in[i + 1]);
            hp_dr_out[i] = pom
                * (mc.p[i + 1] * mc.dvr[i + 1]
                    + grid.vol[i + 1] * mc.dp_dr_00[i + 1]);
            hp_dt_00[i] = pom * grid.vol[i] * mc.dp_dt_00[i];
            hp_dt_out[i] = pom * grid.vol[i + 1] * mc.dp_dt_00[i + 1];
        }
        let pom_n = grid.r[nzn] * grid.r[nzn] / (2.0 * dc.g * grid.m[nzn]);
        grid.hp_face[nzn] = pom_n * mc.p[nzn] * grid.vol[nzn];
        hp_dr_in[nzn] = pom_n
            * (mc.p[nzn] * mc.dvrm[nzn] + grid.vol[nzn] * mc.dp_dr_in[nzn]);
        hp_dr_00[nzn] = 2.0 * grid.hp_face[nzn] / grid.r[nzn]
            + pom_n
                * (mc.p[nzn] * mc.dvr[nzn] + grid.vol[nzn] * mc.dp_dr_00[nzn]);
        hp_dt_00[nzn] = pom_n * grid.vol[nzn] * mc.dp_dt_00[nzn];

        let mut pii = vec![0.0_f64; len];
        let mut dpii_dr_in = vec![0.0_f64; len];
        let mut dpii_dr_00 = vec![0.0_f64; len];
        let mut dpii_dr_out = vec![0.0_f64; len];
        let mut dpii_dt_00 = vec![0.0_f64; len];
        let mut dpii_dt_out = vec![0.0_f64; len];
        for i in 1..nzn {
            let qc_i = mc.qqs[i] / mc.cps[i];
            let qc_ip1 = mc.qqs[i + 1] / mc.cps[i + 1];
            let pom = f64::midpoint(qc_i, qc_ip1);
            let pom2 = 0.5 * (mc.p[i + 1] - mc.p[i]);
            let igr1 = pom * (mc.p[i + 1] - mc.p[i])
                - (spyres_math::libm_log(grid.t[i + 1])
                    - spyres_math::libm_log(grid.t[i]));
            let igr1x0 = pom2
                * ((mc.dqq_dr_00[i] - qc_i * mc.dcp_dr_00[i]) / mc.cps[i]
                    + (mc.dqq_dr_in[i + 1] - qc_ip1 * mc.dcp_dr_in[i + 1])
                        / mc.cps[i + 1])
                + pom * (mc.dp_dr_in[i + 1] - mc.dp_dr_00[i]);
            let igr1xm = pom2 * (mc.dqq_dr_in[i] - qc_i * mc.dcp_dr_in[i])
                / mc.cps[i]
                - pom * mc.dp_dr_in[i];
            let igr1xp = pom2
                * (mc.dqq_dr_00[i + 1] - qc_ip1 * mc.dcp_dr_00[i + 1])
                / mc.cps[i + 1]
                + pom * mc.dp_dr_00[i + 1];
            let igr1y0 = pom2 * (mc.dqq_dt_00[i] - qc_i * mc.dcp_dt_00[i])
                / mc.cps[i]
                - pom * mc.dp_dt_00[i]
                + 1.0 / grid.t[i];
            let igr1yp = pom2
                * (mc.dqq_dt_00[i + 1] - qc_ip1 * mc.dcp_dt_00[i + 1])
                / mc.cps[i + 1]
                + pom * mc.dp_dt_00[i + 1]
                - 1.0 / grid.t[i + 1];

            let vsum = grid.vol[i] + grid.vol[i + 1];
            let pom_v = 2.0 / vsum;
            let pom2_v = 8.0 * PI * (grid.r[i] * grid.r[i]) / grid.dm_bar[i]
                * grid.hp_face[i];
            let igr2 =
                4.0 * PI * (grid.r[i] * grid.r[i]) * grid.hp_face[i] * pom_v
                    / grid.dm_bar[i];
            let igr2x0 = 2.0 * igr2 / grid.r[i]
                + igr2 / grid.hp_face[i] * hp_dr_00[i]
                - pom2_v / (vsum * vsum) * (mc.dvr[i] + mc.dvrm[i + 1]);
            let igr2xm = -pom2_v / (vsum * vsum) * mc.dvrm[i]
                + igr2 / grid.hp_face[i] * hp_dr_in[i];
            let igr2xp = -pom2_v / (vsum * vsum) * mc.dvr[i + 1]
                + igr2 / grid.hp_face[i] * hp_dr_out[i];
            let igr2y0 = igr2 / grid.hp_face[i] * hp_dt_00[i];
            let igr2yp = igr2 / grid.hp_face[i] * hp_dt_out[i];

            grid.y_face[i] = igr1 * igr2;
            let dy_dr_00 = igr1 * igr2x0 + igr2 * igr1x0;
            let dy_dr_in = igr1 * igr2xm + igr2 * igr1xm;
            let dy_dr_out = igr1 * igr2xp + igr2 * igr1xp;
            let dy_dt_00 = igr1 * igr2y0 + igr2 * igr1y0;
            let dy_dt_out = igr1 * igr2yp + igr2 * igr1yp;

            let c_scale = dc.alfas * alfa;
            let cp_avg = f64::midpoint(mc.cps[i], mc.cps[i + 1]);
            pii[i] = c_scale * cp_avg * grid.y_face[i];
            dpii_dr_in[i] = c_scale
                * (cp_avg * dy_dr_in + grid.y_face[i] * 0.5 * mc.dcp_dr_in[i]);
            dpii_dr_00[i] = c_scale
                * (cp_avg * dy_dr_00
                    + grid.y_face[i]
                        * 0.5
                        * (mc.dcp_dr_00[i] + mc.dcp_dr_in[i + 1]));
            dpii_dr_out[i] = c_scale
                * (cp_avg * dy_dr_out
                    + grid.y_face[i] * 0.5 * mc.dcp_dr_00[i + 1]);
            dpii_dt_00[i] = c_scale
                * (cp_avg * dy_dt_00 + grid.y_face[i] * 0.5 * mc.dcp_dt_00[i]);
            dpii_dt_out[i] = c_scale
                * (cp_avg * dy_dt_out
                    + grid.y_face[i] * 0.5 * mc.dcp_dt_00[i + 1]);
        }

        if dc.ibotom == 0 && nzn > 1 {
            return Err(EnvelopeError::InvalidInput(
                "RSP turbulence partials require IBOTOM >= 1 for nzn > 1"
                    .to_owned(),
            ));
        }
        for i in (dc.ibotom + 1)..nzn {
            let pom = f64::midpoint(
                pii[i] / grid.hp_face[i],
                pii[i - 1] / grid.hp_face[i - 1],
            );
            let pom2 = grid.t[i] * mc.p[i] * mc.qqs[i] / mc.cps[i];
            let pom3 = grid.et[i].sqrt();
            self.source[i] = pom * pom2 * pom3;
            let tem1 = 0.5 * pom2 * pom3;
            let temi = -pii[i] / (grid.hp_face[i] * grid.hp_face[i]);
            let temm =
                -pii[i - 1] / (grid.hp_face[i - 1] * grid.hp_face[i - 1]);

            let dsrc_dr_out =
                tem1 * (dpii_dr_out[i] / grid.hp_face[i] + temi * hp_dr_out[i]);
            let mut dsrc_dr_00 = tem1
                * (dpii_dr_00[i] / grid.hp_face[i]
                    + dpii_dr_out[i - 1] / grid.hp_face[i - 1]
                    + temi * hp_dr_00[i]
                    + temm * hp_dr_out[i - 1]);
            let mut dsrc_dr_in = tem1
                * (dpii_dr_in[i] / grid.hp_face[i]
                    + dpii_dr_00[i - 1] / grid.hp_face[i - 1]
                    + temi * hp_dr_in[i]
                    + temm * hp_dr_00[i - 1]);
            let dsrc_dr_in2 = tem1
                * (dpii_dr_in[i - 1] / grid.hp_face[i - 1]
                    + temm * hp_dr_in[i - 1]);
            let dsrc_dt_out =
                tem1 * (dpii_dt_out[i] / grid.hp_face[i] + temi * hp_dt_out[i]);
            let mut dsrc_dt_00 = tem1
                * (dpii_dt_00[i] / grid.hp_face[i]
                    + dpii_dt_out[i - 1] / grid.hp_face[i - 1]
                    + temi * hp_dt_00[i]
                    + temm * hp_dt_out[i - 1]);
            let dsrc_dt_in = tem1
                * (dpii_dt_00[i - 1] / grid.hp_face[i - 1]
                    + temm * hp_dt_00[i - 1]);
            let dsrc_dw_00 = pom * pom2 * 0.5 / pom3;

            let tem2 = pom * pom3;
            dsrc_dt_00 += tem2 / mc.cps[i]
                * (mc.p[i] * mc.qqs[i]
                    + grid.t[i] * mc.qqs[i] * mc.dp_dt_00[i]
                    + grid.t[i] * mc.p[i] * mc.dqq_dt_00[i]
                    - grid.t[i] * mc.p[i] * mc.qqs[i] / mc.cps[i]
                        * mc.dcp_dt_00[i]);
            dsrc_dr_00 += tem2 * grid.t[i] / mc.cps[i]
                * (mc.qqs[i] * mc.dp_dr_00[i] + mc.p[i] * mc.dqq_dr_00[i]
                    - mc.p[i] * mc.qqs[i] / mc.cps[i] * mc.dcp_dr_00[i]);
            dsrc_dr_in += tem2 * grid.t[i] / mc.cps[i]
                * (mc.qqs[i] * mc.dp_dr_in[i] + mc.p[i] * mc.dqq_dr_in[i]
                    - mc.p[i] * mc.qqs[i] / mc.cps[i] * mc.dcp_dr_in[i]);

            let pom_d = (dc.cede / alfa)
                * (spyres_math::libm_pow(grid.et[i], 1.5)
                    - spyres_math::libm_pow(efl02, 1.5));
            let pom2_d = f64::midpoint(grid.hp_face[i], grid.hp_face[i - 1]);
            self.damp[i] = pom_d / pom2_d;
            let tem3 = -0.5 * pom_d / (pom2_d * pom2_d);
            let dd_dr_out = tem3 * hp_dr_out[i];
            let dd_dr_00 = tem3 * (hp_dr_00[i] + hp_dr_out[i - 1]);
            let dd_dr_in = tem3 * (hp_dr_in[i] + hp_dr_00[i - 1]);
            let dd_dr_in2 = tem3 * hp_dr_in[i - 1];
            let dd_dt_out = tem3 * hp_dt_out[i];
            let dd_dt_00 = tem3 * (hp_dt_00[i] + hp_dt_out[i - 1]);
            let dd_dt_in = tem3 * hp_dt_00[i - 1];
            let dd_dw_00 = 1.5 * (dc.cede / alfa) / pom2_d * pom3;

            let (
                mut ddr_dr_out,
                mut ddr_dr_00,
                mut ddr_dr_in,
                mut ddr_dr_in2,
                mut ddr_dt_out,
                mut ddr_dt_00,
                mut ddr_dt_in,
                mut ddr_dw_00,
            ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            if dc.gammar != 0.0 {
                let pr = (dc.gammar * dc.gammar) / (alfa * alfa) * 4.0 * dc.sig;
                let pr2 = spyres_math::pow3(grid.t[i])
                    * spyres_math::pow2(grid.vol[i])
                    / (mc.cps[i] * mc.k[i]);
                let pr4 = f64::midpoint(
                    spyres_math::pow2(grid.hp_face[i]),
                    spyres_math::pow2(grid.hp_face[i - 1]),
                );
                self.dampr[i] = pr * pr2 * grid.et[i] / pr4;
                let tr1 = -self.dampr[i] / pr4;
                ddr_dr_out = tr1 * (grid.hp_face[i] * hp_dr_out[i]);
                ddr_dr_00 = tr1
                    * (grid.hp_face[i] * hp_dr_00[i]
                        + grid.hp_face[i - 1] * hp_dr_out[i - 1]);
                ddr_dr_in = tr1
                    * (grid.hp_face[i] * hp_dr_in[i]
                        + grid.hp_face[i - 1] * hp_dr_00[i - 1]);
                ddr_dr_in2 = tr1 * (grid.hp_face[i - 1] * hp_dr_in[i - 1]);
                ddr_dt_out = tr1 * (grid.hp_face[i] * hp_dt_out[i]);
                ddr_dt_00 = tr1
                    * (grid.hp_face[i] * hp_dt_00[i]
                        + grid.hp_face[i - 1] * hp_dt_out[i - 1]);
                ddr_dt_in = tr1 * (grid.hp_face[i - 1] * hp_dt_00[i - 1]);
                ddr_dw_00 = pr * pr2 / pr4;

                let tr2 = pr * grid.et[i] / pr4;
                let cpk = mc.cps[i] * mc.k[i];
                ddr_dr_00 += tr2
                    * spyres_math::pow3(grid.t[i])
                    * (2.0 * grid.vol[i] * mc.dvr[i]
                        - grid.vol[i]
                            * grid.vol[i]
                            * (1.0 / mc.cps[i] * mc.dcp_dr_00[i]
                                + 1.0 / mc.k[i] * mc.dk_dv_00[i] * mc.dvr[i]))
                    / cpk;
                ddr_dr_in += tr2
                    * spyres_math::pow3(grid.t[i])
                    * (2.0 * grid.vol[i] * mc.dvrm[i]
                        - grid.vol[i]
                            * grid.vol[i]
                            * (1.0 / mc.cps[i] * mc.dcp_dr_in[i]
                                + 1.0 / mc.k[i] * mc.dk_dv_00[i] * mc.dvrm[i]))
                    / cpk;
                ddr_dt_00 += tr2
                    * spyres_math::pow2(grid.vol[i])
                    * (3.0 * spyres_math::pow2(grid.t[i])
                        - spyres_math::pow3(grid.t[i])
                            * (1.0 / mc.cps[i] * mc.dcp_dt_00[i]
                                + 1.0 / mc.k[i] * mc.dk_dt_00[i]))
                    / cpk;
            }

            self.dc_dr_00[i] = dsrc_dr_00 - dd_dr_00 - ddr_dr_00;
            self.dc_dr_out[i] = dsrc_dr_out - dd_dr_out - ddr_dr_out;
            self.dc_dr_in[i] = dsrc_dr_in - dd_dr_in - ddr_dr_in;
            self.dc_dr_in2[i] = dsrc_dr_in2 - dd_dr_in2 - ddr_dr_in2;
            self.dc_dt_in[i] = dsrc_dt_in - dd_dt_in - ddr_dt_in;
            self.dc_dt_00[i] = dsrc_dt_00 - dd_dt_00 - ddr_dt_00;
            self.dc_dt_out[i] = dsrc_dt_out - dd_dt_out - ddr_dt_out;
            self.dc_dw_00[i] = dsrc_dw_00 - dd_dw_00 - ddr_dw_00;
        }

        for i in dc.ibotom..nzn {
            if alfa == 0.0 {
                continue;
            }
            let pom = 4.0
                * PI
                * (grid.r[i] * grid.r[i])
                * (grid.t[i] / grid.vol[i] + grid.t[i + 1] / grid.vol[i + 1])
                * 0.5
                * (dc.alfac / dc.alfas);
            let pom3 = f64::midpoint(grid.et[i].sqrt(), grid.et[i + 1].sqrt());
            self.lc[i] = pom * pii[i] * pom3;
            if grid.et[i] != 0.0 {
                self.dlcz0[i] = pom * pii[i] * 0.25 / grid.et[i].sqrt();
            }
            if grid.et[i + 1] != 0.0 {
                self.dlczp[i] = pom * pii[i] * 0.25 / grid.et[i + 1].sqrt();
            }
            let pom2 = 4.0
                * PI
                * (grid.r[i] * grid.r[i])
                * pii[i]
                * 0.5
                * (dc.alfac / dc.alfas)
                * pom3;
            let pom_w = pom * pom3;
            self.dlcx0[i] = pom_w * dpii_dr_00[i]
                + 2.0 * self.lc[i] / grid.r[i]
                - pom2
                    * (grid.t[i] / (grid.vol[i] * grid.vol[i]) * mc.dvr[i]
                        + grid.t[i + 1] / (grid.vol[i + 1] * grid.vol[i + 1])
                            * mc.dvrm[i + 1]);
            self.dlcxm[i] = pom_w * dpii_dr_in[i]
                - pom2 * grid.t[i] / (grid.vol[i] * grid.vol[i]) * mc.dvrm[i];
            self.dlcxp[i] = pom_w * dpii_dr_out[i]
                - pom2 * grid.t[i + 1] / (grid.vol[i + 1] * grid.vol[i + 1])
                    * mc.dvr[i + 1];
            self.dlcy0[i] = pom_w * dpii_dt_00[i] + pom2 / grid.vol[i];
            self.dlcyp[i] = pom_w * dpii_dt_out[i] + pom2 / grid.vol[i + 1];

            if i == dc.ibotom {
                self.dlcz0[i] = 0.0;
            }
            if i == nzn - 1 {
                self.dlczp[i] = 0.0;
            }
            if negflu == 0 && pii[i] < 0.0 {
                (
                    self.lc[i],
                    self.dlcx0[i],
                    self.dlcxm[i],
                    self.dlcxp[i],
                    self.dlcy0[i],
                    self.dlcyp[i],
                    self.dlcz0[i],
                    self.dlczp[i],
                ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            } else if negflu == 1 && pii[i] < 0.0 && iter_ii > 300 {
                self.dlcz0[i] = 0.0;
                self.dlczp[i] = 0.0;
            }

            if alfat != 0.0 && alfa != 0.0 {
                let pt = -(2.0 / 3.0)
                    * alfa
                    * alfat
                    * spyres_math::pow2(
                        4.0 * PI * spyres_math::pow2(grid.r[i]),
                    );
                let pt2 = grid.hp_face[i]
                    * 0.5
                    * (1.0 / spyres_math::pow2(grid.vol[i])
                        + 1.0 / spyres_math::pow2(grid.vol[i + 1]));
                let pt3 = (spyres_math::libm_pow(grid.et[i + 1], 1.5)
                    - spyres_math::libm_pow(grid.et[i], 1.5))
                    / grid.dm_bar[i];
                self.lt[i] = pt * pt2 * pt3;
                self.dltx0[i] = 4.0 * self.lt[i] / grid.r[i]
                    + self.lt[i] / pt2
                        * grid.hp_face[i]
                        * (-(1.0 / spyres_math::pow3(grid.vol[i]) * mc.dvr[i])
                            - 1.0 / spyres_math::pow3(grid.vol[i + 1])
                                * mc.dvrm[i + 1])
                    + self.lt[i] / grid.hp_face[i] * hp_dr_00[i];
                self.dltxm[i] = self.lt[i] / pt2
                    * grid.hp_face[i]
                    * (-(1.0 / spyres_math::pow3(grid.vol[i]) * mc.dvrm[i]))
                    + self.lt[i] / grid.hp_face[i] * hp_dr_in[i];
                self.dltxp[i] = self.lt[i] / pt2
                    * grid.hp_face[i]
                    * (-(1.0 / spyres_math::pow3(grid.vol[i + 1])
                        * mc.dvr[i + 1]))
                    + self.lt[i] / grid.hp_face[i] * hp_dr_out[i];
                self.dlty0[i] = self.lt[i] / grid.hp_face[i] * hp_dt_00[i];
                self.dltyp[i] = self.lt[i] / grid.hp_face[i] * hp_dt_out[i];
                self.dltz0[i] =
                    -pt * pt2 * 1.5 * grid.et[i].sqrt() / grid.dm_bar[i];
                self.dltzp[i] =
                    pt * pt2 * 1.5 * grid.et[i + 1].sqrt() / grid.dm_bar[i];
            }
        }

        for i in (dc.ibotom + 1)..nzn {
            if alfap != 0.0 {
                self.pturb[i] = alfap * grid.et[i] / grid.vol[i];
                self.dptrb_dw_00[i] = alfap / grid.vol[i];
                let tem1 = -alfap * grid.et[i] / (grid.vol[i] * grid.vol[i]);
                self.dptrb_dr_00[i] = tem1 * mc.dvr[i];
                self.dptrb_dr_in[i] = tem1 * mc.dvrm[i];
            }
        }
        Ok(())
    }
}

fn continuation_step(aalfa_x: f64, ic: usize) -> Result<f64, EnvelopeError> {
    match ic {
        #[allow(clippy::cast_precision_loss)]
        1..=20 => Ok(aalfa_x * (ic as f64) / 20.0),
        21..=100 => Ok(f64::from_bits(0x7FF4_0000_0000_0000)),
        _ => Err(EnvelopeError::ConvergenceFailure(format!(
            "RELAX_ENV: continuation index {ic} is past AAP/AAT(100)"
        ))),
    }
}

/// Relaxes the static `RSP` envelope via damped $3N \times 3N$ banded Newton
/// iteration (`RELAX_ENV` in `star/private/rsp_relax_env.f90:127-1333`).
#[allow(clippy::too_many_lines, clippy::float_cmp, clippy::similar_names)]
fn relax_env(
    params: &RspParams,
    micro: &RspMicro,
    dc: &DerivedConsts,
    rng: &mut MesaRanmar,
    grid: &mut EnvelopeGrid,
    scalars: &mut BuildScalars,
) -> Result<(), EnvelopeError> {
    let nzn = grid.nzn;
    let l0 = params.lum * dc.sunl;
    let th0 = params.t_anchor;
    let te = params.teff;
    let nzt = params.nz_outer;
    let efl02 = dc.efl0 * dc.efl0;
    let fsub = params.dq_1_factor;
    let mstar = grid.m[nzn];
    let psurf = if params.use_prad_for_psurf {
        let t_0 = spyres_math::pow(0.5_f64, 0.25) * te;
        CRAD * spyres_math::pow4(t_0) / 3.0
    } else {
        0.0
    };

    let n_anchor = nzn - nzt + 1;
    let summ: f64 = (1..=n_anchor).map(|i| grid.dm[i]).sum();

    let aalfa = dc.alfa;
    let alfa = dc.alfa;
    let aalfap = dc.alfap;
    let aalfat = dc.alfat;
    let mut alfap = 0.0_f64;
    let mut alfat = 0.0_f64;
    let (mut icap, mut icat) = (1_usize, 1_usize);
    let (mut ndivap, mut ndivat) = (20_usize, 20_usize);
    let mut negflu = 0_i32;
    let mut ending = false;

    let precr = 1.0e-10_f64;
    let dxh = 0.01_f64;
    let prec1 = params.relax_dm_tolerance;
    let max_dmn_cnt = params.relax_max_tries;
    let mut dmn_cnt = 0_usize;
    let mut ddt = -grid.dm[nzn] / 1000.0;
    let mut dmnl = 0.0_f64;
    let mut tnl = 0.0_f64;
    let mut iop = 0_usize;

    let mut mc = ZoneMicro::new(nzn);
    let mut tb = RelaxTurbPartials::new(nzn);
    let n_eq = 3 * nzn;
    let ldab = 16_usize;
    let mut hd = vec![[0.0_f64; 12]; n_eq + 2];
    let mut hr = vec![0.0_f64; n_eq + 1];
    let mut ab = vec![0.0_f64; ldab * n_eq];
    let mut ipiv = vec![0_usize; n_eq];

    loop {
        if iop > 0 {
            let mut dmn = grid.dm[nzn - 1];
            let tt = grid.t[n_anchor] - th0;
            if iop > 1 {
                ddt = tt * (dmn - dmnl) / (tt - tnl);
                if (ddt / dmn).abs() > 0.1 {
                    ddt = 0.1 * dmn * (ddt / ddt.abs());
                }

                let mut advanced_stage = false;
                if params.relax_alfap_before_alfat {
                    if (ddt / dmn).abs() < prec1 && alfap != aalfap {
                        alfap = continuation_step(aalfap, icap)?;
                        icap += 1;
                        ddt = -grid.dm[nzn] / 100_000.0;
                        advanced_stage = true;
                    } else {
                        if (ddt / dmn).abs() < prec1
                            && icap == 21
                            && ndivap == 20
                        {
                            dmn_cnt = 0;
                            ndivap = 0;
                        }
                        if (ddt / dmn).abs() < prec1 && alfat != aalfat {
                            alfat = continuation_step(aalfat, icat)?;
                            icat += 1;
                            ddt = -grid.dm[nzn] / 100_000.0;
                            advanced_stage = true;
                        } else if (ddt / dmn).abs() < prec1
                            && icat == 21
                            && ndivat == 20
                        {
                            dmn_cnt = 0;
                            ndivat = 0;
                        }
                    }
                } else if (ddt / dmn).abs() < prec1 && alfat != aalfat {
                    alfat = continuation_step(aalfat, icat)?;
                    icat += 1;
                    ddt = -grid.dm[nzn] / 100_000.0;
                    advanced_stage = true;
                } else {
                    if (ddt / dmn).abs() < prec1 && icat == 21 && ndivat == 20 {
                        dmn_cnt = 0;
                        ndivat = 0;
                    }
                    if (ddt / dmn).abs() < prec1 && alfap != aalfap {
                        alfap = continuation_step(aalfap, icap)?;
                        icap += 1;
                        ddt = -grid.dm[nzn] / 100_000.0;
                        advanced_stage = true;
                    } else if (ddt / dmn).abs() < prec1
                        && icap == 21
                        && ndivap == 20
                    {
                        dmn_cnt = 0;
                        ndivap = 0;
                    }
                }

                if !advanced_stage && (ddt / dmn).abs() < prec1 {
                    if negflu >= 1 {
                        if negflu == 2 {
                            ending = true;
                        } else {
                            ddt = -grid.dm[nzn] / 100_000.0;
                            negflu = 2;
                            advanced_stage = true;
                        }
                    } else {
                        ddt = -grid.dm[nzn] / 100_000.0;
                        negflu = 1;
                        advanced_stage = true;
                    }
                }

                if !ending
                    && !advanced_stage
                    && dmn_cnt >= max_dmn_cnt
                    && aalfa == alfa
                {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "RELAX_ENV exceeded max tries ({max_dmn_cnt}) for \
                         outer dm"
                    )));
                }
            }

            if !ending {
                tnl = tt;
                dmnl = dmn;
                dmn_cnt += 1;
                if params.relax_adjust_inner_mass_distribution {
                    dmn -= ddt;
                    let aone = dmn;
                    let mut haha = 1.01_f64;
                    let mut converged_h = false;
                    for _ in 1..=100 {
                        let arg = 1.0 - (summ / aone) * (1.0 - haha);
                        #[allow(clippy::cast_precision_loss)]
                        let pom = (1.0 / (n_anchor as f64))
                            * spyres_math::libm_log10(arg);
                        let next_h = spyres_math::libm_pow(10.0, pom);
                        if (haha - next_h).abs() < 1.0e-10 {
                            haha = next_h;
                            converged_h = true;
                            break;
                        }
                        haha = next_h;
                    }
                    if !converged_h {
                        return Err(EnvelopeError::ConvergenceFailure(
                            "RELAX_ENV failed to converge HAHA".to_owned(),
                        ));
                    }
                    for i in (1..=nzn).rev() {
                        if i == nzn {
                            grid.m[i] = mstar;
                            grid.dm[i] = dmn * fsub;
                            grid.dm_bar[i] = 0.5 * grid.dm[i];
                        } else {
                            if i >= n_anchor {
                                grid.dm[i] = dmn;
                            } else {
                                #[allow(
                                    clippy::cast_possible_truncation,
                                    clippy::cast_possible_wrap
                                )]
                                let exp = (n_anchor - i) as i32;
                                grid.dm[i] =
                                    aone * spyres_math::powi(haha, exp);
                            }
                            grid.dm_bar[i] =
                                f64::midpoint(grid.dm[i], grid.dm[i + 1]);
                            grid.m[i] = grid.m[i + 1] - grid.dm[i + 1];
                        }
                    }
                }
            }
        }

        let mut inner_converged = false;
        for iter_ii in 1..=8000 {
            for i in 2..=nzn {
                let t1 = dc.p43 / grid.dm[i];
                grid.vol[i] = t1
                    * (spyres_math::pow3(grid.r[i])
                        - spyres_math::pow3(grid.r[i - 1]));
                mc.dvrm[i] = -3.0 * t1 * spyres_math::pow2(grid.r[i - 1]);
                mc.dvr[i] = 3.0 * t1 * spyres_math::pow2(grid.r[i]);
                if i == nzn {
                    grid.t[nzn] = spyres_math::libm_pow(
                        0.5 * l0
                            / (4.0
                                * PI
                                * dc.sig
                                * spyres_math::pow2(grid.r[nzn])),
                        0.25,
                    );
                }
                let out = eval_total_eos_kap(micro, grid.t[i], grid.vol[i])?;
                mc.store(i, &out);
                if !mc.dqq_dt_00[i].is_finite() {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "RELAX_ENV: bad dQQ_dT_00({i}) = {}",
                        mc.dqq_dt_00[i]
                    )));
                }
                mc.update_radial_chain(i);
            }

            mc.p[1] = mc.p[2]
                + dc.g * grid.m[1] * grid.dm_bar[1]
                    / (dc.p4 * spyres_math::powi_f90(grid.r[1], 4));
            let (vol1, _) = eop(micro, grid.t[1], mc.p[1])?;
            grid.vol[1] = vol1;
            scalars.r_center = spyres_math::pow(
                spyres_math::pow3(grid.r[1])
                    - 3.0 * grid.vol[1] * grid.dm[1] / dc.p4,
                1.0 / 3.0,
            );
            let t1_1 = dc.p43 / grid.dm[1];
            mc.dvrm[1] = -3.0 * t1_1 * spyres_math::pow2(scalars.r_center);
            mc.dvr[1] = 3.0 * t1_1 * spyres_math::pow2(grid.r[1]);
            let out1 = eval_total_eos_kap(micro, grid.t[1], grid.vol[1])?;
            mc.store(1, &out1);
            mc.update_radial_chain(1);

            tb.evaluate(
                dc, alfa, alfap, alfat, efl02, grid, &mc, negflu, iter_ii,
            )?;
            if let Some(i) = (1..=nzn).find(|&i| !tb.lt[i].is_finite()) {
                return Err(EnvelopeError::ConvergenceFailure(format!(
                    "RELAX_ENV: bad Lt({i}) = {}",
                    tb.lt[i]
                )));
            }

            for row in hd.iter_mut().take(n_eq + 1) {
                row.fill(0.0);
            }
            hr.fill(0.0);

            for i in 1..=nzn {
                let iw = 1 + 3 * (i - 1);
                let ic = 2 + 3 * (i - 1);
                let ir = 3 + 3 * (i - 1);
                let (lr_i, dlt, dltp, dlrm, dlr, dlrp) = if i < nzn {
                    let w_00 = spyres_math::powi_f90(grid.t[i], 4);
                    let w_out = spyres_math::powi_f90(grid.t[i + 1], 4);
                    let bw = spyres_math::libm_log(w_out / w_00);
                    let bk = spyres_math::libm_log(mc.k[i + 1] / mc.k[i]);
                    let t1 = -dc.cl * spyres_math::powi_f90(grid.r[i], 4)
                        / grid.dm_bar[i];
                    let t2 = (w_out / mc.k[i + 1] - w_00 / mc.k[i])
                        / (1.0 - bk / bw);
                    let lr_val = t1 * t2;
                    let t3 = t1 / (bw - bk);
                    let dlk = (t3 / mc.k[i]) * (w_00 * bw / mc.k[i] - t2);
                    let dlkp =
                        -(t3 / mc.k[i + 1]) * (w_out * bw / mc.k[i + 1] - t2);
                    (
                        lr_val,
                        -4.0 * (t3 / grid.t[i])
                            * (w_00 * bw / mc.k[i] - t2 * bk / bw)
                            + dlk * mc.dk_dt_00[i],
                        4.0 * (t3 / grid.t[i + 1])
                            * (w_out * bw / mc.k[i + 1] - t2 * bk / bw)
                            + dlkp * mc.dk_dt_00[i + 1],
                        dlk * mc.dk_dv_00[i] * mc.dvrm[i],
                        4.0 * t1 * t2 / grid.r[i]
                            + dlk * mc.dk_dv_00[i] * mc.dvr[i]
                            + dlkp * mc.dk_dv_00[i + 1] * mc.dvrm[i + 1],
                        dlkp * mc.dk_dv_00[i + 1] * mc.dvr[i + 1],
                    )
                } else {
                    (
                        l0,
                        4.0 * l0 / grid.t[i],
                        0.0,
                        0.0,
                        2.0 * l0 / grid.r[i],
                        0.0,
                    )
                };
                hr[iw] = -(lr_i / l0 + tb.lc[i] / l0 + tb.lt[i] / l0 - 1.0);
                if !hr[iw].is_finite() {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "RELAX_ENV: bad energy residual HR({iw}) at I={i}"
                    )));
                }
                hd[iw][6] = (dlt + tb.dlcy0[i] + tb.dlty0[i]) / l0;
                hd[iw][9] = (dltp + tb.dlcyp[i] + tb.dltyp[i]) / l0;
                hd[iw][5] = (dlrm + tb.dlcxm[i] + tb.dltxm[i]) / l0;
                hd[iw][8] = (dlr + tb.dlcx0[i] + tb.dltx0[i]) / l0;
                hd[iw][11] = (dlrp + tb.dlcxp[i] + tb.dltxp[i]) / l0;
                hd[iw][7] = (tb.dlcz0[i] + tb.dltz0[i]) / l0;
                hd[iw][10] = (tb.dlczp[i] + tb.dltzp[i]) / l0;

                let t1_m =
                    -dc.p4 * spyres_math::pow2(grid.r[i]) / grid.dm_bar[i];
                hr[ir] = if i == nzn {
                    -t1_m * (psurf - mc.p[i] - tb.pturb[i])
                        + dc.g * grid.m[i] / spyres_math::pow2(grid.r[i])
                } else {
                    -t1_m
                        * (mc.p[i + 1] - mc.p[i] + tb.pturb[i + 1]
                            - tb.pturb[i])
                        + dc.g * grid.m[i] / spyres_math::pow2(grid.r[i])
                };
                hd[ir][3] = t1_m * (-mc.dp_dr_in[i] - tb.dptrb_dr_in[i]);
                hd[ir][4] = t1_m * (-mc.dp_dt_00[i]);
                hd[ir][5] = t1_m * (-tb.dptrb_dw_00[i]);
                hd[ir][8] = t1_m * tb.dptrb_dw_00[i + 1];
                if i < nzn {
                    hd[ir][6] = t1_m
                        * (mc.dp_dr_in[i + 1] - mc.dp_dr_00[i]
                            + tb.dptrb_dr_in[i + 1]
                            - tb.dptrb_dr_00[i])
                        + 4.0 * dc.g * grid.m[i] / spyres_math::pow3(grid.r[i]);
                    hd[ir][7] = t1_m * mc.dp_dt_00[i + 1];
                    hd[ir][9] =
                        t1_m * (mc.dp_dr_00[i + 1] + tb.dptrb_dr_00[i + 1]);
                } else {
                    hd[ir][6] = t1_m * (-mc.dp_dr_00[i])
                        + 4.0 * dc.g * grid.m[i] / spyres_math::pow3(grid.r[i]);
                }

                if i <= dc.ibotom || i == nzn || alfa == 0.0 {
                    hd[ic][6] = 1.0;
                    hr[ic] = 0.0;
                } else {
                    let t1_c = -1.0 / grid.dm[i];
                    hr[ic] = -(t1_c * (tb.lt[i] - tb.lt[i - 1]) + tb.source[i]
                        - tb.damp[i]
                        - tb.dampr[i]);
                    if !hr[ic].is_finite() {
                        return Err(EnvelopeError::ConvergenceFailure(format!(
                            "RELAX_ENV: bad convective residual HR({ic}) at I={i}"
                        )));
                    }
                    hd[ic][3] = t1_c * (-tb.dltz0[i - 1]);
                    hd[ic][6] =
                        tb.dc_dw_00[i] + t1_c * (tb.dltz0[i] - tb.dltzp[i - 1]);
                    hd[ic][9] = t1_c * tb.dltzp[i];
                    hd[ic][1] = tb.dc_dr_in2[i] + t1_c * (-tb.dltxm[i - 1]);
                    hd[ic][4] =
                        tb.dc_dr_in[i] + t1_c * (tb.dltxm[i] - tb.dltx0[i - 1]);
                    hd[ic][7] =
                        tb.dc_dr_00[i] + t1_c * (tb.dltx0[i] - tb.dltxp[i - 1]);
                    hd[ic][10] = tb.dc_dr_out[i] + t1_c * tb.dltxp[i];
                    hd[ic][2] = tb.dc_dt_in[i] + t1_c * (-tb.dlty0[i - 1]);
                    hd[ic][5] =
                        tb.dc_dt_00[i] + t1_c * (tb.dlty0[i] - tb.dltyp[i - 1]);
                    hd[ic][8] = tb.dc_dt_out[i] + t1_c * tb.dltyp[i];
                }

                if i == nzn {
                    hd[iw].fill(0.0);
                    hd[iw][6] = 1.0;
                    hr[iw] = 0.0;
                    hd[ir][4] = 0.0;
                    hd[ic][5] = 0.0;
                }
                if i == nzn - 1 {
                    hd[iw][9] = 0.0;
                    hd[ir][7] = 0.0;
                    hd[ic][8] = 0.0;
                }
            }

            if ending {
                return Ok(());
            }

            ab.fill(0.0);
            for (row, hd_row) in hd.iter().enumerate().take(n_eq + 1).skip(1) {
                let col_lo = row.saturating_sub(5).max(1);
                let col_hi = (row + 5).min(n_eq);
                for col in col_lo..=col_hi {
                    let band_row = (10 + row) - col;
                    let hd_idx = (6 + col) - row;
                    ab[band_row * n_eq + (col - 1)] = hd_row[hd_idx];
                }
            }
            let rhs = &mut hr[1..=n_eq];
            dgbtrf(n_eq, 5, 5, &mut ab, ldab, &mut ipiv).map_err(|e| {
                EnvelopeError::ConvergenceFailure(format!(
                    "RELAX_ENV dgbtrf failed at iter {iter_ii}: {e}"
                ))
            })?;
            dgbtrs(n_eq, 5, 5, &ab, ldab, &ipiv, rhs).map_err(|e| {
                EnvelopeError::ConvergenceFailure(format!(
                    "RELAX_ENV dgbtrs failed at iter {iter_ii}: {e}"
                ))
            })?;

            let mut ezh = 1.0_f64;
            let mut xxc = 0.0_f64;
            for i in 2..=nzn {
                let ir = 3 + 3 * (i - 1) - 1;
                let ic = ir - 1;
                let iw = ir - 2;
                if grid.et[i] > 1.0e-20 * efl02 {
                    xxc = (rhs[ic] / grid.et[i]).abs();
                }
                let xxr = ((rhs[ir - 3] - rhs[ir])
                    / (grid.r[i] - grid.r[i - 1]))
                    / dxh;
                let xxt = (rhs[iw] / grid.t[i]).abs() / dxh;
                ezh = 1.0
                    / spyres_math::f_max_mesa(
                        spyres_math::f_max_mesa(xxr, 1.0 / ezh),
                        spyres_math::f_max_mesa(xxt, xxc),
                    );
            }

            let (mut dxxr, mut dxxt, mut dxxc) = (0.0_f64, 0.0_f64, 0.0_f64);
            for i in 1..=nzn {
                let iw = 3 * (i - 1);
                let ic = iw + 1;
                let ir = iw + 2;
                grid.t[i] += ezh * rhs[iw] / 2.0;
                grid.r[i] += ezh * rhs[ir] / 2.0;
                grid.et[i] += ezh * rhs[ic] / 2.0;
                if grid.et[i] <= 0.0 {
                    grid.et[i] = efl02 * 1.0e-4 * rng.next_f64()?;
                }
                dxxr =
                    spyres_math::f_max_mesa(dxxr, (rhs[ir] / grid.r[i]).abs());
                dxxt =
                    spyres_math::f_max_mesa(dxxt, (rhs[iw] / grid.t[i]).abs());
                if grid.et[i] > 1.0e-20 * efl02 {
                    dxxc = spyres_math::f_max_mesa(
                        dxxc,
                        (rhs[ic] / grid.et[i]).abs(),
                    );
                }
            }

            if dxxc.abs() < precr && dxxr.abs() < precr && dxxt.abs() < precr {
                iop += 1;
                inner_converged = true;
                break;
            }
        }

        if !inner_converged {
            return Err(EnvelopeError::ConvergenceFailure(
                "RELAX_ENV failed to converge inner Newton loop in 8000 \
                 iterations"
                    .to_owned(),
            ));
        }
    }
}

/// Normalizes `dq[0..nz]` and fills `q[0..nz]` (surface-to-center enclosed
/// mass fraction), matching `star_utils.f90:712-752`.
fn set_dq_q_and_m(
    dq: &mut [f64],
    q: &mut [f64],
    m: &mut [f64],
    dm: &mut [f64],
    m_center: f64,
    xmstar: f64,
) -> Result<(), EnvelopeError> {
    let nz = dq.len();
    let sum_dq: f64 = dq.iter().sum();
    if !(sum_dq > 0.0 && sum_dq.is_finite()) {
        return Err(EnvelopeError::InvalidInput(format!(
            "bad sum(dq) = {sum_dq}"
        )));
    }
    for d in dq.iter_mut() {
        *d /= sum_dq;
    }
    q[0] = 1.0;
    for k in 1..nz {
        q[k] = q[k - 1] - dq[k - 1];
    }
    for k in 0..nz {
        m[k] = m_center + q[k] * xmstar;
        dm[k] = dq[k] * xmstar;
    }
    Ok(())
}

/// Fills `dm_bar[0..nz]` using MESA's `RSP` convention
/// (`star/private/star_utils.f90:651-666`).
fn set_dm_bar_rsp(dm: &[f64], dm_bar: &mut [f64]) {
    let nz = dm.len();
    for k in 1..nz - 1 {
        dm_bar[k] = f64::midpoint(dm[k - 1], dm[k]);
    }
    dm_bar[0] = 0.5 * dm[0];
    dm_bar[nz - 1] = f64::midpoint(dm[nz - 2], dm[nz - 1]);
}

/// Runs `cleanup_for_LINA` (`star/private/rsp_def.f90:719-782`) +
/// `copy_results` (`:778-861`) rounding on `grid`, returning rounded
/// `r_center` and `m_center`.
#[allow(clippy::many_single_char_names)]
fn cleanup_grid(
    dc: &DerivedConsts,
    scalars: &mut BuildScalars,
    grid: &mut EnvelopeGrid,
) -> Result<(), EnvelopeError> {
    let nzn = grid.nzn;
    if nzn < 2 {
        return Err(EnvelopeError::InvalidInput(format!(
            "cleanup_for_LINA requires nzn >= 2, got {nzn}"
        )));
    }
    let mut dq = vec![0.0_f64; nzn];
    let mut q = vec![0.0_f64; nzn];
    let mut m = vec![0.0_f64; nzn];
    let mut dm = vec![0.0_f64; nzn];
    let mut dm_bar = vec![0.0_f64; nzn];
    let mut r = vec![0.0_f64; nzn];
    let mut t = vec![0.0_f64; nzn];
    let mut et = vec![0.0_f64; nzn];
    let mut rho = vec![0.0_f64; nzn];

    for i in 1..=nzn {
        let k = nzn - i;
        m[k] = grid.m[i];
        dq[k] = spyres_math::f_div_mesa(grid.dm[i], scalars.xmstar);
        r[k] = grid.r[i];
        t[k] = grid.t[i];
        let w = spyres_math::f_sqrt_mesa(grid.et[i]);
        et[k] = spyres_math::f_mul_mesa(w, w);
    }
    dq[nzn - 1] = spyres_math::f_div_mesa(
        spyres_math::f_sub_mesa(m[nzn - 1], scalars.m_center),
        scalars.xmstar,
    );
    set_dq_q_and_m(
        &mut dq,
        &mut q,
        &mut m,
        &mut dm,
        scalars.m_center,
        scalars.xmstar,
    )?;
    set_dm_bar_rsp(&dm, &mut dm_bar);

    for i in 1..=nzn {
        let k = nzn - i;
        let w = spyres_math::f_sqrt_mesa(et[k]);
        et[k] = spyres_math::f_mul_mesa(w, w);
        r[k] = spyres_math::exp(spyres_math::log(r[k]));
        t[k] = spyres_math::exp(spyres_math::log(t[k]));
    }
    for i in 1..=nzn {
        let k = nzn - i;
        let vol = if i == 1 {
            dc.p43 / dm[k]
                * (spyres_math::pow3(r[k])
                    - spyres_math::pow3(scalars.r_center))
        } else {
            vol_shell_qp(dc.p43 / dm[k], r[k], r[k + 1])
        };
        rho[k] = spyres_math::exp(spyres_math::log(1.0 / vol));
        let vol_rev = 1.0 / rho[k];
        if i == 1 {
            scalars.r_center = spyres_math::pow(
                spyres_math::pow3(r[k]) - vol_rev * dm[k] / dc.p43,
                1.0 / 3.0,
            );
        }
    }
    scalars.m_center = scalars.mstar - scalars.xmstar;

    for i in 1..=nzn {
        let k = nzn - i;
        grid.m[i] = m[k];
        grid.dm[i] = dm[k];
        grid.dm_bar[i] = dm_bar[k];
        grid.r[i] = r[k];
        grid.vol[i] = 1.0 / rho[k];
        grid.t[i] = t[k];
        grid.et[i] = et[k];
    }
    Ok(())
}

/// Converts a finalized `EnvelopeGrid` into MESA's 0-based surface-to-center
/// [`EnvelopeModel`] following `finish_build_rsp_model` + `set_star_vars_rsp` +
/// `init_hyd::eval_vars` (`star/private/rsp_def.f90:440-586`,
/// `star/private/rsp.f90:154-201`).
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn finalize_envelope(
    params: &RspParams,
    micro: &RspMicro,
    dc: &DerivedConsts,
    scalars: &mut BuildScalars,
    rng: MesaRanmar,
    grid: &EnvelopeGrid,
) -> Result<EnvelopeModel, EnvelopeError> {
    let nz = grid.nzn;
    let mut m = vec![0.0_f64; nz];
    let mut dm = vec![0.0_f64; nz];
    let mut dm_bar = vec![0.0_f64; nz];
    let mut dq = vec![0.0_f64; nz];
    let mut q = vec![0.0_f64; nz];
    let mut r = vec![0.0_f64; nz];
    let mut rmid = vec![0.0_f64; nz];
    let mut t = vec![0.0_f64; nz];
    let mut rho = vec![0.0_f64; nz];
    let mut vol = vec![0.0_f64; nz];
    let mut et = vec![0.0_f64; nz];
    let mut lr = vec![0.0_f64; nz];
    let mut lc = vec![0.0_f64; nz];
    let mut l = vec![0.0_f64; nz];
    let mut fr = vec![0.0_f64; nz];
    let mut hp_face = vec![0.0_f64; nz];
    let mut y_face = vec![0.0_f64; nz];

    // `finish_build_rsp_model` (`rsp_def.f90:490-515`, `rsp.f90:165-190`).
    for i in 1..=nz {
        let k = nz - i;
        m[k] = grid.m[i];
        dm[k] = grid.dm[i];
        dm_bar[k] = grid.dm_bar[i];
        r[k] = grid.r[i];
        t[k] = grid.t[i];
        let w = spyres_math::f_sqrt_mesa(grid.et[i]);
        et[k] = spyres_math::f_mul_mesa(w, w);
        lr[k] = grid.lr[i];
        lc[k] = grid.lc[i];
        l[k] = grid.lr[i] + grid.lc[i];
        fr[k] = grid.lr[i] / (4.0 * PI * spyres_math::pow2(r[k]));
        hp_face[k] = grid.hp_face[i];
        y_face[k] = grid.y_face[i];
        if spyres_utils::is_bad(l[k]) {
            return Err(EnvelopeError::InvalidInput(format!(
                "bad L at k={k}: {}",
                l[k]
            )));
        }
        if spyres_utils::is_bad(grid.vol[i]) || grid.vol[i] <= 0.0 {
            return Err(EnvelopeError::InvalidInput(format!(
                "bad Vol at k={k}: {}",
                grid.vol[i]
            )));
        }
        dq[k] = spyres_math::f_div_mesa(dm[k], scalars.xmstar);
    }
    dq[nz - 1] = spyres_math::f_div_mesa(
        spyres_math::f_sub_mesa(m[nz - 1], scalars.m_center),
        scalars.xmstar,
    );
    set_dq_q_and_m(
        &mut dq,
        &mut q,
        &mut m,
        &mut dm,
        scalars.m_center,
        scalars.xmstar,
    )?;

    // `set_star_vars_rsp` (`rsp_def.f90:520-586`).
    let sum_dm = dm.iter().copied().fold(0.0_f64, spyres_math::f_add_mesa);
    for k in 0..nz {
        dq[k] = spyres_math::f_div_mesa(dm[k], sum_dm);
    }
    scalars.xmstar = sum_dm;
    set_dq_q_and_m(
        &mut dq,
        &mut q,
        &mut m,
        &mut dm,
        scalars.m_center,
        scalars.xmstar,
    )?;
    m[0] = scalars.mstar;
    for k in 1..nz {
        dm[k - 1] = dq[k - 1] * scalars.xmstar;
        m[k] = m[k - 1] - dm[k - 1];
    }
    dm[nz - 1] = m[nz - 1] - scalars.m_center;
    set_dm_bar_rsp(&dm, &mut dm_bar);

    for k in 0..nz {
        let r_in = if k + 1 == nz {
            scalars.r_center
        } else {
            r[k + 1]
        };
        let vol_s = dc.p43 / dm[k]
            * (spyres_math::pow3(r[k]) - spyres_math::pow3(r_in));
        rmid[k] = f64::midpoint(r[k], r_in);
        if spyres_utils::is_bad(vol_s) {
            return Err(EnvelopeError::InvalidInput(format!(
                "set_star_vars: bad Vol({k}) = {vol_s}"
            )));
        }
        rho[k] = spyres_math::exp(spyres_math::log(1.0 / vol_s));
        vol[k] = 1.0 / rho[k];
        t[k] = spyres_math::exp(spyres_math::log(t[k]));
        r[k] = spyres_math::exp(spyres_math::log(r[k]));
    }

    // `init_hyd::eval_vars`: 106-bit shell volumes + combined EOS/opacity.
    let mut p = vec![0.0_f64; nz];
    let mut pgas = vec![0.0_f64; nz];
    let mut prad = vec![0.0_f64; nz];
    let mut e = vec![0.0_f64; nz];
    let mut egas = vec![0.0_f64; nz];
    let mut erad = vec![0.0_f64; nz];
    let mut op = vec![0.0_f64; nz];
    let mut cp = vec![0.0_f64; nz];
    let mut qq = vec![0.0_f64; nz];
    let mut csnd = vec![0.0_f64; nz];
    for i in 1..=nz {
        let k = nz - i;
        let t1 = dc.p43 / dm[k];
        vol[k] = if i == 1 {
            t1 * (spyres_math::pow3(r[k]) - spyres_math::pow3(scalars.r_center))
        } else {
            vol_shell_qp(t1, r[k], r[k + 1])
        };
        rho[k] = 1.0 / vol[k];
        let o = micro.eval_t_v(t[k], vol[k])?;
        pgas[k] = o.pgas;
        erad[k] = CRAD * spyres_math::powi_f90(t[k], 4) * vol[k];
        prad[k] = F_EDD_ISOTROPIC * erad[k] / vol[k];
        p[k] = pgas[k] + prad[k];
        egas[k] = o.egas;
        e[k] = o.egas + erad[k];
        op[k] = o.op;
        cp[k] = o.cp;
        qq[k] = o.q;
        csnd[k] = o.csnd;
    }

    let psurf = if params.psurf > 0.0 {
        params.psurf
    } else if params.set_psurf_to_multiple_of_initial_p1 > 0.0 {
        params.set_psurf_to_multiple_of_initial_p1 * p[0]
    } else {
        scalars.psurf_from_atm
    };

    Ok(EnvelopeModel {
        nz,
        ibotom: dc.ibotom,
        mstar: scalars.mstar,
        xmstar: scalars.xmstar,
        m_center: scalars.m_center,
        r_center: scalars.r_center,
        l_center: scalars.l_center,
        teff: params.teff,
        psurf,
        psurf_from_atm: scalars.psurf_from_atm,
        rng,
        m,
        dm,
        dm_bar,
        r,
        rmid,
        v: vec![0.0; nz],
        rho,
        vol,
        t,
        p,
        pgas,
        prad,
        e,
        egas,
        erad,
        et,
        l,
        lr,
        lc,
        fr,
        op,
        cp,
        qq,
        csnd,
        hp_face,
        y_face,
    })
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
    let mut grid = stah(params, micro, &dc_init, &mut scalars)?;
    let dc = DerivedConsts::from_params(params, grid.nzn);

    let mut rng = MesaRanmar::new();
    if params.relax_initial_model {
        relax_env(params, micro, &dc, &mut rng, &mut grid, &mut scalars)?;
    }

    cleanup_grid(&dc, &mut scalars, &mut grid)?;
    finalize_envelope(params, micro, &dc, &mut scalars, rng, &grid)
}
