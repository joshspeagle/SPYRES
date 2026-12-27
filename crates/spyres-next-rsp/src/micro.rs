// SPDX-License-Identifier: GPL-3.0-or-later
//! Homogeneous `RSP` envelope microphysics adapter wrapping `spyres-next-eos`
//! and `spyres-next-kap` (`#2407`, M1).
//!
//! Direct evaluation prefers [`FastEos::eval_dt_exact`] (bit-exact tiled
//! `FreeEOS` / `OPAL/SCVH`, avoiding frozen `BUILTIN_DT_TABLES` and `HELM`
//! loads) and falls back cleanly to [`FastEos::eval_zone`] when a point leaves
//! the tiled regime. Opacity uses [`FastKap::new_exact`] (bit-identical to
//! frozen `kap_get`).

use std::fmt;

use rayon::prelude::*;
use spyres_chem::{
    chem_xsol, get_composition_info, lodders03_element_atom_percent,
    solar_element_zfrac, NuclideCatalog, SolarScale,
};
use spyres_const::{CRAD, LN10};
use spyres_eos::{
    eos_gamma_pt_get, EosConfig, I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_GAMMA1,
    I_LN_E, I_LN_FREE_E, I_LN_PGAS,
};
use spyres_kap::KapConfig;
use spyres_next_eos::{FastEos, ZoneEos};
use spyres_next_kap::fast::{FastKap, Routes, Thermo};
use spyres_num::{eval_brent_safe_zero, NumError};

use crate::params::{cepheid_chem_ids, RspParams};

const INV_F_TOL: f64 = 1.0e-13;
const INV_X_TOL: f64 = 1.0e-12;
const INV_MAX_ITERS: usize = 100;
const INV_MAX_STEP_DEX: f64 = 0.5;
const INV_LOG_RHO_MIN: f64 = -24.99;
const INV_LOG_RHO_MAX: f64 = 10.0;
const INV_LOG_T_MIN: f64 = 2.0;
const INV_LOG_T_MAX: f64 = 10.0;

/// Errors returned by [`RspComposition`] and [`RspMicro`].
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RspMicroError {
    /// Invalid composition, parameter, or thermodynamic input.
    InvalidInput(String),
    /// Equation-of-state evaluation error.
    Eos(String),
    /// Opacity evaluation error.
    Kap(String),
    /// Inverse EOS root-finding failure.
    Inversion(String),
}

impl fmt::Display for RspMicroError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidInput(m) => write!(f, "RSP invalid input: {m}"),
            Self::Eos(m) => write!(f, "RSP EOS error: {m}"),
            Self::Kap(m) => write!(f, "RSP opacity error: {m}"),
            Self::Inversion(m) => write!(f, "RSP EOS inversion error: {m}"),
        }
    }
}

impl std::error::Error for RspMicroError {}

/// Cached homogeneous `RSP` envelope composition and element totals
/// (`init_for_rsp_eos_and_kap`, `star/private/rsp_eval_eos_and_kap.f90:54-157`).
#[derive(Debug, Clone, PartialEq)]
#[allow(clippy::doc_markdown)] // LaTeX math subscripts (e.g. `$X_j$`).
pub struct RspComposition {
    /// 1-based MESA `chem_id` indices (`len = species`).
    pub chem_id: Vec<usize>,
    /// Normalized species mass fractions $X_j$ (`len = species`).
    pub xa: Vec<f64>,
    /// Total hydrogen mass fraction $X$.
    pub x: f64,
    /// Total helium mass fraction $Y$.
    pub y: f64,
    /// Total metal mass fraction $Z$.
    pub z: f64,
    /// Mean nucleon number $\bar{A}$.
    pub abar: f64,
    /// Mean atomic charge $\bar{Z}$.
    pub zbar: f64,
    /// Mean $Z^{5/3}$.
    pub z53bar: f64,
    /// Total carbon mass fraction (for Type 2 opacities).
    pub xc: f64,
    /// Total nitrogen mass fraction.
    pub xn: f64,
    /// Total oxygen mass fraction.
    pub xo: f64,
    /// Total neon mass fraction.
    pub xne: f64,
}

impl RspComposition {
    /// Builds homogeneous `RSP` abundances from `(x, z, initial_he3,
    /// initial_zfracs, initial_dump_missing_heaviest)` matching frozen
    /// `RspChemCache::from_controls`.
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for invalid species,
    /// `initial_he3 >= initial_y`, invalid `initial_zfracs`, bad `sum(xa)`, or
    /// non-finite `zbar`.
    pub fn from_params(
        chem_id: &[usize],
        params: &RspParams,
    ) -> Result<Self, RspMicroError> {
        let xa = standard_metals_xa(
            chem_id,
            params.x,
            params.z,
            params.initial_he3,
            params.initial_zfracs,
            params.initial_dump_missing_heaviest,
        )?;
        let sum_xa = xa.iter().fold(0.0, |acc, &v| acc + v);
        if (1.0 - sum_xa).abs() > 1.0e-8 {
            return Err(RspMicroError::InvalidInput(format!(
                "sum(xa) = {sum_xa}"
            )));
        }
        let comp = Self::from_xa(chem_id, xa)?;
        if spyres_utils::is_bad(comp.zbar) {
            return Err(RspMicroError::InvalidInput(format!(
                "bad zbar = {}",
                comp.zbar
            )));
        }
        Ok(comp)
    }

    /// Builds [`RspComposition`] from explicit `chem_id` and `xa` vectors.
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] if `chem_id` is empty, lengths
    /// disagree, an isotope ID is unknown, or composition info fails.
    pub fn from_xa(
        chem_id: &[usize],
        xa: Vec<f64>,
    ) -> Result<Self, RspMicroError> {
        if chem_id.is_empty() || chem_id.len() != xa.len() {
            return Err(RspMicroError::InvalidInput(
                "chem_id and xa must be non-empty and equal length".to_owned(),
            ));
        }
        let catalog = NuclideCatalog::builtin_ref();
        let info = get_composition_info(catalog, chem_id, &xa, true)
            .map_err(|e| RspMicroError::InvalidInput(e.to_string()))?;
        let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
        for (&cid, &x_i) in chem_id.iter().zip(xa.iter()) {
            let nuc = catalog.get_by_id(cid).ok_or_else(|| {
                RspMicroError::InvalidInput(format!("unknown chem_id {cid}"))
            })?;
            match nuc.z {
                6 => xc += x_i,
                7 => xn += x_i,
                8 => xo += x_i,
                10 => xne += x_i,
                _ => {}
            }
        }
        Ok(Self {
            chem_id: chem_id.to_vec(),
            xa,
            x: info.xh,
            y: info.xhe,
            z: info.xz,
            abar: info.abar,
            zbar: info.zbar,
            z53bar: info.z53bar,
            xc,
            xn,
            xo,
            xne,
        })
    }
}

/// Thermodynamic and opacity outputs in $(T, V = 1/\rho)$ coordinates,
/// matching frozen `spyres_star::rsp::eos_kap::RspEosKapOut`.
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::doc_markdown)] // LaTeX math subscripts (e.g. `$c_s$`, `$C_P$`).
pub struct MicroOut {
    /// Gas pressure $P_{\mathrm{gas}}$ ($\mathrm{dyn\,cm^{-2}}$).
    pub pgas: f64,
    /// $\partial P_{\mathrm{gas}} / \partial V$ ($\mathrm{dyn\,g\,cm^{-5}}$).
    pub d_pg_dv: f64,
    /// $\partial P_{\mathrm{gas}} / \partial T$ ($\mathrm{dyn\,cm^{-2}\,K^{-1}}$).
    pub d_pg_dt: f64,
    /// Radiation pressure $P_{\mathrm{rad}} = \frac{1}{3} a T^4$ ($\mathrm{dyn\,cm^{-2}}$).
    pub prad: f64,
    /// $\partial P_{\mathrm{rad}} / \partial T$ ($\mathrm{dyn\,cm^{-2}\,K^{-1}}$).
    pub d_pr_dt: f64,
    /// Specific gas internal energy $e_{\mathrm{gas}} = e - e_{\mathrm{rad}}$ ($\mathrm{erg\,g^{-1}}$).
    pub egas: f64,
    /// $\partial e_{\mathrm{gas}} / \partial V$ ($\mathrm{erg\,cm^{-3}}$).
    pub d_egas_dv: f64,
    /// $\partial e_{\mathrm{gas}} / \partial T$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub d_egas_dt: f64,
    /// Specific radiation energy $e_{\mathrm{rad}} = 3 P_{\mathrm{rad}} V$ ($\mathrm{erg\,g^{-1}}$).
    pub erad: f64,
    /// $\partial e_{\mathrm{rad}} / \partial V$ ($\mathrm{erg\,cm^{-3}}$).
    pub d_erad_dv: f64,
    /// $\partial e_{\mathrm{rad}} / \partial T$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub d_erad_dt: f64,
    /// Adiabatic sound speed $c_s$ ($\mathrm{cm\,s^{-1}}$).
    pub csnd: f64,
    /// Specific heat at constant pressure $C_P$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub cp: f64,
    /// $\partial C_P / \partial V$ ($\mathrm{erg\,K^{-1}\,cm^{-3}}$).
    pub cpv: f64,
    /// $\partial C_P / \partial T$ ($\mathrm{erg\,g^{-1}\,K^{-2}}$).
    pub cpt: f64,
    /// Thermal expansion coefficient $Q = \chi_T / (\rho T \chi_\rho)$ ($\mathrm{K^{-1}}$).
    pub q: f64,
    /// $\partial Q / \partial V$ ($\mathrm{g\,cm^{-3}\,K^{-1}}$).
    pub qv: f64,
    /// $\partial Q / \partial T$ ($\mathrm{K^{-2}}$).
    pub qt: f64,
    /// Rosseland mean opacity $\kappa$ ($\mathrm{cm^2\,g^{-1}}$), including `opacity_factor`.
    pub op: f64,
    /// $\partial \kappa / \partial V$ ($\mathrm{cm^{-1}}$).
    pub opv: f64,
    /// $\partial \kappa / \partial T$ ($\mathrm{cm^2\,g^{-1}\,K^{-1}}$).
    pub opt: f64,
}

/// Combined EOS + opacity adapter for a homogeneous `RSP` envelope.
pub struct RspMicro {
    eos: FastEos,
    kap: FastKap,
    eos_cfg: EosConfig,
    kap_cfg: KapConfig,
    comp: RspComposition,
    kap_density_factor: f64,
    opacity_factor: f64,
    min_logt_off: f64,
    min_logt_on: f64,
    max_logt_on: f64,
    max_logt_off: f64,
}

impl RspMicro {
    /// Constructs [`RspMicro`] with default [`EosConfig`] and
    /// `params.kap_config()`.
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if composition or provider setup fails.
    pub fn new(
        chem_id: Vec<usize>,
        params: &RspParams,
    ) -> Result<Self, RspMicroError> {
        Self::with_configs(
            chem_id,
            params,
            EosConfig::default(),
            params.kap_config(),
        )
    }

    /// Constructs [`RspMicro`] with explicit [`EosConfig`] and [`KapConfig`].
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if composition or provider setup fails.
    pub fn with_configs(
        chem_id: Vec<usize>,
        params: &RspParams,
        eos_cfg: EosConfig,
        kap_cfg: KapConfig,
    ) -> Result<Self, RspMicroError> {
        spyres_math::math_init();
        let comp = RspComposition::from_params(&chem_id, params)?;
        let kap = FastKap::new_exact(&kap_cfg, &chem_id)
            .map_err(|e| RspMicroError::Kap(e.to_string()))?;
        let eos = FastEos::with_config(chem_id, eos_cfg)
            .map_err(|e| RspMicroError::Eos(e.to_string()))?;
        Ok(Self {
            eos,
            kap,
            eos_cfg,
            kap_cfg,
            comp,
            kap_density_factor: params.kap_density_factor,
            opacity_factor: params.opacity_factor,
            min_logt_off: params.min_logt_for_opacity_factor_off,
            min_logt_on: params.min_logt_for_opacity_factor_on,
            max_logt_on: params.max_logt_for_opacity_factor_on,
            max_logt_off: params.max_logt_for_opacity_factor_off,
        })
    }

    /// Constructs [`RspMicro`] configured for `rsp_Cepheid` (`o18_and_ne22.net`,
    /// `initial_zfracs = 6`, `X = 0.73`, `Z = 0.007`, `a09` / `lowT_fa05_a09p` /
    /// `a09_co`, `Zbase = 0.007`).
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if catalog lookup or provider setup fails.
    pub fn cepheid_default() -> Result<Self, RspMicroError> {
        let chem_id =
            cepheid_chem_ids().map_err(RspMicroError::InvalidInput)?;
        Self::new(chem_id, &RspParams::cepheid_default())
    }

    /// Returns the homogeneous envelope composition.
    #[must_use]
    pub fn composition(&self) -> &RspComposition {
        &self.comp
    }

    /// Returns the underlying [`FastEos`] provider.
    #[must_use]
    pub fn eos(&self) -> &FastEos {
        &self.eos
    }

    /// Returns the underlying [`FastKap`] provider.
    #[must_use]
    pub fn kap(&self) -> &FastKap {
        &self.kap
    }

    /// Returns the active [`EosConfig`].
    #[must_use]
    pub fn eos_config(&self) -> &EosConfig {
        &self.eos_cfg
    }

    /// Returns the active [`KapConfig`].
    #[must_use]
    pub fn kap_config(&self) -> &KapConfig {
        &self.kap_cfg
    }

    /// Evaluates combined EOS and Rosseland opacity at `(\log_{10}\rho,
    /// \log_{10} T)` in cgs units (`g cm^-3`, `K`).
    ///
    /// # Errors
    /// Returns [`RspMicroError`] for `log_rho < -25`, non-finite inputs,
    /// provider failures, or non-positive/bad `egas`.
    #[allow(clippy::similar_names)] // Paired (d/dV, d/dT) thermo partials.
    pub fn eval_rho_t(
        &self,
        log_rho: f64,
        log_t: f64,
    ) -> Result<MicroOut, RspMicroError> {
        if !(log_rho.is_finite() && log_t.is_finite()) {
            return Err(RspMicroError::InvalidInput(format!(
                "non-finite (log_rho={log_rho}, log_t={log_t})"
            )));
        }
        if log_rho < -25.0 {
            return Err(RspMicroError::Eos(
                "eos evaluated at too low a density (log_rho < -25)".to_owned(),
            ));
        }
        let rho = spyres_math::exp10(log_rho);
        let t = spyres_math::exp10(log_t);
        let vol = 1.0 / rho;
        let z_eos = self.eval_eos_only(log_rho, log_t)?;

        let dlnd_dv = -rho;
        let (op, opv, opt) = if self.kap_density_factor > 0.0 {
            (self.kap_density_factor * vol, self.kap_density_factor, 0.0)
        } else {
            let th = Thermo {
                log_rho,
                log_t,
                lnfree_e: [
                    z_eos.res[I_LN_FREE_E],
                    z_eos.d_dlnd[I_LN_FREE_E],
                    z_eos.d_dln_t[I_LN_FREE_E],
                ],
                eta: [
                    z_eos.res[I_ETA],
                    z_eos.d_dlnd[I_ETA],
                    z_eos.d_dln_t[I_ETA],
                ],
            };
            let mut routes = Routes::default();
            let [opacity, dlnkap_dlnd, dlnkap_dlnt] = self
                .kap
                .eval_kap(&self.comp.xa, &th, &mut routes)
                .map_err(|e| RspMicroError::Kap(e.to_string()))?;
            let factor = self.effective_opacity_factor(log_t);
            (
                opacity * factor,
                dlnkap_dlnd * opacity * dlnd_dv,
                dlnkap_dlnt * opacity / t,
            )
        };

        let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
        let d_pr_dt = 4.0 * prad / t;
        let erad = 3.0 * prad / rho;
        let d_erad_dt = 3.0 * d_pr_dt / rho;
        let d_erad_dv = 3.0 * prad;

        let e_tot = spyres_math::exp(z_eos.res[I_LN_E]);
        let de_dv = e_tot * z_eos.d_dlnd[I_LN_E] * dlnd_dv;
        let de_dt = e_tot * z_eos.d_dln_t[I_LN_E] / t;
        let egas = e_tot - erad;
        if spyres_utils::is_bad(egas) || egas <= 0.0 {
            return Err(RspMicroError::Eos(format!(
                "non-positive RSP egas={egas} at log_rho={log_rho}, log_t={log_t}"
            )));
        }

        let pgas = spyres_math::exp(z_eos.res[I_LN_PGAS]);
        let csnd = (z_eos.res[I_GAMMA1] * (prad + pgas) / rho).max(0.0).sqrt();
        let chi_t = z_eos.res[I_CHI_T];
        let chi_rho = z_eos.res[I_CHI_RHO];
        let q = chi_t / (rho * t * chi_rho);
        let dq_dlnd = q
            * (z_eos.d_dlnd[I_CHI_T] / chi_t
                - z_eos.d_dlnd[I_CHI_RHO] / chi_rho
                - 1.0);
        let dq_dlnt = q
            * (z_eos.d_dln_t[I_CHI_T] / chi_t
                - z_eos.d_dln_t[I_CHI_RHO] / chi_rho
                - 1.0);

        Ok(MicroOut {
            pgas,
            d_pg_dv: pgas * z_eos.d_dlnd[I_LN_PGAS] * dlnd_dv,
            d_pg_dt: pgas * z_eos.d_dln_t[I_LN_PGAS] / t,
            prad,
            d_pr_dt,
            egas,
            d_egas_dv: de_dv - d_erad_dv,
            d_egas_dt: de_dt - d_erad_dt,
            erad,
            d_erad_dv,
            d_erad_dt,
            csnd,
            cp: z_eos.res[I_CP],
            cpv: z_eos.d_dlnd[I_CP] * dlnd_dv,
            cpt: z_eos.d_dln_t[I_CP] / t,
            q,
            qv: dq_dlnd * dlnd_dv,
            qt: dq_dlnt / t,
            op,
            opv,
            opt,
        })
    }

    /// Evaluates combined EOS and opacity at linear `(t, vol)` (`K`,
    /// `cm^3 g^-1`), matching frozen `eval_mesa_eos_and_kap`.
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if `t <= 0`, `vol <= 0`, or [`Self::eval_rho_t`] fails.
    pub fn eval_t_v(
        &self,
        t: f64,
        vol: f64,
    ) -> Result<MicroOut, RspMicroError> {
        if !(t > 0.0 && vol > 0.0 && t.is_finite() && vol.is_finite()) {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid (t={t}, vol={vol})"
            )));
        }
        let log_rho = spyres_math::log10(1.0 / vol);
        let log_t = spyres_math::log10(t);
        self.eval_rho_t(log_rho, log_t)
    }

    /// Evaluates [`Self::eval_rho_t`] across shells in parallel via `rayon`,
    /// preserving input shell order.
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] if slice lengths differ, or the
    /// first failing shell's error in shell order.
    pub fn eval_shells_par(
        &self,
        log_rho: &[f64],
        log_t: &[f64],
    ) -> Result<Vec<MicroOut>, RspMicroError> {
        if log_rho.len() != log_t.len() {
            return Err(RspMicroError::InvalidInput(format!(
                "log_rho len {} != log_t len {}",
                log_rho.len(),
                log_t.len()
            )));
        }
        log_rho
            .par_iter()
            .zip(log_t.par_iter())
            .map(|(&lr, &lt)| self.eval_rho_t(lr, lt))
            .collect()
    }

    /// Ideal $\gamma$-law density ($\gamma = 5/3$) for `(p, t)` (`dyn cm^-2`,
    /// `K`), matching frozen `eval1_gamma_pt_get_rho`.
    ///
    /// # Errors
    /// Returns [`RspMicroError::Inversion`] if `eos_gamma_pt_get` fails.
    pub fn gamma_rho_of_pt(
        &self,
        p: f64,
        t: f64,
    ) -> Result<f64, RspMicroError> {
        let log_p = spyres_math::log10(p);
        let log_t = spyres_math::log10(t);
        eos_gamma_pt_get(self.comp.abar, p, log_p, t, log_t, 5.0 / 3.0)
            .map(|o| o.rho)
            .map_err(|e| RspMicroError::Inversion(e.to_string()))
    }

    /// Evaluates the EOS alone at `(\log_{10}\rho, \log_{10} T)` using the
    /// tiled exact-order path with fallback to [`FastEos::eval_zone`].
    fn eval_eos_only(
        &self,
        log_rho: f64,
        log_t: f64,
    ) -> Result<ZoneEos, RspMicroError> {
        match self
            .eos
            .eval_dt_exact(log_rho, log_t, self.comp.x, self.comp.z)
        {
            Ok(Some(z)) => Ok(z),
            Ok(None) => self
                .eos
                .eval_zone(log_rho * LN10, log_t * LN10, &self.comp.xa, 0)
                .map_err(|e| RspMicroError::Eos(e.to_string())),
            Err(e) => Err(RspMicroError::Eos(e)),
        }
    }

    /// Solves $P_{\mathrm{tot}}(\rho, T) = P$ for $\rho$ (`g cm^-3`) using the
    /// tiled EOS via safeguarded Newton-Raphson with outward bracketing and
    /// Brent fallback (`eval1_mesa_Rho_given_PT`,
    /// `star/private/rsp_eval_eos_and_kap.f90:725-777`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/non-finite
    /// inputs or [`RspMicroError::Inversion`] if the root search fails.
    pub fn rho_of_pt(
        &self,
        p: f64,
        t: f64,
        rho_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(p > 0.0
            && t > 0.0
            && rho_guess > 0.0
            && p.is_finite()
            && t.is_finite()
            && rho_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid rho_of_pt inputs (P={p}, T={t}, rho_guess={rho_guess})"
            )));
        }
        let log_t = spyres_math::log10(t);
        let log_p = spyres_math::log10(p);
        let log_rho_guess = spyres_math::log10(rho_guess);
        let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
        let sol = solve_1d_root(
            "rho_of_pt",
            log_rho_guess,
            INV_LOG_RHO_MIN,
            INV_LOG_RHO_MAX,
            |log_rho| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let pgas = spyres_math::exp(z.res[I_LN_PGAS]);
                let ptot = pgas + prad;
                let f = spyres_math::log10(ptot) - log_p;
                let df = (pgas / ptot) * z.d_dlnd[I_LN_PGAS];
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    /// Solves total specific energy $e(\rho, T) = e$ for $T$ (`K`) using the
    /// tiled EOS via safeguarded Newton-Raphson with Brent fallback
    /// (`eval1_mesa_eosDE_and_kap`,
    /// `star/private/rsp_eval_eos_and_kap.f90:463-591`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/bad inputs or
    /// [`RspMicroError::Inversion`] if the root search fails.
    pub fn t_of_erho(
        &self,
        e: f64,
        rho: f64,
        t_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(e > 0.0
            && rho > 0.0
            && t_guess > 0.0
            && !spyres_utils::is_bad(e)
            && rho.is_finite()
            && t_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid t_of_erho inputs (e={e}, rho={rho}, t_guess={t_guess})"
            )));
        }
        let log_rho = spyres_math::log10(rho);
        let ln_e_want = spyres_math::log10(e) * LN10;
        let log_t_guess = spyres_math::log10(t_guess);
        let sol = solve_1d_root(
            "t_of_erho",
            log_t_guess,
            INV_LOG_T_MIN,
            INV_LOG_T_MAX,
            |log_t| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let f = z.res[I_LN_E] - ln_e_want;
                let df = LN10 * z.d_dln_t[I_LN_E];
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    /// Solves gas specific energy $e_{\mathrm{gas}}(\rho, T) = e_{\mathrm{gas}}$
    /// for $T$ (`K`) using the tiled EOS via safeguarded Newton-Raphson with
    /// Brent fallback (`eval1_mesa_eosDEgas_and_kap`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/bad inputs or
    /// [`RspMicroError::Inversion`] if the root search fails.
    pub fn t_of_egas_rho(
        &self,
        egas: f64,
        rho: f64,
        t_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(egas > 0.0
            && rho > 0.0
            && t_guess > 0.0
            && !spyres_utils::is_bad(egas)
            && rho.is_finite()
            && t_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid t_of_egas_rho inputs (egas={egas}, rho={rho}, t_guess={t_guess})"
            )));
        }
        let log_rho = spyres_math::log10(rho);
        let log_t_guess = spyres_math::log10(t_guess);
        let sol = solve_1d_root(
            "t_of_egas_rho",
            log_t_guess,
            INV_LOG_T_MIN,
            INV_LOG_T_MAX,
            |log_t| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let t = spyres_math::exp10(log_t);
                let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
                let erad = 3.0 * prad / rho;
                let e_tot = spyres_math::exp(z.res[I_LN_E]);
                let egas_val = e_tot - erad;
                let f = (egas_val - egas) / egas;
                let df = LN10 * (e_tot * z.d_dln_t[I_LN_E] - 4.0 * erad) / egas;
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    /// Solves $P_{\mathrm{tot}}(\rho, T) = P$ for $T$ (`K`) using the tiled EOS
    /// via safeguarded Newton-Raphson with Brent fallback
    /// (`eval1_mesa_T_given_DP`,
    /// `star/private/rsp_eval_eos_and_kap.f90:696-722`).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] for non-positive/non-finite
    /// inputs or [`RspMicroError::Inversion`] if the root search fails.
    pub fn t_of_prho(
        &self,
        p: f64,
        rho: f64,
        t_guess: f64,
    ) -> Result<f64, RspMicroError> {
        if !(p > 0.0
            && rho > 0.0
            && t_guess > 0.0
            && p.is_finite()
            && rho.is_finite()
            && t_guess.is_finite())
        {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid t_of_prho inputs (P={p}, rho={rho}, t_guess={t_guess})"
            )));
        }
        let log_rho = spyres_math::log10(rho);
        let log_p = spyres_math::log10(p);
        let log_t_guess = spyres_math::log10(t_guess);
        let sol = solve_1d_root(
            "t_of_prho",
            log_t_guess,
            INV_LOG_T_MIN,
            INV_LOG_T_MAX,
            |log_t| {
                let z = self.eval_eos_only(log_rho, log_t)?;
                let t = spyres_math::exp10(log_t);
                let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
                let pgas = spyres_math::exp(z.res[I_LN_PGAS]);
                let ptot = pgas + prad;
                let f = spyres_math::log10(ptot) - log_p;
                let df = (pgas * z.d_dln_t[I_LN_PGAS] + 4.0 * prad) / ptot;
                Ok((f, df))
            },
        )?;
        Ok(spyres_math::exp10(sol))
    }

    #[allow(clippy::float_cmp)]
    fn effective_opacity_factor(&self, log_t: f64) -> f64 {
        let mut f = self.opacity_factor;
        if f != 1.0 && self.min_logt_off > 0.0 {
            if log_t >= self.max_logt_off || log_t <= self.min_logt_off {
                f = 1.0;
            } else if log_t > self.max_logt_on {
                f = 1.0
                    + (f - 1.0) * (log_t - self.max_logt_off)
                        / (self.max_logt_on - self.max_logt_off);
            } else if log_t < self.min_logt_on {
                f = 1.0
                    + (f - 1.0) * (log_t - self.min_logt_off)
                        / (self.min_logt_on - self.min_logt_off);
            }
        }
        f
    }
}

/// Safeguarded 1-D Newton-Raphson solver in dex with running `[lo, hi]`
/// bracket, bisection guard, outward bracketing, and Brent fallback.
fn solve_1d_root<F>(
    label: &str,
    x_guess: f64,
    x_min: f64,
    x_max: f64,
    mut eval: F,
) -> Result<f64, RspMicroError>
where
    F: FnMut(f64) -> Result<(f64, f64), RspMicroError>,
{
    let mut x = x_guess.clamp(x_min, x_max);
    let mut lo: Option<(f64, f64)> = None;
    let mut hi: Option<(f64, f64)> = None;
    let mut prev_dx = f64::INFINITY;
    let mut prev_width = f64::INFINITY;

    let update_bracket =
        |xk: f64,
         fk: f64,
         lo: &mut Option<(f64, f64)>,
         hi: &mut Option<(f64, f64)>| {
            if fk < 0.0 {
                let replace = match *lo {
                    None => true,
                    Some((_, fl)) => fk.abs() < fl.abs(),
                };
                if replace {
                    *lo = Some((xk, fk));
                }
            } else if fk > 0.0 {
                let replace = match *hi {
                    None => true,
                    Some((_, fh)) => fk.abs() < fh.abs(),
                };
                if replace {
                    *hi = Some((xk, fk));
                }
            }
        };

    for _ in 0..INV_MAX_ITERS {
        let (f, df) = eval(x)?;
        if !f.is_finite() {
            return Err(RspMicroError::Inversion(format!(
                "{label}: non-finite residual at x={x}"
            )));
        }
        if f == 0.0 || (f.abs() <= INV_F_TOL && prev_dx.abs() <= INV_X_TOL) {
            return Ok(x);
        }
        update_bracket(x, f, &mut lo, &mut hi);

        let bracket = match (lo, hi) {
            (Some((x0, f0)), Some((x1, f1))) if (x0 - x1).abs() > 0.0 => {
                if x0 < x1 {
                    Some((x0, f0, x1, f1))
                } else {
                    Some((x1, f1, x0, f0))
                }
            }
            _ => None,
        };

        let newton_x = if df.is_finite() && df.abs() > 0.0 {
            let step = (-f / df).clamp(-INV_MAX_STEP_DEX, INV_MAX_STEP_DEX);
            Some((x + step).clamp(x_min, x_max))
        } else {
            None
        };

        let x_next = match (bracket, newton_x) {
            (Some((a, _, b, _)), Some(nx)) if nx > a && nx < b => {
                let width = b - a;
                let step_abs = (nx - x).abs();
                if step_abs > 0.5 * prev_width && width > INV_X_TOL {
                    prev_width = width;
                    a.midpoint(b)
                } else {
                    prev_width = width;
                    nx
                }
            }
            (Some((a, _, b, _)), _) => {
                prev_width = b - a;
                a.midpoint(b)
            }
            (None, Some(nx)) => nx,
            (None, None) => break,
        };

        prev_dx = x_next - x;
        if prev_dx == 0.0 {
            if f.abs() <= INV_F_TOL {
                return Ok(x);
            }
            break;
        }
        x = x_next;
    }

    run_brent_fallback(label, x_guess, x_min, x_max, lo, hi, eval)
}

/// Completes [`solve_1d_root`] using a sign-changing bracket (reusing any
/// bracket found during Newton, or searching outward) and Brent's method.
fn run_brent_fallback<F>(
    label: &str,
    x_guess: f64,
    x_min: f64,
    x_max: f64,
    lo: Option<(f64, f64)>,
    hi: Option<(f64, f64)>,
    mut eval: F,
) -> Result<f64, RspMicroError>
where
    F: FnMut(f64) -> Result<(f64, f64), RspMicroError>,
{
    let (a, fa, b, fb) = if let (Some((x0, f0)), Some((x1, f1))) = (lo, hi) {
        if x0 < x1 {
            (x0, f0, x1, f1)
        } else {
            (x1, f1, x0, f0)
        }
    } else {
        find_bracket(
            label,
            x_guess.clamp(x_min, x_max),
            x_min,
            x_max,
            &mut eval,
        )?
    };

    if fa == 0.0 {
        return Ok(a);
    }
    if fb == 0.0 {
        return Ok(b);
    }

    let mut eval_err: Option<RspMicroError> = None;
    let brent_res = eval_brent_safe_zero(
        a,
        b,
        f64::EPSILON,
        INV_X_TOL,
        INV_F_TOL,
        |xv| match eval(xv) {
            Ok((fv, _)) if fv.is_finite() => Ok(fv),
            Ok(_) => Err(NumError::NonFiniteValue("non-finite residual")),
            Err(e) => {
                eval_err = Some(e);
                Err(NumError::NonFiniteValue("eos eval failed"))
            }
        },
        fa,
        fb,
    );
    match brent_res {
        Ok((root, f_root))
            if f_root.is_finite() && f_root.abs() <= INV_F_TOL.max(1.0e-11) =>
        {
            Ok(root)
        }
        Ok((root, f_root)) => Err(RspMicroError::Inversion(format!(
            "{label}: Brent stopped at x={root}, f={f_root}"
        ))),
        Err(num_err) => Err(eval_err.unwrap_or_else(|| {
            RspMicroError::Inversion(format!(
                "{label}: Brent failed: {num_err}"
            ))
        })),
    }
}

/// Searches outward from `x0` within `[x_min, x_max]` for a sign change.
fn find_bracket<F>(
    label: &str,
    x0: f64,
    x_min: f64,
    x_max: f64,
    eval: &mut F,
) -> Result<(f64, f64, f64, f64), RspMicroError>
where
    F: FnMut(f64) -> Result<(f64, f64), RspMicroError>,
{
    let (f0, _) = eval(x0)?;
    if !f0.is_finite() {
        return Err(RspMicroError::Inversion(format!(
            "{label}: non-finite residual at bracket origin x={x0}"
        )));
    }
    if f0 == 0.0 {
        return Ok((x0, 0.0, x0, 0.0));
    }
    let mut step = 0.05_f64;
    let mut last_lo = (x0, f0);
    let mut last_hi = (x0, f0);
    while step <= 6.4 {
        let cand_lo = (x0 - step).clamp(x_min, x_max);
        if cand_lo < last_lo.0 {
            if let Ok((fl, _)) = eval(cand_lo) {
                if fl.is_finite() {
                    if fl == 0.0 {
                        return Ok((cand_lo, 0.0, cand_lo, 0.0));
                    }
                    if (fl < 0.0) != (last_lo.1 < 0.0) {
                        return Ok((cand_lo, fl, last_lo.0, last_lo.1));
                    }
                    last_lo = (cand_lo, fl);
                }
            }
        }
        let cand_hi = (x0 + step).clamp(x_min, x_max);
        if cand_hi > last_hi.0 {
            if let Ok((fh, _)) = eval(cand_hi) {
                if fh.is_finite() {
                    if fh == 0.0 {
                        return Ok((cand_hi, 0.0, cand_hi, 0.0));
                    }
                    if (fh < 0.0) != (last_hi.1 < 0.0) {
                        return Ok((last_hi.0, last_hi.1, cand_hi, fh));
                    }
                    last_hi = (cand_hi, fh);
                }
            }
        }
        step *= 2.0;
    }
    Err(RspMicroError::Inversion(format!(
        "{label}: failed to bracket root near x={x0} in [{x_min}, {x_max}]"
    )))
}

/// Computes standard solar-scaled abundances `xa` matching frozen
/// `spyres_star::rsp::eos_kap::compute_standard_metals_xa`
/// (`star/private/adjust_xyz.f90:991-1220`).
fn standard_metals_xa(
    chem_id: &[usize],
    rsp_x: f64,
    rsp_z: f64,
    initial_he3: f64,
    initial_zfracs: usize,
    dump_missing_into_heaviest: bool,
) -> Result<Vec<f64>, RspMicroError> {
    if chem_id.is_empty() {
        return Err(RspMicroError::InvalidInput("empty chem_id".to_owned()));
    }
    let catalog = NuclideCatalog::builtin_ref();
    let initial_x = rsp_x.clamp(0.0, 1.0);
    let initial_z = rsp_z.clamp(0.0, 1.0);
    let initial_y = (1.0 - (initial_x + initial_z)).max(0.0);
    let (he3, he4) = if initial_he3 < 0.0 {
        let x3 = chem_xsol("he3");
        let x4 = chem_xsol("he4");
        let denom = x3 + x4;
        (initial_y * x3 / denom, initial_y * x4 / denom)
    } else if initial_he3 < initial_y {
        (initial_he3, initial_y - initial_he3)
    } else {
        return Err(RspMicroError::InvalidInput(format!(
            "initial_he3 ({initial_he3}) >= initial_y ({initial_y})"
        )));
    };

    let species = chem_id.len();
    let mut xa = vec![0.0_f64; species];
    let mut isos = Vec::with_capacity(species);
    for (j, &cid) in chem_id.iter().enumerate() {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            RspMicroError::InvalidInput(format!("unknown chem_id {cid}"))
        })?;
        xa[j] = match iso.name.as_str() {
            "h1" => initial_x,
            "he3" => he3,
            "he4" => he4,
            _ => 0.0,
        };
        isos.push(iso);
    }

    let scale = SolarScale::from_id(initial_zfracs)
        .map_err(|e| RspMicroError::InvalidInput(e.to_string()))?;
    let zfrac = solar_element_zfrac(scale, catalog);
    let jskip = dump_missing_into_heaviest.then(|| {
        let (mut wmax, mut best) = (-1.0_f64, 0_usize);
        for (j, iso) in isos.iter().enumerate() {
            if iso.w > wmax {
                wmax = iso.w;
                best = j;
            }
        }
        best
    });

    let ztotal = (1.0 - (initial_x + he3 + he4)).clamp(0.0, 1.0);
    let mut new_xa = vec![0.0_f64; species];
    for (j, iso) in isos.iter().enumerate() {
        if Some(j) == jskip || iso.z <= 2 || iso.z > zfrac.len() {
            continue;
        }
        let frac = 0.01 * lodders03_element_atom_percent(&iso.name) * iso.w;
        if frac > 0.0 {
            let frac_sum: f64 = isos
                .iter()
                .filter(|other| other.z == iso.z)
                .map(|other| {
                    0.01 * lodders03_element_atom_percent(&other.name) * other.w
                })
                .sum();
            if frac_sum > 0.0 {
                new_xa[j] = ztotal * zfrac[iso.z - 1] * (frac / frac_sum);
            }
        }
    }

    let sum_metals: f64 = new_xa.iter().sum();
    if let Some(js) = jskip {
        new_xa[js] = (ztotal - sum_metals).max(0.0);
        for (j, iso) in isos.iter().enumerate() {
            if j == js || iso.z > 2 {
                xa[j] = new_xa[j];
            }
        }
    } else if sum_metals > 0.0 {
        for (j, iso) in isos.iter().enumerate() {
            if iso.z > 2 {
                xa[j] = new_xa[j] * ztotal / sum_metals;
            }
        }
    }

    let total: f64 = xa.iter().sum();
    if total <= 0.0 || !total.is_finite() {
        return Err(RspMicroError::InvalidInput(format!(
            "bad sum(xa) = {total}"
        )));
    }
    for v in &mut xa {
        *v /= total;
    }
    Ok(xa)
}
