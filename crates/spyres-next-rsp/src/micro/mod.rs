// SPDX-License-Identifier: GPL-3.0-or-later
//! Homogeneous `RSP` envelope microphysics adapter wrapping `spyres-next-eos`
//! and `spyres-next-kap` (`#2407`, M1).
//!
//! Direct evaluation prefers [`FastEos::eval_dt_exact`] (bit-exact tiled
//! `FreeEOS` / `OPAL/SCVH`, avoiding frozen `BUILTIN_DT_TABLES` and `HELM`
//! loads) and falls back cleanly to [`FastEos::eval_zone`] when a point leaves
//! the tiled regime. Opacity uses [`FastKap::new_exact`] (bit-identical to
//! frozen `kap_get`).

mod inv;

use std::fmt;

use rayon::prelude::*;
use spyres_chem::{
    chem_xsol, get_composition_info, lodders03_element_atom_percent,
    solar_element_zfrac, NuclideCatalog, SolarScale,
};
use spyres_const::{CRAD, LN10};
use spyres_eos::{
    EosConfig, I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_GAMMA1, I_GRAD_AD, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS,
};
use spyres_kap::KapConfig;
use spyres_next_eos::{FastEos, ZoneEos};
use spyres_next_kap::fast::{FastKap, Routes, Thermo};

use crate::params::RspParams;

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

/// Thermodynamic and opacity outputs required for pulsation-data export
/// (`star/private/pulse_gyre.f90:317-362`).
#[derive(Debug, Clone, Copy, Default, PartialEq)]
#[allow(clippy::doc_markdown)]
pub struct PulseZoneMicro {
    /// Total EOS pressure $P = P_{\mathrm{gas}} + P_{\mathrm{rad}}$
    /// ($\mathrm{dyn\,cm^{-2}}$).
    pub peos: f64,
    /// First adiabatic exponent $\Gamma_1$.
    pub gamma1: f64,
    /// Adiabatic temperature gradient $\nabla_{\mathrm{ad}}$.
    pub grada: f64,
    /// Temperature pressure exponent $\chi_T$.
    pub chi_t: f64,
    /// Density pressure exponent $\chi_\rho$.
    pub chi_rho: f64,
    /// Rosseland mean opacity $\kappa$ ($\mathrm{cm^2\,g^{-1}}$).
    pub opacity: f64,
    /// $\partial \kappa / \partial \ln T$ ($\mathrm{cm^2\,g^{-1}}$).
    pub d_opacity_dlnt: f64,
    /// $\partial \kappa / \partial \ln \rho$ ($\mathrm{cm^2\,g^{-1}}$).
    pub d_opacity_dlnd: f64,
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
    #[allow(clippy::needless_pass_by_value)] // Keeps existing public `Vec<usize>` signature.
    pub fn new(
        chem_id: Vec<usize>,
        params: &RspParams,
    ) -> Result<Self, RspMicroError> {
        Self::with_configs(
            &chem_id,
            params,
            EosConfig::default(),
            params.kap_config(),
        )
    }

    pub(crate) fn kap_density_factor(&self) -> f64 {
        self.kap_density_factor
    }

    /// Constructs [`RspMicro`] with explicit `use_pc` and `use_skye` switches
    /// while building [`KapConfig`] from `params`.
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if composition or provider setup fails.
    #[allow(clippy::needless_pass_by_value)] // Matches `RspMicro::new` signature.
    pub fn new_with_eos(
        chem_id: Vec<usize>,
        params: &RspParams,
        use_pc: bool,
        use_skye: bool,
    ) -> Result<Self, RspMicroError> {
        let eos_cfg = EosConfig {
            use_pc,
            use_skye,
            ..EosConfig::default()
        };
        Self::with_configs(&chem_id, params, eos_cfg, params.kap_config())
    }

    /// Constructs [`RspMicro`] with explicit [`EosConfig`] and [`KapConfig`].
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if composition or provider setup fails.
    pub fn with_configs(
        chem_id: &[usize],
        params: &RspParams,
        eos_cfg: EosConfig,
        kap_cfg: KapConfig,
    ) -> Result<Self, RspMicroError> {
        let comp = RspComposition::from_params(chem_id, params)?;
        Self::build_with_comp(comp, params, &eos_cfg, kap_cfg)
    }

    /// Constructs [`RspMicro`] from explicit `chem_id` and homogeneous `xa`
    /// abundances with caller-supplied [`EosConfig`] and [`KapConfig`].
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if `chem_id`/`xa` are invalid, `sum(xa)` is
    /// not normalized, `zbar` is invalid, or provider setup fails.
    pub fn from_xa_with_configs(
        chem_id: &[usize],
        xa: Vec<f64>,
        params: &RspParams,
        eos_cfg: EosConfig,
        kap_cfg: KapConfig,
    ) -> Result<Self, RspMicroError> {
        let sum_xa = xa.iter().fold(0.0, |acc, &v| acc + v);
        if (1.0 - sum_xa).abs() > 1.0e-8 {
            return Err(RspMicroError::InvalidInput(format!(
                "sum(xa) = {sum_xa}"
            )));
        }
        let comp = RspComposition::from_xa(chem_id, xa)?;
        if spyres_utils::is_bad(comp.zbar) {
            return Err(RspMicroError::InvalidInput(format!(
                "bad zbar = {}",
                comp.zbar
            )));
        }
        Self::build_with_comp(comp, params, &eos_cfg, kap_cfg)
    }

    /// Constructs [`RspMicro`] directly from a loaded `.mod` file's own
    /// species names and mass fractions, using default [`EosConfig`] and
    /// `params.kap_config()`.
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if any isotope is unknown, `xa` is empty or
    /// inhomogeneous across shells (`> 1e-10`), or provider setup fails.
    pub fn from_mod_data(
        mod_data: &crate::mod_io::RspModData,
        params: &RspParams,
    ) -> Result<Self, RspMicroError> {
        Self::from_mod_data_with_configs(
            mod_data,
            params,
            EosConfig::default(),
            params.kap_config(),
        )
    }

    /// Constructs [`RspMicro`] directly from a loaded `.mod` file's own
    /// species names and mass fractions with explicit [`EosConfig`] and
    /// [`KapConfig`].
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if any isotope is unknown, `xa` is empty or
    /// inhomogeneous across shells (`> 1e-10`), or provider setup fails.
    pub fn from_mod_data_with_configs(
        mod_data: &crate::mod_io::RspModData,
        params: &RspParams,
        eos_cfg: EosConfig,
        kap_cfg: KapConfig,
    ) -> Result<Self, RspMicroError> {
        if mod_data.chem_names.is_empty() || mod_data.xa.is_empty() {
            return Err(RspMicroError::InvalidInput(
                "RSP .mod has empty chem_names or xa".to_owned(),
            ));
        }
        let catalog = NuclideCatalog::builtin_ref();
        let mut chem_id = Vec::with_capacity(mod_data.chem_names.len());
        for name in &mod_data.chem_names {
            let cid = catalog.get_nuclide_index(name).ok_or_else(|| {
                RspMicroError::InvalidInput(format!(
                    "RSP .mod unknown isotope {name:?}"
                ))
            })?;
            chem_id.push(cid);
        }
        let n_sp = chem_id.len();
        let xa0 = &mod_data.xa[0];
        if xa0.len() != n_sp {
            return Err(RspMicroError::InvalidInput(format!(
                "RSP .mod xa[0] len {} != chem_names len {n_sp}",
                xa0.len()
            )));
        }
        for (k, row) in mod_data.xa.iter().enumerate().skip(1) {
            if row.len() != n_sp {
                return Err(RspMicroError::InvalidInput(format!(
                    "RSP .mod xa[{k}] len {} != chem_names len {n_sp}",
                    row.len()
                )));
            }
            for (i, (&val, &ref_val)) in row.iter().zip(xa0.iter()).enumerate()
            {
                let diff = (val - ref_val).abs();
                if diff > 1.0e-10 || !diff.is_finite() {
                    return Err(RspMicroError::InvalidInput(format!(
                        "RSP .mod composition inhomogeneous for {} \
                         (|xa[{k}] - xa[0]| = {diff:.3e} > 1e-10)",
                        mod_data.chem_names[i]
                    )));
                }
            }
        }
        Self::from_xa_with_configs(
            &chem_id,
            xa0.clone(),
            params,
            eos_cfg,
            kap_cfg,
        )
    }

    fn build_with_comp(
        comp: RspComposition,
        params: &RspParams,
        eos_cfg: &EosConfig,
        kap_cfg: KapConfig,
    ) -> Result<Self, RspMicroError> {
        spyres_math::math_init();
        let kap = FastKap::new_exact(&kap_cfg, &comp.chem_id)
            .map_err(|e| RspMicroError::Kap(e.to_string()))?;
        let eos = FastEos::with_config(comp.chem_id.clone(), *eos_cfg)
            .map_err(|e| RspMicroError::Eos(e.to_string()))?;
        Ok(Self {
            eos,
            kap,
            eos_cfg: *eos_cfg,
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
        let rho = spyres_math::exp10(log_rho);
        let t = spyres_math::exp10(log_t);
        let vol = 1.0 / rho;
        self.eval_linear_inner(rho, log_rho, t, log_t, vol)
    }

    /// Evaluates combined EOS and opacity at linear `(t, vol)` (`K`,
    /// `cm^3 g^-1`), preserving exact linear `(rho, t, vol)` without
    /// `exp10(log10(..))` round-trip bias (matching frozen
    /// `eval_mesa_eos_and_kap`).
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if `t <= 0`, `vol <= 0`, inputs are
    /// non-finite, `log_rho < -25`, provider evaluation fails, or `egas` is
    /// non-positive/bad.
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
        let rho = 1.0 / vol;
        let log_rho = spyres_math::log10(rho);
        let log_t = spyres_math::log10(t);
        self.eval_linear_inner(rho, log_rho, t, log_t, vol)
    }

    /// Shared EOS + opacity evaluation using exact linear `(rho, t, vol)`
    /// alongside their base-10 logs (`log_rho`, `log_t`).
    #[allow(clippy::similar_names)] // Paired (d/dV, d/dT) thermo partials.
    fn eval_linear_inner(
        &self,
        rho: f64,
        log_rho: f64,
        t: f64,
        log_t: f64,
        vol: f64,
    ) -> Result<MicroOut, RspMicroError> {
        if log_rho < -25.0 {
            return Err(RspMicroError::Eos(
                "eos evaluated at too low a density (log_rho < -25)".to_owned(),
            ));
        }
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

    /// Evaluates [`Self::eval_rho_t`] across shells with chunked `rayon`,
    /// preserving input shell order.
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] if slice lengths differ, or a
    /// failing shell's error.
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
        let mut out = vec![MicroOut::default(); log_rho.len()];
        self.eval_shells_into(log_rho, log_t, &mut out)?;
        Ok(out)
    }

    /// Evaluates [`Self::eval_rho_t`] across shells with chunked `rayon`
    /// directly into the pre-allocated `out` slice (zero heap allocations).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] if slice lengths differ, or a
    /// failing shell's error.
    pub fn eval_shells_into(
        &self,
        log_rho: &[f64],
        log_t: &[f64],
        out: &mut [MicroOut],
    ) -> Result<(), RspMicroError> {
        let n = log_rho.len();
        if n != log_t.len() || n != out.len() {
            return Err(RspMicroError::InvalidInput(format!(
                "eval_shells_into length mismatch: log_rho={n}, log_t={}, out={}",
                log_t.len(),
                out.len()
            )));
        }
        let threads = rayon::current_num_threads().max(1);
        let chunk = (n / threads).max(16);
        out.par_chunks_mut(chunk)
            .zip(log_rho.par_chunks(chunk).zip(log_t.par_chunks(chunk)))
            .try_for_each(|(out_chunk, (lr_chunk, lt_chunk))| {
                for ((slot, &lr), &lt) in
                    out_chunk.iter_mut().zip(lr_chunk).zip(lt_chunk)
                {
                    *slot = self.eval_rho_t(lr, lt)?;
                }
                Ok(())
            })
    }

    /// Evaluates [`Self::eval_t_v`] across shells with chunked `rayon`,
    /// preserving input shell order.
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] if slice lengths differ, or a
    /// failing shell's error.
    pub fn eval_shells_t_v_par(
        &self,
        t: &[f64],
        vol: &[f64],
    ) -> Result<Vec<MicroOut>, RspMicroError> {
        if t.len() != vol.len() {
            return Err(RspMicroError::InvalidInput(format!(
                "t len {} != vol len {}",
                t.len(),
                vol.len()
            )));
        }
        let mut out = vec![MicroOut::default(); t.len()];
        self.eval_shells_t_v_into(t, vol, &mut out)?;
        Ok(out)
    }

    /// Evaluates [`Self::eval_t_v`] across shells with chunked `rayon`
    /// directly into the pre-allocated `out` slice (zero heap allocations).
    ///
    /// # Errors
    /// Returns [`RspMicroError::InvalidInput`] if slice lengths differ, or a
    /// failing shell's error.
    pub fn eval_shells_t_v_into(
        &self,
        t: &[f64],
        vol: &[f64],
        out: &mut [MicroOut],
    ) -> Result<(), RspMicroError> {
        let n = t.len();
        if n != vol.len() || n != out.len() {
            return Err(RspMicroError::InvalidInput(format!(
                "eval_shells_t_v_into length mismatch: t={n}, vol={}, out={}",
                vol.len(),
                out.len()
            )));
        }
        let threads = rayon::current_num_threads().max(1);
        let chunk = (n / threads).max(16);
        out.par_chunks_mut(chunk)
            .zip(t.par_chunks(chunk).zip(vol.par_chunks(chunk)))
            .try_for_each(|(out_chunk, (t_chunk, v_chunk))| {
                for ((slot, &tk), &vk) in
                    out_chunk.iter_mut().zip(t_chunk).zip(v_chunk)
                {
                    *slot = self.eval_t_v(tk, vk)?;
                }
                Ok(())
            })
    }

    /// Evaluates the EOS and opacity fields needed by GYRE pulsation export at
    /// linear `(t, vol)` (`K`, `cm^3 g^-1`).
    ///
    /// # Errors
    /// Returns [`RspMicroError`] if `t <= 0`, `vol <= 0`, inputs are
    /// non-finite, `log_rho < -25`, or provider evaluation fails.
    pub fn eval_pulse_zone(
        &self,
        t: f64,
        vol: f64,
    ) -> Result<PulseZoneMicro, RspMicroError> {
        if !(t > 0.0 && vol > 0.0 && t.is_finite() && vol.is_finite()) {
            return Err(RspMicroError::InvalidInput(format!(
                "invalid (t={t}, vol={vol})"
            )));
        }
        let rho = 1.0 / vol;
        let log_rho = spyres_math::log10(rho);
        let log_t = spyres_math::log10(t);
        if log_rho < -25.0 {
            return Err(RspMicroError::Eos(
                "eos evaluated at too low a density (log_rho < -25)".to_owned(),
            ));
        }
        let z_eos = self.eval_eos_only(log_rho, log_t)?;
        let (opacity, d_op_temp, d_op_dens) = if self.kap_density_factor > 0.0 {
            let op = self.kap_density_factor * vol;
            (op, 0.0, -op)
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
            let [op, dlogk_dens, dlogk_temp] = self
                .kap
                .eval_kap(&self.comp.xa, &th, &mut routes)
                .map_err(|e| RspMicroError::Kap(e.to_string()))?;
            let eff = op * self.effective_opacity_factor(log_t);
            (eff, dlogk_temp * eff, dlogk_dens * eff)
        };
        let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
        let pgas = spyres_math::exp(z_eos.res[I_LN_PGAS]);
        Ok(PulseZoneMicro {
            peos: pgas + prad,
            gamma1: z_eos.res[I_GAMMA1],
            grada: z_eos.res[I_GRAD_AD],
            chi_t: z_eos.res[I_CHI_T],
            chi_rho: z_eos.res[I_CHI_RHO],
            opacity,
            d_opacity_dlnt: d_op_temp,
            d_opacity_dlnd: d_op_dens,
        })
    }

    /// Evaluates the EOS alone at `(\log_{10}\rho, \log_{10} T)` using the
    /// tiled exact-order path with fallback to [`FastEos::eval_zone`].
    pub(super) fn eval_eos_only(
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
