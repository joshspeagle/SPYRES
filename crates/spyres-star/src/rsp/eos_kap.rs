// SPDX-License-Identifier: GPL-3.0-or-later
//! Homogeneous envelope abundance construction and $(T, V)$ EOS/opacity
//! partials for `RSP` (`star/private/rsp_eval_eos_and_kap.f90:1-693` and
//! `star/private/adjust_xyz.f90:991-1220`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::{
    chem_xsol, get_composition_info, lodders03_element_atom_percent,
    solar_element_zfrac, NuclideCatalog, SolarScale,
};
use spyres_const::CRAD;
use spyres_eos::{
    eos_dt_get_from_weights_with_tables, CmsTableSet, EosDtTableSet,
    EosEvalOutput, I_CHI_RHO, I_CHI_T, I_CP, I_ETA, I_GAMMA1, I_LN_E,
    I_LN_FREE_E, I_LN_PGAS,
};
use spyres_kap::get_kap_results;

use crate::controls::{StarControls, StarError, StarJobControls};
use crate::state::model::StarModel;

pub use crate::rsp::eos_inv::{
    eval1_gamma_pt_get_rho, eval1_mesa_eos_de_and_kap,
    eval1_mesa_eos_degas_and_kap, eval1_mesa_rho_given_pt,
    eval1_mesa_t_given_dp, get_surf_p_t_kap, set_rho_for_new_pgas,
    set_t_for_new_egas, set_t_for_new_energy, set_t_for_new_pgas,
};

/// Cached homogeneous `RSP` abundance state and species weights
/// (`star/private/rsp_def.f90:36-46` and `star/private/rsp_eval_eos_and_kap.f90:54-139`).
#[derive(Debug, Clone, serde::Serialize, serde::Deserialize)]
pub struct RspChemCache {
    /// 1-based `chem_id` indices (`len = species`).
    pub chem_id: Vec<usize>,
    /// Normalized species mass fractions $X_j$ (`len = species`).
    pub xa: Vec<f64>,
    /// Hydrogen, helium, and metal mass fractions $(X, Y, Z)$.
    pub x: f64,
    /// Helium mass fraction $Y$.
    pub y: f64,
    /// Metal mass fraction $Z$.
    pub z: f64,
    /// Composition moments $(\bar{A}, \bar{Z}, \overline{Z^{5/3}})$.
    pub abar: f64,
    /// Mean atomic charge $\bar{Z}$.
    pub zbar: f64,
    /// Mean $Z^{5/3}$.
    pub z53bar: f64,
    /// Total C, N, O, and Ne mass fractions for Type 2 opacities.
    pub xc: f64,
    /// Total nitrogen mass fraction.
    pub xn: f64,
    /// Total oxygen mass fraction.
    pub xo: f64,
    /// Total neon mass fraction.
    pub xne: f64,
    z_int: Vec<usize>,
    azion: Vec<f64>,
    acmi: Vec<f64>,
    a_baryon: Vec<f64>,
}

/// Thermodynamic and opacity outputs in $(T, V = 1/\rho)$ coordinates returned
/// by [`eval_mesa_eos_and_kap`] (`star/private/rsp_eval_eos_and_kap.f90:160-335`).
#[derive(Debug, Clone, Copy, Default)]
pub struct RspEosKapOut {
    /// Gas pressure $P_{\mathrm{gas}}$ ($\mathrm{dyn\,cm^{-2}}$) and partials wrt $(V, T)$.
    pub pgas: f64,
    /// $\partial P_{\mathrm{gas}} / \partial V$.
    pub d_pg_dv: f64,
    /// $\partial P_{\mathrm{gas}} / \partial T$.
    pub d_pg_dt: f64,
    /// Radiation pressure $P_{\mathrm{rad}} = \frac{1}{3}a T^4$ and $\partial P_{\mathrm{rad}}/\partial T$.
    pub prad: f64,
    /// $\partial P_{\mathrm{rad}} / \partial T$.
    pub d_pr_dt: f64,
    /// Specific gas energy $e_{\mathrm{gas}} = e - e_{\mathrm{rad}}$ ($\mathrm{erg\,g^{-1}}$) and partials.
    pub egas: f64,
    /// $\partial e_{\mathrm{gas}} / \partial V$.
    pub d_egas_dv: f64,
    /// $\partial e_{\mathrm{gas}} / \partial T$.
    pub d_egas_dt: f64,
    /// Specific radiation energy $e_{\mathrm{rad}} = 3 P_{\mathrm{rad}} V$ and partials.
    pub erad: f64,
    /// $\partial e_{\mathrm{rad}} / \partial V$.
    pub d_erad_dv: f64,
    /// $\partial e_{\mathrm{rad}} / \partial T$.
    pub d_erad_dt: f64,
    /// Adiabatic sound speed $c_s$ ($\mathrm{cm\,s^{-1}}$).
    pub csnd: f64,
    /// Specific heat $C_P$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$) and $(V, T)$ partials.
    pub cp: f64,
    /// $\partial C_P / \partial V$.
    pub cpv: f64,
    /// $\partial C_P / \partial T$.
    pub cpt: f64,
    /// Thermal expansion coefficient $Q = \chi_T / (\rho T \chi_\rho)$ ($\mathrm{K^{-1}}$) and partials.
    pub q: f64,
    /// $\partial Q / \partial V$.
    pub qv: f64,
    /// $\partial Q / \partial T$.
    pub qt: f64,
    /// Rosseland mean opacity $\kappa$ ($\mathrm{cm^2\,g^{-1}}$) and $(V, T)$ partials.
    pub op: f64,
    /// $\partial \kappa / \partial V$.
    pub opv: f64,
    /// $\partial \kappa / \partial T$.
    pub opt: f64,
}

impl RspChemCache {
    /// Builds the homogeneous `RSP` composition from `(RSP_X, RSP_Z,
    /// initial_he3, initial_zfracs)` (`init_for_rsp_eos_and_kap` in
    /// `star/private/rsp_eval_eos_and_kap.f90:54-157`, with
    /// `get_xa_for_standard_metals`, `star/private/adjust_xyz.f90:991-1093`).
    ///
    /// # Errors
    /// [`StarError::InvalidInput`] for upstream's `ierr = -1` returns
    /// (`initial_he3 >= initial_y`, `:83-87`; a failing
    /// `get_xa_for_standard_metals`, `:88-96`; `abs(1 - sum(xa)) > 1d-8`,
    /// `:97-109`) and for the `stop` on a bad `zbar` (`:114-123`).
    pub fn from_controls(
        chem_id: &[usize],
        job: &StarJobControls,
        controls: &StarControls,
    ) -> Result<Self, StarError> {
        // `:70-72`.
        let initial_x = f_max_mesa(f_min_mesa(1.0, controls.rsp_x), 0.0);
        let initial_z = f_max_mesa(f_min_mesa(1.0, controls.rsp_z), 0.0);
        let initial_y = f_max_mesa(1.0 - (initial_x + initial_z), 0.0);
        let initial_h1 = initial_x;
        let initial_h2 = 0.0;
        // `s% initial_he3`, the `&controls` value (`:75-87`).
        let (initial_he3, initial_he4) = if controls.initial_he3 < 0.0 {
            let xsol_he3 = chem_xsol("he3");
            let xsol_he4 = chem_xsol("he4");
            (
                initial_y * xsol_he3 / (xsol_he3 + xsol_he4),
                initial_y * xsol_he4 / (xsol_he3 + xsol_he4),
            )
        } else if controls.initial_he3 < initial_y {
            (controls.initial_he3, initial_y - controls.initial_he3)
        } else {
            return Err(StarError::InvalidInput(format!(
                "ERROR: initial_he3 is larger than initial_y ({} >= \
                 {initial_y})",
                controls.initial_he3
            )));
        };
        let xa = crate::mesh::accretion_xa::standard_metals_xa(
            chem_id,
            &controls.mix_wind,
            initial_h1,
            initial_h2,
            initial_he3,
            initial_he4,
            job.initial_zfracs,
            controls.rsp.initial_dump_missing_heaviest,
        )
        .map_err(|e| {
            StarError::InvalidInput(format!(
                "failed in get_xa_for_standard_metals: {e}"
            ))
        })?;
        // `:97-109`: `sum(xa(:))`, left to right.
        let sum_xa = xa.iter().fold(0.0, |acc, &x| acc + x);
        if (1.0 - sum_xa).abs() > 1.0e-8 {
            return Err(StarError::InvalidInput(format!(
                "init_for_rsp_eos_and_kap: sum(xa(:)) = {sum_xa}"
            )));
        }
        let cache = Self::from_xa(chem_id, xa)?;
        // `:114-123`: `stop` on a bad `zbar`.
        if spyres_utils::is_bad(cache.zbar) {
            return Err(StarError::InvalidInput(format!(
                "init_for_rsp_eos_and_kap: basic_composition_info zbar = {}",
                cache.zbar
            )));
        }
        Ok(cache)
    }

    /// Builds [`RspChemCache`] from zone `0` of an existing [`StarModel`]
    /// (`restart_rsp_eos_and_kap` when loading a saved `.mod` or `.photo`).
    pub fn from_model_zone0(model: &StarModel) -> Result<Self, StarError> {
        if model.nz == 0 || model.species == 0 {
            return Err(StarError::InvalidInput(String::from(
                "empty StarModel in RspChemCache::from_model_zone0",
            )));
        }
        Self::from_xa(&model.chem_id, model.cell_xa(0).to_vec())
    }

    /// Builds [`RspChemCache`] from explicit `chem_id` and `xa`.
    pub fn from_xa(chem_id: &[usize], xa: Vec<f64>) -> Result<Self, StarError> {
        let catalog = NuclideCatalog::builtin_ref();
        let comp =
            get_composition_info(catalog, chem_id, &xa, true).map_err(|e| {
                StarError::MicrophysicsError(format!("RSP composition: {e}"))
            })?;
        let n = chem_id.len();
        let mut z_int = Vec::with_capacity(n);
        let mut azion = Vec::with_capacity(n);
        let mut acmi = Vec::with_capacity(n);
        let mut a_baryon = Vec::with_capacity(n);
        let (mut xc, mut xn, mut xo, mut xne) = (0.0, 0.0, 0.0, 0.0);
        for (&cid, &x_i) in chem_id.iter().zip(xa.iter()) {
            let nuc = catalog.get_by_id(cid).ok_or_else(|| {
                StarError::InvalidInput(format!("unknown chem_id {cid}"))
            })?;
            z_int.push(nuc.z);
            azion.push(nuc.z as f64);
            acmi.push(nuc.w);
            a_baryon.push(nuc.z_plus_n as f64);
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
            x: comp.xh,
            y: comp.xhe,
            z: comp.xz,
            abar: comp.abar,
            zbar: comp.zbar,
            z53bar: comp.z53bar,
            xc,
            xn,
            xo,
            xne,
            z_int,
            azion,
            acmi,
            a_baryon,
        })
    }

    pub(crate) fn eval_eos_dt(
        &self,
        model: &StarModel,
        rho: f64,
        log_rho: f64,
        t: f64,
        log_t: f64,
    ) -> Result<EosEvalOutput, StarError> {
        eos_dt_get_from_weights_with_tables(
            crate::micro::micro::builtin_helm_table()?,
            EosDtTableSet::builtin(),
            CmsTableSet::builtin(),
            self.x,
            self.z,
            rho,
            log_rho,
            t,
            log_t,
            self.abar,
            self.zbar,
            &self.xa,
            &self.z_int,
            &self.azion,
            &self.acmi,
            &self.a_baryon,
            &model.eos_config,
        )
        .map_err(|e| StarError::MicrophysicsError(format!("RSP eosDT: {e}")))
    }
}

/// Computes standard solar-scaled abundances `xa` for `chem_id`
/// (`get_xa_for_standard_metals` and `adjust_z_fractions` in
/// `star/private/adjust_xyz.f90:991-1220`).
pub fn compute_standard_metals_xa(
    chem_id: &[usize],
    rsp_x: f64,
    rsp_z: f64,
    initial_he3: f64,
    initial_zfracs: usize,
    dump_missing_into_heaviest: bool,
) -> Result<Vec<f64>, StarError> {
    let species = chem_id.len();
    if species == 0 {
        return Err(StarError::InvalidInput(String::from("empty chem_id")));
    }
    let catalog = NuclideCatalog::builtin_ref();
    let initial_x = f_max_mesa(f_min_mesa(1.0, rsp_x), 0.0);
    let initial_z = f_max_mesa(f_min_mesa(1.0, rsp_z), 0.0);
    let initial_y = f_max_mesa(1.0 - (initial_x + initial_z), 0.0);
    let (he3, he4) = if initial_he3 < 0.0 {
        let x3 = chem_xsol("he3");
        let x4 = chem_xsol("he4");
        let denom = x3 + x4;
        (initial_y * x3 / denom, initial_y * x4 / denom)
    } else if initial_he3 < initial_y {
        // Strict `<`: `star/private/rsp_eval_eos_and_kap.f90:80` rejects initial_he3 == initial_y.
        (initial_he3, initial_y - initial_he3)
    } else {
        return Err(StarError::InvalidInput(format!(
            "initial_he3 ({initial_he3}) >= initial_y ({initial_y})"
        )));
    };

    let mut xa = vec![0.0_f64; species];
    let mut isos = Vec::with_capacity(species);
    for (j, &cid) in chem_id.iter().enumerate() {
        let iso = catalog.get_by_id(cid).ok_or_else(|| {
            StarError::InvalidInput(format!("unknown chem_id {cid}"))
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
        .map_err(|e| StarError::InvalidInput(e.to_string()))?;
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

    let ztotal =
        f_max_mesa(f_min_mesa(1.0 - (initial_x + he3 + he4), 1.0), 0.0);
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
        new_xa[js] = f_max_mesa(ztotal - sum_metals, 0.0);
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
        return Err(StarError::InvalidInput(format!("bad sum(xa) = {total}")));
    }
    for v in &mut xa {
        *v /= total;
    }
    Ok(xa)
}

pub(crate) fn effective_opacity_factor(
    controls: &StarControls,
    log_t: f64,
) -> f64 {
    effective_opacity_factor_from(controls.opacity_factor, controls, log_t)
}

/// [`effective_opacity_factor`] starting from `opacity_factor` instead of
/// `controls.opacity_factor` (`extra_opacity_factor(k)` under
/// `use_other_opacity_factor`, `star/private/rsp_eval_eos_and_kap.f90:662-666`).
pub(crate) fn effective_opacity_factor_from(
    opacity_factor: f64,
    controls: &StarControls,
    log_t: f64,
) -> f64 {
    let mut f = opacity_factor;
    let r = &controls.rsp;
    if f != 1.0 && r.min_logt_for_opacity_factor_off > 0.0 {
        if log_t >= r.max_logt_for_opacity_factor_off
            || log_t <= r.min_logt_for_opacity_factor_off
        {
            f = 1.0;
        } else if log_t > r.max_logt_for_opacity_factor_on {
            f = 1.0
                + (f - 1.0) * (log_t - r.max_logt_for_opacity_factor_off)
                    / (r.max_logt_for_opacity_factor_on
                        - r.max_logt_for_opacity_factor_off);
        } else if log_t < r.min_logt_for_opacity_factor_on {
            f = 1.0
                + (f - 1.0) * (log_t - r.min_logt_for_opacity_factor_off)
                    / (r.min_logt_for_opacity_factor_on
                        - r.min_logt_for_opacity_factor_off);
        }
    }
    f
}

/// The cell stores of `eval1_mesa_eos_and_kap` made before `get_eos`
/// (`star/private/rsp_eval_eos_and_kap.f90:215-222`): `store_rho_in_xh` /
/// `get_rho_and_lnd_from_xh`, `store_T_in_xh` / `get_T_and_lnT_from_xh`, and
/// `abar`, `zbar`, `z53bar`.
fn store_cell_before_eos(
    model: &mut StarModel,
    chem: &RspChemCache,
    k: usize,
    rho: f64,
    t: f64,
) -> Result<(), StarError> {
    let lnd = spyres_math::log(rho);
    let rho_stored = spyres_math::exp(lnd);
    let ln_t = spyres_math::log(t);
    let t_stored = spyres_math::exp(ln_t);
    model.lnd[k] = lnd;
    model.rho[k] = rho_stored;
    model.ln_t[k] = ln_t;
    model.t[k] = t_stored;
    model.store_cell_lnd_in_xh(k)?;
    model.store_cell_lnt_in_xh(k)?;
    model.abar[k] = chem.abar;
    model.zbar[k] = chem.zbar;
    model.z53bar[k] = chem.z53bar;
    Ok(())
}

/// `mesa_error` in the `RSP` EOS/opacity layer: a fatal, non-retriable stop
/// (`call mesa_error(__FILE__,__LINE__,...)` in
/// `star/private/rsp_eval_eos_and_kap.f90`).
pub(crate) fn rsp_mesa_error(
    site: &str,
    detail: impl std::fmt::Display,
) -> StarError {
    StarError::InvalidInput(format!("mesa_error in {site}: {detail}"))
}

/// `eval1_kap` (`star/private/rsp_eval_eos_and_kap.f90:594-693`): opacity
/// `(OP, OPV, OPT)` for cell `cell_k` (`None` for upstream `k <= 0` or
/// `k > nz`) from the EOS results.
///
/// `opacity_factor` is `extra_opacity_factor(k)` for a cell under
/// `use_other_opacity_factor`, else `s% opacity_factor` (`:662-666`).
///
/// # Errors
/// A failing `kap_get` or `other_kap_get` stops with `mesa_error`
/// (`:647-658`), returned as a non-retriable [`StarError::InvalidInput`];
/// `use_other_kap` without a hook fails as upstream's null hook does.
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval1_kap_with_eos(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: Option<usize>,
    vol: f64,
    log_rho: f64,
    dlnd_dv: f64,
    t: f64,
    log_t: f64,
    eos: &EosEvalOutput,
) -> Result<(f64, f64, f64), StarError> {
    // `:616-621`.
    if model.controls.rsp.kap_density_factor > 0.0 {
        let f = model.controls.rsp.kap_density_factor;
        return Ok((f * vol, f, 0.0));
    }
    // `:631-646`: `other_kap_get` replaces `kap_get` when `use_other_kap`.
    let (opacity, dlnkap_dlnd, dlnkap_dlnt) = if model.controls.use_other_kap {
        let hook = model.aux.other_kap_get.clone().ok_or_else(|| {
            rsp_mesa_error(
                "eval1_kap",
                crate::micro::other_hooks::NULL_OTHER_KAP_GET_ERROR,
            )
        })?;
        let args = crate::micro::other_hooks::OtherKapGetArgs {
            model: &*model,
            k: cell_k
                .filter(|&idx| idx < model.nz)
                .map_or(0, |idx| idx + 1),
            kap_config: &model.kap_config,
            chem_id: &chem.chem_id,
            xa: &chem.xa,
            log10_rho: log_rho,
            log10_t: log_t,
            lnfree_e: eos.res[I_LN_FREE_E],
            d_lnfree_e_dlnrho: eos.d_dlnd[I_LN_FREE_E],
            d_lnfree_e_dlnt: eos.d_dln_t[I_LN_FREE_E],
            eta: eos.res[I_ETA],
            d_eta_dlnrho: eos.d_dlnd[I_ETA],
            d_eta_dlnt: eos.d_dln_t[I_ETA],
        };
        let out = hook
            .0
            .other_kap_get(&args)
            .map_err(|e| rsp_mesa_error("eval1_kap", e))?;
        (out.kap, out.dlnkap_dlnrho, out.dlnkap_dlnt)
    } else {
        let out = get_kap_results(
            &model.kap_config,
            chem.zbar,
            chem.x,
            chem.z,
            chem.xc,
            chem.xn,
            chem.xo,
            chem.xne,
            log_rho,
            log_t,
            eos.res[I_LN_FREE_E],
            eos.d_dlnd[I_LN_FREE_E],
            eos.d_dln_t[I_LN_FREE_E],
            eos.res[I_ETA],
            eos.d_dlnd[I_ETA],
            eos.d_dln_t[I_ETA],
        )
        .map_err(|e| rsp_mesa_error("eval1_kap", e))?;
        (out.kap, out.dlnkap_dln_rho, out.dlnkap_dln_t)
    };
    // `:662-688`.
    let base_factor = match cell_k {
        Some(k) if k < model.nz && model.controls.use_other_opacity_factor => {
            *model.aux.extra_opacity_factor.get(k).ok_or_else(|| {
                StarError::InvalidInput(format!(
                    "eval1_kap: extra_opacity_factor({}) is unset \
                     (star/private/rsp_eval_eos_and_kap.f90:663)",
                    k + 1
                ))
            })?
        }
        _ => model.controls.opacity_factor,
    };
    let factor =
        effective_opacity_factor_from(base_factor, &model.controls, log_t);
    // `:689-691`: `s% opacity(k)` for `0 < k <= nz`.
    if let Some(k) = cell_k.filter(|&idx| idx < model.nz) {
        model.opacity[k] = opacity;
    }
    Ok((
        opacity * factor,
        dlnkap_dlnd * opacity * dlnd_dv,
        dlnkap_dlnt * opacity / t,
    ))
}

/// Evaluates `eosDT` and Rosseland opacity in $(T, V = 1/\rho)$ coordinates
/// (`eval1_mesa_eos_and_kap` in `star/private/rsp_eval_eos_and_kap.f90:181-322`).
///
/// # Errors
/// A failing `get_eos` (including `logRho < -25`,
/// `star/private/eos_support.f90:70-76`) stops with `mesa_error`
/// (`:252-267`), returned as
/// a non-retriable [`StarError::InvalidInput`], as do opacity failures
/// (`eval1_kap_with_eos`); `is_bad(egas) .or. egas <= 0` sets `ierr = -1`
/// after every output is computed (`:317-320`).
pub fn eval1_mesa_eos_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: Option<usize>,
    skip_kap: bool,
    t: f64,
    vol: f64,
) -> Result<RspEosKapOut, StarError> {
    // `:209-213`.
    let rho = 1.0 / vol;
    let log_rho = spyres_math::log10(rho);
    let log_t = spyres_math::log10(t);
    let cell_k = cell_k.filter(|&idx| idx < model.nz);
    let fail = |e: StarError| {
        rsp_mesa_error(
            "eval1_mesa_eos_and_kap",
            format!("RSP failed in get_eos: {e}"),
        )
    };
    // `:215-222`: the cell is stored before `get_eos`.
    if let Some(k) = cell_k {
        store_cell_before_eos(model, chem, k, rho, t).map_err(fail)?;
    }
    // `get_eos` (`star/private/eos_support.f90:70-76`): no evaluation below
    // `logRho = -25`; the `ierr` then stops in `mesa_error` (`:252-267`).
    let eos = if log_rho < -25.0 {
        model.retry_message =
            String::from("eos evaluated at too low a density");
        Err(StarError::MicrophysicsError(model.retry_message.clone()))
    } else {
        chem.eval_eos_dt(model, rho, log_rho, t, log_t)
    }
    .map_err(fail)?;
    // `:228-237`: the cell branch stores the EOS (`store_eos_for_cell`,
    // `star/private/micro.f90:464-510`) and takes `CSND = s% csound(k)`;
    // the other branch keeps `CSND = sqrt(max(0, gamma1*(Prad+Pgas)/Rho))`.
    let csnd_stored = match cell_k {
        Some(k) => {
            crate::micro::micro::store_eos_for_cell(model, k, &eos)
                .map_err(fail)?;
            Some(model.csound[k])
        }
        None => None,
    };
    let out = assemble_rsp_eos_kap_out(
        model,
        chem,
        cell_k,
        skip_kap,
        rho,
        log_rho,
        t,
        log_t,
        vol,
        &eos,
        csnd_stored,
    )?;
    // `:317-320`.
    if spyres_utils::is_bad(out.egas) || out.egas <= 0.0 {
        return Err(StarError::MicrophysicsError(format!(
            "non-positive RSP egas={} at T={t}, V={vol}",
            out.egas
        )));
    }
    Ok(out)
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn assemble_rsp_eos_kap_out(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: Option<usize>,
    skip_kap: bool,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    vol: f64,
    eos: &EosEvalOutput,
    csnd_stored: Option<f64>,
) -> Result<RspEosKapOut, StarError> {
    let dlnd_dv = -rho;
    let (op, opv, opt) = if skip_kap {
        (0.0, 0.0, 0.0)
    } else {
        eval1_kap_with_eos(
            model, chem, cell_k, vol, log_rho, dlnd_dv, t, log_t, eos,
        )?
    };

    let prad = CRAD * spyres_math::powi_f90(t, 4) / 3.0;
    let d_pr_dt = 4.0 * prad / t;
    let erad = 3.0 * prad / rho;
    let d_erad_dt = 3.0 * d_pr_dt / rho;
    let d_erad_dv = 3.0 * prad;

    let e_tot = spyres_math::exp(eos.res[I_LN_E]);
    let de_dv = e_tot * eos.d_dlnd[I_LN_E] * dlnd_dv;
    let de_dt = e_tot * eos.d_dln_t[I_LN_E] / t;
    let egas = e_tot - erad;
    let pgas = spyres_math::exp(eos.res[I_LN_PGAS]);
    let csnd = csnd_stored.unwrap_or_else(|| {
        f_max_mesa(eos.res[I_GAMMA1] * (prad + pgas) / rho, 0.0).sqrt()
    });
    let chi_t = eos.res[I_CHI_T];
    let chi_rho = eos.res[I_CHI_RHO];
    let q = chi_t / (rho * t * chi_rho);
    let dq_dlnd = q
        * (eos.d_dlnd[I_CHI_T] / chi_t - eos.d_dlnd[I_CHI_RHO] / chi_rho - 1.0);
    let dq_dlnt = q
        * (eos.d_dln_t[I_CHI_T] / chi_t
            - eos.d_dln_t[I_CHI_RHO] / chi_rho
            - 1.0);

    Ok(RspEosKapOut {
        pgas,
        d_pg_dv: pgas * eos.d_dlnd[I_LN_PGAS] * dlnd_dv,
        d_pg_dt: pgas * eos.d_dln_t[I_LN_PGAS] / t,
        prad,
        d_pr_dt,
        egas,
        d_egas_dv: de_dv - d_erad_dv,
        d_egas_dt: de_dt - d_erad_dt,
        erad,
        d_erad_dv,
        d_erad_dt,
        csnd,
        cp: eos.res[I_CP],
        cpv: eos.d_dlnd[I_CP] * dlnd_dv,
        cpt: eos.d_dln_t[I_CP] / t,
        q,
        qv: dq_dlnd * dlnd_dv,
        qt: dq_dlnt / t,
        op,
        opv,
        opt,
    })
}

/// Evaluates `eosDT` and Rosseland opacity (`skip_kap = false`).
pub fn eval_mesa_eos_and_kap(
    model: &mut StarModel,
    chem: &RspChemCache,
    cell_k: Option<usize>,
    t: f64,
    vol: f64,
) -> Result<RspEosKapOut, StarError> {
    eval1_mesa_eos_and_kap(model, chem, cell_k, false, t, vol)
}
