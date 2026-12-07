// SPDX-License-Identifier: GPL-3.0-or-later
//! Closed-form ideal $\gamma$-law $(\rho, E)$ equation of state (`eos_gamma_DE_get`).
//!
//! Mirrors `Get_eos_gamma_DE_Results` in `eos/private/eosde_eval.f90`.

use crate::types::{
    EosError, I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_DE_DRHO, I_DS_DRHO, I_DS_DT,
    I_ETA, I_GAMMA1, I_GAMMA3, I_GRAD_AD, I_LN_E, I_LN_FREE_E, I_LN_PGAS,
    I_LN_S, I_MU, NUM_EOS_BASIC_RESULTS,
};
use spyres_const::{AVO, CRAD, KERG, LN10};
use spyres_utils::is_bad;

/// Result of the closed-form ideal $\gamma$-law $(\rho, E)$ evaluation (`eos_gamma_de_get`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EosGammaDeOutput {
    /// Temperature $T$ ($\mathrm{K}$).
    pub t: f64,
    /// $\log_{10}(T / \mathrm{K})$.
    pub log10_t: f64,
    /// $(\partial \ln T / \partial \ln E)_\rho = 1$.
    pub dln_t_dln_e_c_rho: f64,
    /// $(\partial \ln T / \partial \ln \rho)_E = 0$.
    pub dln_t_dlnd_c_e: f64,
    /// $(\partial \ln P_{\mathrm{gas}} / \partial \ln E)_\rho = 1$.
    pub dln_pgas_dln_e_c_rho: f64,
    /// $(\partial \ln P_{\mathrm{gas}} / \partial \ln \rho)_E = 1$.
    pub dln_pgas_dlnd_c_e: f64,
    /// Basic EOS result array (`NUM_EOS_BASIC_RESULTS`).
    pub res: [f64; NUM_EOS_BASIC_RESULTS],
    /// Density partials $(\partial / \partial \ln \rho)_T$.
    pub d_dlnd: [f64; NUM_EOS_BASIC_RESULTS],
    /// Temperature partials $(\partial / \partial \ln T)_\rho$.
    pub d_dln_t: [f64; NUM_EOS_BASIC_RESULTS],
}

/// Output of `eos_gamma_pt_get` (`eos/public/eos_lib.f90:427-463`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EosGammaPtOutput {
    /// Mass density $\rho$ ($\mathrm{g\,cm^{-3}}$).
    pub rho: f64,
    /// $\log_{10}(\rho / \mathrm{g\,cm^{-3}})$.
    pub log10_rho: f64,
    /// Embedded `eos_gamma_de_get` result.
    pub de: EosGammaDeOutput,
}

/// Output of `eos_gamma_dt_get` (`eos/public/eos_lib.f90:466-505`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct EosGammaDtOutput {
    /// Ideal-gas pressure $P_{\mathrm{gas}}$ ($\mathrm{dyn\,cm^{-2}}$).
    pub pgas: f64,
    /// Blackbody radiation pressure $P_{\mathrm{rad}}$ ($\mathrm{dyn\,cm^{-2}}$).
    pub prad: f64,
    /// Specific internal energy $E$ ($\mathrm{erg\,g^{-1}}$).
    pub energy: f64,
    /// Specific entropy $S$ ($\mathrm{erg\,g^{-1}\,K^{-1}}$).
    pub entropy: f64,
    /// Embedded `eos_gamma_de_get` result.
    pub de: EosGammaDeOutput,
}

/// Blackbody radiation pressure $P_{\mathrm{rad}}(T) = \frac{1}{3} a T^4$
/// (`Radiation_Pressure` in `eos/public/eos_lib.f90:88-92`).
#[must_use]
#[inline]
pub fn radiation_pressure(t: f64) -> f64 {
    CRAD * t * t * t * t / 3.0
}

/// Blackbody radiation energy density $u_{\mathrm{rad}}(T) = a T^4$
/// (`Radiation_Energy` in `eos/public/eos_lib.f90:94-98`).
#[must_use]
#[inline]
pub fn radiation_energy(t: f64) -> f64 {
    CRAD * t * t * t * t
}

/// Ideal $\gamma$-law helper (`eos_gamma_DP_get_ET` in
/// `eos/public/eos_lib.f90:332-341`): returns `(energy, T)`.
#[must_use]
#[inline]
pub fn eos_gamma_dp_get_et(
    abar: f64,
    rho: f64,
    p: f64,
    gamma: f64,
) -> (f64, f64) {
    let energy = (p / rho) / (gamma - 1.0);
    let t = (gamma - 1.0) * energy * abar / (AVO * KERG);
    (energy, t)
}

/// Ideal $\gamma$-law helper (`eos_gamma_DE_get_PT` in
/// `eos/public/eos_lib.f90:344-353`): returns `(P, T)`.
#[must_use]
#[inline]
pub fn eos_gamma_de_get_pt(
    abar: f64,
    rho: f64,
    energy: f64,
    gamma: f64,
) -> (f64, f64) {
    let p = (gamma - 1.0) * energy * rho;
    let t = (gamma - 1.0) * energy * abar / (AVO * KERG);
    (p, t)
}

/// Ideal $\gamma$-law helper (`eos_gamma_DT_get_P_energy` in
/// `eos/public/eos_lib.f90:356-365`): returns `(P, energy)`.
#[must_use]
#[inline]
pub fn eos_gamma_dt_get_p_energy(
    abar: f64,
    rho: f64,
    t: f64,
    gamma: f64,
) -> (f64, f64) {
    let p = AVO * KERG * rho * t / abar;
    let energy = (p / rho) / (gamma - 1.0);
    (p, energy)
}

/// Ideal $\gamma$-law helper (`eos_gamma_PRho_get_T_energy` in
/// `eos/public/eos_lib.f90:368-377`): returns `(T, energy)`.
#[must_use]
#[inline]
pub fn eos_gamma_prho_get_t_energy(
    abar: f64,
    p: f64,
    rho: f64,
    gamma: f64,
) -> (f64, f64) {
    let (energy, t) = eos_gamma_dp_get_et(abar, rho, p, gamma);
    (t, energy)
}

/// Ideal $\gamma$-law helper (`eos_gamma_PT_get_rho_energy` in
/// `eos/public/eos_lib.f90:380-389`): returns `(rho, energy)`.
#[must_use]
#[inline]
pub fn eos_gamma_pt_get_rho_energy(
    abar: f64,
    p: f64,
    t: f64,
    gamma: f64,
) -> (f64, f64) {
    let rho = (p / t) * abar / (AVO * KERG);
    let energy = (p / rho) / (gamma - 1.0);
    (rho, energy)
}

fn eval_gamma_de_core(
    abar: f64,
    rho: f64,
    energy: f64,
    log10_e: f64,
    gamma: f64,
) -> EosGammaDeOutput {
    let avo_k_div_abar = AVO * KERG / abar;
    let p = (gamma - 1.0) * energy * rho;
    let t = (gamma - 1.0) * energy / avo_k_div_abar;
    let log10_t = spyres_math::log10(t);

    let cv = avo_k_div_abar / (gamma - 1.0);

    let raw_s = cv * spyres_math::log(p / spyres_math::pow(rho, gamma)) + 1.0e9;
    let entropy = if is_bad(raw_s) || raw_s <= 0.0 {
        1.0e-99
    } else {
        raw_s
    };

    let mut res = [0.0; NUM_EOS_BASIC_RESULTS];
    let mut d_dlnd = [0.0; NUM_EOS_BASIC_RESULTS];
    let mut d_dln_t = [0.0; NUM_EOS_BASIC_RESULTS];

    res[I_LN_PGAS] = spyres_math::log(p);
    d_dlnd[I_LN_PGAS] = 1.0;
    d_dln_t[I_LN_PGAS] = 1.0;

    res[I_LN_E] = log10_e * LN10;
    d_dlnd[I_LN_E] = 0.0;
    d_dln_t[I_LN_E] = 1.0;

    // Upstream `Get_eos_gamma_DE_Results` (`eos/private/eosde_eval.f90:84-104`)
    // sets `d_dlnRho_const_T(i_lnS) = 0`, `d_dlnT_const_Rho(i_lnS) = 0`,
    // `res(i_dS_dT) = 0`, `res(i_dS_dRho) = 0`, `res(i_mu) = 1 / abar`,
    // `res(i_lnfree_e) = -1e99`, `res(i_eta) = 0`, and leaves
    // `res(i_frac_ideal) = 0`.
    res[I_LN_S] = spyres_math::log(entropy);
    d_dlnd[I_LN_S] = 0.0;
    d_dln_t[I_LN_S] = 0.0;

    res[I_GRAD_AD] = (gamma - 1.0) / gamma;
    res[I_CHI_RHO] = 1.0;
    res[I_CHI_T] = 1.0;
    res[I_CP] = gamma * cv;
    res[I_CV] = cv;
    res[I_DE_DRHO] = 0.0;
    res[I_DS_DT] = 0.0;
    res[I_DS_DRHO] = 0.0;
    d_dlnd[I_DS_DRHO] = 0.0;
    d_dln_t[I_DS_DT] = 0.0;

    res[I_MU] = 1.0 / abar;
    res[I_LN_FREE_E] = -1.0e99;
    res[I_GAMMA1] = gamma;
    res[I_GAMMA3] = gamma;
    res[I_ETA] = 0.0;

    EosGammaDeOutput {
        t,
        log10_t,
        dln_t_dln_e_c_rho: 1.0,
        dln_t_dlnd_c_e: 0.0,
        dln_pgas_dln_e_c_rho: 1.0,
        dln_pgas_dlnd_c_e: 1.0,
        res,
        d_dlnd,
        d_dln_t,
    }
}

/// Evaluates the closed-form ideal $\gamma$-law EOS from $(\rho, E)$ (`eos_gamma_DE_get`).
///
/// Mirrors `Get_eos_gamma_DE_Results` in `eos/private/eosde_eval.f90:30-111`.
#[must_use]
pub fn eos_gamma_de_get(
    abar: f64,
    _zbar: f64,
    rho: f64,
    energy: f64,
    gamma: f64,
) -> EosGammaDeOutput {
    eval_gamma_de_core(abar, rho, energy, spyres_math::log10(energy), gamma)
}

/// Evaluates `Get_eos_gamma_DE_Results` (`eos/private/eosde_eval.f90:30-111`)
/// verbatim using caller-supplied `log10_e` and zeroing all 26 slots of `res`,
/// `d_dlnd`, and `d_dln_t` (`res(1:nv) = 0d0`).
#[must_use]
pub fn get_eos_gamma_de_results(
    abar: f64,
    energy: f64,
    log10_e: f64,
    rho: f64,
    _log10_rho: f64,
    gamma: f64,
) -> EosGammaDeOutput {
    eval_gamma_de_core(abar, rho, energy, log10_e, gamma)
}

/// Fallible ideal $\gamma$-law $(\rho, E)$ evaluator accepting explicit
/// `log10_e` and validating `rho > 0 && energy > 0` (`eos_gamma_DE_get` in
/// `eos/public/eos_lib.f90:392-424`, `#1162`).
pub fn try_eos_gamma_de_get_with_log10(
    abar: f64,
    _zbar: f64,
    energy: f64,
    log10_e: f64,
    rho: f64,
    _log10_rho: f64,
    gamma: f64,
) -> Result<EosGammaDeOutput, EosError> {
    if rho <= 0.0 || energy <= 0.0 {
        return Err(EosError::InvalidState {
            context: "eos_gamma_de_get",
            detail: format!(
                "requires rho > 0 and energy > 0 (rho={rho:e}, energy={energy:e})"
            ),
        });
    }
    Ok(eval_gamma_de_core(abar, rho, energy, log10_e, gamma))
}

/// Evaluates the closed-form ideal $\gamma$-law EOS from `(P, T)`
/// (`eos_gamma_PT_get` in `eos/public/eos_lib.f90:427-463`).
pub fn eos_gamma_pt_get(
    abar: f64,
    p: f64,
    _log10_p: f64,
    t: f64,
    _log10_t: f64,
    gamma: f64,
) -> Result<EosGammaPtOutput, EosError> {
    if p <= 0.0 || t <= 0.0 {
        return Err(EosError::InvalidState {
            context: "eos_gamma_pt_get",
            detail: format!("requires P > 0 and T > 0 (P={p:e}, T={t:e})"),
        });
    }
    let (rho, energy) = eos_gamma_pt_get_rho_energy(abar, p, t, gamma);
    let log10_rho = spyres_math::log10(rho);
    let de = try_eos_gamma_de_get_with_log10(
        abar,
        0.0,
        energy,
        spyres_math::log10(energy),
        rho,
        log10_rho,
        gamma,
    )?;
    Ok(EosGammaPtOutput { rho, log10_rho, de })
}

/// Evaluates the closed-form ideal $\gamma$-law EOS from `(rho, T)`
/// (`eos_gamma_DT_get` in `eos/public/eos_lib.f90:466-505`).
pub fn eos_gamma_dt_get(
    abar: f64,
    rho: f64,
    log10_rho: f64,
    t: f64,
    _log10_t: f64,
    gamma: f64,
) -> Result<EosGammaDtOutput, EosError> {
    if rho <= 0.0 || t <= 0.0 {
        return Err(EosError::InvalidState {
            context: "eos_gamma_dt_get",
            detail: format!(
                "requires rho > 0 and T > 0 (rho={rho:e}, T={t:e})"
            ),
        });
    }
    let (_p, energy) = eos_gamma_dt_get_p_energy(abar, rho, t, gamma);
    let de = try_eos_gamma_de_get_with_log10(
        abar,
        0.0,
        energy,
        spyres_math::log10(energy),
        rho,
        log10_rho,
        gamma,
    )?;
    let pgas = spyres_math::exp(de.res[I_LN_PGAS]);
    let prad = radiation_pressure(t);
    let energy_out = spyres_math::exp(de.res[I_LN_E]);
    let entropy = spyres_math::exp(de.res[I_LN_S]);
    Ok(EosGammaDtOutput {
        pgas,
        prad,
        energy: energy_out,
        entropy,
        de,
    })
}

#[cfg(test)]
mod tests {
    use super::get_eos_gamma_de_results;
    use crate::types::{I_FRAC_HELM, I_FRAC_IDEAL, I_LN_E, I_LN_S};

    #[test]
    fn test_get_eos_gamma_de_results_verbatim_slots_and_clamp() {
        let out = get_eos_gamma_de_results(
            1.3,
            1.0e13,
            13.0,
            1.0e-4,
            -4.0,
            5.0 / 3.0,
        );
        assert!(out.res[I_LN_E].is_finite() && out.t > 0.0);
        assert!(out.res[I_FRAC_HELM..=I_FRAC_IDEAL]
            .iter()
            .all(|&v| v == 0.0));

        // Negative entropy triggers `1e-99` clamp without early rejection.
        let clamped =
            get_eos_gamma_de_results(1.3, -1.0, 0.0, 1.0e-4, -4.0, 5.0 / 3.0);
        assert_eq!(clamped.res[I_LN_S], spyres_math::log(-0.0_f64 + 1.0e-99));
    }
}
