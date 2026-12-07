//! Potekhin-Chabrier (`PC`) fully ionized electron-ion plasma equation of state
//! (`eos/private/pc_eos.f90` and `eos/private/eospc_eval.f90`).

pub mod blin;
pub mod blin_c;
pub mod coulomb_ion;
pub mod coulomb_screen;
pub mod elect;
pub mod eosfi;
pub mod excor;
pub mod excor_table;
pub mod excor_table_writer;
pub mod ferinv;
pub mod fscrliq8_table;
pub mod melange;
pub mod support_unwired;

pub use melange::{melange9, melange9_inout, Melange9Output};

use rayon::prelude::*;
use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_chem::NuclideCatalog;
use spyres_const::{AMU, AVO, FOUR_THIRDS_PI, KERG, ONE_THIRD, QE};

use crate::types::{
    EosError, EosEvalOutput, I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_DE_DRHO,
    I_DS_DRHO, I_DS_DT, I_ETA, I_FRAC_HELM, I_FRAC_IDEAL, I_FRAC_PC, I_GAMMA1,
    I_GAMMA3, I_GRAD_AD, I_LATENT_DDLNRHO, I_LATENT_DDLNT, I_LN_E, I_LN_FREE_E,
    I_LN_PGAS, I_LN_S, I_MU, I_PHASE, NUM_EOS_BASIC_RESULTS,
};

/// Configuration controls for the `PC` equation of state (`eos.defaults`).
#[derive(
    Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct PcConfig {
    /// Minimum species mass fraction included in `PC` (`1e-4`).
    pub mass_fraction_limit_for_pc: f64,
    /// Upper density threshold (`log10(rho)`) for pure `PC` (`2.999`).
    pub log_rho1_pc_limit: f64,
    /// Lower density threshold (`log10(rho)`) below which `PC` is excluded (`2.8`).
    pub log_rho2_pc_limit: f64,
    /// Lower temperature threshold (`log10(T)`) for pure `PC` when `T` limits are used (`7.6`).
    pub log_t1_pc_limit: f64,
    /// Upper temperature threshold (`log10(T)`) above which `PC` is excluded (`7.7`).
    pub log_t2_pc_limit: f64,
    /// Use electron coupling `\log_{10} \Gamma_e` limits instead of `\log_{10} T` (`true`).
    pub pc_use_gamma_limit_instead_of_t: bool,
    /// `\log_{10} \Gamma_e` threshold below which pure `HELM` is used (`-1.8`).
    pub log_gamma_e_all_helm: f64,
    /// `\log_{10} \Gamma_e` threshold above which pure `PC` is used (`-1.7`).
    pub log_gamma_e_all_pc: f64,
    /// Mean ion `\Gamma_i` where liquid-to-solid crystallization blend begins (`170.0`).
    pub pc_gamma_start_crystal: f64,
    /// Mean ion `\Gamma_i` where plasma is fully crystallized (`180.0`).
    pub pc_gamma_full_crystal: f64,
    /// Include Planckian photon radiation pressure and energy (`true`).
    pub include_radiation: bool,
}

impl Default for PcConfig {
    fn default() -> Self {
        Self {
            mass_fraction_limit_for_pc: 1.0e-4,
            log_rho1_pc_limit: 2.999,
            log_rho2_pc_limit: 2.8,
            log_t1_pc_limit: 7.6,
            log_t2_pc_limit: 7.7,
            pc_use_gamma_limit_instead_of_t: true,
            log_gamma_e_all_helm: -1.8,
            log_gamma_e_all_pc: -1.7,
            pc_gamma_start_crystal: 170.0,
            pc_gamma_full_crystal: 180.0,
            include_radiation: true,
        }
    }
}

/// Evaluate `Get_PC_alfa` (`eos/private/eospc_eval.f90:31-96`), returning
/// `(alfa, d_alfa_dlogT, d_alfa_dlogRho)` where `alfa = 0` is pure `PC` and
/// `alfa = 1` is zero `PC` (pure fallback).
#[must_use]
pub fn get_pc_alfa(
    config: &PcConfig,
    log_rho: f64,
    log_t: f64,
    abar: f64,
    zbar: f64,
) -> (f64, f64, f64) {
    let mut log_rho_lo = config.log_rho2_pc_limit;
    let log_rho_hi = config.log_rho1_pc_limit;

    if config.pc_use_gamma_limit_instead_of_t {
        let log_ge0 = spyres_math::log10(
            QE * QE
                * spyres_math::pow(
                    FOUR_THIRDS_PI * AVO * zbar / abar,
                    ONE_THIRD,
                )
                / KERG,
        );
        let log_ge = log_ge0 + log_rho / 3.0 - log_t;
        let log_ge_lo = config.log_gamma_e_all_helm;
        let log_ge_hi = config.log_gamma_e_all_pc;
        let log_t_lo = log_ge0 + log_rho_lo / 3.0 - log_ge_lo;
        let log_t_hi = log_ge0 + log_rho_hi / 3.0 - log_ge_hi;

        if log_rho <= log_rho_lo || log_ge <= log_ge_lo {
            (1.0, 0.0, 0.0)
        } else if log_rho >= log_rho_hi && log_ge >= log_ge_hi {
            (0.0, 0.0, 0.0)
        } else if log_t >= log_t_hi {
            let span = log_ge_hi - log_ge_lo;
            let alfa = (log_ge_hi - log_ge) / span;
            let d_alfa_dlog_t = 1.0 / span;
            let d_alfa_dlog_rho = -(1.0 / 3.0) / span;
            (alfa, d_alfa_dlog_t, d_alfa_dlog_rho)
        } else {
            if log_t >= log_t_lo {
                log_rho_lo = (log_t_lo + log_ge_lo - log_ge0) * 3.0;
            }
            let span = log_rho_hi - log_rho_lo;
            let alfa = (log_rho_hi - log_rho) / span;
            let d_alfa_dlog_rho = -1.0 / span;
            (alfa, 0.0, d_alfa_dlog_rho)
        }
    } else {
        let log_t_lo = config.log_t1_pc_limit;
        let log_t_hi = config.log_t2_pc_limit;
        if log_rho <= log_rho_lo || log_t >= log_t_hi {
            (1.0, 0.0, 0.0)
        } else if log_rho >= log_rho_hi && log_t <= log_t_lo {
            (0.0, 0.0, 0.0)
        } else if log_t >= log_t_lo {
            let span = log_t_hi - log_t_lo;
            let alfa = (log_t - log_t_lo) / span;
            (alfa, 1.0 / span, 0.0)
        } else {
            let span = log_rho_hi - log_rho_lo;
            let alfa = (log_rho_hi - log_rho) / span;
            (alfa, 0.0, -1.0 / span)
        }
    }
}

/// Populates the 17 thermodynamic `PC` result channels (`I_LN_PGAS..=I_PHASE`),
/// leaving channels `17..26` untouched (`eos/private/eospc_eval.f90:197-361`).
#[allow(clippy::too_many_arguments)]
pub fn do1_into(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    ay: &mut [f64],
    azion: &[f64],
    acmi: &[f64],
    res: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd: &mut [f64; NUM_EOS_BASIC_RESULTS],
) -> Result<(), EosError> {
    const UN_T6: f64 = 0.3157746;

    let t = AutoDiffReal2VarOrder1::var1(t_real);
    let rho = AutoDiffReal2VarOrder1::var2(rho_real);
    let temp = (t * 1.0e-6) / UN_T6;

    let start_crystal = config.pc_gamma_start_crystal;
    let full_crystal = config.pc_gamma_full_crystal;

    let m = melange9_inout(
        ay,
        azion,
        acmi,
        rho,
        temp,
        start_crystal,
        full_crystal,
    )?;

    let phase = if m.gami_mean.val < start_crystal {
        AutoDiffReal2VarOrder1::zero()
    } else if m.gami_mean.val > full_crystal {
        AutoDiffReal2VarOrder1::constant(1.0)
    } else {
        (m.gami_mean - start_crystal) / (full_crystal - start_crystal)
    };

    let tnk = 8.31447e7 / m.cmi_mean * rho * t;
    let pgas = m.p_nkt * tnk;
    let mut p_nkt = m.p_nkt;
    let mut u_nkt = m.u_nkt;
    let mut s_nk = m.s_nk;
    let mut cv_nkt = m.cv;
    let mut chir = m.chir;
    let mut chit = m.chit;

    if config.include_radiation {
        let p_tot_nkt = p_nkt + m.prad_nkt;
        chit = chit * (p_nkt / p_tot_nkt) + 4.0 * m.prad_nkt / p_tot_nkt;
        chir = chir * (p_nkt / p_tot_nkt);
        p_nkt = p_tot_nkt;
        u_nkt = u_nkt + 3.0 * m.prad_nkt;
        s_nk = s_nk + 4.0 * m.prad_nkt;
        cv_nkt = cv_nkt + 12.0 * m.prad_nkt;
    }

    let p = p_nkt * tnk;
    let n = 1.0 / (abar * AMU);
    let cv = cv_nkt * n * KERG;
    let gamma3 = 1.0 + p / rho * chit / (t * cv);
    let gamma1 = chit * (gamma3 - 1.0) + chir;
    let grad_ad = (gamma3 - 1.0) / gamma1;
    let cp = cv * gamma1 / chir;
    let de_drho = (1.0 - chit) * p / (rho * rho);
    let ds_dt = cv / t;
    let ds_drho = -p * chit / (rho * rho * t);
    let mu = AutoDiffReal2VarOrder1::constant(abar / (1.0 + zbar));
    let lnfree_e =
        AutoDiffReal2VarOrder1::constant(spyres_math::log(zbar / abar));
    let ln_pgas = pgas.ln();
    let ln_e = (u_nkt * n * KERG * t).safe_log();
    let ln_s = (s_nk * n * KERG).safe_log();

    let channels: [(usize, AutoDiffReal2VarOrder1); 17] = [
        (I_LN_PGAS, ln_pgas),
        (I_LN_E, ln_e),
        (I_LN_S, ln_s),
        (I_GRAD_AD, grad_ad),
        (I_CHI_RHO, chir),
        (I_CHI_T, chit),
        (I_CP, cp),
        (I_CV, cv),
        (I_DE_DRHO, de_drho),
        (I_DS_DT, ds_dt),
        (I_DS_DRHO, ds_drho),
        (I_MU, mu),
        (I_LN_FREE_E, lnfree_e),
        (I_GAMMA1, gamma1),
        (I_GAMMA3, gamma3),
        (I_ETA, m.chi),
        (I_PHASE, phase),
    ];

    for (idx, ad) in channels {
        res[idx] = ad.val;
        d_dln_t[idx] = ad.d1[0] * t.val;
        d_dlnd[idx] = ad.d1[1] * rho.val;
    }
    Ok(())
}

#[allow(clippy::too_many_arguments)]
fn get_pc_results_impl<const D: usize>(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    azion: &[f64],
    acmi: &[f64],
    res: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dxa: &mut [[f64; D]],
) -> Result<(), EosError> {
    let species = xa.len().min(azion.len()).min(acmi.len());
    if d_dxa.len() != species {
        return Err(EosError::InvalidState {
            context: "get_pc_results",
            detail: format!(
                "d_dxa len ({}) != species ({species})",
                d_dxa.len()
            ),
        });
    }
    for row in d_dxa.iter_mut() {
        row.fill(0.0);
    }

    let mut ay_buf = [0.0_f64; 32];
    let mut ay_vec = Vec::new();
    let ay: &mut [f64] = if species <= 32 {
        &mut ay_buf[..species]
    } else {
        ay_vec.resize(species, 0.0);
        &mut ay_vec
    };
    for j in 0..species {
        if xa[j] >= config.mass_fraction_limit_for_pc {
            ay[j] = xa[j] / acmi[j];
        }
    }

    do1_into(
        config, rho_real, t_real, abar, zbar, ay, azion, acmi, res, d_dln_t,
        d_dlnd,
    )?;

    if spyres_utils::is_bad(res[I_LN_S]) {
        return Err(EosError::Fatal {
            context: "get_pc_results",
            detail: format!(
                "Get_PC_Results produced non-finite lnS ({})",
                res[I_LN_S]
            ),
        });
    }
    Ok(())
}

/// Evaluates `Get_PC_Results` verbatim into caller-owned arrays (`eos/private/eospc_eval.f90:143-363`).
#[allow(clippy::too_many_arguments)]
pub fn get_pc_results_into(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    azion: &[f64],
    acmi: &[f64],
    res: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dxa: &mut [[f64; NUM_EOS_BASIC_RESULTS]],
) -> Result<(), EosError> {
    get_pc_results_impl(
        config, rho_real, t_real, abar, zbar, xa, azion, acmi, res, d_dln_t,
        d_dlnd, d_dxa,
    )
}

#[allow(clippy::too_many_arguments)]
fn get_pc_for_eosdt_impl<const D: usize>(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    azion: &[f64],
    acmi: &[f64],
    res: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dxa: &mut [[f64; D]],
) -> Result<bool, EosError> {
    get_pc_results_impl(
        config, rho_real, t_real, abar, zbar, xa, azion, acmi, res, d_dln_t,
        d_dlnd, d_dxa,
    )?;
    for idx in [I_LATENT_DDLNT, I_LATENT_DDLNRHO] {
        res[idx] = 0.0;
        d_dln_t[idx] = 0.0;
        d_dlnd[idx] = 0.0;
    }
    res[I_FRAC_HELM..=I_FRAC_IDEAL].fill(0.0);
    d_dlnd[I_FRAC_HELM..=I_FRAC_IDEAL].fill(0.0);
    d_dln_t[I_FRAC_HELM..=I_FRAC_IDEAL].fill(0.0);
    res[I_FRAC_PC] = 1.0;
    Ok(false)
}

/// Evaluates `get_PC_for_eosdt` verbatim into caller-owned arrays (`eos/private/eospc_eval.f90:99-140`),
/// returning `skip = false`.
#[allow(clippy::too_many_arguments)]
pub fn get_pc_for_eosdt_into(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    azion: &[f64],
    acmi: &[f64],
    res: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dxa: &mut [[f64; NUM_EOS_BASIC_RESULTS]],
) -> Result<bool, EosError> {
    get_pc_for_eosdt_impl(
        config, rho_real, t_real, abar, zbar, xa, azion, acmi, res, d_dln_t,
        d_dlnd, d_dxa,
    )
}

#[allow(clippy::too_many_arguments)]
pub(crate) fn get_pc_for_eosdt_into_2ch(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    azion: &[f64],
    acmi: &[f64],
    out: &mut EosEvalOutput,
) -> Result<bool, EosError> {
    get_pc_for_eosdt_impl(
        config,
        rho_real,
        t_real,
        abar,
        zbar,
        xa,
        azion,
        acmi,
        &mut out.res,
        &mut out.d_dln_t,
        &mut out.d_dlnd,
        &mut out.d_dxa,
    )
}

/// Evaluate `Get_PC_Results` / `get_PC_for_eosdt` (`eos/private/eospc_eval.f90:99-363`)
/// directly from species mass fractions `xa`, atomic charges `azion`,
/// and atomic weights `acmi` (`\mathrm{amu}`).
pub fn eval_pc_eos_from_weights(
    config: &PcConfig,
    rho_real: f64,
    t_real: f64,
    abar: f64,
    zbar: f64,
    xa: &[f64],
    azion: &[f64],
    acmi: &[f64],
) -> Result<EosEvalOutput, EosError> {
    let species = xa.len().min(azion.len()).min(acmi.len());
    let mut out = EosEvalOutput::zeros(0);
    let mut dummy_dxa = vec![[0.0_f64; 2]; species];
    let _skip = get_pc_for_eosdt_impl(
        config,
        rho_real,
        t_real,
        abar,
        zbar,
        xa,
        azion,
        acmi,
        &mut out.res,
        &mut out.d_dln_t,
        &mut out.d_dlnd,
        &mut dummy_dxa,
    )?;
    Ok(out)
}

/// Evaluate `get_PC_for_eosdt` from 1-based MESA `chem_id` identifiers and
/// species mass fractions `xa`.
pub fn eval_pc_eos(
    config: &PcConfig,
    rho: f64,
    t: f64,
    abar: f64,
    zbar: f64,
    chem_id: &[usize],
    xa: &[f64],
) -> Result<EosEvalOutput, EosError> {
    if chem_id.len() != xa.len() {
        return Err(EosError::InvalidState {
            context: "eval_pc_eos",
            detail: "chem_id and xa length mismatch".to_string(),
        });
    }
    let catalog = NuclideCatalog::builtin_ref();
    let n = chem_id.len();
    if n <= 32 {
        let mut az_buf = [0.0_f64; 32];
        let mut ac_buf = [0.0_f64; 32];
        for (idx, &cid) in chem_id.iter().enumerate() {
            let nuc = catalog.get_by_id(cid).ok_or_else(|| {
                EosError::InvalidState {
                    context: "eval_pc_eos",
                    detail: format!("unknown chem_id {cid}"),
                }
            })?;
            az_buf[idx] = nuc.z as f64;
            ac_buf[idx] = nuc.w;
        }
        return eval_pc_eos_from_weights(
            config,
            rho,
            t,
            abar,
            zbar,
            xa,
            &az_buf[..n],
            &ac_buf[..n],
        );
    }
    let (_, azion, acmi, _) = crate::blend_dt::extract_species_weights(
        catalog,
        chem_id,
        "eval_pc_eos",
    )?;
    eval_pc_eos_from_weights(config, rho, t, abar, zbar, xa, &azion, &acmi)
}

/// Parallel multi-zone `PC` evaluation over `n_zones` stellar zones using `rayon`.
pub fn eval_pc_eos_zones(
    config: &PcConfig,
    rho: &[f64],
    t: &[f64],
    abar: &[f64],
    zbar: &[f64],
    xa_flat: &[f64],
    azion: &[f64],
    acmi: &[f64],
) -> Result<Vec<EosEvalOutput>, EosError> {
    let n_zones = rho.len();
    let species = azion.len();
    if t.len() != n_zones
        || abar.len() != n_zones
        || zbar.len() != n_zones
        || acmi.len() != species
        || xa_flat.len() != n_zones * species
    {
        return Err(EosError::InvalidState {
            context: "eval_pc_eos_zones",
            detail: "zone slice length mismatch".to_string(),
        });
    }
    (0..n_zones)
        .into_par_iter()
        .map(|i| {
            let xa_i = &xa_flat[i * species..(i + 1) * species];
            eval_pc_eos_from_weights(
                config, rho[i], t[i], abar[i], zbar[i], xa_i, azion, acmi,
            )
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_do1_and_get_pc_for_eosdt_into_preserve_or_clear_slots() {
        let cfg = PcConfig::default();
        let xa = [0.5_f64, 0.5_f64];
        let azion = [6.0_f64, 8.0_f64];
        let acmi = [12.0_f64, 16.0_f64];
        let mut ay = [xa[0] / acmi[0], xa[1] / acmi[1]];
        let mut res = [99.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dt = [88.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dr = [77.0_f64; NUM_EOS_BASIC_RESULTS];

        do1_into(
            &cfg, 1.0e5, 1.0e7, 13.7142857, 6.8571428, &mut ay, &azion, &acmi,
            &mut res, &mut dt, &mut dr,
        )
        .expect("do1_into succeeds");
        assert!(res[I_LN_PGAS].is_finite());
        assert_eq!(res[I_LATENT_DDLNT], 99.0);

        let mut d_dxa = vec![[1.0_f64; NUM_EOS_BASIC_RESULTS]; 2];
        let skip = get_pc_for_eosdt_into(
            &cfg, 1.0e5, 1.0e7, 13.7142857, 6.8571428, &xa, &azion, &acmi,
            &mut res, &mut dt, &mut dr, &mut d_dxa,
        )
        .expect("get_pc_for_eosdt_into succeeds");
        assert!(!skip);
        assert_eq!(res[I_LATENT_DDLNT], 0.0);
        assert_eq!(res[I_LATENT_DDLNRHO], 0.0);
        assert_eq!(res[I_FRAC_PC], 1.0);
        assert_eq!(res[I_FRAC_HELM], 0.0);
        assert!(d_dxa.iter().all(|r| r.iter().all(|&v| v == 0.0)));
    }
}
