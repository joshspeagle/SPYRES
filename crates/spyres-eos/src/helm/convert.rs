//! Conversion of raw `helmeos2` output to the 26-channel MESA `EosEvalOutput`
//! (`do_convert_helm_results`, `eval_helm_eos`, and `eval_helm_eos_zones`).
//!
//! This module ports `eos/private/eos_helm_eval.f90` (`get_helm_for_eosdt` and
//! `do_convert_helm_results`).

use rayon::prelude::*;
use spyres_const::AVO;

use crate::helm::eval::{helmeos2aux, HelmConfig};
use crate::helm::table::HelmTable;
use crate::helm::{
    H_CHID, H_CHIT, H_CP, H_CV, H_DCHIDDA, H_DCHIDDD, H_DCHIDDT, H_DCHIDDZ,
    H_DCHITDA, H_DCHITDD, H_DCHITDT, H_DCHITDZ, H_DCPDA, H_DCPDD, H_DCPDT,
    H_DCPDZ, H_DCVDA, H_DCVDD, H_DCVDT, H_DCVDZ, H_DEA, H_DED, H_DEDA, H_DEDD,
    H_DEDT, H_DEDZ, H_DET, H_DETAA, H_DETAD, H_DETAT, H_DETAZ, H_DEZ,
    H_DGAM1DA, H_DGAM1DD, H_DGAM1DT, H_DGAM1DZ, H_DGAM3DA, H_DGAM3DD,
    H_DGAM3DT, H_DGAM3DZ, H_DNABDA, H_DNABDD, H_DNABDT, H_DNABDZ, H_DPGASA,
    H_DPGASD, H_DPGAST, H_DPGASZ, H_DSA, H_DSD, H_DSDA, H_DSDD, H_DSDT, H_DSDZ,
    H_DST, H_DSTA, H_DSTT, H_DSTZ, H_DSZ, H_DXNEA, H_DXNED, H_DXNET, H_DXNEZ,
    H_ETAELE, H_ETOT, H_GAM1, H_GAM3, H_NABAD, H_PGAS, H_STOT, H_XNE,
    NUM_HELM_RESULTS,
};
use crate::types::{
    EosError, EosEvalOutput, I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_DE_DRHO,
    I_DS_DRHO, I_DS_DT, I_ETA, I_FRAC_HELM, I_FRAC_IDEAL, I_GAMMA1, I_GAMMA3,
    I_GRAD_AD, I_LATENT_DDLNRHO, I_LN_E, I_LN_FREE_E, I_LN_PGAS, I_LN_S, I_MU,
    I_PHASE, NUM_EOS_BASIC_RESULTS,
};

/// Minimum zone count for parallel `rayon` dispatch in `eval_helm_eos_zones`.
const PARALLEL_ZONE_THRESHOLD: usize = 64;

/// Converts raw `helmeos2` output in-place into caller buffers (`res`,
/// `d_dlnd`, `d_dln_t`, `d_dabar`, `d_dzbar`) matching `do_convert_helm_results`
/// (`eos/private/eos_helm_eval.f90:163-310`), leaving `I_PHASE..=I_FRAC_IDEAL`
/// (`16..26`) and `d_dxa` untouched.
#[allow(clippy::too_many_arguments)]
pub fn do_convert_helm_results_into(
    helm_res: &[f64; NUM_HELM_RESULTS],
    _z: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    t: f64,
    out: &mut EosEvalOutput,
    d_dabar: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dzbar: &mut [f64; NUM_EOS_BASIC_RESULTS],
) {
    let energy = helm_res[H_ETOT - 1];
    let entropy = helm_res[H_STOT - 1];
    let pgas = helm_res[H_PGAS - 1];
    let mu = abar / (1.0 + zbar);
    let free_e =
        spyres_autodiff::f_max_mesa(helm_res[H_XNE - 1], 1.0e-99) / (AVO * rho);

    out.res[I_LN_E] = spyres_math::log(energy);
    out.res[I_LN_S] = spyres_math::log(entropy);
    out.res[I_LN_PGAS] = spyres_math::log(pgas);

    out.res[I_GRAD_AD] = helm_res[H_NABAD - 1];
    out.res[I_CHI_RHO] = helm_res[H_CHID - 1];
    out.res[I_CHI_T] = helm_res[H_CHIT - 1];
    out.res[I_CP] = helm_res[H_CP - 1];
    out.res[I_CV] = helm_res[H_CV - 1];
    out.res[I_DE_DRHO] = helm_res[H_DED - 1];
    out.res[I_DS_DT] = helm_res[H_DST - 1];
    out.res[I_DS_DRHO] = helm_res[H_DSD - 1];
    out.res[I_MU] = mu;
    out.res[I_LN_FREE_E] = spyres_math::log(free_e);
    out.res[I_GAMMA1] = helm_res[H_GAM1 - 1];
    out.res[I_GAMMA3] = helm_res[H_GAM3 - 1];
    out.res[I_ETA] = helm_res[H_ETAELE - 1];

    out.d_dlnd[I_LN_S] = helm_res[H_DSD - 1] * rho / entropy;
    out.d_dlnd[I_LN_PGAS] = helm_res[H_DPGASD - 1] * rho / pgas;
    out.d_dlnd[I_LN_E] = helm_res[H_DED - 1] * rho / energy;

    out.d_dlnd[I_GRAD_AD] = helm_res[H_DNABDD - 1] * rho;
    out.d_dlnd[I_CHI_RHO] = helm_res[H_DCHIDDD - 1] * rho;
    out.d_dlnd[I_CHI_T] = helm_res[H_DCHITDD - 1] * rho;
    out.d_dlnd[I_CP] = helm_res[H_DCPDD - 1] * rho;
    out.d_dlnd[I_CV] = helm_res[H_DCVDD - 1] * rho;
    out.d_dlnd[I_DE_DRHO] = helm_res[H_DEDD - 1] * rho;
    out.d_dlnd[I_DS_DT] = helm_res[H_DSDT - 1] * rho;
    out.d_dlnd[I_DS_DRHO] = helm_res[H_DSDD - 1] * rho;
    out.d_dlnd[I_MU] = 0.0;
    out.d_dlnd[I_LN_FREE_E] = helm_res[H_DXNED - 1] / (AVO * free_e) - 1.0;
    out.d_dlnd[I_GAMMA1] = helm_res[H_DGAM1DD - 1] * rho;
    out.d_dlnd[I_GAMMA3] = helm_res[H_DGAM3DD - 1] * rho;
    out.d_dlnd[I_ETA] = helm_res[H_DETAD - 1] * rho;

    out.d_dln_t[I_LN_S] = helm_res[H_DST - 1] * t / entropy;
    out.d_dln_t[I_LN_PGAS] = helm_res[H_DPGAST - 1] * t / pgas;
    out.d_dln_t[I_LN_E] = helm_res[H_DET - 1] * t / energy;

    out.d_dln_t[I_GRAD_AD] = helm_res[H_DNABDT - 1] * t;
    out.d_dln_t[I_CHI_RHO] = helm_res[H_DCHIDDT - 1] * t;
    out.d_dln_t[I_CHI_T] = helm_res[H_DCHITDT - 1] * t;
    out.d_dln_t[I_CP] = helm_res[H_DCPDT - 1] * t;
    out.d_dln_t[I_CV] = helm_res[H_DCVDT - 1] * t;
    out.d_dln_t[I_DE_DRHO] = helm_res[H_DEDT - 1] * t;
    out.d_dln_t[I_DS_DT] = helm_res[H_DSTT - 1] * t;
    out.d_dln_t[I_DS_DRHO] = helm_res[H_DSDT - 1] * t;
    out.d_dln_t[I_MU] = 0.0;
    out.d_dln_t[I_LN_FREE_E] =
        (helm_res[H_DXNET - 1] * t / (AVO * rho)) / free_e;
    out.d_dln_t[I_GAMMA1] = helm_res[H_DGAM1DT - 1] * t;
    out.d_dln_t[I_GAMMA3] = helm_res[H_DGAM3DT - 1] * t;
    out.d_dln_t[I_ETA] = helm_res[H_DETAT - 1] * t;

    d_dabar[I_LN_S] = helm_res[H_DSA - 1] / entropy;
    d_dabar[I_LN_PGAS] = helm_res[H_DPGASA - 1] / pgas;
    d_dabar[I_LN_E] = helm_res[H_DEA - 1] / energy;
    d_dabar[I_GRAD_AD] = helm_res[H_DNABDA - 1];
    d_dabar[I_CHI_RHO] = helm_res[H_DCHIDDA - 1];
    d_dabar[I_CHI_T] = helm_res[H_DCHITDA - 1];
    d_dabar[I_CP] = helm_res[H_DCPDA - 1];
    d_dabar[I_CV] = helm_res[H_DCVDA - 1];
    d_dabar[I_DE_DRHO] = helm_res[H_DEDA - 1];
    d_dabar[I_DS_DT] = helm_res[H_DSTA - 1];
    d_dabar[I_DS_DRHO] = helm_res[H_DSDA - 1];
    d_dabar[I_MU] = 0.0;
    d_dabar[I_LN_FREE_E] = (helm_res[H_DXNEA - 1] / (AVO * rho)) / free_e;
    d_dabar[I_GAMMA1] = helm_res[H_DGAM1DA - 1];
    d_dabar[I_GAMMA3] = helm_res[H_DGAM3DA - 1];
    d_dabar[I_ETA] = helm_res[H_DETAA - 1];

    d_dzbar[I_LN_S] = helm_res[H_DSZ - 1] / entropy;
    d_dzbar[I_LN_PGAS] = helm_res[H_DPGASZ - 1] / pgas;
    d_dzbar[I_LN_E] = helm_res[H_DEZ - 1] / energy;
    d_dzbar[I_GRAD_AD] = helm_res[H_DNABDZ - 1];
    d_dzbar[I_CHI_RHO] = helm_res[H_DCHIDDZ - 1];
    d_dzbar[I_CHI_T] = helm_res[H_DCHITDZ - 1];
    d_dzbar[I_CP] = helm_res[H_DCPDZ - 1];
    d_dzbar[I_CV] = helm_res[H_DCVDZ - 1];
    d_dzbar[I_DE_DRHO] = helm_res[H_DEDZ - 1];
    d_dzbar[I_DS_DT] = helm_res[H_DSTZ - 1];
    d_dzbar[I_DS_DRHO] = helm_res[H_DSDZ - 1];
    d_dzbar[I_MU] = 0.0;
    d_dzbar[I_LN_FREE_E] = (helm_res[H_DXNEZ - 1] / (AVO * rho)) / free_e;
    d_dzbar[I_GAMMA1] = helm_res[H_DGAM1DZ - 1];
    d_dzbar[I_GAMMA3] = helm_res[H_DGAM3DZ - 1];
    d_dzbar[I_ETA] = helm_res[H_DETAZ - 1];
}

/// Converts raw `helmeos2` output into the 26-channel MESA `EosEvalOutput` and
/// composition partial derivatives `(d_dabar, d_dzbar)`
/// (`do_convert_helm_results` in `eos/private/eos_helm_eval.f90:163-310`).
#[must_use]
pub fn do_convert_helm_results(
    abar: f64,
    zbar: f64,
    rho: f64,
    t: f64,
    helm_res: &[f64; NUM_HELM_RESULTS],
) -> (
    EosEvalOutput,
    [f64; NUM_EOS_BASIC_RESULTS],
    [f64; NUM_EOS_BASIC_RESULTS],
) {
    let mut out = EosEvalOutput::zeros(0);
    let mut d_dabar = [0.0; NUM_EOS_BASIC_RESULTS];
    let mut d_dzbar = [0.0; NUM_EOS_BASIC_RESULTS];
    do_convert_helm_results_into(
        helm_res,
        0.0,
        abar,
        zbar,
        rho,
        t,
        &mut out,
        &mut d_dabar,
        &mut d_dzbar,
    );
    (out, d_dabar, d_dzbar)
}

/// Evaluates `Get_HELMEOS_Results` (`eos/private/eos_helm_eval.f90:103-160`)
/// into `helm_res`, `out`, `d_dabar`, and `d_dzbar`, returning `Ok(off_table)`
/// (returning early without calling [`do_convert_helm_results_into`] when
/// `off_table == true` or on error).
///
/// # Errors
/// Returns `Err(ierr)` propagated from [`helmeos2aux`].
#[allow(clippy::too_many_arguments)]
pub fn get_helmeos_results_into(
    table: &HelmTable,
    z: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    cfg: &HelmConfig,
    helm_res: &mut [f64; NUM_HELM_RESULTS],
    out: &mut EosEvalOutput,
    d_dabar: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dzbar: &mut [f64; NUM_EOS_BASIC_RESULTS],
) -> Result<bool, i32> {
    let clipped_cfg = HelmConfig {
        clip_to_table_boundaries: true,
        ..*cfg
    };
    let off_table = helmeos2aux(
        table,
        t,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        &clipped_cfg,
        helm_res,
    )?;
    if off_table {
        return Ok(true);
    }
    do_convert_helm_results_into(
        helm_res, z, abar, zbar, rho, t, out, d_dabar, d_dzbar,
    );
    Ok(false)
}

#[allow(clippy::too_many_arguments)]
fn get_helm_for_eosdt_core(
    table: &HelmTable,
    z: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    xa: &[f64],
    z_int: &[usize],
    a_baryon: &[f64],
    cfg: &HelmConfig,
    out: &mut EosEvalOutput,
    d_dabar: &mut [f64; NUM_EOS_BASIC_RESULTS],
    d_dzbar: &mut [f64; NUM_EOS_BASIC_RESULTS],
) -> Result<Option<(f64, f64, f64)>, EosError> {
    let mut helm_res = [0.0_f64; NUM_HELM_RESULTS];
    let off_table = get_helmeos_results_into(
        table,
        z,
        abar,
        zbar,
        rho,
        log_rho,
        t,
        log_t,
        cfg,
        &mut helm_res,
        out,
        d_dabar,
        d_dzbar,
    )
    .map_err(|code| EosError::OffTable {
        context: "get_helm_for_eosdt",
        detail: format!(
            "helmeos2 returned ierr={code} at rho={rho:e}, T={t:e}"
        ),
    })?;
    if off_table {
        return Ok(None);
    }

    // Matches `composition_info` (`chem/public/chem_lib.f90:205-223, 237-239`)
    // called by `eos/private/eos_helm_eval.f90:72-85`.
    let mut sumx = 0.0_f64;
    let mut sum_y = 0.0_f64;
    let mut sum_yz = 0.0_f64;
    for ((&xi, &ai), &zi) in xa.iter().zip(a_baryon).zip(z_int) {
        let yi = xi / ai;
        sumx += xi;
        sum_y += yi;
        sum_yz += yi * (zi as f64);
    }
    let abar_ci = sumx / sum_y;
    let zbar_ci = sum_yz * abar_ci;

    d_dabar[I_PHASE..=I_LATENT_DDLNRHO].fill(0.0);
    d_dzbar[I_PHASE..=I_LATENT_DDLNRHO].fill(0.0);
    d_dabar[I_FRAC_HELM..=I_FRAC_IDEAL].fill(0.0);
    d_dzbar[I_FRAC_HELM..=I_FRAC_IDEAL].fill(0.0);

    out.res[I_PHASE..=I_LATENT_DDLNRHO].fill(0.0);
    out.d_dln_t[I_PHASE..=I_LATENT_DDLNRHO].fill(0.0);
    out.d_dlnd[I_PHASE..=I_LATENT_DDLNRHO].fill(0.0);
    out.set_single_component_fraction(I_FRAC_HELM);
    Ok(Some((sumx, abar_ci, zbar_ci)))
}

fn fill_helm_d_dxa<const D: usize>(
    sumx: f64,
    abar_ci: f64,
    zbar_ci: f64,
    a_baryon: &[f64],
    z_int: &[usize],
    d_dabar: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dzbar: &[f64; NUM_EOS_BASIC_RESULTS],
    dst: &mut Vec<[f64; D]>,
) {
    dst.clear();
    dst.reserve(a_baryon.len().min(z_int.len()));
    for (&ai, &zi) in a_baryon.iter().zip(z_int.iter()) {
        let dabar_dx = abar_ci * (ai - abar_ci) / ai / sumx;
        let dzbar_dx = abar_ci * ((zi as f64) - zbar_ci) / ai / sumx;
        dst.push(std::array::from_fn(|j| {
            d_dabar[j] * dabar_dx + d_dzbar[j] * dzbar_dx
        }));
    }
}

/// Evaluates `get_helm_for_eosdt` (`eos/private/eos_helm_eval.f90:35-100`)
/// into `out` with 2-channel `out.d_dxa` (`i_lnPgas`, `i_lnE`), returning
/// `Ok(skip)`.
///
/// # Errors
/// Returns [`EosError::OffTable`] when `helmeos2` reports an error code.
#[allow(clippy::too_many_arguments)]
pub fn get_helm_for_eosdt_into(
    table: &HelmTable,
    z: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    xa: &[f64],
    z_int: &[usize],
    a_baryon: &[f64],
    cfg: &HelmConfig,
    out: &mut EosEvalOutput,
) -> Result<bool, EosError> {
    let mut d_dabar = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dzbar = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let Some((sumx, abar_ci, zbar_ci)) = get_helm_for_eosdt_core(
        table,
        z,
        abar,
        zbar,
        rho,
        log_rho,
        t,
        log_t,
        xa,
        z_int,
        a_baryon,
        cfg,
        out,
        &mut d_dabar,
        &mut d_dzbar,
    )?
    else {
        return Ok(true);
    };
    fill_helm_d_dxa::<2>(
        sumx,
        abar_ci,
        zbar_ci,
        a_baryon,
        z_int,
        &d_dabar,
        &d_dzbar,
        &mut out.d_dxa,
    );
    Ok(false)
}

/// Evaluates `get_helm_for_eosdt` (`eos/private/eos_helm_eval.f90:35-100`)
/// returning `(out, full_26ch_d_dxa, skip)` with full `(26, species)`
/// composition derivatives matching upstream internal arrays.
///
/// # Errors
/// Returns [`EosError::OffTable`] when `helmeos2` reports an error code.
#[allow(clippy::too_many_arguments)]
pub fn get_helm_for_eosdt_full_dxa(
    table: &HelmTable,
    z: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    xa: &[f64],
    z_int: &[usize],
    a_baryon: &[f64],
    cfg: &HelmConfig,
) -> Result<(EosEvalOutput, Vec<[f64; NUM_EOS_BASIC_RESULTS]>, bool), EosError>
{
    let mut out = EosEvalOutput::zeros(xa.len());
    let mut d_dabar = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dzbar = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let Some((sumx, abar_ci, zbar_ci)) = get_helm_for_eosdt_core(
        table,
        z,
        abar,
        zbar,
        rho,
        log_rho,
        t,
        log_t,
        xa,
        z_int,
        a_baryon,
        cfg,
        &mut out,
        &mut d_dabar,
        &mut d_dzbar,
    )?
    else {
        return Ok((out, Vec::new(), true));
    };
    let mut d_dxa_full = Vec::new();
    fill_helm_d_dxa::<NUM_EOS_BASIC_RESULTS>(
        sumx,
        abar_ci,
        zbar_ci,
        a_baryon,
        z_int,
        &d_dabar,
        &d_dzbar,
        &mut d_dxa_full,
    );
    out.d_dxa.clear();
    out.d_dxa.reserve(d_dxa_full.len());
    out.d_dxa.extend(d_dxa_full.iter().map(|ch| [ch[0], ch[1]]));
    Ok((out, d_dxa_full, false))
}

/// Public MESA wrapper matching `eos_convert_helm_results`
/// (`eos/public/eos_lib.f90:590-613`).
#[allow(clippy::too_many_arguments)]
#[must_use]
pub fn eos_convert_helm_results(
    helm_res: &[f64; NUM_HELM_RESULTS],
    _z: f64,
    _x: f64,
    abar: f64,
    zbar: f64,
    rho: f64,
    t: f64,
    _basic_flag: bool,
) -> (
    EosEvalOutput,
    [f64; NUM_EOS_BASIC_RESULTS],
    [f64; NUM_EOS_BASIC_RESULTS],
) {
    do_convert_helm_results(abar, zbar, rho, t, helm_res)
}

/// Evaluates the 26-channel `HELM` equation of state (`get_helm_for_eosdt` in
/// `eos/private/eos_helm_eval.f90:35-100`) using the built-in [`HelmTable`].
///
/// # Errors
/// Returns `Err(1)` if `(temp, den)` falls off the HELM table (`off_table`),
/// or `Err(ierr)` if `helmeos2` / `HelmTable::builtin` fails.
pub fn eval_helm_eos(
    temp: f64,
    den: f64,
    abar: f64,
    zbar: f64,
) -> Result<
    (
        EosEvalOutput,
        [f64; NUM_EOS_BASIC_RESULTS],
        [f64; NUM_EOS_BASIC_RESULTS],
    ),
    i32,
> {
    let table = HelmTable::builtin().map_err(|_| -1_i32)?;
    let config = HelmConfig::default();
    let mut helm_res = [0.0_f64; NUM_HELM_RESULTS];
    let mut out = EosEvalOutput::zeros(0);
    let mut d_dabar = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dzbar = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let off_table = get_helmeos_results_into(
        table,
        0.0,
        abar,
        zbar,
        den,
        spyres_math::log10(den),
        temp,
        spyres_math::log10(temp),
        &config,
        &mut helm_res,
        &mut out,
        &mut d_dabar,
        &mut d_dzbar,
    )?;
    if off_table {
        return Err(1);
    }
    out.res[I_FRAC_HELM] = 1.0;
    Ok((out, d_dabar, d_dzbar))
}

/// Evaluates `eval_helm_eos` across a batch of stellar zones in parallel when
/// `n_zones` exceeds the parallel threshold (`PARALLEL_ZONE_THRESHOLD = 64`).
///
/// # Errors
/// Returns `Err(-1)` if zone input lengths mismatch, or propagates the error
/// code from [`eval_helm_eos`] for any failing/off-table zone.
pub fn eval_helm_eos_zones(
    temps: &[f64],
    dens: &[f64],
    abars: &[f64],
    zbars: &[f64],
) -> Result<Vec<EosEvalOutput>, i32> {
    let n = temps.len();
    if dens.len() != n || abars.len() != n || zbars.len() != n {
        return Err(-1);
    }
    let eval_one = |i: usize| -> Result<EosEvalOutput, i32> {
        eval_helm_eos(temps[i], dens[i], abars[i], zbars[i])
            .map(|(out, _, _)| out)
    };
    if n >= PARALLEL_ZONE_THRESHOLD {
        (0..n).into_par_iter().map(eval_one).collect()
    } else {
        (0..n).map(eval_one).collect()
    }
}

#[cfg(test)]
mod tests {
    use super::get_helm_for_eosdt_into;
    use crate::helm::{HelmConfig, HelmTable};
    use crate::types::EosEvalOutput;

    #[test]
    fn test_get_helm_for_eosdt_into_fills_empty_and_reuses_capacity() {
        let ht = HelmTable::builtin().expect("builtin HELM");
        let cfg = HelmConfig::default();
        let xa = [0.7, 0.3];
        let z_int = [1_usize, 2_usize];
        let a_baryon = [1.0, 4.0];

        let mut empty_out = EosEvalOutput::zeros(0);
        let skip = get_helm_for_eosdt_into(
            ht,
            0.0,
            1.29,
            1.14,
            1.0,
            0.0,
            1.0e8,
            8.0,
            &xa,
            &z_int,
            &a_baryon,
            &cfg,
            &mut empty_out,
        )
        .expect("on-table HELM");
        assert!(!skip);
        assert_eq!(empty_out.d_dxa.len(), 2);

        let cap_before = empty_out.d_dxa.capacity();
        let ptr_before = empty_out.d_dxa.as_ptr();
        let skip2 = get_helm_for_eosdt_into(
            ht,
            0.0,
            1.29,
            1.14,
            10.0,
            1.0,
            1.0e8,
            8.0,
            &xa,
            &z_int,
            &a_baryon,
            &cfg,
            &mut empty_out,
        )
        .expect("reuse HELM buffer");
        assert!(!skip2);
        assert_eq!(empty_out.d_dxa.capacity(), cap_before);
        assert_eq!(empty_out.d_dxa.as_ptr(), ptr_before);
    }
}
