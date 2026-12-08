//! Full `HELM` equation-of-state evaluation (`helmeos2` and `HelmConfig`).
//!
//! This module ports `eos/private/helm.f90`, `eos/private/helm_sum_totals.dek`,
//! `eos/private/helm_gammas.dek`, and `eos/private/helm_store_results.dek`.

use spyres_const::CLIGHT;
use spyres_utils::is_bad;

use crate::helm::components::{eval_ideal_ions, eval_radiation, HelmThermoVar};
use crate::helm::coulomb::eval_helm_coulomb;
use crate::helm::elec_pos::eval_electron_positron;
use crate::helm::table::HelmTable;
use crate::helm::{
    H_CHID, H_CHIT, H_CP, H_CS, H_CV, H_DCHIDDA, H_DCHIDDD, H_DCHIDDT,
    H_DCHIDDZ, H_DCHITDA, H_DCHITDD, H_DCHITDT, H_DCHITDZ, H_DCPDA, H_DCPDD,
    H_DCPDT, H_DCPDZ, H_DCVDA, H_DCVDD, H_DCVDT, H_DCVDZ, H_DEA, H_DED, H_DEDA,
    H_DEDD, H_DEDT, H_DEDZ, H_DET, H_DETAA, H_DETAD, H_DETAT, H_DETAZ, H_DEZ,
    H_DGAM1DA, H_DGAM1DD, H_DGAM1DT, H_DGAM1DZ, H_DGAM2DA, H_DGAM2DD,
    H_DGAM2DT, H_DGAM2DZ, H_DGAM3DA, H_DGAM3DD, H_DGAM3DT, H_DGAM3DZ, H_DNABDA,
    H_DNABDD, H_DNABDT, H_DNABDZ, H_DPA, H_DPD, H_DPGASA, H_DPGASD, H_DPGASDD,
    H_DPGASDT, H_DPGAST, H_DPGASZ, H_DPRADD, H_DPRADT, H_DPT, H_DPZ, H_DSA,
    H_DSD, H_DSDA, H_DSDD, H_DSDT, H_DSDZ, H_DST, H_DSTA, H_DSTT, H_DSTZ,
    H_DSZ, H_DXNEA, H_DXNED, H_DXNET, H_DXNEZ, H_EGAS, H_ERAD, H_ETAELE,
    H_ETOT, H_GAM1, H_GAM2, H_GAM3, H_NABAD, H_PGAS, H_PLASG, H_PRAD, H_PTOT,
    H_SGAS, H_SRAD, H_STOT, H_VALID, H_XNE, H_XNI, NUM_HELM_RESULTS,
};
use crate::types::EosError;

/// Configuration parameters for the `HELM` equation of state (`eos.defaults`).
#[derive(
    Debug, Clone, Copy, PartialEq, serde::Serialize, serde::Deserialize,
)]
pub struct HelmConfig {
    /// Temperature threshold ($\mathrm{K}$) below which Coulomb terms roll off.
    pub coulomb_temp_cut: f64,
    /// Density threshold ($\mathrm{g\,cm^{-3}}$) below which Coulomb terms
    /// roll off.
    pub coulomb_den_cut: f64,
    /// Include blackbody radiation pressure, energy, and entropy.
    pub include_radiation: bool,
    /// Include electron-positron biquintic/bicubic table contributions.
    pub include_elec_pos: bool,
    /// Clip out-of-bounds $(\rho Y_e, T)$ queries to `HELM` table boundaries.
    pub clip_to_table_boundaries: bool,
}

impl Default for HelmConfig {
    fn default() -> Self {
        Self {
            coulomb_temp_cut: -1.0e99,
            coulomb_den_cut: -1.0e99,
            include_radiation: true,
            include_elec_pos: true,
            // Match upstream MESA eos/private/helm.f90:191-212: do not silently
            // clip out-of-bounds (rho*Ye, T) queries unless explicitly enabled.
            clip_to_table_boundaries: false,
        }
    }
}

/// Evaluates the raw 409-element `HELM` result vector (`helmeos2` in
/// `eos/private/helm.f90:37-69`) by delegating directly to [`helmeos2aux`].
///
/// # Errors
/// Returns `Err(ierr)` if out of bounds (`1`) or thermodynamically inconsistent
/// (`-1`: `gam1_gas < 0`, gas/total `dfk < 0`, or non-finite `gam3`).
#[allow(clippy::too_many_arguments)]
pub fn helmeos2(
    table: &HelmTable,
    temp_in: f64,
    log_temp_in: f64,
    den_in: f64,
    log_den_in: f64,
    abar: f64,
    zbar: f64,
    config: &HelmConfig,
) -> Result<([f64; NUM_HELM_RESULTS], bool), i32> {
    let mut res = [0.0_f64; NUM_HELM_RESULTS];
    let off_table = helmeos2aux(
        table,
        temp_in,
        log_temp_in,
        den_in,
        log_den_in,
        abar,
        zbar,
        config,
        &mut res,
    )?;
    Ok((res, off_table))
}

/// Core `HELM` evaluator (`helmeos2aux` in `eos/private/helm.f90:72-303`)
/// mutating `helm_res` in place and respecting
/// `table.with_coulomb_corrections` and `table.{templo,temphi,denlo,denhi}`.
///
/// # Errors
/// Returns `Err(ierr)` if out of bounds (`1`) or thermodynamically inconsistent
/// (`-1`).
#[allow(clippy::too_many_arguments)]
pub fn helmeos2aux(
    table: &HelmTable,
    temp_in: f64,
    log_temp_in: f64,
    den_in: f64,
    log_den_in: f64,
    abar: f64,
    zbar: f64,
    config: &HelmConfig,
    helm_res: &mut [f64; NUM_HELM_RESULTS],
) -> Result<bool, i32> {
    let ytot1 = 1.0 / abar;
    let ye = ytot1 * zbar;

    let temp = temp_in;
    let log_temp = log_temp_in;
    let den = den_in;
    let din = ye * den;
    // Mirrors upstream's argument list and return value; neither changes
    // the result (`eos/private/helm.f90:159`).
    let _ = log_den_in;
    let off_table = false;

    let skip_elec_pos = !config.include_elec_pos;
    if !skip_elec_pos {
        // Upstream never clips and never sets `off_table`: the
        // `clip_to_table_boundaries` argument is unused, and an out-of-range
        // point returns `ierr = 1` (`eos/private/helm.f90:192-212`).
        if temp < table.templo
            || din < table.denlo
            || temp > table.temphi
            || din > table.denhi
        {
            return Err(1);
        }
    }
    if abar < 0.0 {
        return Err(1);
    }

    let (prad, erad, srad) =
        eval_radiation(temp, den, config.include_radiation);
    let (pion, eion, sion, xni, _etaion) = eval_ideal_ions(temp, den, abar);
    let (pele, eele, sele, etaele, xnefer) = eval_electron_positron(
        table,
        temp,
        log_temp,
        den,
        abar,
        zbar,
        config.include_elec_pos,
    )?;

    let (pcoul, ecoul, scoul, plasg) =
        if table.with_coulomb_corrections && !skip_elec_pos {
            eval_helm_coulomb(
                temp,
                den,
                abar,
                zbar,
                &xni,
                &pion,
                config.coulomb_temp_cut,
                config.coulomb_den_cut,
            )?
        } else {
            (
                HelmThermoVar::default(),
                HelmThermoVar::default(),
                HelmThermoVar::default(),
                0.0,
            )
        };

    let pgas = pion.add(&pele).add(&pcoul);
    let egas = eion.add(&eele).add(&ecoul);
    let sgas = sion.add(&sele).add(&scoul);
    if pgas.val < 1.0e-20 || egas.val < 1.0e-20 || sgas.val < 1.0e-20 {
        return Err(1);
    }

    let pres = prad.add(&pgas);
    let ener = erad.add(&egas);
    let entr = srad.add(&sgas);

    store_gammas_and_results(
        temp, den, &pres, &ener, &entr, &pgas, &egas, &sgas, &prad, &erad,
        &srad, &etaele, &xni, &xnefer, plasg, helm_res,
    )?;
    // Upstream `eos/private/helm.f90:296` leaves `helm_res(h_crp:h_valid) = 0`.
    helm_res[393..H_VALID].fill(0.0);
    Ok(off_table)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn store_gammas_and_results(
    temp: f64,
    den: f64,
    pres: &HelmThermoVar,
    ener: &HelmThermoVar,
    entr: &HelmThermoVar,
    pgas: &HelmThermoVar,
    egas: &HelmThermoVar,
    sgas: &HelmThermoVar,
    prad: &HelmThermoVar,
    erad: &HelmThermoVar,
    srad: &HelmThermoVar,
    etaele: &HelmThermoVar,
    xni: &HelmThermoVar,
    xnefer: &HelmThermoVar,
    plasg: f64,
    res: &mut [f64; NUM_HELM_RESULTS],
) -> Result<(), i32> {
    let tempinv = 1.0 / temp;
    let deninv = 1.0 / den;
    let clight2 = CLIGHT * CLIGHT;

    // Gas-only consistency checks (`eos/private/helm_gammas.dek:11-127`).
    let presinv_gas = 1.0 / pgas.val;
    let ww_gas = temp * presinv_gas;
    let chit_gas = ww_gas * pgas.dt;
    let chid_gas = (den * presinv_gas) * pgas.dd;
    let cv_gas = egas.dt;
    let ww_g = pgas.val * deninv;
    let zz_g = 1.0 / cv_gas;
    let z_g = tempinv * zz_g;
    let xx_g = chit_gas * z_g;
    let x_gas = ww_g * xx_g;
    let gam1_gas = chit_gas * x_gas + chid_gas;
    if gam1_gas < 0.0 {
        return Err(-1);
    }
    let x_gas_cs = egas.val + clight2;
    let z_gas_cs = 1.0 + x_gas_cs * den * presinv_gas;
    let xx_gas_cs = 1.0 / z_gas_cs;
    let dfk_gas = gam1_gas * xx_gas_cs;
    if dfk_gas < 0.0 {
        return Err(-1);
    }

    let presinv = 1.0 / pres.val;

    // Match upstream eos/private/helm_gammas.dek:140-246 operation-for-operation.
    let ww = temp * presinv;
    let yy = -ww * presinv * pres.dt;
    let chit = ww * pres.dt;
    let dchitdd = yy * pres.dd + ww * pres.ddt;
    let dchitdt = yy * pres.dt + ww * pres.dtt + pres.dt * presinv;
    let dchitda = yy * pres.da + ww * pres.dta;
    let dchitdz = yy * pres.dz + ww * pres.dtz;

    let ww = den * presinv;
    let yy = -ww * presinv * pres.dd;
    let chid = ww * pres.dd;
    let dchiddd = yy * pres.dd + ww * pres.ddd + pres.dd * presinv;
    let dchiddt = yy * pres.dt + ww * pres.ddt;
    let dchidda = yy * pres.da + ww * pres.dda;
    let dchiddz = yy * pres.dz + ww * pres.ddz;

    let cv = ener.dt;
    let dcvdd = ener.ddt;
    let dcvdt = ener.dtt;
    let dcvda = ener.dta;
    let dcvdz = ener.dtz;

    let ww = pres.val * deninv;
    let yy = -ww * deninv;
    let zz = 1.0 / cv;
    let z = tempinv * zz;
    let xx = chit * z;
    let x = ww * xx;
    let dfk = xx * zz;

    let gam3 = x + 1.0;
    let dgam3dd =
        (pres.dd * deninv + yy) * xx + (dchitdd * z - dfk * dcvdd) * ww;
    let dgam3dt = (pres.dt * deninv - ww * tempinv) * xx
        + (dchitdt * z - dfk * dcvdt) * ww;
    let dgam3da = pres.da * deninv * xx + (dchitda * z - dfk * dcvda) * ww;
    let dgam3dz = pres.dz * deninv * xx + (dchitdz * z - dfk * dcvdz) * ww;
    if is_bad(gam3) {
        return Err(-1);
    }

    let gam1 = chit * x + chid;
    let dgam1dd = dchitdd * x + chit * dgam3dd + dchiddd;
    let dgam1dt = dchitdt * x + chit * dgam3dt + dchiddt;
    let dgam1da = dchitda * x + chit * dgam3da + dchidda;
    let dgam1dz = dchitdz * x + chit * dgam3dz + dchiddz;

    let z = 1.0 / gam1;
    let nabad = x * z;
    let dnabdd = (dgam3dd - nabad * dgam1dd) * z;
    let dnabdt = (dgam3dt - nabad * dgam1dt) * z;
    let dnabda = (dgam3da - nabad * dgam1da) * z;
    let dnabdz = (dgam3dz - nabad * dgam1dz) * z;

    let ww = 1.0 - nabad;
    let gam2 = 1.0 / ww;
    let z = gam2 * gam2;
    let dgam2dd = z * dnabdd;
    let dgam2dt = z * dnabdt;
    let dgam2da = z * dnabda;
    let dgam2dz = z * dnabdz;

    let z = 1.0 / chid;
    let ww = gam1 * z;
    let yy = -ww * z * cv;
    let zz = cv * z;
    let cp = cv * ww;
    let dcpdd = dcvdd * ww + zz * dgam1dd + yy * dchiddd;
    let dcpdt = dcvdt * ww + zz * dgam1dt + yy * dchiddt;
    let dcpda = dcvda * ww + zz * dgam1da + yy * dchidda;
    let dcpdz = dcvdz * ww + zz * dgam1dz + yy * dchiddz;

    let x_cs = ener.val + clight2;
    let z_cs = 1.0 + x_cs * den * presinv;
    let dfk_cs = gam1 * (1.0 / z_cs);
    if dfk_cs < 0.0 {
        return Err(-1);
    }
    let cs = CLIGHT * dfk_cs.sqrt();

    res[H_PTOT - 1] = pres.val;
    res[H_DPD - 1] = pres.dd;
    res[H_DPT - 1] = pres.dt;
    res[H_DPA - 1] = pres.da;
    res[H_DPZ - 1] = pres.dz;
    res[H_ETOT - 1] = ener.val;
    res[H_DED - 1] = ener.dd;
    res[H_DET - 1] = ener.dt;
    res[H_DEA - 1] = ener.da;
    res[H_DEZ - 1] = ener.dz;
    res[H_DEDD - 1] = ener.ddd;
    res[H_DEDT - 1] = ener.ddt;
    res[H_DEDA - 1] = ener.dda;
    res[H_DEDZ - 1] = ener.ddz;
    res[H_STOT - 1] = entr.val;
    res[H_DSD - 1] = entr.dd;
    res[H_DST - 1] = entr.dt;
    res[H_DSA - 1] = entr.da;
    res[H_DSZ - 1] = entr.dz;
    res[H_DSDD - 1] = entr.ddd;
    res[H_DSDT - 1] = entr.ddt;
    res[H_DSDA - 1] = entr.dda;
    res[H_DSDZ - 1] = entr.ddz;
    res[H_DSTT - 1] = entr.dtt;
    res[H_DSTA - 1] = entr.dta;
    res[H_DSTZ - 1] = entr.dtz;

    res[H_PGAS - 1] = pgas.val;
    res[H_DPGASD - 1] = pgas.dd;
    res[H_DPGAST - 1] = pgas.dt;
    res[H_DPGASA - 1] = pgas.da;
    res[H_DPGASZ - 1] = pgas.dz;
    res[H_DPGASDD - 1] = pgas.ddd;
    res[H_DPGASDT - 1] = pgas.ddt;
    res[H_EGAS - 1] = egas.val;
    res[H_SGAS - 1] = sgas.val;

    res[H_PRAD - 1] = prad.val;
    res[H_DPRADD - 1] = prad.dd;
    res[H_DPRADT - 1] = prad.dt;
    res[H_ERAD - 1] = erad.val;
    res[H_SRAD - 1] = srad.val;

    res[H_ETAELE - 1] = etaele.val;
    res[H_DETAD - 1] = etaele.dd;
    res[H_DETAT - 1] = etaele.dt;
    res[H_DETAA - 1] = etaele.da;
    res[H_DETAZ - 1] = etaele.dz;
    res[H_XNI - 1] = xni.val;
    res[H_XNE - 1] = xnefer.val;
    res[H_DXNED - 1] = xnefer.dd;
    res[H_DXNET - 1] = xnefer.dt;
    res[H_DXNEA - 1] = xnefer.da;
    res[H_DXNEZ - 1] = xnefer.dz;
    res[H_PLASG - 1] = plasg;

    res[H_CHIT - 1] = chit;
    res[H_DCHITDD - 1] = dchitdd;
    res[H_DCHITDT - 1] = dchitdt;
    res[H_DCHITDA - 1] = dchitda;
    res[H_DCHITDZ - 1] = dchitdz;
    res[H_CHID - 1] = chid;
    res[H_DCHIDDD - 1] = dchiddd;
    res[H_DCHIDDT - 1] = dchiddt;
    res[H_DCHIDDA - 1] = dchidda;
    res[H_DCHIDDZ - 1] = dchiddz;
    res[H_CV - 1] = cv;
    res[H_DCVDD - 1] = dcvdd;
    res[H_DCVDT - 1] = dcvdt;
    res[H_DCVDA - 1] = dcvda;
    res[H_DCVDZ - 1] = dcvdz;
    res[H_CP - 1] = cp;
    res[H_DCPDD - 1] = dcpdd;
    res[H_DCPDT - 1] = dcpdt;
    res[H_DCPDA - 1] = dcpda;
    res[H_DCPDZ - 1] = dcpdz;
    res[H_GAM1 - 1] = gam1;
    res[H_DGAM1DD - 1] = dgam1dd;
    res[H_DGAM1DT - 1] = dgam1dt;
    res[H_DGAM1DA - 1] = dgam1da;
    res[H_DGAM1DZ - 1] = dgam1dz;
    res[H_GAM2 - 1] = gam2;
    res[H_DGAM2DD - 1] = dgam2dd;
    res[H_DGAM2DT - 1] = dgam2dt;
    res[H_DGAM2DA - 1] = dgam2da;
    res[H_DGAM2DZ - 1] = dgam2dz;
    res[H_GAM3 - 1] = gam3;
    res[H_DGAM3DD - 1] = dgam3dd;
    res[H_DGAM3DT - 1] = dgam3dt;
    res[H_DGAM3DA - 1] = dgam3da;
    res[H_DGAM3DZ - 1] = dgam3dz;
    res[H_NABAD - 1] = nabad;
    res[H_DNABDD - 1] = dnabdd;
    res[H_DNABDT - 1] = dnabdt;
    res[H_DNABDA - 1] = dnabda;
    res[H_DNABDZ - 1] = dnabdz;
    res[H_CS - 1] = cs;
    Ok(())
}

/// Evaluates `Get_HELM_Results` (`eos/private/eos_helm_eval.f90:313-359`)
/// verbatim into caller-supplied `helm_res`, returning `Ok(off_table)` or raw
/// upstream `Err(ierr)` (`-2`, `-3`, or `helmeos2` error code) after setting
/// `helm_res[H_VALID - 1] = 1.0`.
#[allow(clippy::too_many_arguments)]
pub fn get_helm_results_into(
    table: &HelmTable,
    abar: f64,
    zbar: f64,
    rho_in: Option<f64>,
    log_rho_in: Option<f64>,
    t_in: Option<f64>,
    log_t_in: Option<f64>,
    config: &HelmConfig,
    helm_res: &mut [f64; NUM_HELM_RESULTS],
) -> Result<bool, i32> {
    let t = match (t_in, log_t_in) {
        (Some(t), _) => t,
        (None, Some(lt)) => spyres_math::exp10(lt),
        (None, None) => return Err(-2),
    };
    let log_t = log_t_in.unwrap_or_else(|| spyres_math::log10(t));

    let rho = match (rho_in, log_rho_in) {
        (Some(r), _) => r,
        (None, Some(lr)) => spyres_math::exp10(lr),
        (None, None) => return Err(-3),
    };
    let log_rho = log_rho_in.unwrap_or_else(|| spyres_math::log10(rho));

    let clipped_cfg = HelmConfig {
        clip_to_table_boundaries: true,
        ..*config
    };
    let res = helmeos2aux(
        table,
        t,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        &clipped_cfg,
        helm_res,
    );
    helm_res[H_VALID - 1] = 1.0;
    res
}

/// Evaluates `HELM` directly with optional linear/log10 `rho` and `t` arguments
/// (`Get_HELM_Results` in `eos/private/eos_helm_eval.f90:313-359`).
#[allow(clippy::too_many_arguments)]
pub fn get_helm_results(
    table: &HelmTable,
    abar: f64,
    zbar: f64,
    rho_in: Option<f64>,
    log_rho_in: Option<f64>,
    t_in: Option<f64>,
    log_t_in: Option<f64>,
    config: &HelmConfig,
) -> Result<([f64; NUM_HELM_RESULTS], bool), EosError> {
    let mut res = [0.0_f64; NUM_HELM_RESULTS];
    match get_helm_results_into(
        table, abar, zbar, rho_in, log_rho_in, t_in, log_t_in, config, &mut res,
    ) {
        Ok(off_table) => Ok((res, off_table)),
        Err(-2) => Err(EosError::InvalidState {
            context: "get_helm_results",
            detail: "both T and log10(T) omitted (ierr=-2)".to_string(),
        }),
        Err(-3) => Err(EosError::InvalidState {
            context: "get_helm_results",
            detail: "both Rho and log10(Rho) omitted (ierr=-3)".to_string(),
        }),
        Err(code) => Err(EosError::OffTable {
            context: "get_helm_results",
            detail: format!("helmeos2 returned ierr={code}"),
        }),
    }
}

/// Public MESA wrapper matching `eos_get_helm_results`
/// (`eos/public/eos_lib.f90:539-584`).
#[allow(clippy::too_many_arguments)]
pub fn eos_get_helm_results(
    table: &HelmTable,
    _x: f64,
    abar: f64,
    zbar: f64,
    rho_in: Option<f64>,
    log_rho_in: Option<f64>,
    t_in: Option<f64>,
    log_t_in: Option<f64>,
    config: &HelmConfig,
) -> Result<[f64; NUM_HELM_RESULTS], EosError> {
    let (res, _off_table) = get_helm_results(
        table, abar, zbar, rho_in, log_rho_in, t_in, log_t_in, config,
    )?;
    Ok(res)
}

/// Public alias mirroring `helmeos2_eval` (`eos/public/eos_lib.f90:224-242`).
#[allow(clippy::too_many_arguments)]
pub fn helmeos2_eval(
    table: &HelmTable,
    t: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    config: &HelmConfig,
) -> Result<([f64; NUM_HELM_RESULTS], bool), i32> {
    helmeos2(table, t, log_t, rho, log_rho, abar, zbar, config)
}
