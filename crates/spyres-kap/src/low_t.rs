//! Low-temperature molecular/dust opacity evaluators (`kap_aesopus.f90` and `kapcn.f90`).
//!
//! Implements Marigo & Aringer (2009) `AESOPUS` (`AESOPUS_get`) and
//! Lederer & Aringer (2009) `kapCN` (`kapCN_get`).

use crate::loader::{kap_tables, AesopusData, AesopusZSet, KapCnData};
use crate::types::KapError;
use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_interp1d::interpolate_vector_pm;
use spyres_interp2d::{interp_evbicub_prevalidated_db, Interp2dError};
use spyres_math::{exp10, safe_log10};
use spyres_num::binary_search;

/// Evaluate bundled `AESOPUS_AGSS09` low-$T$ opacity at
/// `(Zref, X, XC, XN, XO, logRho, logT)` (`AESOPUS_get` in
/// `kap/private/kap_aesopus.f90`).
///
/// Returns `(kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if `(logR, logT)` lies outside the AESOPUS table bounds.
pub fn aesopus_get(
    zref: f64,
    x: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    let ka = &kap_tables()?.aesopus;
    aesopus_get_with_data(ka, zref, x, xc, xn, xo, log_rho, log_t)
}

/// Evaluate an explicit [`AesopusData`] low-$T$ opacity table at
/// `(Zref, X, XC, XN, XO, logRho, logT)` (`AESOPUS_get` in
/// `kap/private/kap_aesopus.f90:327-350`).
///
/// Returns `(kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if `(logR, logT)` lies outside `ka`'s bounds or
/// interpolation fails.
pub fn aesopus_get_with_data(
    ka: &AesopusData,
    zref: f64,
    x: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    let log_r = log_rho - 3.0 * log_t + 18.0;
    let res = aesopus_interp(ka, zref, x, xc, xn, xo, log_r, log_t)?;
    let kap = exp10(res[0]);
    let dlnkap_dln_rho = res[1];
    let dlnkap_dln_t = res[2] - 3.0 * res[1];
    Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
}

/// Interpolate AESOPUS opacity across reference metallicity `Zref`
/// (`AESOPUS_interp` in `kap/private/kap_aesopus.f90`).
#[allow(clippy::too_many_arguments)]
pub fn aesopus_interp(
    ka: &AesopusData,
    zref: f64,
    x: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    log_r: f64,
    log_t: f64,
) -> Result<[f64; 3], KapError> {
    let min_lr = ka.log_rs[0];
    let max_lr = ka.log_rs[ka.log_rs.len() - 1];
    let min_lt = ka.log_ts[0];
    let max_lt = ka.log_ts[ka.log_ts.len() - 1];
    if log_r < min_lr || log_r > max_lr || log_t < min_lt || log_t > max_lt {
        return Err(KapError::OutOfBounds(
            "AESOPUS_interp: logR, logT outside table bounds",
        ));
    }

    let num_zs = ka.zs.len();
    if zref <= ka.zs[0] {
        return aesopus_interp_fixed_zref(ka, 0, x, xc, xn, xo, log_r, log_t);
    }
    if zref >= ka.zs[num_zs - 1] {
        return aesopus_interp_fixed_zref(
            ka,
            num_zs - 1,
            x,
            xc,
            xn,
            xo,
            log_r,
            log_t,
        );
    }

    // `kap/private/kap_aesopus.f90:374-380`: require at least 3 Z values for Z interpolation
    if num_zs < 3 {
        return Err(KapError::TableIo(format!(
            "AESOPUS_interp: insufficient number of Z values for interpolation (need >= 3, got {num_zs})"
        )));
    }
    // `kap/private/kap_aesopus.f90:384-389`: on failed search (`NaN`/`None` ->
    // `-1` in `num_binary_search.dek:73-86`), upstream clamps `iZ = min(num_Zs-1,
    // max(-1, 2)) = 2` (0-based `1`, always in bounds when `num_zs >= 3`, #702).
    let iz = binary_search(&ka.zs, zref, None)
        .unwrap_or(0)
        .clamp(1, num_zs - 2);

    let mut raw_res = [[0.0_f64; 3]; 3];
    for (k, offset) in [iz - 1, iz, iz + 1].iter().enumerate() {
        raw_res[k] = aesopus_interp_fixed_zref(
            ka, *offset, x, xc, xn, xo, log_r, log_t,
        )?;
    }

    let x_old = &ka.log_zs[(iz - 1)..=(iz + 1)];
    let x_new = [safe_log10(zref)];
    let mut res = [0.0_f64; 3];
    for c in 0..3 {
        let v_old = [raw_res[0][c], raw_res[1][c], raw_res[2][c]];
        let v_new =
            interpolate_vector_pm(x_old, &v_old, &x_new).map_err(|_| {
                KapError::NumericalFailure("AESOPUS Z interp_pm failed")
            })?;
        res[c] = v_new[0];
    }
    Ok(res)
}

/// Interpolate AESOPUS opacity at a fixed `Zref` index
/// (`AESOPUS_interp_fixedZref` in `kap/private/kap_aesopus.f90`).
#[allow(clippy::too_many_arguments)]
pub fn aesopus_interp_fixed_zref(
    ka: &AesopusData,
    iz: usize,
    x: f64,
    xc: f64,
    xn: f64,
    xo: f64,
    log_r: f64,
    log_t: f64,
) -> Result<[f64; 3], KapError> {
    if ka.ts[iz].slices.is_empty() {
        return Err(KapError::MissingTable("AESOPUS Z table set not loaded"));
    }

    let zref = ka.zs[iz];
    let fco = safe_log10(xc / xo) - ka.fco_ref;
    let fc = safe_log10(xc / zref) - ka.fc_ref;
    let fn_val = safe_log10(xn / zref) - ka.fn_ref;

    let ts = &ka.ts[iz];
    let (ix, wx) = clipped_linear_weights(x, &ts.xs)?;
    let (ifco, wfco) = clipped_linear_weights(fco, &ts.fcos)?;
    let (ifc, wfc) = clipped_linear_weights(fc, &ts.fcs)?;
    let (ifn, wfn) = clipped_linear_weights(fn_val, &ts.fns)?;

    let mut res = [0.0_f64; 3];
    for corner in 0..16 {
        let (i, j, k, l) = (
            (corner >> 3) & 1,
            (corner >> 2) & 1,
            (corner >> 1) & 1,
            corner & 1,
        );
        let w = wx[i] * wfco[j] * wfc[k] * wfn[l];
        if w == 0.0 {
            continue;
        }
        let raw = aesopus_interp_rt(
            ka,
            ts,
            ix + i,
            ifco + j,
            ifc + k,
            ifn + l,
            log_r,
            log_t,
        )?;
        res[0] += w * raw[0];
        res[1] += w * raw[1];
        res[2] += w * raw[2];
    }
    Ok(res)
}

/// Compute clipped piecewise-linear interpolation index and weights
/// (`clipped_linear_weights` in `kap/private/kap_aesopus.f90`).
pub fn clipped_linear_weights(
    val: f64,
    vec: &[f64],
) -> Result<(usize, [f64; 2]), KapError> {
    // `kap/private/kap_aesopus.f90:529-545` + `num/public/num_binary_search.dek:73-86`:
    // `NaN` (or unbracketed `val` on non-monotonic tables) makes `binary_search`
    // return `loc = -1`, reading `vec(-1)`/`vec(0)` out of bounds
    // (`#169`, `#702`, `#1252`).
    if val.is_nan() {
        return Err(KapError::OutOfBounds(
            "clipped_linear_weights: NaN input would read vec(-1) OOB in MESA binary_search (#43, #702, #1252)",
        ));
    }
    let len = vec.len();
    if val <= vec[0] {
        return Ok((0, [1.0, 0.0]));
    }
    if val >= vec[len - 1] {
        return Ok((len - 1, [1.0, 0.0]));
    }
    let loc = binary_search(vec, val, Some(len / 2))
        .filter(|&k| k + 1 < len)
        .ok_or(KapError::OutOfBounds(
            "clipped_linear_weights: binary_search failed (`vec(-1)` OOB in kap_aesopus.f90:544-545, #43, #702, #1252)",
        ))?;
    let w2 = (val - vec[loc]) / (vec[loc + 1] - vec[loc]);
    let w1 = 1.0 - w2;
    Ok((loc, [w1, w2]))
}

/// Evaluate bicubic AESOPUS opacity at `(logR, logT)`
/// (`AESOPUS_interp_RT` in `kap/private/kap_aesopus.f90`).
#[allow(clippy::too_many_arguments)]
pub fn aesopus_interp_rt(
    ka: &AesopusData,
    ts: &AesopusZSet,
    ix: usize,
    ico: usize,
    ic: usize,
    in_: usize,
    log_r: f64,
    log_t: f64,
) -> Result<[f64; 3], KapError> {
    let n_fco = ts.fcos.len();
    let n_fc = ts.fcs.len();
    let n_fn = ts.fns.len();
    let flat_idx = ((ix * n_fco + ico) * n_fc + ic) * n_fn + in_;
    let slice = &ts.slices[flat_idx];
    let (kap1, ilinx, iliny) = slice.spline_data(&ka.log_rs, &ka.log_ts)?;
    eval_evbicub_kap(
        log_r,
        log_t,
        &ka.log_rs,
        &ka.log_ts,
        *ilinx,
        *iliny,
        kap1,
        "interp_evbicub_db failed in AESOPUS",
    )
}

/// Evaluate prevalidated PSPLINE bicubic coefficients for low-$T$ tables
/// (`AESOPUS_interp_RT` / `kapCN_interp_RT`).
#[allow(clippy::too_many_arguments)]
pub fn eval_evbicub_kap(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
    coeffs: &[[f64; 4]],
    err_ctx: &'static str,
) -> Result<[f64; 3], KapError> {
    match interp_evbicub_prevalidated_db(xget, yget, x, y, ilinx, iliny, coeffs) {
        Ok(ev) => Ok([ev.f, ev.df_dx, ev.df_dy]),
        // `interp_2d/private/bicub_db.f:2092,2108,2132,2152` (`herm2xy_db`):
        // `NaN` bypasses `<` / `>` checks and hits implicit `int(NaN)` ->
        // `x(-2147483648)` / `y(-2147483648)` OOB SIGSEGV (`#169`, #1242).
        Err(Interp2dError::NonFiniteInput) => Err(KapError::NumericalFailure(
            "non-finite input would hit herm2xy_db int(NaN) SIGSEGV in AESOPUS (#43, #1242)",
        )),
        Err(_) => Err(KapError::NumericalFailure(err_ctx)),
    }
}

/// Evaluate `kapCN` low-$T$ opacity at `(Z, X, fC, fN, logRho, logT)`
/// (`kapCN_get` in `kap/private/kapcn.f90`).
///
/// Returns `(kap, dlnkap_dln_rho, dlnkap_dln_t)`.
///
/// # Errors
/// Returns [`KapError`] if `(logR, logT)` lies outside the `kapCN` table bounds.
pub fn kapcn_get(
    z: f64,
    x: f64,
    fc: f64,
    fn_val: f64,
    log_rho: f64,
    log_t: f64,
) -> Result<(f64, f64, f64), KapError> {
    let kcn = &kap_tables()?.kap_cn;
    let log_r = log_rho - 3.0 * log_t + 18.0;
    let res = kapcn_interp(kcn, z, x, fc, fn_val, log_r, log_t)?;
    let kap = exp10(res[0]);
    let dlnkap_dln_rho = res[1];
    let dlnkap_dln_t = res[2] - 3.0 * res[1];
    Ok((kap, dlnkap_dln_rho, dlnkap_dln_t))
}

/// Check whether `(logR, logT)` lies outside the `kapCN` table domain
/// (`outside_R_and_T_bounds` in `kap/private/kapcn.f90:310-315`).
#[must_use]
pub fn outside_r_and_t_bounds(kcn: &KapCnData, log_r: f64, log_t: f64) -> bool {
    log_r < kcn.log_rs[0]
        || log_r > kcn.log_rs[kcn.log_rs.len() - 1]
        || log_t < kcn.log_ts[0]
        || log_t > kcn.log_ts[kcn.log_ts.len() - 1]
}

/// Interpolate `kapCN` opacity across `(Z, X, fC, fN, logR, logT)`
/// (`kapCN_interp` in `kap/private/kapcn.f90`).
pub fn kapcn_interp(
    kcn: &KapCnData,
    z: f64,
    x: f64,
    fc: f64,
    fn_val: f64,
    log_r: f64,
    log_t: f64,
) -> Result<[f64; 3], KapError> {
    if outside_r_and_t_bounds(kcn, log_r, log_t) {
        return Err(KapError::OutOfBounds(
            "kapCN_interp: logR, logT outside table bounds",
        ));
    }
    let num_zs = kcn.zs.len();
    let my_z = f_max_mesa(f_min_mesa(z, kcn.zs[num_zs - 1]), kcn.zs[0]);
    // In 1-based Fortran: iZ = max(2, min(iZ, num_kapCN_Zs - 2)); in 0-based: 1..=num_zs-3
    let iz = binary_search(&kcn.zs, z, None)
        .unwrap_or(0)
        .clamp(1, num_zs - 3);

    if z == kcn.zs[iz] {
        return kapcn_interp_fixed_z(kcn, iz, x, fc, fn_val, log_r, log_t);
    }

    let mut res_z = [[0.0_f64; 3]; 4];
    let mut log_z_ary = [0.0_f64; 4];
    for (k, &izz) in [iz - 1, iz, iz + 1, iz + 2].iter().enumerate() {
        res_z[k] = kapcn_interp_fixed_z(kcn, izz, x, fc, fn_val, log_r, log_t)?;
        log_z_ary[k] = spyres_math::log10(kcn.zs[izz]);
    }
    let x_new = [spyres_math::log10(my_z)];
    let mut result = [0.0_f64; 3];
    for c in 0..3 {
        let v_old = [res_z[0][c], res_z[1][c], res_z[2][c], res_z[3][c]];
        let v_new = interpolate_vector_pm(&log_z_ary, &v_old, &x_new).map_err(
            |_| KapError::NumericalFailure("kapCN Z interp_pm failed"),
        )?;
        result[c] = v_new[0];
    }
    Ok(result)
}

/// Compute 3-point Lagrange interpolation weights
/// (`interp` in `kap/private/kapcn.f90`).
#[must_use]
pub fn lagrange_3pt_weights(a: &[f64; 3], x: f64) -> [f64; 3] {
    let mut b = [1.0_f64; 3];
    for i in 0..3 {
        for j in 0..3 {
            if j != i {
                b[i] = (b[i] * (x - a[j])) / (a[i] - a[j]);
            }
        }
    }
    b
}

/// Interpolate `kapCN` opacity at fixed metallicity index `iz`
/// (`kapCN_interp_fixedZ` in `kap/private/kapcn.f90`).
pub fn kapcn_interp_fixed_z(
    kcn: &KapCnData,
    iz: usize,
    x: f64,
    fc: f64,
    fn_val: f64,
    log_r: f64,
    log_t: f64,
) -> Result<[f64; 3], KapError> {
    let zset = &kcn.z_sets[iz];
    // Mirror Fortran `max(min(val, hi), lo)` (`kapcn.o:0x216d..0x2207`): x86
    // `minsd hi, val` returns `hi` when `val` is `NaN` (`#1148`).
    let my_x = f_max_mesa(f_min_mesa(x, kcn.xs[2]), kcn.xs[0]);
    let my_fc = f_max_mesa(f_min_mesa(fc, zset.fcs[6]), zset.fcs[0]);
    let my_fn = f_max_mesa(f_min_mesa(fn_val, zset.fns[2]), zset.fns[0]);

    // In 1-based Fortran: ifC = max(2, min(ifC, 6)); in 0-based: 1..=5
    let ifc = binary_search(&zset.fcs, my_fc, None)
        .unwrap_or(0)
        .clamp(1, 5);

    let wx = lagrange_3pt_weights(&kcn.xs, my_x);
    let wfn = lagrange_3pt_weights(&zset.fns, my_fn);
    let fc_sub = [zset.fcs[ifc - 1], zset.fcs[ifc], zset.fcs[ifc + 1]];
    let wfc = lagrange_3pt_weights(&fc_sub, my_fc);

    let mut result = [0.0_f64; 3];
    for (i, &w_fn) in wfn.iter().enumerate() {
        for (j, &w_x) in wx.iter().enumerate() {
            for (n, &w_fc) in wfc.iter().enumerate() {
                // 0-based tbl index corresponding to Fortran 1-based: 21*(i-1) + 7*(j-1) + (ifC+n-2)
                let tbl_idx = 21 * i + 7 * j + (ifc + n - 1);
                let (kap1, ilinx, iliny) =
                    zset.spline_data(tbl_idx, &kcn.log_rs, &kcn.log_ts)?;
                let res = match interp_evbicub_prevalidated_db(
                    log_r,
                    log_t,
                    &kcn.log_rs,
                    &kcn.log_ts,
                    *ilinx,
                    *iliny,
                    kap1,
                ) {
                    Ok(ev) => [ev.f, ev.df_dx, ev.df_dy],
                    // `interp_2d/private/bicub_db.f:2092,2108,2132,2152` (`herm2xy_db`):
                    // `NaN` bypasses `<` / `>` checks and hits implicit `int(NaN)`
                    // (`x(-2147483648)` OOB SIGSEGV; measured via `--probe kapcn_logr_nan`
                    // on `libkap.a`, `#169`, #1242).
                    Err(Interp2dError::NonFiniteInput) => {
                        return Err(KapError::NumericalFailure(
                            "non-finite input would hit herm2xy_db int(NaN) SIGSEGV in kapCN (#43, #1242)",
                        ));
                    }
                    // `kap/private/kapcn.f90:361-362,406-412` +
                    // `interp_2d/public/interp_2d_lib_db.f90:168-169`:
                    // `kapCN_interp_RT` ignores `ierr /= 0` and copies uninitialized `res`.
                    Err(Interp2dError::OutOfRange { .. }) => {
                        return Err(KapError::OutOfBounds(
                            "kapCN_interp_RT out of range would read uninitialized res (#43, #1265)",
                        ));
                    }
                    Err(_) => {
                        return Err(KapError::NumericalFailure(
                            "interp_evbicub_db failed in kapCN",
                        ));
                    }
                };
                let w = w_fn * w_x * w_fc;
                result[0] += w * res[0];
                result[1] += w * res[1];
                result[2] += w * res[2];
            }
        }
    }
    Ok(result)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_kapcn_interp_fixed_z_oob_returns_out_of_bounds_error_1265() {
        let kcn = &kap_tables().unwrap().kap_cn;
        assert!(matches!(
            kapcn_interp_fixed_z(kcn, 0, 0.7, 1.0, 1.0, -30.0, 3.5),
            Err(KapError::OutOfBounds(_))
        ));
    }
}
