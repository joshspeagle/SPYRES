// SPDX-License-Identifier: GPL-3.0-or-later
//! 4D Tabulated Equation of State (`OPAL/SCVH` and `FreeEOS`) evaluation (`tables_4d`).
//!
//! Ports the 2D bicubic $(\log_{10} Q, \log_{10} T)$ spline tables and $(X, Z)$
//! composition interpolation from upstream MESA `eosdt_load_tables.f90` and
//! `eosdt_eval.f90` (`Get1_eosdt_Results`, `Get1_eosdt_for_X`, `Eval_Xtable`,
//! `Do_EoS_Interpolations`, `Get_FreeEOS_alfa`, and `get_opal_scvh_alfa_and_partials`).

pub mod blend_alfa;
pub mod load_unwired;
pub mod slice_cache;
pub mod spline;
pub mod table_io;
pub mod table_set;

pub use blend_alfa::{
    get_free_eos_alfa, get_opal_scvh_alfa_and_partials, FreeEosConfig,
    OpalScvhConfig,
};
pub use spline::{
    check_xeos_interpolation_data, do_eos_interpolations, eval_xtable,
    eval_xtable_16, locate_log_q, locate_log_t, make_xeos_interpolation_data,
    EosDtTableKind, EosDtVertex, EosDtXzTable, NUM_EOS_TABLE_VALS,
};
pub use table_set::{
    clear_eos_files_loaded, eosdt_relative_data_path, eosdt_table_stem,
    eosdt_table_stem_with_controls, format_xz_str, get_eosdt_table_filenames,
    num_eos_files_loaded, validate_bundled_eosdt_table_controls, DtXzInfo,
    EosDtTableSet,
};

use crate::types::{
    EosError, EosEvalOutput, I_FRAC_FREE_EOS, I_FRAC_HELM, I_FRAC_OPAL_SCVH,
    I_LATENT_DDLNRHO, I_LN_E, I_LN_PGAS, I_LN_S, I_PHASE,
    NUM_EOS_BASIC_RESULTS, NUM_EOS_FRAC_RESULTS,
};
use spyres_chem::{get_composition_info, NuclideCatalog};
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa, f_sub_mesa};
use spyres_utils::is_bad;

struct XInterpArrays {
    res: [f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd: [f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t: [f64; NUM_EOS_BASIC_RESULTS],
    d_dx: [f64; NUM_EOS_BASIC_RESULTS],
}

/// Cold SSE2 NaN fallback for linear X interpolation in [`get1_eosdt_for_x`].
#[cold]
#[inline(never)]
fn linear_x_interp_nan(
    x: f64,
    x1: f64,
    x2: f64,
    r: [&[f64; NUM_EOS_TABLE_VALS]; 2],
    d: [&[f64; NUM_EOS_TABLE_VALS]; 2],
    t: [&[f64; NUM_EOS_TABLE_VALS]; 2],
) -> XInterpArrays {
    let denom = f_sub_mesa(x1, x2);
    let alfa = f_div_mesa(f_sub_mesa(x, x2), denom);
    let beta = f_sub_mesa(1.0, alfa);
    let dalfa_dx = f_div_mesa(1.0, denom);
    let dbeta_dx = -dalfa_dx;

    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dx = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    for j in 0..NUM_EOS_TABLE_VALS {
        res[j] =
            f_add_mesa(f_mul_mesa(alfa, r[0][j]), f_mul_mesa(beta, r[1][j]));
        d_dlnd[j] =
            f_add_mesa(f_mul_mesa(alfa, d[0][j]), f_mul_mesa(beta, d[1][j]));
        d_dln_t[j] =
            f_add_mesa(f_mul_mesa(alfa, t[0][j]), f_mul_mesa(beta, t[1][j]));
        d_dx[j] = f_add_mesa(
            f_mul_mesa(dalfa_dx, r[0][j]),
            f_mul_mesa(dbeta_dx, r[1][j]),
        );
    }
    XInterpArrays {
        res,
        d_dlnd,
        d_dln_t,
        d_dx,
    }
}

/// Cold SSE2 NaN fallback for quadratic X interpolation in [`get1_eosdt_for_x`].
#[cold]
#[inline(never)]
fn quad_x_interp_nan(
    dx: f64,
    del_x: f64,
    r_outs: &[[f64; NUM_EOS_TABLE_VALS]; 4],
    d_outs: &[[f64; NUM_EOS_TABLE_VALS]; 4],
    t_outs: &[[f64; NUM_EOS_TABLE_VALS]; 4],
) -> XInterpArrays {
    let denom = f_mul_mesa(f_mul_mesa(2.0, dx), dx);
    let c = [
        f_div_mesa(
            f_add_mesa(
                f_sub_mesa(
                    f_mul_mesa(f_mul_mesa(2.0, dx), dx),
                    f_mul_mesa(f_mul_mesa(3.0, dx), del_x),
                ),
                f_mul_mesa(del_x, del_x),
            ),
            denom,
        ),
        f_div_mesa(
            f_mul_mesa(
                f_mul_mesa(2.0, f_sub_mesa(f_mul_mesa(2.0, dx), del_x)),
                del_x,
            ),
            denom,
        ),
        f_div_mesa(f_mul_mesa(del_x, f_sub_mesa(del_x, dx)), denom),
    ];
    let dcdx = [
        f_div_mesa(
            f_add_mesa(f_mul_mesa(-3.0, dx), f_mul_mesa(2.0, del_x)),
            denom,
        ),
        f_div_mesa(
            f_mul_mesa(
                2.0,
                f_sub_mesa(f_mul_mesa(2.0, dx), f_mul_mesa(2.0, del_x)),
            ),
            denom,
        ),
        f_div_mesa(f_sub_mesa(f_mul_mesa(2.0, del_x), dx), denom),
    ];
    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dx = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    for j in 0..NUM_EOS_TABLE_VALS {
        res[j] = f_add_mesa(
            f_add_mesa(
                f_mul_mesa(c[0], r_outs[0][j]),
                f_mul_mesa(c[1], r_outs[1][j]),
            ),
            f_mul_mesa(c[2], r_outs[2][j]),
        );
        d_dlnd[j] = f_add_mesa(
            f_add_mesa(
                f_mul_mesa(c[0], d_outs[0][j]),
                f_mul_mesa(c[1], d_outs[1][j]),
            ),
            f_mul_mesa(c[2], d_outs[2][j]),
        );
        d_dln_t[j] = f_add_mesa(
            f_add_mesa(
                f_mul_mesa(c[0], t_outs[0][j]),
                f_mul_mesa(c[1], t_outs[1][j]),
            ),
            f_mul_mesa(c[2], t_outs[2][j]),
        );
        d_dx[j] = f_add_mesa(
            f_add_mesa(
                f_mul_mesa(dcdx[0], r_outs[0][j]),
                f_mul_mesa(dcdx[1], r_outs[1][j]),
            ),
            f_mul_mesa(dcdx[2], r_outs[2][j]),
        );
    }
    XInterpArrays {
        res,
        d_dlnd,
        d_dln_t,
        d_dx,
    }
}

#[inline]
fn eval_kind_ix_iz_16(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    ix_1based: usize,
    iz_1based: usize,
    log_rho: f64,
    log_t: f64,
) -> Result<
    (
        [f64; NUM_EOS_TABLE_VALS],
        [f64; NUM_EOS_TABLE_VALS],
        [f64; NUM_EOS_TABLE_VALS],
    ),
    EosError,
> {
    let tbl = tables.get_table(kind, ix_1based, iz_1based)?;
    eval_xtable_16(&tbl, log_rho, log_t)
}

#[inline]
fn eval_kind_ix_iz(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    ix_1based: usize,
    iz_1based: usize,
    log_rho: f64,
    log_t: f64,
) -> Result<EosEvalOutput, EosError> {
    let tbl = tables.get_table(kind, ix_1based, iz_1based)?;
    eval_xtable(&tbl, log_rho, log_t)
}

/// Evaluates `Get1_eosdt_for_X` at fixed metallicity index `iz_1based` and hydrogen fraction `x`.
///
/// Mirrors `Get1_eosdt_for_X` in `eos/private/eosdt_eval.f90` (lines 1751..2020),
/// returning `(EosEvalOutput, d_dX)`.
pub fn get1_eosdt_for_x(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    iz_1based: usize,
    x: f64,
    log_rho: f64,
    log_t: f64,
    use_linear_interp_for_x: bool,
    tiny: f64,
) -> Result<(EosEvalOutput, [f64; NUM_EOS_BASIC_RESULTS]), EosError> {
    let xz = match kind {
        EosDtTableKind::OpalScvh => &tables.opal_xz,
        EosDtTableKind::FreeEos => &tables.free_xz,
    };
    let xs = &xz.xs_for_z[iz_1based - 1];
    let num_xs = xs.len();
    if num_xs == 0 || xs[0] != 0.0 {
        return Err(EosError::InvalidState {
            context: "get1_eosdt_for_x",
            detail: format!(
                "invalid Xs_for_Z grid for iz={iz_1based}: num_xs={num_xs}, xs[0]={}",
                xs.first().copied().unwrap_or(f64::NAN)
            ),
        });
    }

    if x < tiny || num_xs == 1 {
        let out = eval_kind_ix_iz(tables, kind, 1, iz_1based, log_rho, log_t)?;
        return Ok((out, [0.0; NUM_EOS_BASIC_RESULTS]));
    }

    if x >= xs[num_xs - 1] {
        let out =
            eval_kind_ix_iz(tables, kind, num_xs, iz_1based, log_rho, log_t)?;
        if is_bad(out.res[I_LN_S]) {
            return Err(EosError::InvalidState {
                context: "get1_eosdt_for_x",
                detail: "bad lnS at upper X boundary".to_string(),
            });
        }
        return Ok((out, [0.0; NUM_EOS_BASIC_RESULTS]));
    }

    let do_linear = |tables: &EosDtTableSet| -> Result<
        (EosEvalOutput, [f64; NUM_EOS_BASIC_RESULTS]),
        EosError,
    > {
        let mut ix_1based = 2;
        for candidate in 2..=num_xs {
            if xs[candidate - 1] >= x {
                ix_1based = candidate;
                break;
            }
        }
        let (r1, d1, t1) = eval_kind_ix_iz_16(
            tables,
            kind,
            ix_1based - 1,
            iz_1based,
            log_rho,
            log_t,
        )?;
        let (r2, d2, t2) = eval_kind_ix_iz_16(
            tables, kind, ix_1based, iz_1based, log_rho, log_t,
        )?;

        let x1 = xs[ix_1based - 2];
        let x2 = xs[ix_1based - 1];
        let denom = x1 - x2;
        let alfa = (x - x2) / denom;
        let beta = 1.0 - alfa;
        let dalfa_dx = 1.0 / denom;
        let dbeta_dx = -dalfa_dx;

        let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut d_dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut d_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut d_dx = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut nan_acc = denom + alfa + beta + dalfa_dx;

        for j in 0..NUM_EOS_TABLE_VALS {
            let r_v = alfa * r1[j] + beta * r2[j];
            let d_v = alfa * d1[j] + beta * d2[j];
            let t_v = alfa * t1[j] + beta * t2[j];
            let x_v = dalfa_dx * r1[j] + dbeta_dx * r2[j];
            res[j] = r_v;
            d_dlnd[j] = d_v;
            d_dln_t[j] = t_v;
            d_dx[j] = x_v;
            nan_acc += r_v + d_v + t_v + x_v;
        }
        if nan_acc.is_nan() {
            let fixed = linear_x_interp_nan(
                x,
                x1,
                x2,
                [&r1, &r2],
                [&d1, &d2],
                [&t1, &t2],
            );
            res = fixed.res;
            d_dlnd = fixed.d_dlnd;
            d_dln_t = fixed.d_dln_t;
            d_dx = fixed.d_dx;
        }
        if is_bad(d_dx[0]) {
            return Err(EosError::InvalidState {
                context: "get1_eosdt_for_x",
                detail: format!(
                    "non-finite d_dX[0]={} in linear X interp",
                    d_dx[0]
                ),
            });
        }

        Ok((
            EosEvalOutput {
                res,
                d_dlnd,
                d_dln_t,
                d_dxa: Vec::new(),
            },
            d_dx,
        ))
    };

    if use_linear_interp_for_x || num_xs == 2 {
        return do_linear(tables);
    }

    let (ix_lo, ix_hi) = if x <= xs[1] {
        (1, 3)
    } else if x >= xs[num_xs - 2] {
        (num_xs - 2, num_xs)
    } else {
        let mut found: Option<(usize, usize)> = None;
        for ix in 3..num_xs {
            if x <= xs[ix - 1] {
                found = Some((ix - 2, ix + 1));
                break;
            }
        }
        found.ok_or_else(|| EosError::InvalidState {
            context: "get1_eosdt_for_x",
            detail: format!("failed to bracket X={x} in xs"),
        })?
    };

    let dx1 = xs[ix_lo] - xs[ix_lo - 1];
    let dx2 = xs[ix_lo + 1] - xs[ix_lo];
    let equal_spaced = if ix_hi - ix_lo == 2 {
        (dx1 - dx2).abs() <= tiny
    } else {
        let dx3 = xs[ix_hi - 1] - xs[ix_lo + 1];
        (dx1 - dx2).abs() <= tiny && (dx2 - dx3).abs() <= tiny
    };

    if !equal_spaced {
        return do_linear(tables);
    }

    let mut r_outs = [[0.0_f64; NUM_EOS_TABLE_VALS]; 4];
    let mut d_outs = [[0.0_f64; NUM_EOS_TABLE_VALS]; 4];
    let mut t_outs = [[0.0_f64; NUM_EOS_TABLE_VALS]; 4];
    for (slot, ix) in (ix_lo..=ix_hi).enumerate() {
        let (r, d, t) =
            eval_kind_ix_iz_16(tables, kind, ix, iz_1based, log_rho, log_t)?;
        r_outs[slot] = r;
        d_outs[slot] = d;
        t_outs[slot] = t;
    }

    let del_x = x - xs[ix_lo - 1];
    let dx = dx1;
    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dx = [0.0_f64; NUM_EOS_BASIC_RESULTS];

    if ix_hi - ix_lo == 2 {
        let denom = (2.0 * dx) * dx;
        let c = [
            ((2.0 * dx) * dx - (3.0 * dx) * del_x + del_x * del_x) / denom,
            (2.0 * (2.0 * dx - del_x)) * del_x / denom,
            del_x * (del_x - dx) / denom,
        ];
        let dcdx = [
            (-3.0 * dx + 2.0 * del_x) / denom,
            2.0 * (2.0 * dx - 2.0 * del_x) / denom,
            (2.0 * del_x - dx) / denom,
        ];
        let mut nan_acc =
            denom + c[0] + c[1] + c[2] + dcdx[0] + dcdx[1] + dcdx[2];
        for j in 0..NUM_EOS_TABLE_VALS {
            let r_v =
                c[0] * r_outs[0][j] + c[1] * r_outs[1][j] + c[2] * r_outs[2][j];
            let d_v =
                c[0] * d_outs[0][j] + c[1] * d_outs[1][j] + c[2] * d_outs[2][j];
            let t_v =
                c[0] * t_outs[0][j] + c[1] * t_outs[1][j] + c[2] * t_outs[2][j];
            let x_v = dcdx[0] * r_outs[0][j]
                + dcdx[1] * r_outs[1][j]
                + dcdx[2] * r_outs[2][j];
            res[j] = r_v;
            d_dlnd[j] = d_v;
            d_dln_t[j] = t_v;
            d_dx[j] = x_v;
            nan_acc += r_v + d_v + t_v + x_v;
        }
        if nan_acc.is_nan() {
            let fixed = quad_x_interp_nan(dx, del_x, &r_outs, &d_outs, &t_outs);
            res = fixed.res;
            d_dlnd = fixed.d_dlnd;
            d_dln_t = fixed.d_dln_t;
            d_dx = fixed.d_dx;
        }
        if is_bad(d_dx[0]) {
            return Err(EosError::InvalidState {
                context: "get1_eosdt_for_x",
                detail: format!(
                    "non-finite d_dX[0]={} in quadratic X interp",
                    d_dx[0]
                ),
            });
        }
    } else {
        let raw_coef = (x - xs[ix_lo]) / dx;
        let coef_ge0 = spyres_autodiff::f_max_mesa(raw_coef, 0.0);
        let coef = spyres_autodiff::f_min_mesa(coef_ge0, 1.0);
        let c = [
            -coef * (coef - 1.0) * (coef - 1.0) / 2.0,
            (2.0 - coef * coef * (5.0 - 3.0 * coef)) / 2.0,
            coef * (1.0 + coef * (4.0 - 3.0 * coef)) / 2.0,
            coef * coef * (coef - 1.0) / 2.0,
        ];
        let dcoef_dx = 1.0 / dx;
        let dcdx = [
            -(3.0 * coef * coef - 4.0 * coef + 1.0) / 2.0 * dcoef_dx,
            (9.0 * coef * coef - 10.0 * coef) / 2.0 * dcoef_dx,
            -(9.0 * coef * coef - 8.0 * coef - 1.0) / 2.0 * dcoef_dx,
            coef * (3.0 * coef - 2.0) / 2.0 * dcoef_dx,
        ];
        for j in 0..NUM_EOS_TABLE_VALS {
            res[j] = c[0] * r_outs[0][j]
                + (c[1] * r_outs[1][j]
                    + (c[2] * r_outs[2][j] + c[3] * r_outs[3][j]));
            d_dlnd[j] = c[0] * d_outs[0][j]
                + (c[1] * d_outs[1][j]
                    + (c[2] * d_outs[2][j] + c[3] * d_outs[3][j]));
            d_dln_t[j] = c[0] * t_outs[0][j]
                + (c[1] * t_outs[1][j]
                    + (c[2] * t_outs[2][j] + c[3] * t_outs[3][j]));
            d_dx[j] = dcdx[0] * r_outs[0][j]
                + dcdx[1] * r_outs[1][j]
                + dcdx[2] * r_outs[2][j]
                + dcdx[3] * r_outs[3][j];
        }
        if is_bad(d_dx[0]) {
            return Err(EosError::InvalidState {
                context: "get1_eosdt_for_x",
                detail: format!(
                    "non-finite d_dX[0]={} in cubic X interp",
                    d_dx[0]
                ),
            });
        }
    }

    Ok((
        EosEvalOutput {
            res,
            d_dlnd,
            d_dln_t,
            d_dxa: Vec::new(),
        },
        d_dx,
    ))
}

/// Evaluates `Get1_eosdt_Results` across $(X, Z, \log_{10} \rho, \log_{10} T)$.
///
/// Mirrors `Get1_eosdt_Results` in `eos/private/eosdt_eval.f90` (lines 1632..1748),
/// returning `(EosEvalOutput, d_dX, d_dZ)`.
pub fn get1_eosdt_results(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    z: f64,
    x: f64,
    log_rho: f64,
    log_t: f64,
    use_linear_interp_for_x: bool,
    tiny: f64,
) -> Result<
    (
        EosEvalOutput,
        [f64; NUM_EOS_BASIC_RESULTS],
        [f64; NUM_EOS_BASIC_RESULTS],
    ),
    EosError,
> {
    let xz = match kind {
        EosDtTableKind::OpalScvh => &tables.opal_xz,
        EosDtTableKind::FreeEos => &tables.free_xz,
    };
    let n_zs = xz.zs.len();
    if n_zs < 3 {
        return Err(EosError::InvalidState {
            context: "get1_eosdt_results",
            detail: format!("nZs={n_zs} < 3"),
        });
    }
    if xz.zs[0] != 0.0 {
        return Err(EosError::InvalidState {
            context: "get1_eosdt_results",
            detail: format!("zs[0]={} != 0.0", xz.zs[0]),
        });
    }
    if (xz.zs[0] - 2.0 * xz.zs[1] + xz.zs[2]).abs() > tiny {
        return Err(EosError::InvalidState {
            context: "get1_eosdt_results",
            detail: format!(
                "non-uniform first 3 Zs: [{}, {}, {}]",
                xz.zs[0], xz.zs[1], xz.zs[2]
            ),
        });
    }

    if z <= spyres_autodiff::f_max_mesa(xz.zs[0], 1.0e-20) {
        let (out, d_dx) = get1_eosdt_for_x(
            tables,
            kind,
            1,
            x,
            log_rho,
            log_t,
            use_linear_interp_for_x,
            tiny,
        )?;
        return Ok((out, d_dx, [0.0; NUM_EOS_BASIC_RESULTS]));
    }

    if z >= xz.zs[n_zs - 1] {
        let (out, d_dx) = get1_eosdt_for_x(
            tables,
            kind,
            n_zs,
            x,
            log_rho,
            log_t,
            use_linear_interp_for_x,
            tiny,
        )?;
        return Ok((out, d_dx, [0.0; NUM_EOS_BASIC_RESULTS]));
    }

    let mut iz_hi = 2;
    for iz in 2..=n_zs {
        if z < xz.zs[iz - 1] {
            iz_hi = iz;
            break;
        }
    }
    let iz1 = iz_hi - 1;
    let iz2 = iz_hi;
    let z1 = xz.zs[iz1 - 1];
    let z2 = xz.zs[iz2 - 1];
    let c2 = (z - z1) / (z2 - z1);
    let c1 = 1.0 - c2;
    let dcdz2 = 1.0 / (z2 - z1);
    let dcdz1 = -dcdz2;

    let (out1, dx1) = get1_eosdt_for_x(
        tables,
        kind,
        iz1,
        x,
        log_rho,
        log_t,
        use_linear_interp_for_x,
        tiny,
    )?;
    let (out2, dx2) = get1_eosdt_for_x(
        tables,
        kind,
        iz2,
        x,
        log_rho,
        log_t,
        use_linear_interp_for_x,
        tiny,
    )?;

    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dx = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dz = [0.0_f64; NUM_EOS_BASIC_RESULTS];

    for j in 0..NUM_EOS_TABLE_VALS {
        res[j] = c1 * out1.res[j] + c2 * out2.res[j];
        d_dlnd[j] = c1 * out1.d_dlnd[j] + c2 * out2.d_dlnd[j];
        d_dln_t[j] = c1 * out1.d_dln_t[j] + c2 * out2.d_dln_t[j];
        d_dx[j] = c1 * dx1[j] + c2 * dx2[j];
        d_dz[j] = dcdz1 * out1.res[j] + dcdz2 * out2.res[j];
    }

    Ok((
        EosEvalOutput {
            res,
            d_dlnd,
            d_dln_t,
            d_dxa: Vec::new(),
        },
        d_dx,
        d_dz,
    ))
}

fn map_xz_dxa<const D: usize>(
    z_int: &[usize],
    d_dx: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dz: &[f64; NUM_EOS_BASIC_RESULTS],
    row_of: impl Fn(&[f64; NUM_EOS_BASIC_RESULTS]) -> [f64; D],
) -> Vec<[f64; D]> {
    let mut d_dxa = Vec::with_capacity(z_int.len());
    for &zi in z_int {
        match zi {
            1 => d_dxa.push(row_of(d_dx)),
            2 => d_dxa.push([0.0; D]),
            _ => d_dxa.push(row_of(d_dz)),
        }
    }
    d_dxa
}

/// Evaluates `get_opal_scvh_for_eosdt` or `get_FreeEOS_for_eosdt` from precomputed nuclear charges `z_int`.
///
/// Mirrors `get1_for_eosdt` in `eos/private/eosdt_eval.f90` (lines 1584..1629).
#[allow(clippy::too_many_arguments)]
pub fn eval_eosdt_table_from_weights(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    z: f64,
    x: f64,
    log_rho: f64,
    log_t: f64,
    z_int: &[usize],
    use_linear_interp_for_x: bool,
    tiny: f64,
) -> Result<EosEvalOutput, EosError> {
    let (mut out, d_dx, d_dz) = get1_eosdt_results(
        tables,
        kind,
        z,
        x,
        log_rho,
        log_t,
        use_linear_interp_for_x,
        tiny,
    )?;

    out.d_dxa =
        map_xz_dxa(z_int, &d_dx, &d_dz, |arr| [arr[I_LN_PGAS], arr[I_LN_E]]);
    let frac_idx = match kind {
        EosDtTableKind::OpalScvh => I_FRAC_OPAL_SCVH,
        EosDtTableKind::FreeEos => I_FRAC_FREE_EOS,
    };
    out.set_single_component_fraction(frac_idx);
    Ok(out)
}

/// Verbatim full-26-channel variant of `get1_for_eosdt` / `get_opal_scvh_for_eosdt`
/// / `get_FreeEOS_for_eosdt` (`eos/private/eosdt_eval.f90:976-1058, 1584-1629`),
/// assigning all 26 channels into `d_dxa` (`Vec<[f64; NUM_EOS_BASIC_RESULTS]>`),
/// zeroing `i_phase..=i_latent_ddlnRho` and `i_frac..`, and setting the active
/// `i_frac_*` marker to `1.0`.
#[allow(clippy::too_many_arguments)]
pub fn eval_eosdt_table_from_weights_full_dxa(
    tables: &EosDtTableSet,
    kind: EosDtTableKind,
    z: f64,
    x: f64,
    log_rho: f64,
    log_t: f64,
    z_int: &[usize],
    use_linear_interp_for_x: bool,
    tiny: f64,
) -> Result<
    (
        [f64; NUM_EOS_BASIC_RESULTS],
        [f64; NUM_EOS_BASIC_RESULTS],
        [f64; NUM_EOS_BASIC_RESULTS],
        Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
    ),
    EosError,
> {
    let (mut out, d_dx, d_dz) = get1_eosdt_results(
        tables,
        kind,
        z,
        x,
        log_rho,
        log_t,
        use_linear_interp_for_x,
        tiny,
    )?;
    let d_dxa = map_xz_dxa(z_int, &d_dx, &d_dz, |arr| *arr);
    let phase_end = I_LATENT_DDLNRHO + 1;
    out.res[I_PHASE..phase_end].fill(0.0);
    out.d_dln_t[I_PHASE..phase_end].fill(0.0);
    out.d_dlnd[I_PHASE..phase_end].fill(0.0);
    let frac_end = I_FRAC_HELM + NUM_EOS_FRAC_RESULTS;
    out.res[I_FRAC_HELM..frac_end].fill(0.0);
    out.d_dlnd[I_FRAC_HELM..frac_end].fill(0.0);
    out.d_dln_t[I_FRAC_HELM..frac_end].fill(0.0);
    let frac_idx = match kind {
        EosDtTableKind::OpalScvh => I_FRAC_OPAL_SCVH,
        EosDtTableKind::FreeEos => I_FRAC_FREE_EOS,
    };
    out.res[frac_idx] = 1.0;
    Ok((out.res, out.d_dlnd, out.d_dln_t, d_dxa))
}

fn comp_and_z_int(
    chem_id: &[usize],
    xa: &[f64],
    context: &'static str,
) -> Result<(f64, f64, Vec<usize>), EosError> {
    let catalog = NuclideCatalog::builtin_ref();
    let comp =
        get_composition_info(catalog, chem_id, xa, true).map_err(|e| {
            EosError::InvalidState {
                context,
                detail: e.to_string(),
            }
        })?;
    let mut z_int = Vec::with_capacity(chem_id.len());
    for &cid in chem_id {
        let nuc =
            catalog
                .get_by_id(cid)
                .ok_or_else(|| EosError::InvalidState {
                    context,
                    detail: format!("unknown chem_id {cid}"),
                })?;
        z_int.push(nuc.z as usize);
    }
    Ok((comp.xz, comp.xh, z_int))
}

/// Evaluates the standalone `OPAL/SCVH` tabulated EOS for `(rho, T, chem_id, xa)`.
pub fn eval_opal_scvh_eos(
    tables: &EosDtTableSet,
    rho: f64,
    t: f64,
    chem_id: &[usize],
    xa: &[f64],
    cfg: &OpalScvhConfig,
) -> Result<EosEvalOutput, EosError> {
    let (xz, xh, z_int) = comp_and_z_int(chem_id, xa, "eval_opal_scvh_eos")?;
    eval_eosdt_table_from_weights(
        tables,
        EosDtTableKind::OpalScvh,
        xz,
        xh,
        spyres_math::log10(rho),
        spyres_math::log10(t),
        &z_int,
        cfg.use_linear_interp_for_x,
        cfg.tiny_fuzz,
    )
}

/// Evaluates the standalone `FreeEOS` tabulated EOS for `(rho, T, chem_id, xa)`.
pub fn eval_free_eos(
    tables: &EosDtTableSet,
    rho: f64,
    t: f64,
    chem_id: &[usize],
    xa: &[f64],
    cfg: &FreeEosConfig,
) -> Result<EosEvalOutput, EosError> {
    let (xz, xh, z_int) = comp_and_z_int(chem_id, xa, "eval_free_eos")?;
    eval_eosdt_table_from_weights(
        tables,
        EosDtTableKind::FreeEos,
        xz,
        xh,
        spyres_math::log10(rho),
        spyres_math::log10(t),
        &z_int,
        cfg.use_linear_interp_for_x,
        cfg.tiny_fuzz,
    )
}
