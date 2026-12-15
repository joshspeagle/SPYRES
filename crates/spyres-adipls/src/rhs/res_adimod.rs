// SPDX-License-Identifier: GPL-3.0-or-later
//! ADIPLS model setup and truncation (`res_adimod.c.d.f`, `#479`).

use crate::error::AdiplsError;
use crate::model::{AmdlAa, IAA_ARG};
use crate::print;

/// Resampled equilibrium model produced by [`res_adimod`].
#[derive(Debug, Clone, PartialEq)]
pub struct ResAdimodOutput {
    /// Number of mesh points `nn` in the solver model.
    pub nn: usize,
    /// Potentially updated `iturpr` (`8` when `iggt == 1`).
    pub iturpr: i32,
    /// Model header scalars `data(1:8)`.
    pub data: [f64; 8],
    /// Fractional radius grid `x(1:nn)`.
    pub x: Vec<f64>,
    /// Ten-row `aa` matrix with rows `1..=5` and `10` set (unset input rows
    /// `6..=9` remain explicitly unset per `#479`).
    pub aa: AmdlAa,
}

/// Statement 95 of `res_adimod` (`res_adimod.c.d.f:180-185`).
fn finish_message(data: &[f64; 8]) -> Result<(), AdiplsError> {
    const AMSUN: f64 = 1.989e33_f64;
    let f =
        "(/' Finish setting model with M =',f10.5,' Msun, R =',1pe13.5,' cm'/)";
    let items = [print::fr(data[0] / AMSUN), print::fr(data[1])];
    let (ou, pr) = (print::istdou(), print::istdpr());
    print::wfmt(ou, f, &items)?;
    if pr > 0 && pr != ou {
        print::wfmt(pr, f, &items)?;
    }
    Ok(())
}

/// A Fortran default integer from a signed index.
fn isize_i32(v: isize) -> i32 {
    i32::try_from(v).unwrap_or(i32::MAX)
}

/// Reset an input AMDL model into ADIPLS's internal mesh and `aa(10, :)`
/// layout, matching `res_adimod` (`adipls/adipack.c/adipls/res_adimod.c.d.f:1-195`).
///
/// Honors `#479` (`#169`): unset input rows `6..=9` are never read
/// when copying `aa_in` rows `1..=ivar_in`; if `iggt == 1` (`mod(idata8/10, 10)
/// == 2`) requests `aa(6, :)`, returns [`AdiplsError::UnsetAmdlRow`].
///
/// # Errors
/// Returns:
/// - [`AdiplsError::Solver`] if `nn_in = 0` or `ivar_in` exceeds `iaa`
///   (#1483).
/// - [`AdiplsError::Solver`] if subsampling with stride `in_step > 1` fails
///   the `n1 == nn_in` check: upstream sets `icry = -1` and skips setting
///   `aa(10, .)` (`res_adimod.c.d.f:150-156`), and its caller never tests
///   `icry` (`adipls.c.d.f:1543-1546`), so the run continues with the
///   previous model's `aa(10, .)`, memory this port does not keep (#169).
/// - [`AdiplsError::ConversionOverflow`] if `data_in[7] + 0.1_f32` cannot be
///   converted to `i32`.
/// - [`AdiplsError::UnsetAmdlRow`] if required rows `1..=5` are unset, or if
///   `iggt == 1` attempts to read unset row `6`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn res_adimod(
    x_in: &[f64],
    aa_in: &AmdlAa,
    data_in: [f64; 8],
    nn_in: usize,
    ivar_in: usize,
    in_step: i32,
    iriche: i32,
    iturpr: &mut i32,
    isprtp: i32,
    omgrtp: &mut [f64],
) -> Result<ResAdimodOutput, AdiplsError> {
    // `res_adimod.c.d.f:55` reads `x_in(1)` of an empty model (with `iggt`
    // the earlier read is `aa_in(6, nn_in)`, `:46,48`) (#1483). Rows
    // `i > iaa` of the copies at `:85,92,105,132,146` alias the next column by
    // storage sequence and only the last column spills past `nn`; the path is
    // unreachable because `IVARMD < IAA_ARG`. The slice lengths are the
    // caller's dimension contract (`nn_in` is `x_in.len()` in the driver).
    if nn_in == 0 {
        return Err(AdiplsError::Solver {
            routine: "res_adimod",
            message: "nn_in = 0 reads x_in(1) of an empty model (res_adimod.c.d.f:55, #1483)"
                .to_string(),
        });
    }
    if ivar_in > IAA_ARG {
        return Err(AdiplsError::Solver {
            routine: "res_adimod",
            message: format!(
                "ivar_in = {ivar_in} copies rows past aa(iaa = {IAA_ARG}, n) on the last column (res_adimod.c.d.f:85,92,105,132,146, #1483)"
            ),
        });
    }
    debug_assert!(
        x_in.len() >= nn_in && aa_in.nn() >= nn_in,
        "res_adimod: x_in({}) and aa_in({}) must cover nn_in = {nn_in}",
        x_in.len(),
        aa_in.nn()
    );

    if print::istdpr() > 0 {
        print::wfmt(print::istdpr(), "(/' Enter res_adimod'/)", &[])?;
    }
    let data = data_in;
    let d8_shifted = data_in[7] + f64::from(0.1_f32);
    if !d8_shifted.is_finite()
        || d8_shifted < f64::from(i32::MIN)
        || d8_shifted > f64::from(i32::MAX)
    {
        return Err(AdiplsError::ConversionOverflow {
            field: "data_in(8)",
            value: data_in[7],
        });
    }
    #[allow(clippy::cast_possible_truncation)]
    let idata8 = d8_shifted as i32;
    let iggt = if (idata8 / 10) % 10 == 2 {
        *iturpr = 8;
        // `aa_in(6, nn_in)` printed by format 105 (`res_adimod.c.d.f:46-48`,
        // #479).
        let a6 = aa_in.get(6, nn_in - 1)?;
        print::ou_pr(
            "(//' Model contains g/(g tilde) in aa(6,.).'/' Surface value =',1pe13.5/' iturpr reset to 8')",
            &[print::fr(a6)],
        )?;
        true
    } else {
        false
    };

    let sincen = x_in[0] == 0.0_f64;
    let sinsur = data_in[6] >= 0.0_f64;
    let nsin = usize::from(sincen) + usize::from(sinsur);

    // Build index map `src_indices` (0-based into `x_in`/`aa_in`) matching
    // `res_adimod.c.d.f:65-158`.
    // res_adimod.c.d.f:42-100, in Fortran signed integer arithmetic
    // (truncating `/` and `mod`).
    let nn_in_i = nn_in.cast_signed();
    let nsin_i = nsin.cast_signed();
    let (nn, src_indices): (usize, Vec<usize>) = if in_step <= 1 {
        let nshift = isize::from(!(iriche != 1 || (nn_in_i - nsin_i) % 2 == 1));
        let nn_i = nn_in_i - nshift;
        if nshift != 0 {
            print::ou_pr(
                "(//' **** Warning in s/r res_adimod. nn reduced from',i5,' to',i5)",
                &[print::fi(isize_i32(nn_in_i)), print::fi(isize_i32(nn_i))],
            )?;
        }
        let Ok(nn) = usize::try_from(nn_i) else {
            return Err(res_adimod_undefined(nn_in, nn_i));
        };
        if nn == 0 {
            return Err(res_adimod_undefined(nn_in, nn_i));
        }
        let mut idx = Vec::with_capacity(nn);
        idx.push(0);
        for n in 1..nn {
            idx.push(n + usize::try_from(nshift).unwrap_or(0));
        }
        if isprtp != 0 {
            for (dst, &src) in idx.iter().enumerate().skip(1) {
                omgrtp[dst] = omgrtp[src];
            }
        }
        (nn, idx)
    } else {
        let step = isize::try_from(in_step).unwrap_or(isize::MAX);
        let mut nn_i = if sincen {
            (nn_in_i - 2) / step + 2
        } else {
            (nn_in_i - 1) / step + 1
        };
        if iriche == 1 && (nn_i - nsin_i) % 2 == 0 {
            print::ou_pr(
                "(//' **** Warning in s/r res_adimod. nn reduced from',i5,' to',i5)",
                &[print::fi(isize_i32(nn_i)), print::fi(isize_i32(nn_i - 1))],
            )?;
            nn_i -= 1;
        }
        let Ok(nn) = usize::try_from(nn_i) else {
            return Err(res_adimod_undefined(nn_in, nn_i));
        };
        let mut idx = Vec::with_capacity(nn);
        let mut n1: isize;
        let nstart = if sincen {
            idx.push(0);
            n1 = nn_in_i - step * (nn_i - 1);
            2_usize
        } else {
            n1 = nn_in_i - step * (nn_i + 1);
            1_usize
        };
        for n in nstart..=nn {
            n1 += step;
            let Some(src) = usize::try_from(n1 - 1).ok().filter(|&v| v < nn_in)
            else {
                return Err(res_adimod_undefined(nn_in, nn_i));
            };
            idx.push(src);
            if isprtp != 0 {
                omgrtp[n - 1] = omgrtp[src];
            }
        }
        if n1 != nn_in_i {
            print::ou_pr(
                "(//' **** error in s/r res_adimod in taking every',i4,'-th point. nn_in, nn =',2i5)",
                &[print::fi(in_step), print::fi(isize_i32(nn_in_i)), print::fi(isize_i32(nn_i))],
            )?;
            finish_message(&data)?;
            return Err(AdiplsError::Solver {
                routine: "res_adimod",
                message: format!(
                    "subsampling mismatch: n1={n1} != nn_in={nn_in} for \
                     in={in_step}; upstream continues with the previous \
                     model's aa(10, .) (res_adimod.c.d.f:150-156, #169)"
                ),
            });
        }
        (nn, idx)
    };

    let mut x_out = Vec::with_capacity(nn);
    for &src in &src_indices {
        x_out.push(x_in[src]);
    }

    let mut aa_out = AmdlAa::new_unset(nn);
    for row in 1..=ivar_in {
        if row <= 5 || aa_in.is_row_set(row)? {
            let in_row = aa_in.row(row)?;
            let mut vals = Vec::with_capacity(nn);
            for &src in &src_indices {
                vals.push(in_row[src]);
            }
            aa_out.set_row(row, vals)?;
        }
    }

    // Set `aa(10, :)` (`res_adimod.c.d.f:162-179`).
    let mut row10 = Vec::with_capacity(nn);
    if *iturpr == 1 {
        let r1 = aa_out.row(1)?;
        for n in 0..nn {
            let xn = x_out[n];
            let ggt = if xn < f64::from(0.999_f32) {
                1.0_f64
            } else {
                1.0_f64 / (((xn * xn) * xn) * r1[n])
            };
            row10.push(ggt);
        }
    } else if iggt {
        let r6 = aa_out.row(6)?;
        row10.extend_from_slice(r6);
    } else {
        row10.resize(nn, 1.0_f64);
    }
    aa_out.set_row(10, row10)?;
    finish_message(&data)?;

    Ok(ResAdimodOutput {
        nn,
        iturpr: *iturpr,
        data,
        x: x_out,
        aa: aa_out,
    })
}

fn res_adimod_undefined(nn_in: usize, nn: isize) -> AdiplsError {
    AdiplsError::Solver {
        routine: "res_adimod",
        message: format!(
            "nn_in = {nn_in} gives nn = {nn}: upstream then reads or writes \
             outside x_in, aa_in or x (res_adimod.c.d.f:42-125); behaviour \
             is undefined, deferred issue #1437"
        ),
    }
}
