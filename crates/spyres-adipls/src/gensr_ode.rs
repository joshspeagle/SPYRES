// SPDX-License-Identifier: GPL-3.0-or-later
//! Safe Rust ports of MESA 26.4.1 `adipls/adipack.c/gensr/` initial-value
//! integrators and small utilities that `libadipls.a` links but the
//! `mdintg = 5` path does not reach (`#171`, `#1301`).
//!
//! - [`eiginh`], [`ieigst`], [`egenv2`], [`iclcon`]
//!   (`adipls/adipack.c/gensr/eiginh.d.f`)
//! - [`lininh`] (`adipls/adipack.c/gensr/lininh.new.d.f`)
//! - [`rnmean`] (`adipls/adipack.c/gensr/rnmean.d.f`)
//! - [`intgpt`] (`adipls/adipack.c/gensr/intgpt.d.f`)
//! - [`length`] (`adipls/adipack.c/gensr/length.f`)
//! - [`strcompr`] (`adipls/adipack.c/gensr/strcompr.f`)
//!
//! Fortran `common` blocks become explicit arguments or return values, and
//! `write(istdpr, ...)` diagnostics are not reproduced (no file I/O in this
//! crate). Arrays use Fortran column-major layout with the leading dimensions
//! of the upstream argument lists.

// Fortran loop and index arithmetic is transcribed as written: `midpoint`
// would change rounding, and index casts mirror default-integer variables.
#![allow(
    clippy::approx_constant,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::comparison_chain,
    clippy::float_cmp,
    clippy::manual_midpoint,
    clippy::many_single_char_names,
    clippy::unreadable_literal
)]

use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa, libm_atan2,
    libm_cos, libm_exp, libm_log, libm_sin,
};

use crate::error::AdiplsError;

/// `data pi/3.14159265358979d0/` in `iclcon`
/// (`adipls/adipack.c/gensr/eiginh.d.f:291`).
const ICLCON_PI: f64 = 3.14159265358979_f64;

/// Fortran `sign(a, b)`: magnitude of `a` with the sign of `b`.
#[inline]
fn fsign(a: f64, b: f64) -> f64 {
    a.abs().copysign(b)
}

/// Fortran `max(a, b)` for the finite arguments of this file.
///
/// The NaN behaviour of the reference object is not emulated yet (`RULES.md`
/// section 2); the call sites below only see finite values.
#[inline]
fn fmax(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// Integer part of `x`, the largest integer `<= x` (`intgpt`,
/// `adipls/adipack.c/gensr/intgpt.d.f:1-11`).
///
/// Differs from Fortran `int` for negative non-integer `x`.
#[must_use]
pub fn intgpt(x: f64) -> i32 {
    // intgpt.d.f:6
    let mut ix = x as i32;
    // intgpt.d.f:7
    if x < 0.0_f64 && f64::from(ix) != x {
        ix -= 1;
    }
    ix
}

/// Length of the non-blank portion of `t` (`length`,
/// `adipls/adipack.c/gensr/length.f:1-17`).
///
/// Returns the 1-based position of the last character that is not a blank, or
/// 0 when `t` is empty or blank.
#[must_use]
pub fn length(t: &str) -> usize {
    let bytes = t.as_bytes();
    let l = bytes.len();
    // adipls/adipack.c/gensr/length.f:8-13
    for i in 1..=l {
        let k = l - i + 1;
        if bytes[k - 1] != b' ' {
            return k;
        }
    }
    0
}

/// Remove blanks from `s` (`strcompr`,
/// `adipls/adipack.c/gensr/strcompr.f:1-24`).
///
/// Upstream collects into a `character*80` buffer; more than 80 non-blank
/// characters writes past `s1` (`strcompr.f:7,13-15`), which is undefined,
/// and returns an error here (#1484).
///
/// # Errors
///
/// [`AdiplsError::InvalidModel`] when `s` has more than 80 non-blank bytes.
pub fn strcompr(s: &str) -> Result<String, AdiplsError> {
    let mut s1 = String::new();
    // strcompr.f:11-16
    for ch in s.chars() {
        if ch != ' ' {
            s1.push(ch);
            if s1.len() > 80 {
                return Err(AdiplsError::InvalidModel {
                    message: "strcompr: result exceeds character*80 buffer \
                              (strcompr.f:7,13-15, #1484)"
                        .to_string(),
                });
            }
        }
    }
    Ok(s1)
}

/// Gaussian weighted running mean over `imean` points (`rnmean`,
/// `adipls/adipack.c/gensr/rnmean.d.f:1-45`).
///
/// `a` and `b` are the first rows of arrays with leading dimensions `ia` and
/// `ib`. `imean` is incremented by 1 when even, with the `write(istdpr,
/// 120)` warning (`rnmean.d.f:21`).
pub fn rnmean(
    a: &[f64],
    b: &mut [f64],
    nn: usize,
    ia: usize,
    ib: usize,
    imean: &mut i32,
) {
    let mut w = [0.0_f64; 101];
    // rnmean.d.f:19-22
    if *imean % 2 == 0 {
        *imean += 1;
        let pr = crate::print::istdpr();
        if pr > 0 {
            let _ = crate::print::wfmt(
                pr,
                "(/' **** Warning in s/r rnmean. imean increased to',i4)",
                &[crate::print::fi(*imean)],
            );
        }
    }
    // rnmean.d.f:24-27
    let imh = (*imean - 1) / 2;
    for i in 1..=*imean {
        // float(i-imh-1)/float(imh) is a default-real quotient.
        let xx = f64::from((i - imh - 1) as f32 / imh as f32);
        w[(i - 1) as usize] = libm_exp(-(3.0_f64 * xx * xx));
    }
    // rnmean.d.f:31-42
    for n in 1..=nn as i32 {
        let irange = imh.min(n - 1).min(nn as i32 - n);
        let n1 = n - irange;
        let n2 = n + irange;
        let mut sum = 0.0_f64;
        let mut wsum = 0.0_f64;
        let mut i = imh - irange;
        for k in n1..=n2 {
            i += 1;
            sum += w[(i - 1) as usize] * a[(k as usize - 1) * ia];
            wsum += w[(i - 1) as usize];
        }
        b[(n as usize - 1) * ib] = sum / wsum;
    }
}

/// Eigenvalues and eigenvectors of a real 2x2 matrix (`egenv2`,
/// `adipls/adipack.c/gensr/eiginh.d.f:192-285`).
///
/// `a`, `x` are column-major `(2, 2)` and `al` holds the eigenvalues. Returns
/// the upstream flag `i`: `1` or `2` real eigenvalues, `-1` complex pair.
#[must_use]
#[allow(clippy::many_single_char_names, clippy::float_cmp)]
pub fn egenv2(a: &[f64; 4], x: &mut [f64; 4], al: &mut [f64; 2]) -> i32 {
    // Column-major accessors: a(i,j) = a[(j-1)*2 + (i-1)].
    let a11 = a[0];
    let a21 = a[1];
    let a12 = a[2];
    let a22 = a[3];
    let eps = 1.0e-10_f64;
    let eps2 = eps * eps;
    let alp = (a11 + a22) / 2.0_f64;
    let y = a22 - a11;
    let x1 = a12 * a21;
    // eiginh.d.f:210 `if(abs(x1).lt.eps2) goto 2`
    if x1.abs() < eps2 {
        // label 2 (eiginh.d.f:254)
        if y.abs() < eps {
            // label 3: diagonal elements equal (eiginh.d.f:265-284)
            let mut i: usize = 0;
            if a21.abs() > eps {
                // label 4
                x[1] = 1.0_f64;
                x[3] = 0.0_f64;
            } else {
                i = 1;
                al[0] = a11;
                x[0] = 1.0_f64;
                x[2] = 0.0_f64;
                if a12.abs() < eps {
                    // go to 5
                } else {
                    x[1] = 0.0_f64;
                    x[3] = 1.0_f64;
                    return 1;
                }
            }
            // label 5
            i += 1;
            al[i - 1] = a22;
            x[i - 1] = 0.0_f64;
            x[2 + i - 1] = 1.0_f64;
            return i as i32;
        }
        // two different real eigenvalues (eiginh.d.f:255-263)
        al[0] = a11;
        al[1] = a22;
        x[0] = 1.0_f64;
        x[3] = 1.0_f64;
        x[2] = -a21 / y;
        x[1] = a12 / y;
        return 2;
    }
    let mut dis = y * y + 4.0_f64 * x1;
    // eiginh.d.f:212 `if(abs(dis).gt.eps2) goto 6`
    if dis.abs() > eps2 {
        // label 6 (eiginh.d.f:227)
        if dis < 0.0_f64 {
            // two complex eigenvalues (eiginh.d.f:243-252)
            al[0] = alp;
            al[1] = f_div_mesa(f_sqrt_mesa(-dis), 2.0_f64);
            let xx = f_sub_mesa(alp, a11);
            let xx1 = f_sub_mesa(f_mul_mesa(xx, xx), f_div_mesa(dis, 4.0_f64));
            x[0] = f_div_mesa(f_mul_mesa(a12, xx), xx1);
            x[2] = 1.0_f64;
            x[1] = -f_div_mesa(f_mul_mesa(a12, al[1]), xx1);
            x[3] = 0.0_f64;
            return -1;
        }
        // two real eigenvalues (eiginh.d.f:229-241)
        dis = f_div_mesa(f_sqrt_mesa(dis), 2.0_f64);
        let d = f_sub_mesa(f_mul_mesa(a11, a22), x1);
        if alp <= 0.0_f64 {
            al[1] = f_sub_mesa(alp, dis);
            al[0] = f_div_mesa(d, al[1]);
        } else {
            al[0] = f_add_mesa(alp, dis);
            al[1] = f_div_mesa(d, al[0]);
        }
        for j in 0..2 {
            x[2 + j] = 1.0_f64;
            x[j] = f_div_mesa(a12, f_sub_mesa(al[j], a11));
        }
        return 2;
    }
    // dis = 0, one real eigenvalue (eiginh.d.f:214-225)
    al[0] = alp;
    x[0] = 2.0_f64 * a12 / y;
    x[2] = 1.0_f64;
    if a12.abs() > a21.abs() {
        x[1] = 0.0_f64;
        x[3] = 1.0_f64;
    } else {
        x[1] = 1.0_f64;
        x[3] = 0.0_f64;
    }
    1
}

/// Contribution to the classification index from the interval `(0, tt)`
/// (`iclcon`, `adipls/adipack.c/gensr/eiginh.d.f:286-342`).
///
/// `a` is column-major `(2, 2)`, `cc` column-major `(2, *)`.
#[must_use]
#[allow(clippy::float_cmp)]
pub fn iclcon(
    _x: f64,
    a: &[f64; 4],
    tt: f64,
    al: &[f64; 2],
    cc: &[f64],
    ie: i32,
) -> i32 {
    let c1 = cc[0];
    let c2 = cc[2];
    let mut icl: i32 = 0;
    if !(c1 == 0.0_f64 && c2 == 0.0_f64) {
        // eiginh.d.f:298 arithmetic IF on ie - 1
        let tz: Option<f64> = if ie < 1 {
            // oscillatory solution (eiginh.d.f:300-318)
            if al[1] != 0.0_f64 {
                let delta = libm_atan2(c2, c1);
                let zt0 = -(delta / ICLCON_PI) - 0.5_f64;
                let ztt = al[1] * tt / ICLCON_PI + zt0;
                if tt < 0.0_f64 {
                    let (zt1, zt2) = (ztt, zt0);
                    icl = iclcon_zeros(zt1, zt2);
                } else if tt == 0.0_f64 {
                    // go to 50
                } else {
                    let (zt1, zt2) = (zt0, ztt);
                    icl = iclcon_zeros(zt1, zt2);
                }
            }
            None
        } else if ie == 1 {
            // eiginh.d.f:322-324
            if c2 == 0.0_f64 {
                None
            } else {
                Some(-c1 / c2)
            }
        } else if c1 * c2 >= 0.0_f64 || al[0] == al[1] {
            // eiginh.d.f:326
            None
        } else {
            Some(libm_log(-c2 / c1) / (al[0] - al[1]))
        };
        // label 45 (eiginh.d.f:329-333)
        if let Some(tz) = tz {
            if tt < 0.0_f64 {
                if tt < tz && tz <= 0.0_f64 {
                    icl = 1;
                }
            } else if tt == 0.0_f64 {
                // go to 50
            } else if 0.0_f64 < tz && tz <= tt {
                icl = 1;
            }
        }
    }
    // label 50 (eiginh.d.f:335-338)
    let mut isg: i32 = 0;
    if a[2] != 0.0_f64 {
        isg = fsign(1.0_f64, a[2]) as i32;
    }
    -isg * icl
}

/// Zero count of the oscillatory solution between `zt1` and `zt2`
/// (`iclcon`, `adipls/adipack.c/gensr/eiginh.d.f:313-318`).
fn iclcon_zeros(zt1: f64, zt2: f64) -> i32 {
    let izt1 = intgpt(-zt1);
    let izt2 = intgpt(zt2);
    let mut icl = 1 + izt1 + izt2;
    if f64::from(izt1) == -zt1 {
        icl -= 1;
    }
    icl
}

/// Integrate the second-order constant-coefficient equation from 0 to `tt`
/// (`ieigst`, `adipls/adipack.c/gensr/eiginh.d.f:131-191`).
///
/// `yy` holds `ig` solution pairs, `cc` is column-major `(2, 2 ig)`. Returns
/// the eigenvalue flag `ie` from [`egenv2`].
#[allow(clippy::many_single_char_names, clippy::float_cmp)]
pub fn ieigst(
    a: &[f64; 4],
    yy: &mut [f64],
    tt: f64,
    ig: usize,
    al: &mut [f64; 2],
    cc: &mut [f64],
) -> i32 {
    let mut x = [0.0_f64; 4];
    al[0] = 0.0_f64;
    al[1] = 0.0_f64;
    let ie = egenv2(a, &mut x, al);
    // x(i,j) = x[(j-1)*2 + (i-1)]
    let x11 = x[0];
    let x21 = x[1];
    let x12 = x[2];
    let x22 = x[3];
    // eiginh.d.f:141
    let dd = x11 * x22 - x12 * x21;
    for k in 1..=ig {
        // i1 = -1; i1 = i1 + 2 each pass (eiginh.d.f:143-147)
        let i1 = 2 * k - 1;
        let i2 = i1 + 1;
        let i0 = i1 - 1;
        // 1-based set columns i1, i2 of cc: cc(i,i1) = cc[(i1-1)*2 + (i-1)]
        let c1 = (i1 - 1) * 2;
        let c2 = (i2 - 1) * 2;
        let y1 = yy[i1 - 1];
        let y2 = yy[i2 - 1];
        let ca = (x22 * y1 - x21 * y2) / dd;
        let cb = (x11 * y2 - x12 * y1) / dd;
        // x(1,i), x(2,i)
        let xr1 = [x11, x12];
        let xr2 = [x21, x22];
        if ie < 1 {
            // eiginh.d.f:155-165
            for i in 0..2 {
                cc[c1 + i] = ca * xr1[i] + cb * xr2[i];
                cc[c2 + i] = cb * xr1[i] - ca * xr2[i];
            }
            let amt = al[1] * tt;
            let elt = libm_exp(al[0] * tt);
            let c = libm_cos(amt) * elt;
            let s = libm_sin(amt) * elt;
            for i in 0..2 {
                yy[i + i0] = cc[c1 + i] * c + cc[c2 + i] * s;
            }
        } else if ie == 1 {
            // eiginh.d.f:167-180
            let all = 0.5_f64 * (a[0] - a[3]);
            if x21 == 0.0_f64 {
                cc[c2 + 1] = -all;
                cc[c2] = a[2];
            } else {
                cc[c2] = all;
                cc[c2 + 1] = a[1];
            }
            for i in 0..2 {
                cc[c1 + i] = ca * xr1[i] + cb * xr2[i];
                cc[c2 + i] *= cb;
            }
            let elt = libm_exp(al[0] * tt);
            for i in 0..2 {
                yy[i + i0] = (cc[c1 + i] + tt * cc[c2 + i]) * elt;
            }
        } else {
            // eiginh.d.f:182-188
            for i in 0..2 {
                cc[c1 + i] = ca * xr1[i];
                cc[c2 + i] = cb * xr2[i];
            }
            let el1 = libm_exp(al[0] * tt);
            let el2 = libm_exp(al[1] * tt);
            for i in 0..2 {
                yy[i + i0] = cc[c1 + i] * el1 + cc[c2 + i] * el2;
            }
        }
    }
    ie
}

/// Checks the mesh range that `lininh` and `eiginh` step through. Upstream
/// reaches `nc.eq.nn` only after the first step (`lininh.new.d.f:201`, `:207`;
/// `eiginh.d.f:99`, `:123`), so `nn <= 1` runs past the arrays, and a step
/// range outside `x` or `y` reads outside them; both are undefined
/// (deferred issue #1463).
#[allow(clippy::too_many_arguments)]
fn check_inh_range(
    routine: &'static str,
    x_len: usize,
    x_off: usize,
    y_len: usize,
    y_off: usize,
    iy: usize,
    isn: isize,
    nn: usize,
) -> Result<(), AdiplsError> {
    let bad = |m: String| AdiplsError::Solver {
        routine,
        message: format!(
            "{m}; behaviour is undefined upstream, deferred issue #1463"
        ),
    };
    if nn <= 1 {
        return Err(bad(format!(
            "nn = {nn} <= 1: the exit test nc.eq.nn is never reached"
        )));
    }
    let last = isize::try_from(nn - 1).unwrap_or(isize::MAX) * isn;
    for (off, len, per, what) in
        [(x_off, x_len, 1_usize, "x"), (y_off, y_len, iy, "y")]
    {
        let end = off.cast_signed() + last;
        let ok = end >= 0
            && (end.cast_unsigned() + 1) * per <= len
            && (off + 1) * per <= len;
        if !ok {
            return Err(bad(format!(
                "stepping {nn} points by isn = {isn} from {what} offset \
                 {off} leaves the array of length {len}"
            )));
        }
    }
    Ok(())
}

/// Constant-coefficient initial-value integrator for two first-order linear
/// homogeneous equations (`eiginh`,
/// `adipls/adipack.c/gensr/eiginh.d.f:1-130`).
///
/// `rhs(x, aa, finh, iaa, nd)` sets the `(2, 2)` coefficient matrix `aa`
/// (leading dimension `iaa = 2`) at mesh point `x`. `y` has leading dimension
/// `iy`. Returns `icls`, the classification index of `common/clscon/`.
///
/// `x` and `y` are whole arrays; `x_off` and `y_off` are the 0-based mesh
/// index of upstream's first element (`x(nd)`, `y(1,ny)` in the caller), and
/// `isn` is signed because the surface integration steps inward
/// (`shtint.c.d.f:125`, `:140`): upstream's `n` runs `1, 1+isn, ...`
/// relative to that element (`eiginh.d.f:90-116`).
///
/// `ii` is unused upstream (kept for the argument list).
///
/// # Errors
/// [`AdiplsError::Solver`] if `nn <= 1` or the step range leaves `x` or `y`
/// (undefined upstream, deferred issue #1463).
#[allow(clippy::too_many_arguments)]
pub fn eiginh<F>(
    x: &[f64],
    x_off: usize,
    y: &mut [f64],
    y_off: usize,
    mut rhs: F,
    _ii: usize,
    iy: usize,
    ig: usize,
    isn: isize,
    nd1: usize,
    nn: usize,
) -> Result<i32, AdiplsError>
where
    F: FnMut(f64, &mut [f64], &mut [f64], usize, usize),
{
    check_inh_range("eiginh", x.len(), x_off, y.len(), y_off, iy, isn, nn)?;
    let mut f = [0.0_f64; 8];
    let mut finh = [0.0_f64; 2];
    let mut cc = [0.0_f64; 40];
    let mut al = [0.0_f64; 2];
    let mut a = [0.0_f64; 4];
    let ifd = 2_usize;
    let mut icls: i32 = 0;
    // eiginh.d.f:90-96
    let xc = |n: isize| (x_off.cast_signed() + n - 1).cast_unsigned();
    let yc = |n: isize| (y_off.cast_signed() + n - 1).cast_unsigned();
    let mut n: isize = 1;
    let mut nc: usize = 1;
    let mut nd = nd1;
    let mut if1: usize = 1;
    let mut if2: usize = 3;
    let mut x2 = x[xc(1)];
    rhs(x2, &mut f[(if1 - 1) * 2..], &mut finh, ifd, nd);
    loop {
        // eiginh.d.f:98-126
        nd = (nd.cast_signed() + isn).cast_unsigned();
        nc += 1;
        let n1 = n;
        n += isn;
        let x1 = x2;
        x2 = x[xc(n)];
        let dx = x2 - x1;
        rhs(x2, &mut f[(if2 - 1) * 2..], &mut finh, ifd, nd);
        // set mean coefficient matrix (eiginh.d.f:108-112)
        let j1 = if1 - 1;
        let j2 = if2 - 1;
        for i in 0..2 {
            for j in 1..=2 {
                a[(j - 1) * 2 + i] = 0.5_f64
                    * (f[(j1 + j - 1) * 2 + i] + f[(j2 + j - 1) * 2 + i]);
            }
        }
        for i in 0..2 {
            y[yc(n) * iy + i] = y[yc(n1) * iy + i];
        }
        // eiginh.d.f:117-119
        let ie = ieigst(&a, &mut y[yc(n) * iy..], dx, ig, &mut al, &mut cc);
        icls += iclcon(x2, &a, dx, &al, &cc, ie);
        if nc == nn {
            return Ok(icls);
        }
        std::mem::swap(&mut if1, &mut if2);
    }
}

/// Second-order centred-difference integrator for linear inhomogeneous
/// equations (`lininh`, `adipls/adipack.c/gensr/lininh.new.d.f:1-277`).
///
/// `rhs(x, fd, finh, ifd, nd)` sets the `(ii, ii)` coefficient matrix `fd`
/// (leading dimension `ifd = 20`) and the inhomogeneous terms `finh`
/// (`ii * ig` entries). `y` has leading dimension `iy`. `r21` and `ntld` are
/// `common/modfac/`: `ntld == 1` enables the linear-dependence restart (only
/// for `ig == 2`) and `r21` receives the last ratio.
///
/// `x` and `y` are whole arrays; `x_off` and `y_off` are the 0-based mesh
/// index of upstream's first element (`x(nd)`, `y(1,ny)` in the caller), and
/// `isn` is signed because the surface integration steps inward
/// (`shtint.c.d.f:125`, `:140`; `lininh.new.d.f:113`, `:206-209`).
///
/// # Errors
/// [`AdiplsError::Solver`] if `nn <= 1` or the step range leaves `x` or `y`
/// (undefined upstream, deferred issue #1463).
///
/// A zero diagonal element returns early like upstream, whose
/// `write(istdpr, 110)` message is not reproduced.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names,
    clippy::float_cmp
)]
pub fn lininh<F>(
    x: &[f64],
    x_off: usize,
    y: &mut [f64],
    y_off: usize,
    mut rhs: F,
    ii: usize,
    iy: usize,
    ig: usize,
    isn: isize,
    nd1: usize,
    nn: usize,
    r21: &mut f64,
    ntld: i32,
) -> Result<(), AdiplsError>
where
    F: FnMut(f64, &mut [f64], &mut [f64], usize, usize),
{
    let mut fd = [0.0_f64; 400];
    let mut finh = [0.0_f64; 20];
    let mut w = [0.0_f64; 400];
    let mut y1 = [0.0_f64; 20];
    check_inh_range("lininh", x.len(), x_off, y.len(), y_off, iy, isn, nn)?;
    let ifd = 20_usize;
    let iw = 20_usize;
    let xc = |n: isize| (x_off.cast_signed() + n - 1).cast_unsigned();
    let yc = |n: isize| (y_off.cast_signed() + n - 1).cast_unsigned();
    // Column-major accessors for (20, 20) work arrays and y(iy, nn).
    let ix = |i: usize, j: usize, ld: usize| (j - 1) * ld + (i - 1);
    // lininh.new.d.f:104-111
    'restart: loop {
        let mut n: isize = 1;
        let mut nc: usize = 1;
        let mut nd = nd1;
        let ntst = nn as i64 - 2;
        let iig = ii * ig;
        let mut x2 = x[xc(1)];
        rhs(x2, &mut fd, &mut finh, ifd, nd);
        let mut first = true;
        let mut dx = 0.0_f64;
        loop {
            if !first {
                // label 10 (lininh.new.d.f:113-201)
                nd = (nd.cast_signed() + isn).cast_unsigned();
                rhs(x2, &mut fd, &mut finh, ifd, nd);
                for i in 1..=ii {
                    for j in 1..=ii {
                        w[ix(i, j, iw)] = dx * fd[ix(i, j, ifd)];
                    }
                    w[ix(i, i, iw)] += 1.0_f64;
                }
                for i in 1..=iig {
                    y[yc(n) * iy + i - 1] -= dx * finh[i - 1];
                }
                // triangularize (lininh.new.d.f:131-163)
                let ii1 = ii as i64 - 1;
                if ii1 > 0 {
                    for i in 1..=ii1 as usize {
                        let mut r = w[ix(i, i, iw)];
                        if r == 0.0_f64 {
                            return Ok(());
                        }
                        r = -1.0_f64 / r;
                        let i1 = i + 1;
                        for j in i1..=ii {
                            let rj = r * w[ix(j, i, iw)];
                            for k in i1..=ii {
                                w[ix(j, k, iw)] += rj * w[ix(i, k, iw)];
                            }
                            let mut js = j;
                            let mut is = i;
                            for _l in 1..=ig {
                                y[yc(n) * iy + js - 1] +=
                                    rj * y[yc(n) * iy + is - 1];
                                js += ii;
                                is += ii;
                            }
                        }
                    }
                }
                // back substitution (lininh.new.d.f:169-201)
                let mut i = ii + 1;
                for _icnt in 1..=ii {
                    i -= 1;
                    let mut r = w[ix(i, i, iw)];
                    if r == 0.0_f64 {
                        return Ok(());
                    }
                    r = 1.0_f64 / r;
                    let mut is = i;
                    let i1 = i + 1;
                    for _l in 1..=ig {
                        let mut sum = y[yc(n) * iy + is - 1];
                        if i < ii {
                            let mut j1 = is;
                            for j in i1..=ii {
                                j1 += 1;
                                sum -= w[ix(i, j, iw)] * y[yc(n) * iy + j1 - 1];
                            }
                        }
                        y[yc(n) * iy + is - 1] = r * sum;
                        is += ii;
                    }
                }
                if nc == nn {
                    return Ok(());
                }
            }
            first = false;
            // label 20 (lininh.new.d.f:205-225)
            let n1 = n;
            n += isn;
            nc += 1;
            let x1 = x2;
            x2 = x[xc(n)];
            dx = 0.5_f64 * (x1 - x2);
            let mut kg: usize = 0;
            for _l in 1..=ig {
                for i in 1..=ii {
                    let k = kg + i;
                    let mut sum = 0.0_f64;
                    for j in 1..=ii {
                        sum += fd[ix(i, j, ifd)] * y[yc(n1) * iy + kg + j - 1];
                    }
                    y[yc(n) * iy + k - 1] =
                        y[yc(n1) * iy + k - 1] - dx * (sum + finh[k - 1]);
                }
                kg += ii;
            }
            if ntld != 1 {
                continue;
            }
            if nc as i64 != ntst || ig != 2 {
                continue;
            }
            // test for linear dependence (lininh.new.d.f:226-257)
            for i in 1..=iig {
                y1[i - 1] = y[yc(n1) * iy + i - 1];
            }
            let mut aym = 0.0_f64;
            let mut im: usize = 0;
            let mut aym2 = 0.0_f64;
            for i in 1..=ii {
                let ay = y1[i - 1].abs();
                aym2 = fmax(aym2, y1[i + ii - 1].abs());
                if ay <= aym {
                    continue;
                }
                aym = ay;
                im = i;
            }
            *r21 = y1[ii + im - 1] / y1[im - 1];
            let mut s1 = 0.0_f64;
            let mut s2 = 0.0_f64;
            let mut j = ii;
            let mut go_to_10 = false;
            for i in 1..=ii {
                j += 1;
                let yi = y1[i - 1];
                if yi != 0.0_f64 {
                    let ri = y1[j - 1] / y1[i - 1];
                    s1 += (*r21 - ri).abs();
                    s2 += ri.abs();
                } else if y1[j - 1].abs() > 1.0e-5_f64 * aym2 {
                    go_to_10 = true;
                    break;
                }
            }
            if go_to_10 || s1 / s2 > 1.0e-7_f64 {
                continue;
            }
            // nearly linear dependence: modify initial values and restart
            // (lininh.new.d.f:259-270)
            let mut aym = 0.0_f64;
            for i in 1..=ii {
                y1[i - 1] =
                    y[yc(1) * iy + i + ii - 1] - *r21 * y[yc(1) * iy + i - 1];
                aym = fmax(aym, y1[i - 1].abs());
            }
            aym = 1.0_f64 / aym;
            for i in 1..=ii {
                y[yc(1) * iy + ii + i - 1] = aym * y1[i - 1];
            }
            continue 'restart;
        }
    }
}

/// Persistent scan cursor of [`lirt`] (`data n/-1/`,
/// `adipls/adipack.c/gensr/lirt.d.f:40`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LirtState {
    n: i64,
}

impl Default for LirtState {
    fn default() -> Self {
        Self { n: -1 }
    }
}

/// Cubic interpolation with a mesh-spacing-jump test (`lirt`,
/// `adipls/adipack.c/gensr/lirt.d.f:1-184`), specialised to the `ir = 1`
/// that upstream hard-codes at label 1.
///
/// Returns `inter`: `1` interpolated, `0` extrapolated, `10` linear fallback
/// after a jump in mesh spacing larger than `dx_lim = 3`, `-1` on error.
/// The jump message goes to `istdou` (`idiag = 1`, `lirt.d.f:45, 112-117`);
/// the `nt < 2` and equal-ends diagnostics (`:171-174`) are not printed,
/// since every caller turns `-1` into an error. `y` receives `ii` values and
/// `yi` has leading dimension `id`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn lirt(
    z: f64,
    zi: &[f64],
    y: &mut [f64],
    yi: &[f64],
    ii: usize,
    id: usize,
    nt: usize,
    l: i32,
    state: &mut LirtState,
) -> i32 {
    let dx_lim = 3.0_f64;
    let mut il = false;
    // lirt.d.f:52-53
    if nt < 2 {
        return -1;
    }
    if nt < 4 {
        il = true;
    }
    let mut inter: i32 = 1;
    let j0 = nt as i64;
    let diff = zi[nt - 1] - zi[0];
    // lirt.d.f:64-65
    let mut n = state.n - 2 + 1;
    if l <= 1 || n < 1 {
        n = 1;
    }
    let zi_at = |k: i64| zi[(k - 1) as usize];
    // label 2 scan (lirt.d.f:68-73)
    let mut on_mesh = false;
    let mut past_end = false;
    loop {
        if n > j0 {
            past_end = true;
            break;
        }
        if diff < 0.0_f64 {
            let t = zi_at(n) - z;
            if t < 0.0_f64 {
                break;
            } else if t == 0.0_f64 {
                on_mesh = true;
                break;
            }
            n += 1;
        } else if diff == 0.0_f64 {
            // label 102 (lirt.d.f:174-175): `n` was reassigned at
            // lirt.d.f:64-65 and is `save`d (lirt.d.f:39).
            state.n = n;
            return -1;
        } else {
            let t = zi_at(n) - z;
            if t < 0.0_f64 {
                n += 1;
            } else if t == 0.0_f64 {
                on_mesh = true;
                break;
            } else {
                break;
            }
        }
    }
    if on_mesh {
        // label 6
        let j = (n - 1) as usize * id;
        for i in 1..=ii {
            y[i - 1] = yi[i + j - 1];
            if y[i - 1] == 0.0_f64 {
                y[i - 1] = 0.0_f64;
            }
        }
        state.n = n;
        return inter;
    }
    if past_end {
        inter = 0;
    }
    // label 9
    if n <= 1 {
        inter = 0;
    }
    let mut linear = il;
    if !linear {
        // label 10
        let mut m = n;
        let mut k: usize = 3;
        if n <= 2 {
            m = 3;
            k = n as usize;
        }
        if n >= j0 {
            m = j0 - 1;
            k = 4;
        }
        let y1 = zi_at(m - 2);
        let y2 = zi_at(m - 1);
        let y3 = zi_at(m);
        let y4 = zi_at(m + 1);
        let dy12 = ((y2 - y1) / (y3 - y2)).abs();
        let dy23 = ((y3 - y2) / (y4 - y3)).abs();
        if dy12 < 1.0_f64 / dx_lim
            || dy12 > dx_lim
            || dy23 < 1.0_f64 / dx_lim
            || dy23 > dx_lim
        {
            // lirt.d.f:112-117 with `data idiag /1/` (`:45`): only the
            // `istdou` message.
            let _ = crate::print::wfmt(
                crate::print::istdou(),
                "(' **** Excessive jump in mesh spacing at x =',1pe16.8/'      Use linear interpolation')",
                &[crate::print::fr(z)],
            );
            inter = 10;
            linear = true;
        } else {
            let z1 = z - y1;
            let z2 = z - y2;
            let z3 = z - y3;
            let z4 = z - y4;
            let z12 = z1 * z2;
            let z34 = z3 * z4;
            let mut a = [
                z2 * z34 / ((y1 - y2) * (y1 - y3) * (y1 - y4)),
                z1 * z34 / ((y2 - y1) * (y2 - y3) * (y2 - y4)),
                z12 * z4 / ((y3 - y1) * (y3 - y2) * (y3 - y4)),
                z12 * z3 / ((y4 - y1) * (y4 - y2) * (y4 - y3)),
            ];
            let dsum = a[0] + a[1] + a[2] + a[3];
            a[k - 1] = (1.0_f64 + a[k - 1]) - dsum;
            // lirt.d.f:140-150
            let mbase = (m - 1 - 3) * id as i64;
            for i in 1..=ii {
                let mut kk = i as i64 + mbase;
                let mut yy = 0.0_f64;
                for aj in &a {
                    kk += id as i64;
                    yy += aj * yi[(kk - 1) as usize];
                }
                y[i - 1] = yy;
                if y[i - 1] == 0.0_f64 {
                    y[i - 1] = 0.0_f64;
                }
            }
        }
    }
    if linear {
        // label 20
        if n == 1 {
            n = 2;
        }
        if n > j0 {
            n = j0;
        }
        let z1 = zi_at(n);
        let y1 = (z1 - z) / (z1 - zi_at(n - 1));
        let y2 = 1.0_f64 - y1;
        let j = (n - 1) as usize * id;
        let m = j - id;
        for i in 1..=ii {
            y[i - 1] = y1 * yi[i + m - 1] + y2 * yi[i + j - 1];
            if y[i - 1] == 0.0_f64 {
                y[i - 1] = 0.0_f64;
            }
        }
    }
    // label 30
    state.n = n;
    inter
}
