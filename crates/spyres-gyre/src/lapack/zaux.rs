// SPDX-License-Identifier: GPL-3.0-only
//! Reference LAPACK 3.12.0 complex auxiliary routines (`SRC/*.f`), double
//! precision, as the MESA SDK `26.6.1` builds them (`gfortran -O2 -fPIC`).
//!
//! Three objects here are the SDK's CRMATH-patched builds (netlib plus
//! `USE CRMATH`, CRMATH generic names replacing the intrinsics):
//!
//! - `zlange`: complex `ABS(z)` is CRMATH `abs_c` ([`crmath::abs_c`],
//!   `hypot(Re z, Im z)`), not the libm `cabs` of the netlib build.
//! - `zladiv`, `zlarfg`: `DCMPLX` is CRMATH `dcmplx`, a plain constructor
//!   (the bits are unchanged, including signed zeros and NaN payloads).
//!
//! The others are instruction-identical to the netlib build.

pub use super::aux::dladiv;
use super::aux::{fmax, sign};
use super::zblas::{dznrm2, zdscal, zgemv, zgerc, zscal};
use super::{dlamch, ix, lsame, LapackError};
use crate::crmath;
use crate::fcomplex::Cplx;
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
};

const ZERO: Cplx = Cplx::new(0.0, 0.0);
const ONE: Cplx = Cplx::new(1.0, 0.0);

/// `ZLADIV` (`SRC/zladiv.f`, SDK CRMATH build): `x/y` through [`dladiv`].
#[must_use]
pub fn zladiv(x: Cplx, y: Cplx) -> Cplx {
    let (zr, zi) = dladiv(x.re, x.im, y.re, y.im);
    Cplx::new(zr, zi)
}

/// `DLAPY3` (`SRC/dlapy3.f`): `sqrt(x**2 + y**2 + z**2)` avoiding
/// overflow.
#[must_use]
pub fn dlapy3(x: f64, y: f64, z: f64) -> f64 {
    let hugeval = dlamch::RMAX;
    let xabs = x.abs();
    let yabs = y.abs();
    let zabs = z.abs();
    // MAX(XABS, YABS, ZABS) (dlapy3.f:98): the SDK dlapy3.o computes
    // `maxsd |z|,|y|` at +0x51 and then `maxsd |x|` into that at +0x55, so
    // the destination operand is MAX(|y|, |z|) (#1455). The other nesting
    // returns a different NaN when the arguments hold NaNs with different
    // payloads (the DLAPY3P rows of tests/gyre/lapack_nan_oracle.rs).
    let w = fmax(fmax(yabs, zabs), xabs);
    if w == 0.0 || w > hugeval {
        // dlapy3.f:103 (dlapy3.o +0x61/+0x69)
        f_add_mesa(f_add_mesa(xabs, yabs), zabs)
    } else {
        // dlapy3.o +0x76..+0xa2: a^2 + b^2 + c^2 with a^2 as dst, then sqrt * w
        let a = f_div_mesa(xabs, w);
        let b = f_div_mesa(yabs, w);
        let c = f_div_mesa(zabs, w);
        let s = f_add_mesa(
            f_add_mesa(f_mul_mesa(a, a), f_mul_mesa(b, b)),
            f_mul_mesa(c, c),
        );
        f_mul_mesa(f_sqrt_mesa(s), w)
    }
}

/// `ILAZLC` (`SRC/ilazlc.f`): last non-zero column of the `m x n` `A`
/// (0 if none). `m >= 1`.
#[must_use]
pub fn ilazlc(m: usize, n: usize, a: &[Cplx], lda: usize) -> usize {
    if n == 0 {
        return 0;
    }
    if !a[ix(1, n, lda)].is_zero() || !a[ix(m, n, lda)].is_zero() {
        return n;
    }
    for j in (1..=n).rev() {
        for i in 1..=m {
            if !a[ix(i, j, lda)].is_zero() {
                return j;
            }
        }
    }
    0
}

/// `ILAZLR` (`SRC/ilazlr.f`): last non-zero row of the `m x n` `A`
/// (0 if none). `n >= 1`.
#[must_use]
pub fn ilazlr(m: usize, n: usize, a: &[Cplx], lda: usize) -> usize {
    if m == 0 {
        return 0;
    }
    if !a[ix(m, 1, lda)].is_zero() || !a[ix(m, n, lda)].is_zero() {
        return m;
    }
    let mut res = 0;
    for j in 1..=n {
        let mut i = m;
        while i >= 1 && a[ix(i, j, lda)].is_zero() {
            i -= 1;
        }
        res = res.max(i);
    }
    res
}

/// `ZLACGV` (`SRC/zlacgv.f`): conjugate the `n` elements of `x`.
pub fn zlacgv(n: usize, x: &mut [Cplx], incx: usize) {
    for i in 0..n {
        x[i * incx] = x[i * incx].conj();
    }
}

/// `ZLACPY` (`SRC/zlacpy.f`): copy all (`uplo` other than `U`/`L`), the
/// upper (`U`) or the lower (`L`) triangle of `A` to `B`.
pub fn zlacpy(
    uplo: u8,
    m: usize,
    n: usize,
    a: &[Cplx],
    lda: usize,
    b: &mut [Cplx],
    ldb: usize,
) {
    for j in 1..=n {
        let (lo, hi) = if lsame(uplo, b'U') {
            (1, j.min(m))
        } else if lsame(uplo, b'L') {
            (j, m)
        } else {
            (1, m)
        };
        for i in lo..=hi {
            b[ix(i, j, ldb)] = a[ix(i, j, lda)];
        }
    }
}

/// `ZLANGE` (`SRC/zlange.f`, SDK CRMATH build), norms `'M'` (max abs),
/// `'1'`/`'O'` (max column sum), `'I'` (max row sum) and `'F'`/`'E'`
/// (Frobenius, through [`zlassq`]), with `|z| = hypot(Re z, Im z)`
/// ([`crmath::abs_c`]).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for any other `norm`, for which
/// upstream returns an unset value.
pub fn zlange(
    norm: u8,
    m: usize,
    n: usize,
    a: &[Cplx],
    lda: usize,
) -> Result<f64, LapackError> {
    let mut value = 0.0_f64;
    if m.min(n) == 0 {
        return Ok(0.0);
    }
    if lsame(norm, b'M') {
        // zlange.f:157-163
        for j in 1..=n {
            for i in 1..=m {
                let temp = crmath::abs_c(a[ix(i, j, lda)]);
                if value < temp || temp.is_nan() {
                    value = temp;
                }
            }
        }
    } else if lsame(norm, b'O') || norm == b'1' {
        // zlange.f:168-175
        for j in 1..=n {
            let mut sum = 0.0_f64;
            for i in 1..=m {
                sum = f_add_mesa(sum, crmath::abs_c(a[ix(i, j, lda)]));
            }
            if value < sum || sum.is_nan() {
                value = sum;
            }
        }
    } else if lsame(norm, b'I') {
        // zlange.f:180-192
        let mut work = vec![0.0_f64; m];
        for j in 1..=n {
            for i in 1..=m {
                work[i - 1] =
                    f_add_mesa(work[i - 1], crmath::abs_c(a[ix(i, j, lda)]));
            }
        }
        for &temp in &work {
            if value < temp || temp.is_nan() {
                value = temp;
            }
        }
    } else if lsame(norm, b'F') || lsame(norm, b'E') {
        // zlange.f:193-202
        let mut scale = 0.0_f64;
        let mut sum = 1.0_f64;
        for j in 1..=n {
            zlassq(m, &a[ix(1, j, lda)..], 1, &mut scale, &mut sum);
        }
        value = scale * sum.sqrt();
    } else {
        return Err(LapackError::IllegalArgument {
            routine: "ZLANGE",
            info: -1,
        });
    }
    Ok(value)
}

/// `ZLASSQ` (`SRC/zlassq.f90`): updates `(scale, sumsq)` so that
/// `scale**2 * sumsq` gains `sum |x(i)|**2` over the `n` entries of `x`
/// (stride `incx > 0`), with Blue's three accumulators. The constants are
/// `LA_CONSTANTS`' `dtsml = 2**-511`, `dtbig = 2**486`, `dssml = 2**537`,
/// `dsbig = 2**-538` (`SRC/la_constants.f90:119-130`).
pub fn zlassq(
    n: usize,
    x: &[Cplx],
    incx: usize,
    scale: &mut f64,
    sumsq: &mut f64,
) {
    const TSML: f64 = f64::from_bits(0x2000_0000_0000_0000); // 2**-511
    const TBIG: f64 = f64::from_bits(0x5E50_0000_0000_0000); // 2**486
    const SSML: f64 = f64::from_bits(0x6180_0000_0000_0000); // 2**537
    const SBIG: f64 = f64::from_bits(0x1E50_0000_0000_0000); // 2**-538
                                                             // zlassq.f90:148-156
    if scale.is_nan() || sumsq.is_nan() {
        return;
    }
    if *sumsq == 0.0 {
        *scale = 1.0;
    }
    if *scale == 0.0 {
        *scale = 1.0;
        *sumsq = 0.0;
    }
    if n == 0 {
        return;
    }
    // zlassq.f90:166-192
    let mut notbig = true;
    let mut asml = 0.0_f64;
    let mut amed = 0.0_f64;
    let mut abig = 0.0_f64;
    let mut acc = |raw: f64, notbig: &mut bool| {
        let ax = raw.abs();
        if ax > TBIG {
            // zlassq.o +0xd8..+0xe8, +0x1ac..+0x1c0
            let t = f_mul_mesa(ax, SBIG);
            abig = f_add_mesa(abig, f_mul_mesa(t, t));
            *notbig = false;
        } else if ax < TSML {
            // zlassq.o +0x278..+0x28a, +0x29b..+0x2a8
            if *notbig {
                let t = f_mul_mesa(ax, SSML);
                asml = f_add_mesa(asml, f_mul_mesa(t, t));
            }
        } else {
            // zlassq.o +0x190..+0x198, +0xfa..+0x105: signed raw, amed as dst
            amed = f_add_mesa(amed, f_mul_mesa(raw, raw));
        }
    };
    for i in 0..n {
        let z = x[i * incx];
        acc(z.re, &mut notbig);
        acc(z.im, &mut notbig);
    }
    // zlassq.f90:196-219 (zlassq.o +0x1ea..+0x226, +0x3e0..+0x4a9)
    if *sumsq > 0.0 {
        let ax = f_mul_mesa(f_sqrt_mesa(*sumsq), *scale);
        if ax > TBIG {
            if *scale > 1.0 {
                *scale = f_mul_mesa(*scale, SBIG);
                let t = f_mul_mesa(f_mul_mesa(*sumsq, *scale), *scale);
                abig = f_add_mesa(abig, t);
            } else {
                let t = f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(f_mul_mesa(*sumsq, SBIG), SBIG),
                        *scale,
                    ),
                    *scale,
                );
                abig = f_add_mesa(abig, t);
            }
        } else if ax < TSML {
            if notbig {
                if *scale < 1.0 {
                    *scale = f_mul_mesa(*scale, SSML);
                    let t = f_mul_mesa(f_mul_mesa(*sumsq, *scale), *scale);
                    asml = f_add_mesa(asml, t);
                } else {
                    let t = f_mul_mesa(
                        f_mul_mesa(
                            f_mul_mesa(f_mul_mesa(*sumsq, SSML), SSML),
                            *scale,
                        ),
                        *scale,
                    );
                    asml = f_add_mesa(asml, t);
                }
            }
        } else {
            let t = f_mul_mesa(f_mul_mesa(*sumsq, *scale), *scale);
            amed = f_add_mesa(amed, t);
        }
    }
    // zlassq.f90:224-259 (zlassq.o +0x22a..+0x356)
    if abig > 0.0 {
        if amed > 0.0 || amed.is_nan() {
            abig = f_add_mesa(abig, f_mul_mesa(f_mul_mesa(amed, SBIG), SBIG));
        }
        *scale = 1.0 / SBIG;
        *sumsq = abig;
    } else if asml > 0.0 {
        if amed > 0.0 || amed.is_nan() {
            let amed2 = f_sqrt_mesa(amed);
            let asml2 = f_mul_mesa(f_sqrt_mesa(asml), 1.0 / SSML);
            let (ymin, ymax) = if asml2 > amed2 {
                (amed2, asml2)
            } else {
                (asml2, amed2)
            };
            *scale = 1.0;
            let r = f_div_mesa(ymin, ymax);
            *sumsq = f_mul_mesa(
                f_add_mesa(f_mul_mesa(r, r), 1.0),
                f_mul_mesa(ymax, ymax),
            );
        } else {
            *scale = 1.0 / SSML;
            *sumsq = asml;
        }
    } else {
        *scale = 1.0;
        *sumsq = amed;
    }
}

/// `ZLARFG` (`SRC/zlarfg.f`, SDK CRMATH build): elementary reflector `H`
/// with `H**H*(alpha; x) = (beta; 0)`, `beta` real. Updates `alpha` to
/// `beta` and `x` to `v`; returns `tau`.
pub fn zlarfg(n: usize, alpha: &mut Cplx, x: &mut [Cplx], incx: usize) -> Cplx {
    if n == 0 {
        return ZERO;
    }
    let mut xnorm = dznrm2(n - 1, x, incx);
    let mut alphr = alpha.re;
    let mut alphi = alpha.im;
    if xnorm == 0.0 && alphi == 0.0 {
        // H = I (zlarfg.f:151-155)
        return ZERO;
    }
    // zlarfg.f:160-193 (zlarfg.o +0x10c..+0x2d5)
    let mut beta = -sign(dlapy3(alphr, alphi, xnorm), alphr);
    let safmin = f_div_mesa(dlamch::SFMIN, dlamch::EPS);
    let rsafmn = f_div_mesa(1.0, safmin);
    let mut knt = 0;
    if beta.abs() < safmin {
        loop {
            knt += 1;
            zdscal(n - 1, rsafmn, x, incx);
            beta = f_mul_mesa(beta, rsafmn);
            alphi = f_mul_mesa(alphi, rsafmn);
            // zlarfg.o +0x2d5: rsafmn is dst
            alphr = f_mul_mesa(rsafmn, alphr);
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = dznrm2(n - 1, x, incx);
        *alpha = Cplx::new(alphr, alphi);
        beta = -sign(dlapy3(alphr, alphi, xnorm), alphr);
    }
    let tau = Cplx::new(
        f_div_mesa(f_sub_mesa(beta, alphr), beta),
        -f_div_mesa(alphi, beta),
    );
    // ALPHA - BETA: the real BETA is widened to (beta, 0), Im - 0 folds
    let scale = zladiv(ONE, Cplx::new(f_sub_mesa(alpha.re, beta), alpha.im));
    zscal(n - 1, scale, x, incx);
    for _ in 0..knt {
        beta = f_mul_mesa(beta, safmin);
    }
    *alpha = Cplx::from_real(beta);
    tau
}

/// `ZLARF` (`SRC/zlarf.f`): apply `H = I - tau*v*v**H` to `C` from the left
/// (`side = 'L'`) or right. `v` is passed as its own (copied) vector.
/// `work` needs `n` (left) or `m` (right) entries.
///
/// # Errors
///
/// Propagates [`zgemv`]/[`zgerc`] errors.
pub fn zlarf(
    side: u8,
    m: usize,
    n: usize,
    v: &[Cplx],
    incv: usize,
    tau: Cplx,
    c: &mut [Cplx],
    ldc: usize,
    work: &mut [Cplx],
) -> Result<(), LapackError> {
    let applyleft = lsame(side, b'L');
    let mut lastv = 0;
    let mut lastc = 0;
    if !tau.is_zero() {
        // zlarf.f:169-190
        lastv = if applyleft { m } else { n };
        let mut i = 1 + lastv.saturating_sub(1) * incv;
        while lastv > 0 && v[i - 1].is_zero() {
            lastv -= 1;
            if lastv > 0 {
                i -= incv;
            }
        }
        // ILAZLC/ILAZLR only matter when lastv > 0 (zlarf.f:198, 213)
        if lastv > 0 {
            lastc = if applyleft {
                ilazlc(lastv, n, c, ldc)
            } else {
                ilazlr(m, lastv, c, ldc)
            };
        }
    }
    if lastv > 0 {
        if applyleft {
            // zlarf.f:202-207
            zgemv(b'C', lastv, lastc, ONE, c, ldc, v, incv, ZERO, work, 1)?;
            zgerc(lastv, lastc, -tau, v, incv, work, 1, c, ldc)?;
        } else {
            // zlarf.f:217-222
            zgemv(b'N', lastc, lastv, ONE, c, ldc, v, incv, ZERO, work, 1)?;
            zgerc(lastc, lastv, -tau, work, 1, v, incv, c, ldc)?;
        }
    }
    Ok(())
}

/// Per-loop SSE2 operand order of MESA SDK `liblapack.a(zlasr.o)`.
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct ZlasrOrder {
    cy_first: bool,
    cx_r_dst: bool,
    cx_im_r_first: bool,
    sy_r_dst: bool,
    sy_im_r_first: bool,
    cy_r_dst: bool,
    cy_im_r_first: bool,
    sx_r_dst: bool,
    sx_im_r_first: bool,
}

#[inline]
fn sdk_mul_real_widened(
    z: Cplx,
    r: f64,
    r_dst: bool,
    im_r_first: bool,
) -> Cplx {
    let pr = if r_dst {
        f_mul_mesa(r, z.re)
    } else {
        f_mul_mesa(z.re, r)
    };
    let pi = if r_dst {
        f_mul_mesa(r, z.im)
    } else {
        f_mul_mesa(z.im, r)
    };
    let re = f_sub_mesa(pr, f_mul_mesa(z.im, 0.0));
    let im = if im_r_first {
        f_add_mesa(pi, f_mul_mesa(z.re, 0.0))
    } else {
        f_add_mesa(f_mul_mesa(z.re, 0.0), pi)
    };
    Cplx::new(re, im)
}

#[inline]
fn zlasr_rot_pair(
    x: Cplx,
    y: Cplx,
    c: f64,
    s: f64,
    order: ZlasrOrder,
) -> (Cplx, Cplx) {
    let c_x = sdk_mul_real_widened(x, c, order.cx_r_dst, order.cx_im_r_first);
    let s_y = sdk_mul_real_widened(y, s, order.sy_r_dst, order.sy_im_r_first);
    let new_x =
        Cplx::new(f_sub_mesa(c_x.re, s_y.re), f_sub_mesa(c_x.im, s_y.im));
    let c_y = sdk_mul_real_widened(y, c, order.cy_r_dst, order.cy_im_r_first);
    let s_x = sdk_mul_real_widened(x, s, order.sx_r_dst, order.sx_im_r_first);
    let new_y = if order.cy_first {
        Cplx::new(f_add_mesa(c_y.re, s_x.re), f_add_mesa(c_y.im, s_x.im))
    } else {
        Cplx::new(f_add_mesa(s_x.re, c_y.re), f_add_mesa(s_x.im, c_y.im))
    };
    (new_x, new_y)
}

/// `ZLASR` (`SRC/zlasr.f`): apply the real plane rotations
/// `(c(j), s(j))` to the complex `A` from the left (`side = 'L'`) or right
/// (`'R'`), forward (`direct = 'F'`) or backward (`'B'`), with variable
/// (`pivot = 'V'`), top (`'T'`) or bottom (`'B'`) pivot, routed in MESA SDK
/// `liblapack.a(zlasr.o)` SSE2 widened-real operand order (`#1984`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for invalid options.
#[allow(clippy::many_single_char_names, clippy::match_same_arms)]
pub fn zlasr(
    side: u8,
    pivot: u8,
    direct: u8,
    m: usize,
    n: usize,
    c: &[f64],
    s: &[f64],
    a: &mut [Cplx],
    lda: usize,
) -> Result<(), LapackError> {
    let left = lsame(side, b'L');
    if !left && !lsame(side, b'R') {
        return Err(LapackError::IllegalArgument {
            routine: "ZLASR",
            info: 1,
        });
    }
    let pv = lsame(pivot, b'V');
    let pt = lsame(pivot, b'T');
    let pb = lsame(pivot, b'B');
    if !pv && !pt && !pb {
        return Err(LapackError::IllegalArgument {
            routine: "ZLASR",
            info: 2,
        });
    }
    let fwd = lsame(direct, b'F');
    if !fwd && !lsame(direct, b'B') {
        return Err(LapackError::IllegalArgument {
            routine: "ZLASR",
            info: 3,
        });
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    let order = match (left, pv, pt, fwd) {
        // LVF: zlasr.o +0x260..+0x315
        (true, true, _, true) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: true,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: false,
            cy_r_dst: false,
            cy_im_r_first: true,
            sx_r_dst: false,
            sx_im_r_first: true,
        },
        // LVB: zlasr.o +0xa60..+0xb14
        (true, true, _, false) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: true,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: false,
            cy_r_dst: false,
            cy_im_r_first: true,
            sx_r_dst: false,
            sx_im_r_first: true,
        },
        // RVF: zlasr.o +0x490..+0x56c
        (false, true, _, true) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: false,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: false,
            cy_r_dst: false,
            cy_im_r_first: false,
            sx_r_dst: false,
            sx_im_r_first: true,
        },
        // RVB: zlasr.o +0x11d0..+0x12a2
        (false, true, _, false) => ZlasrOrder {
            cy_first: false,
            cx_r_dst: true,
            cx_im_r_first: true,
            sy_r_dst: true,
            sy_im_r_first: true,
            cy_r_dst: true,
            cy_im_r_first: true,
            sx_r_dst: false,
            sx_im_r_first: false,
        },
        // LTF: zlasr.o +0x890..+0x96a
        (true, false, true, true) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: true,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: false,
            cy_r_dst: false,
            cy_im_r_first: false,
            sx_r_dst: false,
            sx_im_r_first: true,
        },
        // LTB: zlasr.o +0xfd0..+0x10aa
        (true, false, true, false) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: true,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: false,
            cy_r_dst: false,
            cy_im_r_first: false,
            sx_r_dst: false,
            sx_im_r_first: true,
        },
        // RTF: zlasr.o +0xc30..+0xd01
        (false, false, true, true) => ZlasrOrder {
            cy_first: false,
            cx_r_dst: false,
            cx_im_r_first: true,
            sy_r_dst: true,
            sy_im_r_first: true,
            cy_r_dst: true,
            cy_im_r_first: true,
            sx_r_dst: false,
            sx_im_r_first: false,
        },
        // RTB: zlasr.o +0x13b0..+0x149b
        (false, false, true, false) => ZlasrOrder {
            cy_first: false,
            cx_r_dst: false,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: false,
            cy_r_dst: true,
            cy_im_r_first: true,
            sx_r_dst: false,
            sx_im_r_first: true,
        },
        // LBF: zlasr.o +0x6e0..+0x7b9
        (true, false, false, true) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: false,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: true,
            cy_r_dst: false,
            cy_im_r_first: false,
            sx_r_dst: false,
            sx_im_r_first: false,
        },
        // LBB: zlasr.o +0x15a0..+0x1679
        (true, false, false, false) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: false,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: true,
            cy_r_dst: false,
            cy_im_r_first: false,
            sx_r_dst: false,
            sx_im_r_first: false,
        },
        // RBF: zlasr.o +0xe20..+0xef2
        (false, false, false, true) => ZlasrOrder {
            cy_first: true,
            cx_r_dst: false,
            cx_im_r_first: false,
            sy_r_dst: false,
            sy_im_r_first: true,
            cy_r_dst: false,
            cy_im_r_first: true,
            sx_r_dst: false,
            sx_im_r_first: false,
        },
        // RBB: zlasr.o +0x1790..+0x1869
        (false, false, false, false) => ZlasrOrder {
            cy_first: false,
            cx_r_dst: false,
            cx_im_r_first: false,
            sy_r_dst: true,
            sy_im_r_first: false,
            cy_r_dst: false,
            cy_im_r_first: false,
            sx_r_dst: false,
            sx_im_r_first: false,
        },
    };
    let (len, inner) = if left { (m, n) } else { (n, m) };
    if pv {
        // A(J+1) = CTEMP*TEMP - STEMP*A(J); A(J) = STEMP*TEMP + CTEMP*A(J)
        // (zlasr.f:275-277, 287-289, 358-360, 370-372)
        let js: Vec<usize> = if fwd {
            (1..len).collect()
        } else {
            (1..len).rev().collect()
        };
        for j in js {
            let ctemp = c[j - 1];
            let stemp = s[j - 1];
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 1..=inner {
                    let (px, py) = if left {
                        (ix(j + 1, i, lda), ix(j, i, lda))
                    } else {
                        (ix(i, j + 1, lda), ix(i, j, lda))
                    };
                    let (nx, ny) =
                        zlasr_rot_pair(a[px], a[py], ctemp, stemp, order);
                    a[px] = nx;
                    a[py] = ny;
                }
            }
        }
    } else if pt {
        // A(J) = CTEMP*TEMP - STEMP*A(1); A(1) = STEMP*TEMP + CTEMP*A(1),
        // TEMP = A(J), rotation J-1 (zlasr.f:294-318, 377-401)
        let js: Vec<usize> = if fwd {
            (2..=len).collect()
        } else {
            (2..=len).rev().collect()
        };
        for j in js {
            let ctemp = c[j - 2];
            let stemp = s[j - 2];
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 1..=inner {
                    let (px, py) = if left {
                        (ix(j, i, lda), ix(1, i, lda))
                    } else {
                        (ix(i, j, lda), ix(i, 1, lda))
                    };
                    let (nx, ny) =
                        zlasr_rot_pair(a[px], a[py], ctemp, stemp, order);
                    a[px] = nx;
                    a[py] = ny;
                }
            }
        }
    } else {
        // A(J) = STEMP*A(LEN) + CTEMP*TEMP; A(LEN) = CTEMP*A(LEN) - STEMP*TEMP,
        // TEMP = A(J), rotation J (zlasr.f:319-343, 402-426)
        let js: Vec<usize> = if fwd {
            (1..len).collect()
        } else {
            (1..len).rev().collect()
        };
        for j in js {
            let ctemp = c[j - 1];
            let stemp = s[j - 1];
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 1..=inner {
                    let (px, py) = if left {
                        (ix(len, i, lda), ix(j, i, lda))
                    } else {
                        (ix(i, len, lda), ix(i, j, lda))
                    };
                    let (nx, ny) =
                        zlasr_rot_pair(a[px], a[py], ctemp, stemp, order);
                    a[px] = nx;
                    a[py] = ny;
                }
            }
        }
    }
    Ok(())
}

/// `ZLASWP` (`SRC/zlaswp.f`): row interchanges `k1..k2` of `ipiv`
/// (1-based) on the `n` columns of `A`, forward (`incx = 1`) or backward
/// (`incx = -1`). The interchanges are pure moves, so upstream's 32-column
/// blocking does not affect the result.
pub fn zlaswp(
    n: usize,
    a: &mut [Cplx],
    lda: usize,
    k1: usize,
    k2: usize,
    ipiv: &[usize],
    incx: i32,
) {
    let rows: Vec<usize> = match incx.cmp(&0) {
        std::cmp::Ordering::Greater => (k1..=k2).collect(),
        std::cmp::Ordering::Less => (k1..=k2).rev().collect(),
        std::cmp::Ordering::Equal => return,
    };
    for i in rows {
        let ip = ipiv[i - 1];
        if ip != i {
            for k in 1..=n {
                a.swap(ix(i, k, lda), ix(ip, k, lda));
            }
        }
    }
}
