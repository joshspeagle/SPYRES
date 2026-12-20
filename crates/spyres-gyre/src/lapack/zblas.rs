// SPDX-License-Identifier: GPL-3.0-only
//! Reference BLAS 3.12.0 complex routines (`BLAS/SRC/*.f`, `dznrm2.f90`),
//! double precision, as the MESA SDK `26.6.1` builds them
//! (`gfortran -O2 -fPIC`). Every routine here is instruction-identical to
//! that build of the netlib source except `ZDSCAL`, whose `DCMPLX` is
//! CRMATH's `dcmplx` (a plain constructor, so the arithmetic is unchanged).
//!
//! Complex arithmetic follows gfortran's inline expansion
//! ([`crate::fcomplex`]): a real operand of a complex product is widened to
//! `(r, +0)` and the full product is kept ([`Cplx::real_mul`]).
//!
//! Vectors are slices starting at `X(1)` with a positive increment.

use super::{ix, lsame, LapackError};
use crate::fcomplex::Cplx;
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
};

const ZERO: Cplx = Cplx::new(0.0, 0.0);
const ONE: Cplx = Cplx::new(1.0, 0.0);

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}

/// `DCABS1` (`BLAS/SRC/dcabs1.f:61`): `|Re z| + |Im z|`.
#[must_use]
#[inline]
pub fn dcabs1(z: Cplx) -> f64 {
    f_add_mesa(z.re.abs(), z.im.abs())
}

/// `DZASUM` (`BLAS/SRC/dzasum.f`): sum of `|Re z| + |Im z|`.
#[must_use]
pub fn dzasum(n: usize, zx: &[Cplx], incx: usize) -> f64 {
    if n == 0 || incx == 0 {
        return 0.0;
    }
    let mut stemp = 0.0_f64;
    for i in 0..n {
        stemp = f_add_mesa(stemp, dcabs1(zx[i * incx]));
    }
    stemp
}

/// `IZAMAX` (`BLAS/SRC/izamax.f`): 1-based index of the first maximal
/// [`dcabs1`]; 0 for `n == 0` or `incx == 0`.
#[must_use]
pub fn izamax(n: usize, zx: &[Cplx], incx: usize) -> usize {
    if n == 0 || incx == 0 {
        return 0;
    }
    let mut imax = 1;
    if n == 1 {
        return 1;
    }
    // izamax.f:101-107 (incx = 1) and :112-121 visit the same elements
    let mut dmax = dcabs1(zx[0]);
    for i in 2..=n {
        let v = dcabs1(zx[(i - 1) * incx]);
        if v > dmax {
            imax = i;
            dmax = v;
        }
    }
    imax
}

/// `DZNRM2` (`BLAS/SRC/dznrm2.f90`, Blue's algorithm, Anderson 2017):
/// Euclidean norm of a complex vector, the real and imaginary parts of each
/// element accumulated in that order.
#[must_use]
pub fn dznrm2(n: usize, x: &[Cplx], incx: usize) -> f64 {
    // Blue's scaling constants for binary64 (dznrm2.f90:95-102)
    const TSML: f64 = f64::from_bits(0x2000_0000_0000_0000); // 2**-511
    const TBIG: f64 = f64::from_bits(0x5E50_0000_0000_0000); // 2**486
    const SSML: f64 = f64::from_bits(0x6180_0000_0000_0000); // 2**537
    const SBIG: f64 = f64::from_bits(0x1E50_0000_0000_0000); // 2**-538
    const MAXN: f64 = f64::MAX;
    if n == 0 {
        return 0.0;
    }
    let mut notbig = true;
    let mut asml = 0.0_f64;
    let mut amed = 0.0_f64;
    let mut abig = 0.0_f64;
    let mut acc = |raw: f64| {
        let ax = raw.abs();
        if ax > TBIG {
            // dznrm2.o +0x70..+0x80, +0xec..+0x100
            let t = f_mul_mesa(ax, SBIG);
            abig = f_add_mesa(abig, f_mul_mesa(t, t));
            notbig = false;
        } else if ax < TSML {
            // dznrm2.o +0x160..+0x172, +0x1aa..+0x1b7
            if notbig {
                let t = f_mul_mesa(ax, SSML);
                asml = f_add_mesa(asml, f_mul_mesa(t, t));
            }
        } else {
            // dznrm2.o +0x148..+0x150, +0x8e..+0x93: signed raw, amed as dst
            amed = f_add_mesa(amed, f_mul_mesa(raw, raw));
        }
    };
    // dznrm2.f90:144-165
    for i in 0..n {
        let z = x[i * incx];
        acc(z.re);
        acc(z.im);
    }
    let (scl, sumsq);
    // dznrm2.f90:169-201 (dznrm2.o +0x108..+0x291)
    if abig > 0.0 {
        #[allow(clippy::eq_op)]
        if amed > 0.0 || amed > MAXN || amed != amed {
            // dznrm2.o +0x128..+0x138: (amed * SBIG) * SBIG is dst
            sumsq = f_add_mesa(f_mul_mesa(f_mul_mesa(amed, SBIG), SBIG), abig);
        } else {
            sumsq = abig;
        }
        scl = 1.0 / SBIG;
    } else if asml > 0.0 {
        #[allow(clippy::eq_op)]
        if amed > 0.0 || amed > MAXN || amed != amed {
            let amed2 = f_sqrt_mesa(amed);
            let asml2 = f_mul_mesa(f_sqrt_mesa(asml), 1.0 / SSML);
            let (ymin, ymax) = if !amed.is_nan() && asml2 > amed2 {
                (amed2, asml2)
            } else {
                (asml2, amed2)
            };
            scl = 1.0;
            let r = f_div_mesa(ymin, ymax);
            // dznrm2.o +0x230..+0x23c: ymax * ymax is dst
            sumsq = f_mul_mesa(
                f_mul_mesa(ymax, ymax),
                f_add_mesa(f_mul_mesa(r, r), 1.0),
            );
        } else {
            scl = 1.0 / SSML;
            sumsq = asml;
        }
    } else {
        scl = 1.0;
        sumsq = amed;
    }
    // dznrm2.o +0x13c..+0x140: sqrt(sumsq) is dst
    f_mul_mesa(f_sqrt_mesa(sumsq), scl)
}

/// `ZSCAL` (`BLAS/SRC/zscal.f`, SDK CRMATH build): `x = za*x` (returns early
/// when `za == (1, 0)`).
pub fn zscal(n: usize, za: Cplx, zx: &mut [Cplx], incx: usize) {
    if n == 0 || incx == 0 || za.feq(ONE) {
        return;
    }
    // zscal.o: unit-stride (+0x100..+0x129) puts zx as mulpd dst and
    // zx.re*za.im as addpd dst; general-stride (+0x80..+0xa8) puts za.re as
    // the first mulpd dst and za.re*zx.im as addpd dst.
    if incx == 1 {
        for z in zx.iter_mut().take(n) {
            let x = *z;
            *z = Cplx::new(
                f_sub_mesa(f_mul_mesa(x.re, za.re), f_mul_mesa(x.im, za.im)),
                f_add_mesa(f_mul_mesa(x.re, za.im), f_mul_mesa(x.im, za.re)),
            );
        }
    } else {
        for i in 0..n {
            let x = zx[i * incx];
            zx[i * incx] = Cplx::new(
                f_sub_mesa(f_mul_mesa(za.re, x.re), f_mul_mesa(x.im, za.im)),
                f_add_mesa(f_mul_mesa(za.re, x.im), f_mul_mesa(x.re, za.im)),
            );
        }
    }
}

/// `ZDSCAL` (`BLAS/SRC/zdscal.f`, SDK CRMATH build): `x = da*x` with real
/// `da`, `DCMPLX(z.re*da, da*z.im)` (`zdscal.o +0x67..+0x75`, `+0xe8..+0xf6`);
/// returns early when `da == 1`.
pub fn zdscal(n: usize, da: f64, zx: &mut [Cplx], incx: usize) {
    if n == 0 || incx == 0 || da == 1.0 {
        return;
    }
    for i in 0..n {
        let z = zx[i * incx];
        zx[i * incx] = Cplx::new(f_mul_mesa(z.re, da), f_mul_mesa(da, z.im));
    }
}

/// `ZDROT` (`BLAS/SRC/zdrot.f`) on two vectors of one array (`x` at
/// offset `ox`, `y` at offset `oy`): `x' = c*x + s*y`, `y' = c*y - s*x`
/// with real `c`, `s` (zdrot.f:126-128), routed in MESA SDK `libblas.a(zdrot.o)`
/// SSE2 widened-real operand order (`c -> (c, 0.0)`, `s -> (s, 0.0)`).
#[allow(clippy::too_many_arguments)]
pub fn zdrot_in(
    n: usize,
    a: &mut [Cplx],
    ox: usize,
    incx: usize,
    oy: usize,
    incy: usize,
    c: f64,
    s: f64,
) {
    if incx == 1 && incy == 1 {
        // zdrot.o +0x1a0..+0x26a (unit stride)
        for i in 0..n {
            let px = ox + i;
            let py = oy + i;
            let cx = a[px];
            let cy = a[py];
            let c_y = Cplx::new(
                f_sub_mesa(f_mul_mesa(cy.re, c), f_mul_mesa(cy.im, 0.0)),
                f_add_mesa(f_mul_mesa(cy.im, c), f_mul_mesa(cy.re, 0.0)),
            );
            let s_x = Cplx::new(
                f_sub_mesa(f_mul_mesa(cx.re, s), f_mul_mesa(cx.im, 0.0)),
                f_add_mesa(f_mul_mesa(cx.im, s), f_mul_mesa(cx.re, 0.0)),
            );
            let new_y = Cplx::new(
                f_sub_mesa(c_y.re, s_x.re),
                f_sub_mesa(c_y.im, s_x.im),
            );
            let c_x = Cplx::new(
                f_sub_mesa(f_mul_mesa(cx.re, c), f_mul_mesa(cx.im, 0.0)),
                f_add_mesa(f_mul_mesa(cx.im, c), f_mul_mesa(cx.re, 0.0)),
            );
            let s_y = Cplx::new(
                f_sub_mesa(f_mul_mesa(cy.re, s), f_mul_mesa(cy.im, 0.0)),
                f_add_mesa(f_mul_mesa(cy.im, s), f_mul_mesa(cy.re, 0.0)),
            );
            let new_x = Cplx::new(
                f_add_mesa(c_x.re, s_y.re),
                f_add_mesa(c_x.im, s_y.im),
            );
            a[py] = new_y;
            a[px] = new_x;
        }
    } else {
        // zdrot.o +0xb0..+0x16e (general stride)
        for i in 0..n {
            let px = ox + i * incx;
            let py = oy + i * incy;
            let cx = a[px];
            let cy = a[py];
            let c_y = Cplx::new(
                f_sub_mesa(f_mul_mesa(cy.re, c), f_mul_mesa(cy.im, 0.0)),
                f_add_mesa(f_mul_mesa(cy.im, c), f_mul_mesa(cy.re, 0.0)),
            );
            let s_x = Cplx::new(
                f_sub_mesa(f_mul_mesa(s, cx.re), f_mul_mesa(0.0, cx.im)),
                f_add_mesa(f_mul_mesa(s, cx.im), f_mul_mesa(0.0, cx.re)),
            );
            let new_y = Cplx::new(
                f_sub_mesa(c_y.re, s_x.re),
                f_sub_mesa(c_y.im, s_x.im),
            );
            let s_y = Cplx::new(
                f_sub_mesa(f_mul_mesa(s, cy.re), f_mul_mesa(cy.im, 0.0)),
                f_add_mesa(f_mul_mesa(cy.re, 0.0), f_mul_mesa(s, cy.im)),
            );
            let c_x = Cplx::new(
                f_sub_mesa(f_mul_mesa(cx.re, c), f_mul_mesa(cx.im, 0.0)),
                f_add_mesa(f_mul_mesa(cx.im, c), f_mul_mesa(cx.re, 0.0)),
            );
            let new_x = Cplx::new(
                f_add_mesa(s_y.re, c_x.re),
                f_add_mesa(s_y.im, c_x.im),
            );
            a[py] = new_y;
            a[px] = new_x;
        }
    }
}

/// `ZSWAP` (`BLAS/SRC/zswap.f`) on two vectors of one array.
pub fn zswap_in(
    n: usize,
    a: &mut [Cplx],
    ox: usize,
    incx: usize,
    oy: usize,
    incy: usize,
) {
    for i in 0..n {
        a.swap(ox + i * incx, oy + i * incy);
    }
}

/// `ZCOPY` (`BLAS/SRC/zcopy.f`).
pub fn zcopy(n: usize, zx: &[Cplx], incx: usize, zy: &mut [Cplx], incy: usize) {
    for i in 0..n {
        zy[i * incy] = zx[i * incx];
    }
}

/// `ZAXPY` (`BLAS/SRC/zaxpy.f`): `y = y + za*x`.
pub fn zaxpy(
    n: usize,
    za: Cplx,
    zx: &[Cplx],
    incx: usize,
    zy: &mut [Cplx],
    incy: usize,
) {
    if n == 0 || dcabs1(za) == 0.0 {
        return;
    }
    for i in 0..n {
        let x = zx[i * incx];
        let y = zy[i * incy];
        // zaxpy.o +0x100..+0x134 (general), +0x1c0..+0x1f0 (unit):
        // x is mulpd dst, prod is addpd dst.
        let prod = Cplx::new(
            f_sub_mesa(f_mul_mesa(x.re, za.re), f_mul_mesa(x.im, za.im)),
            f_add_mesa(f_mul_mesa(x.re, za.im), f_mul_mesa(x.im, za.re)),
        );
        zy[i * incy] =
            Cplx::new(f_add_mesa(prod.re, y.re), f_add_mesa(prod.im, y.im));
    }
}

/// `ZDOTC` (`BLAS/SRC/zdotc.f`, SDK CRMATH build): `x^H * y`, operand order
/// matched to `zdotc.o +0x80..+0xc2` (general: `x.re` is `mulpd` dst) and
/// `+0x100..+0x140` (unit: `y` is `mulpd` dst).
#[must_use]
pub fn zdotc(
    n: usize,
    zx: &[Cplx],
    incx: usize,
    zy: &[Cplx],
    incy: usize,
) -> Cplx {
    let mut ztemp = ZERO;
    let unit = incx == 1 && incy == 1;
    for i in 0..n {
        let x = zx[i * incx];
        let y = zy[i * incy];
        let conj_im = -x.im;
        let (re_p, im_p) = if unit {
            (f_mul_mesa(y.re, x.re), f_mul_mesa(y.im, x.re))
        } else {
            (f_mul_mesa(x.re, y.re), f_mul_mesa(x.re, y.im))
        };
        let prod = Cplx::new(
            f_sub_mesa(re_p, f_mul_mesa(conj_im, y.im)),
            f_add_mesa(f_mul_mesa(conj_im, y.re), im_p),
        );
        ztemp = Cplx::new(
            f_add_mesa(ztemp.re, prod.re),
            f_add_mesa(ztemp.im, prod.im),
        );
    }
    ztemp
}

/// `ZDOTU` (`BLAS/SRC/zdotu.f`, SDK CRMATH build): `x^T * y`, operand order
/// matched to `zdotu.o +0x70..+0xae` (general) and `+0xe0..+0x11c` (unit).
#[must_use]
pub fn zdotu(
    n: usize,
    zx: &[Cplx],
    incx: usize,
    zy: &[Cplx],
    incy: usize,
) -> Cplx {
    let mut ztemp = ZERO;
    for i in 0..n {
        let x = zx[i * incx];
        let y = zy[i * incy];
        let prod = Cplx::new(
            f_sub_mesa(f_mul_mesa(y.re, x.re), f_mul_mesa(x.im, y.im)),
            f_add_mesa(f_mul_mesa(x.im, y.re), f_mul_mesa(y.im, x.re)),
        );
        ztemp = Cplx::new(
            f_add_mesa(ztemp.re, prod.re),
            f_add_mesa(ztemp.im, prod.im),
        );
    }
    ztemp
}

/// `ZGEMV` (`BLAS/SRC/zgemv.f`): `y = alpha*op(A)*x + beta*y`,
/// `op(A) = A`, `A**T` or `A**H`, operand order matched to MESA SDK
/// `libblas.a(zgemv.o)` (#1983).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::many_single_char_names)]
pub fn zgemv(
    trans: u8,
    m: usize,
    n: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    x: &[Cplx],
    incx: usize,
    beta: Cplx,
    y: &mut [Cplx],
    incy: usize,
) -> Result<(), LapackError> {
    if !lsame(trans, b'N') && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(bad("ZGEMV", 1));
    } else if lda < m.max(1) {
        return Err(bad("ZGEMV", 6));
    } else if incx == 0 {
        return Err(bad("ZGEMV", 8));
    } else if incy == 0 {
        return Err(bad("ZGEMV", 11));
    }
    if m == 0 || n == 0 || (alpha.is_zero() && beta.feq(ONE)) {
        return Ok(());
    }
    let noconj = lsame(trans, b'T');
    let notrans = lsame(trans, b'N');
    let leny = if notrans { m } else { n };
    // y := beta*y (zgemv.f:253-278; zgemv.o:+0x7c0..+0x7e8, +0xac0..+0xae9)
    if !beta.feq(ONE) {
        if beta.is_zero() {
            for i in 0..leny {
                y[i * incy] = ZERO;
            }
        } else {
            for i in 0..leny {
                y[i * incy] = zgemm_scalar_mul_ydst(beta, y[i * incy]);
            }
        }
    }
    if alpha.is_zero() {
        return Ok(());
    }
    if notrans {
        // y := alpha*A*x + y (zgemv.f:284-303; zgemv.o:+0x370..+0x3fd, +0x960..+0x9fe)
        for j in 1..=n {
            let temp = zgemm_scalar_mul(alpha, x[(j - 1) * incx]);
            for i in 1..=m {
                let prod = zgemm_axpy_prod(a[ix(i, j, lda)], temp);
                y[(i - 1) * incy] = zgemm_add(prod, y[(i - 1) * incy]);
            }
        }
    } else {
        // y := alpha*A**T*x + y or alpha*A**H*x + y (zgemv.f:308-342)
        for j in 1..=n {
            let mut temp = ZERO;
            if noconj {
                // zgemv.o:+0x620..+0x666, +0x870..+0x8b4
                for i in 1..=m {
                    temp = zgemm_add(
                        temp,
                        zgemm_dot_an_or_tn(a[ix(i, j, lda)], x[(i - 1) * incx]),
                    );
                }
            } else if incx == 1 {
                // zgemv.o:+0xa30..+0xa78
                for i in 1..=m {
                    temp = zgemm_add(
                        temp,
                        zgemm_dot_an_or_tn(a[ix(i, j, lda)].conj(), x[i - 1]),
                    );
                }
            } else {
                // zgemv.o:+0x6e0..+0x72a
                for i in 1..=m {
                    let av = a[ix(i, j, lda)].conj();
                    let xv = x[(i - 1) * incx];
                    let prod = Cplx::new(
                        f_sub_mesa(
                            f_mul_mesa(av.re, xv.re),
                            f_mul_mesa(av.im, xv.im),
                        ),
                        f_add_mesa(
                            f_mul_mesa(av.re, xv.im),
                            f_mul_mesa(av.im, xv.re),
                        ),
                    );
                    temp = zgemm_add(temp, prod);
                }
            }
            // zgemv.o:+0x668..+0x6a6, +0x8b6..+0x8f6
            let at = zgemm_scalar_mul_ydst(alpha, temp);
            y[(j - 1) * incy] = zgemm_add(at, y[(j - 1) * incy]);
        }
    }
    Ok(())
}

/// `ZGERC` (`BLAS/SRC/zgerc.f`): `A = alpha*x*y**H + A`, operand order
/// matched to MESA SDK `libblas.a(zgerc.o)` (#1983).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
pub fn zgerc(
    m: usize,
    n: usize,
    alpha: Cplx,
    x: &[Cplx],
    incx: usize,
    y: &[Cplx],
    incy: usize,
    a: &mut [Cplx],
    lda: usize,
) -> Result<(), LapackError> {
    if incx == 0 {
        return Err(bad("ZGERC", 5));
    } else if incy == 0 {
        return Err(bad("ZGERC", 7));
    } else if lda < m.max(1) {
        return Err(bad("ZGERC", 9));
    }
    if m == 0 || n == 0 || alpha.is_zero() {
        return Ok(());
    }
    // zgerc.f:191-218 (zgerc.o:+0x170..+0x1df, +0x2cc..+0x340)
    for j in 1..=n {
        let yj = y[(j - 1) * incy];
        if !yj.is_zero() {
            let temp = if incx == 1 {
                zgemm_scalar_mul(alpha, yj.conj())
            } else {
                zgemm_scalar_mul_ydst(alpha, yj.conj())
            };
            for i in 1..=m {
                let prod = zgemm_axpy_prod(x[(i - 1) * incx], temp);
                a[ix(i, j, lda)] = zgemm_add(prod, a[ix(i, j, lda)]);
            }
        }
    }
    Ok(())
}

#[inline]
fn zgemm_add(a: Cplx, b: Cplx) -> Cplx {
    Cplx::new(f_add_mesa(a.re, b.re), f_add_mesa(a.im, b.im))
}

/// Complex multiply matching `zgemm.o` scalar form with `x` as real-part
/// `mulsd` dst and `y.im * x.re` as imaginary `addsd` dst (`+0x5c7`,
/// `+0x77e`, `+0x9f1`, `+0xa27`, `+0xa99`, `+0xace`, `+0xe2c`, `+0xe62`,
/// `+0x129f`, `+0x13f6`, `+0x187e`).
#[inline]
fn zgemm_scalar_mul(x: Cplx, y: Cplx) -> Cplx {
    Cplx::new(
        f_sub_mesa(f_mul_mesa(x.re, y.re), f_mul_mesa(x.im, y.im)),
        f_add_mesa(f_mul_mesa(y.im, x.re), f_mul_mesa(y.re, x.im)),
    )
}

/// Complex multiply matching `zgemm.o` epilogue (`+0x126a`, `+0x184b`) with
/// `y` as `mulsd` dst on all four partial products and `y.im * x.re` as
/// imaginary `addsd` dst.
#[inline]
fn zgemm_scalar_mul_ydst(x: Cplx, y: Cplx) -> Cplx {
    Cplx::new(
        f_sub_mesa(f_mul_mesa(y.re, x.re), f_mul_mesa(y.im, x.im)),
        f_add_mesa(f_mul_mesa(y.im, x.re), f_mul_mesa(y.re, x.im)),
    )
}

/// `beta * C(i, j)` for `alpha == 0` (`zgemm.o:+0xf80..+0xfa9`).
#[inline]
fn zgemm_beta_scale_alpha0(beta: Cplx, c: Cplx) -> Cplx {
    Cplx::new(
        f_sub_mesa(f_mul_mesa(beta.re, c.re), f_mul_mesa(c.im, beta.im)),
        f_add_mesa(f_mul_mesa(beta.re, c.im), f_mul_mesa(c.re, beta.im)),
    )
}

/// `beta * C(i, j)` for the untransposed-A (`axpy`) paths
/// (`zgemm.o:+0x880`, `+0x1000`, `+0x1500`).
#[inline]
fn zgemm_beta_scale_axpy(beta: Cplx, c: Cplx) -> Cplx {
    Cplx::new(
        f_sub_mesa(f_mul_mesa(c.re, beta.re), f_mul_mesa(c.im, beta.im)),
        f_add_mesa(f_mul_mesa(c.re, beta.im), f_mul_mesa(c.im, beta.re)),
    )
}

/// Inner `A(i, l) * TEMP` product for the untransposed-A (`axpy`) paths
/// (`zgemm.o:+0x5f0`, `+0x7b0`, `+0x1420`).
#[inline]
fn zgemm_axpy_prod(a: Cplx, temp: Cplx) -> Cplx {
    Cplx::new(
        f_sub_mesa(f_mul_mesa(a.re, temp.re), f_mul_mesa(a.im, temp.im)),
        f_add_mesa(f_mul_mesa(a.im, temp.re), f_mul_mesa(a.re, temp.im)),
    )
}

/// Inner dot-product term `op(A) * B` for `transa in {'C', 'T'}`,
/// `transb = 'N'` (`zgemm.o:+0x980..+0x9ca`, `+0xb70..+0xbb5`).
#[inline]
fn zgemm_dot_an_or_tn(a_eff: Cplx, b: Cplx) -> Cplx {
    Cplx::new(
        f_sub_mesa(f_mul_mesa(b.re, a_eff.re), f_mul_mesa(a_eff.im, b.im)),
        f_add_mesa(f_mul_mesa(a_eff.im, b.re), f_mul_mesa(b.im, a_eff.re)),
    )
}

/// `ZGEMM` (`BLAS/SRC/zgemm.f`): `C = alpha*op(A)*op(B) + beta*C` with
/// `op(X) = X`, `X**T` or `X**H`, operand order matched to MESA SDK
/// `libblas.a(zgemm.o)` (#1983).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream.
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub fn zgemm(
    transa: u8,
    transb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    b: &[Cplx],
    ldb: usize,
    beta: Cplx,
    c: &mut [Cplx],
    ldc: usize,
) -> Result<(), LapackError> {
    // zgemm.f:231-244
    let nota = lsame(transa, b'N');
    let notb = lsame(transb, b'N');
    let conja = lsame(transa, b'C');
    let conjb = lsame(transb, b'C');
    let nrowa = if nota { m } else { k };
    let nrowb = if notb { k } else { n };
    // zgemm.f:248-270
    if !nota && !conja && !lsame(transa, b'T') {
        return Err(bad("ZGEMM", 1));
    } else if !notb && !conjb && !lsame(transb, b'T') {
        return Err(bad("ZGEMM", 2));
    } else if lda < nrowa.max(1) {
        return Err(bad("ZGEMM", 8));
    } else if ldb < nrowb.max(1) {
        return Err(bad("ZGEMM", 10));
    } else if ldc < m.max(1) {
        return Err(bad("ZGEMM", 13));
    }
    if m == 0 || n == 0 || ((alpha.is_zero() || k == 0) && beta.feq(ONE)) {
        return Ok(());
    }
    if alpha.is_zero() {
        // zgemm.f:280-295 (zgemm.o:+0xf20..+0xfc1)
        for j in 1..=n {
            for i in 1..=m {
                c[ix(i, j, ldc)] = if beta.is_zero() {
                    ZERO
                } else {
                    zgemm_beta_scale_alpha0(beta, c[ix(i, j, ldc)])
                };
            }
        }
        return Ok(());
    }
    // `TEMP` accumulated over L, then `C(I,J) = ALPHA*TEMP` or
    // `ALPHA*TEMP + BETA*C(I,J)` (the transposed-A forms).
    let dot_form = |c: &mut [Cplx],
                    elem: &dyn Fn(usize, usize, usize) -> Cplx,
                    mul_alpha: &dyn Fn(Cplx) -> Cplx,
                    mul_beta: &dyn Fn(Cplx) -> Cplx| {
        for j in 1..=n {
            for i in 1..=m {
                let mut temp = ZERO;
                for l in 1..=k {
                    temp = zgemm_add(temp, elem(i, j, l));
                }
                let at = mul_alpha(temp);
                c[ix(i, j, ldc)] = if beta.is_zero() {
                    at
                } else {
                    zgemm_add(at, mul_beta(c[ix(i, j, ldc)]))
                };
            }
        }
    };
    // `C(:,J)` scaled by `BETA`, then `C(I,J) = C(I,J) + TEMP*A(I,L)` with
    // `TEMP = ALPHA*op(B)(L,J)` (the untransposed-A forms).
    let axpy_form = |c: &mut [Cplx], bel: &dyn Fn(usize, usize) -> Cplx| {
        for j in 1..=n {
            if beta.is_zero() {
                for i in 1..=m {
                    c[ix(i, j, ldc)] = ZERO;
                }
            } else if !beta.feq(ONE) {
                for i in 1..=m {
                    c[ix(i, j, ldc)] =
                        zgemm_beta_scale_axpy(beta, c[ix(i, j, ldc)]);
                }
            }
            for l in 1..=k {
                let temp = zgemm_scalar_mul(alpha, bel(l, j));
                for i in 1..=m {
                    c[ix(i, j, ldc)] = zgemm_add(
                        c[ix(i, j, ldc)],
                        zgemm_axpy_prod(a[ix(i, l, lda)], temp),
                    );
                }
            }
        }
    };
    if notb {
        if nota {
            // C := alpha*A*B + beta*C (zgemm.f:304-320, zgemm.o:+0x570..+0x669)
            axpy_form(c, &|l, j| b[ix(l, j, ldb)]);
        } else if conja {
            // C := alpha*A**H*B + beta*C (zgemm.o:+0x931..+0xa80)
            dot_form(
                c,
                &|i, j, l| {
                    zgemm_dot_an_or_tn(
                        a[ix(l, i, lda)].conj(),
                        b[ix(l, j, ldb)],
                    )
                },
                &|t| zgemm_scalar_mul(alpha, t),
                &|cij| zgemm_scalar_mul(beta, cij),
            );
        } else {
            // C := alpha*A**T*B + beta*C (zgemm.o:+0xa88..+0xbdf)
            dot_form(
                c,
                &|i, j, l| {
                    zgemm_dot_an_or_tn(a[ix(l, i, lda)], b[ix(l, j, ldb)])
                },
                &|t| zgemm_scalar_mul(alpha, t),
                &|cij| zgemm_scalar_mul(beta, cij),
            );
        }
    } else if nota {
        if conjb {
            // C := alpha*A*B**H + beta*C (zgemm.o:+0x72b..+0x826)
            axpy_form(c, &|l, j| b[ix(j, l, ldb)].conj());
        } else {
            // C := alpha*A*B**T + beta*C (zgemm.o:+0x13ac..+0x149b)
            axpy_form(c, &|l, j| b[ix(j, l, ldb)]);
        }
    } else if conja {
        if conjb {
            // C := alpha*A**H*B**H + beta*C (zgemm.o:+0xd20..+0xe86)
            let even_end = k & !1;
            dot_form(
                c,
                &|i, j, l| {
                    let av = a[ix(l, i, lda)];
                    let bv = b[ix(j, l, ldb)];
                    if l <= even_end {
                        let nbim = -bv.im;
                        Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(av.re, bv.re),
                                f_mul_mesa(av.im, bv.im),
                            ),
                            f_sub_mesa(
                                f_mul_mesa(nbim, av.re),
                                f_mul_mesa(bv.re, av.im),
                            ),
                        )
                    } else {
                        let naim = -av.im;
                        Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(av.re, bv.re),
                                f_mul_mesa(av.im, bv.im),
                            ),
                            f_sub_mesa(
                                f_mul_mesa(naim, bv.re),
                                f_mul_mesa(bv.im, av.re),
                            ),
                        )
                    }
                },
                &|t| zgemm_scalar_mul(alpha, t),
                &|cij| zgemm_scalar_mul(beta, cij),
            );
        } else {
            // C := alpha*A**H*B**T + beta*C (zgemm.o:+0x17f0..+0x18a2)
            dot_form(
                c,
                &|i, j, l| {
                    zgemm_dot_an_or_tn(
                        a[ix(l, i, lda)].conj(),
                        b[ix(j, l, ldb)],
                    )
                },
                &|t| zgemm_scalar_mul_ydst(alpha, t),
                &|cij| zgemm_scalar_mul(beta, cij),
            );
        }
    } else if conjb {
        // C := alpha*A**T*B**H + beta*C (zgemm.o:+0x1160..+0x12c3)
        let even_end = k & !1;
        dot_form(
            c,
            &|i, j, l| {
                let av = a[ix(l, i, lda)];
                let bv = b[ix(j, l, ldb)].conj();
                if l <= even_end {
                    Cplx::new(
                        f_sub_mesa(
                            f_mul_mesa(av.re, bv.re),
                            f_mul_mesa(bv.im, av.im),
                        ),
                        f_add_mesa(
                            f_mul_mesa(bv.im, av.re),
                            f_mul_mesa(bv.re, av.im),
                        ),
                    )
                } else {
                    Cplx::new(
                        f_sub_mesa(
                            f_mul_mesa(av.re, bv.re),
                            f_mul_mesa(av.im, bv.im),
                        ),
                        f_add_mesa(
                            f_mul_mesa(av.re, bv.im),
                            f_mul_mesa(av.im, bv.re),
                        ),
                    )
                }
            },
            &|t| zgemm_scalar_mul_ydst(alpha, t),
            &|cij| zgemm_scalar_mul(beta, cij),
        );
    } else {
        // C := alpha*A**T*B**T + beta*C (zgemm.o:+0x1610..+0x16bd)
        dot_form(
            c,
            &|i, j, l| {
                let av = a[ix(l, i, lda)];
                let bv = b[ix(j, l, ldb)];
                Cplx::new(
                    f_sub_mesa(
                        f_mul_mesa(av.re, bv.re),
                        f_mul_mesa(av.im, bv.im),
                    ),
                    f_add_mesa(
                        f_mul_mesa(av.re, bv.im),
                        f_mul_mesa(av.im, bv.re),
                    ),
                )
            },
            &|t| {
                Cplx::new(
                    f_sub_mesa(
                        f_mul_mesa(t.re, alpha.re),
                        f_mul_mesa(t.im, alpha.im),
                    ),
                    f_add_mesa(
                        f_mul_mesa(t.re, alpha.im),
                        f_mul_mesa(t.im, alpha.re),
                    ),
                )
            },
            &|cij| {
                Cplx::new(
                    f_sub_mesa(
                        f_mul_mesa(beta.re, cij.re),
                        f_mul_mesa(cij.im, beta.im),
                    ),
                    f_add_mesa(
                        f_mul_mesa(cij.re, beta.im),
                        f_mul_mesa(cij.im, beta.re),
                    ),
                )
            },
        );
    }
    Ok(())
}

/// `ZTRSM` (`BLAS/SRC/ztrsm.f`): solve `op(A)*X = alpha*B` (`SIDE = 'L'`)
/// or `X*op(A) = alpha*B` (`SIDE = 'R'`), `op(A) = A`, `A**T` or `A**H`,
/// overwriting `B`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream.
#[allow(clippy::many_single_char_names)]
pub fn ztrsm(
    side: u8,
    uplo: u8,
    transa: u8,
    diag: u8,
    m: usize,
    n: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    b: &mut [Cplx],
    ldb: usize,
) -> Result<(), LapackError> {
    let lside = lsame(side, b'L');
    let nrowa = if lside { m } else { n };
    let noconj = lsame(transa, b'T');
    let nounit = lsame(diag, b'N');
    let upper = lsame(uplo, b'U');
    if !lside && !lsame(side, b'R') {
        return Err(bad("ZTRSM", 1));
    } else if !upper && !lsame(uplo, b'L') {
        return Err(bad("ZTRSM", 2));
    } else if !lsame(transa, b'N')
        && !lsame(transa, b'T')
        && !lsame(transa, b'C')
    {
        return Err(bad("ZTRSM", 3));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("ZTRSM", 4));
    } else if lda < nrowa.max(1) {
        return Err(bad("ZTRSM", 9));
    } else if ldb < m.max(1) {
        return Err(bad("ZTRSM", 11));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha.is_zero() {
        for j in 1..=n {
            for i in 1..=m {
                b[ix(i, j, ldb)] = ZERO;
            }
        }
        return Ok(());
    }
    if !lside {
        ztrsm_right(upper, transa, noconj, nounit, m, n, alpha, a, lda, b, ldb);
        return Ok(());
    }
    if lsame(transa, b'N') {
        // B := alpha*inv(A)*B (ztrsm.f:278-310)
        for j in 1..=n {
            if !alpha.feq(ONE) {
                for i in 1..=m {
                    b[ix(i, j, ldb)] = alpha * b[ix(i, j, ldb)];
                }
            }
            if upper {
                for k in (1..=m).rev() {
                    if !b[ix(k, j, ldb)].is_zero() {
                        if nounit {
                            b[ix(k, j, ldb)] =
                                b[ix(k, j, ldb)] / a[ix(k, k, lda)];
                        }
                        let bkj = b[ix(k, j, ldb)];
                        for i in 1..k {
                            b[ix(i, j, ldb)] =
                                b[ix(i, j, ldb)] - bkj * a[ix(i, k, lda)];
                        }
                    }
                }
            } else {
                for k in 1..=m {
                    if !b[ix(k, j, ldb)].is_zero() {
                        if nounit {
                            b[ix(k, j, ldb)] =
                                b[ix(k, j, ldb)] / a[ix(k, k, lda)];
                        }
                        let bkj = b[ix(k, j, ldb)];
                        for i in k + 1..=m {
                            b[ix(i, j, ldb)] =
                                b[ix(i, j, ldb)] - bkj * a[ix(i, k, lda)];
                        }
                    }
                }
            }
        }
    } else if upper {
        // B := alpha*inv(A**T)*B or alpha*inv(A**H)*B (ztrsm.f:316-333)
        for j in 1..=n {
            for i in 1..=m {
                let mut temp = alpha * b[ix(i, j, ldb)];
                if noconj {
                    for k in 1..i {
                        temp = temp - a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                    }
                    if nounit {
                        temp = temp / a[ix(i, i, lda)];
                    }
                } else {
                    for k in 1..i {
                        temp =
                            temp - a[ix(k, i, lda)].conj() * b[ix(k, j, ldb)];
                    }
                    if nounit {
                        temp = temp / a[ix(i, i, lda)].conj();
                    }
                }
                b[ix(i, j, ldb)] = temp;
            }
        }
    } else {
        // ztrsm.f:335-351
        for j in 1..=n {
            for i in (1..=m).rev() {
                let mut temp = alpha * b[ix(i, j, ldb)];
                if noconj {
                    for k in i + 1..=m {
                        temp = temp - a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                    }
                    if nounit {
                        temp = temp / a[ix(i, i, lda)];
                    }
                } else {
                    for k in i + 1..=m {
                        temp =
                            temp - a[ix(k, i, lda)].conj() * b[ix(k, j, ldb)];
                    }
                    if nounit {
                        temp = temp / a[ix(i, i, lda)].conj();
                    }
                }
                b[ix(i, j, ldb)] = temp;
            }
        }
    }
    Ok(())
}

/// The `SIDE = 'R'` branch of `ZTRSM` (`BLAS/SRC/ztrsm.f:354-468`):
/// `B := alpha*B*inv(op(A))`.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn ztrsm_right(
    upper: bool,
    transa: u8,
    noconj: bool,
    nounit: bool,
    m: usize,
    n: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    b: &mut [Cplx],
    ldb: usize,
) {
    // `B(:,J) = B(:,J) - T*B(:,K)` for `J /= K`.
    let sub_col = |b: &mut [Cplx], j: usize, k: usize, t: Cplx| {
        for i in 1..=m {
            b[ix(i, j, ldb)] = b[ix(i, j, ldb)] - t * b[ix(i, k, ldb)];
        }
    };
    // `B(:,J) = T*B(:,J)`.
    let scale_col = |b: &mut [Cplx], j: usize, t: Cplx| {
        for i in 1..=m {
            b[ix(i, j, ldb)] = t * b[ix(i, j, ldb)];
        }
    };
    if lsame(transa, b'N') {
        // B := alpha*B*inv(A) (ztrsm.f:356-400)
        let col =
            |b: &mut [Cplx], j: usize, ks: &mut dyn Iterator<Item = usize>| {
                if !alpha.feq(ONE) {
                    scale_col(b, j, alpha);
                }
                for k in ks {
                    if !a[ix(k, j, lda)].is_zero() {
                        sub_col(b, j, k, a[ix(k, j, lda)]);
                    }
                }
                if nounit {
                    let temp = ONE / a[ix(j, j, lda)];
                    scale_col(b, j, temp);
                }
            };
        if upper {
            for j in 1..=n {
                col(b, j, &mut (1..j));
            }
        } else {
            for j in (1..=n).rev() {
                col(b, j, &mut (j + 1..=n));
            }
        }
    } else {
        // B := alpha*B*inv(A**T) or alpha*B*inv(A**H) (ztrsm.f:401-466)
        let col =
            |b: &mut [Cplx], k: usize, js: &mut dyn Iterator<Item = usize>| {
                if nounit {
                    let temp = if noconj {
                        ONE / a[ix(k, k, lda)]
                    } else {
                        ONE / a[ix(k, k, lda)].conj()
                    };
                    scale_col(b, k, temp);
                }
                for j in js {
                    if !a[ix(j, k, lda)].is_zero() {
                        let temp = if noconj {
                            a[ix(j, k, lda)]
                        } else {
                            a[ix(j, k, lda)].conj()
                        };
                        sub_col(b, j, k, temp);
                    }
                }
                if !alpha.feq(ONE) {
                    scale_col(b, k, alpha);
                }
            };
        if upper {
            for k in (1..=n).rev() {
                col(b, k, &mut (1..k));
            }
        } else {
            for k in 1..=n {
                col(b, k, &mut (k + 1..=n));
            }
        }
    }
}

/// Operand-order flags for `ZTRSV` diagonal Smith division (`ztrsv.o`).
#[derive(Clone, Copy)]
#[allow(clippy::struct_excessive_bools)]
struct ZtrsvDivOrder {
    conj: bool,
    lt_div_ratio_first: bool,
    ge_div_ratio_first: bool,
    lt_tr_prod_first: bool,
    lt_mul_ratio_first: bool,
    ge_tr_prod_first: bool,
    ge_mul_ratio_first: bool,
}

#[inline]
fn ztrsv_div(z: Cplx, d: Cplx, ord: ZtrsvDivOrder) -> Cplx {
    if d.re.abs() < d.im.abs() {
        let ratio = if ord.conj {
            f_div_mesa(-d.re, d.im)
        } else {
            f_div_mesa(d.re, d.im)
        };
        let p_div = if ord.lt_div_ratio_first {
            f_mul_mesa(ratio, d.re)
        } else {
            f_mul_mesa(d.re, ratio)
        };
        let div = if ord.conj {
            f_sub_mesa(p_div, d.im)
        } else {
            f_add_mesa(p_div, d.im)
        };
        let re_r = if ord.lt_mul_ratio_first {
            f_mul_mesa(ratio, z.re)
        } else {
            f_mul_mesa(z.re, ratio)
        };
        let im_r = f_mul_mesa(z.im, ratio);
        let tr = if ord.lt_tr_prod_first {
            f_add_mesa(re_r, z.im)
        } else {
            f_add_mesa(z.im, re_r)
        };
        let ti = f_sub_mesa(im_r, z.re);
        Cplx::new(f_div_mesa(tr, div), f_div_mesa(ti, div))
    } else {
        let b_im = if ord.conj { -d.im } else { d.im };
        let ratio = f_div_mesa(b_im, d.re);
        let p_div = if ord.ge_div_ratio_first {
            f_mul_mesa(ratio, b_im)
        } else {
            f_mul_mesa(b_im, ratio)
        };
        let div = f_add_mesa(p_div, d.re);
        let im_r = if ord.ge_mul_ratio_first {
            f_mul_mesa(ratio, z.im)
        } else {
            f_mul_mesa(z.im, ratio)
        };
        let re_r = f_mul_mesa(z.re, ratio);
        let tr = if ord.ge_tr_prod_first {
            f_add_mesa(im_r, z.re)
        } else {
            f_add_mesa(z.re, im_r)
        };
        let ti = f_sub_mesa(z.im, re_r);
        Cplx::new(f_div_mesa(tr, div), f_div_mesa(ti, div))
    }
}

/// `ZTRSV` (`BLAS/SRC/ztrsv.f`, SDK CRMATH build): solve `op(A)*x = b`,
/// `op(A) = A`, `A**T` or `A**H`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub fn ztrsv(
    uplo: u8,
    trans: u8,
    diag: u8,
    n: usize,
    a: &[Cplx],
    lda: usize,
    x: &mut [Cplx],
    incx: usize,
) -> Result<(), LapackError> {
    let ord_n = ZtrsvDivOrder {
        conj: false,
        lt_div_ratio_first: false,
        ge_div_ratio_first: false,
        lt_tr_prod_first: true,
        lt_mul_ratio_first: true,
        ge_tr_prod_first: false,
        ge_mul_ratio_first: true,
    };
    let ord_ut = ZtrsvDivOrder {
        conj: false,
        lt_div_ratio_first: false,
        ge_div_ratio_first: false,
        lt_tr_prod_first: true,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: false,
        ge_mul_ratio_first: false,
    };
    let ord_uc_gen = ZtrsvDivOrder {
        conj: true,
        lt_div_ratio_first: false,
        ge_div_ratio_first: false,
        lt_tr_prod_first: false,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: false,
        ge_mul_ratio_first: false,
    };
    let ord_uc_unit = ZtrsvDivOrder {
        conj: true,
        lt_div_ratio_first: false,
        ge_div_ratio_first: false,
        lt_tr_prod_first: true,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: true,
        ge_mul_ratio_first: false,
    };
    let ord_lt_gen = ZtrsvDivOrder {
        conj: false,
        lt_div_ratio_first: true,
        ge_div_ratio_first: true,
        lt_tr_prod_first: true,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: true,
        ge_mul_ratio_first: false,
    };
    let ord_lc_gen = ZtrsvDivOrder {
        conj: true,
        lt_div_ratio_first: false,
        ge_div_ratio_first: true,
        lt_tr_prod_first: false,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: true,
        ge_mul_ratio_first: false,
    };
    let ord_lt_unit = ZtrsvDivOrder {
        conj: false,
        lt_div_ratio_first: false,
        ge_div_ratio_first: false,
        lt_tr_prod_first: false,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: false,
        ge_mul_ratio_first: false,
    };
    let ord_lc_unit = ZtrsvDivOrder {
        conj: true,
        lt_div_ratio_first: false,
        ge_div_ratio_first: false,
        lt_tr_prod_first: false,
        lt_mul_ratio_first: false,
        ge_tr_prod_first: false,
        ge_mul_ratio_first: false,
    };

    let upper = lsame(uplo, b'U');
    let notran = lsame(trans, b'N');
    let noconj = lsame(trans, b'T');
    let nounit = lsame(diag, b'N');
    if !upper && !lsame(uplo, b'L') {
        return Err(bad("ZTRSV ", 1));
    }
    if !notran && !noconj && !lsame(trans, b'C') {
        return Err(bad("ZTRSV ", 2));
    }
    if !nounit && !lsame(diag, b'U') {
        return Err(bad("ZTRSV ", 3));
    }
    if lda < n.max(1) {
        return Err(bad("ZTRSV ", 6));
    }
    if incx == 0 {
        return Err(bad("ZTRSV ", 8));
    }
    if n == 0 {
        return Ok(());
    }
    let unit = incx == 1;
    if notran {
        if upper {
            // ztrsv.o +0x355/+0xbf8/+0x418 (gen), +0xf7f/+0x14aa/+0x1057 (unit)
            for j in (1..=n).rev() {
                let jx = (j - 1) * incx;
                if !x[jx].feq(ZERO) {
                    if nounit {
                        x[jx] = ztrsv_div(x[jx], a[ix(j, j, lda)], ord_n);
                    }
                    let temp = x[jx];
                    for i in (1..j).rev() {
                        let ii = (i - 1) * incx;
                        let aij = a[ix(i, j, lda)];
                        let prod = Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(aij.re, temp.re),
                                f_mul_mesa(aij.im, temp.im),
                            ),
                            f_add_mesa(
                                f_mul_mesa(aij.im, temp.re),
                                f_mul_mesa(aij.re, temp.im),
                            ),
                        );
                        x[ii] = x[ii] - prod;
                    }
                }
            }
        } else {
            // ztrsv.o +0xa60/+0xbb8/+0xb18 (gen), +0x10f9/+0x1471/+0x11d7 (unit)
            for j in 1..=n {
                let jx = (j - 1) * incx;
                if !x[jx].feq(ZERO) {
                    if nounit {
                        x[jx] = ztrsv_div(x[jx], a[ix(j, j, lda)], ord_n);
                    }
                    let temp = x[jx];
                    for i in j + 1..=n {
                        let ii = (i - 1) * incx;
                        let aij = a[ix(i, j, lda)];
                        let prod = Cplx::new(
                            f_sub_mesa(
                                f_mul_mesa(aij.re, temp.re),
                                f_mul_mesa(aij.im, temp.im),
                            ),
                            f_add_mesa(
                                f_mul_mesa(aij.im, temp.re),
                                f_mul_mesa(aij.re, temp.im),
                            ),
                        );
                        x[ii] = x[ii] - prod;
                    }
                }
            }
        }
    } else if upper {
        // ztrsv.o +0x5bc/+0x4d5/+0x708 (T gen), +0x64c/+0x68f/+0x700 (C gen),
        // +0xd38/+0xc75/+0xea0 (T unit), +0xdb8/+0xdff/+0xe58 (C unit)
        let x_first = noconj || unit;
        let ord = if noconj {
            ord_ut
        } else if unit {
            ord_uc_unit
        } else {
            ord_uc_gen
        };
        for j in 1..=n {
            let jx = (j - 1) * incx;
            let mut temp = x[jx];
            for i in 1..j {
                let aij = a[ix(i, j, lda)];
                let a_im = if noconj { aij.im } else { -aij.im };
                let xi = x[(i - 1) * incx];
                let prod = if x_first {
                    Cplx::new(
                        f_sub_mesa(
                            f_mul_mesa(xi.re, aij.re),
                            f_mul_mesa(a_im, xi.im),
                        ),
                        f_add_mesa(
                            f_mul_mesa(a_im, xi.re),
                            f_mul_mesa(xi.im, aij.re),
                        ),
                    )
                } else {
                    Cplx::new(
                        f_sub_mesa(
                            f_mul_mesa(aij.re, xi.re),
                            f_mul_mesa(a_im, xi.im),
                        ),
                        f_add_mesa(
                            f_mul_mesa(aij.re, xi.im),
                            f_mul_mesa(a_im, xi.re),
                        ),
                    )
                };
                temp = temp - prod;
            }
            if nounit {
                temp = ztrsv_div(temp, a[ix(j, j, lda)], ord);
            }
            x[jx] = temp;
        }
    } else {
        // ztrsv.o +0x81c/+0x854/+0xb48 (T gen), +0x90c/+0x94c/+0xb70 (C gen),
        // +0x12a7/+0x12e3/+0x1438 (T unit), +0x1397/+0x13db/+0x1430 (C unit)
        let ord = match (noconj, unit) {
            (true, true) => ord_lt_unit,
            (true, false) => ord_lt_gen,
            (false, true) => ord_lc_unit,
            (false, false) => ord_lc_gen,
        };
        for j in (1..=n).rev() {
            let jx = (j - 1) * incx;
            let mut temp = x[jx];
            for i in (j + 1..=n).rev() {
                let aij = a[ix(i, j, lda)];
                let a_im = if noconj { aij.im } else { -aij.im };
                let xi = x[(i - 1) * incx];
                let prod = Cplx::new(
                    f_sub_mesa(
                        f_mul_mesa(aij.re, xi.re),
                        f_mul_mesa(a_im, xi.im),
                    ),
                    f_add_mesa(
                        f_mul_mesa(aij.re, xi.im),
                        f_mul_mesa(a_im, xi.re),
                    ),
                );
                temp = temp - prod;
            }
            if nounit {
                temp = ztrsv_div(temp, a[ix(j, j, lda)], ord);
            }
            x[jx] = temp;
        }
    }
    Ok(())
}

/// `ZTRMM` (`BLAS/SRC/ztrmm.f`) with `SIDE = 'R'`: `B = alpha*B*op(A)`,
/// `A` upper or lower triangular, `op(A) = A`, `A**T` or `A**H`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::many_single_char_names)]
pub fn ztrmm_right(
    uplo: u8,
    transa: u8,
    diag: u8,
    m: usize,
    n: usize,
    alpha: Cplx,
    a: &[Cplx],
    lda: usize,
    b: &mut [Cplx],
    ldb: usize,
) -> Result<(), LapackError> {
    // ztrmm.f:217-251 (NROWA = N)
    let noconj = lsame(transa, b'T');
    let nounit = lsame(diag, b'N');
    let upper = lsame(uplo, b'U');
    if !upper && !lsame(uplo, b'L') {
        return Err(bad("ZTRMM ", 2));
    } else if !lsame(transa, b'N')
        && !lsame(transa, b'T')
        && !lsame(transa, b'C')
    {
        return Err(bad("ZTRMM ", 3));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("ZTRMM ", 4));
    } else if lda < n.max(1) {
        return Err(bad("ZTRMM ", 9));
    } else if ldb < m.max(1) {
        return Err(bad("ZTRMM ", 11));
    }
    // ztrmm.f:255-266
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha.is_zero() {
        for j in 1..=n {
            for i in 1..=m {
                b[ix(i, j, ldb)] = ZERO;
            }
        }
        return Ok(());
    }
    if lsame(transa, b'N') {
        if upper {
            // B := alpha*B*A, upper (ztrmm.f:349-364)
            for j in (1..=n).rev() {
                let mut temp = alpha;
                if nounit {
                    temp = temp * a[ix(j, j, lda)];
                }
                for i in 1..=m {
                    b[ix(i, j, ldb)] = temp * b[ix(i, j, ldb)];
                }
                for k in 1..j {
                    if !a[ix(k, j, lda)].is_zero() {
                        let temp = alpha * a[ix(k, j, lda)];
                        for i in 1..=m {
                            b[ix(i, j, ldb)] =
                                b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                        }
                    }
                }
            }
        } else {
            // B := alpha*B*A, lower (ztrmm.f:366-380)
            for j in 1..=n {
                let mut temp = alpha;
                if nounit {
                    temp = temp * a[ix(j, j, lda)];
                }
                for i in 1..=m {
                    b[ix(i, j, ldb)] = temp * b[ix(i, j, ldb)];
                }
                for k in j + 1..=n {
                    if !a[ix(k, j, lda)].is_zero() {
                        let temp = alpha * a[ix(k, j, lda)];
                        for i in 1..=m {
                            b[ix(i, j, ldb)] =
                                b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                        }
                    }
                }
            }
        }
    } else if upper {
        // B := alpha*B*A**T or alpha*B*A**H, upper (ztrmm.f:386-413)
        for k in 1..=n {
            for j in 1..k {
                if !a[ix(j, k, lda)].is_zero() {
                    let temp = if noconj {
                        alpha * a[ix(j, k, lda)]
                    } else {
                        alpha * a[ix(j, k, lda)].conj()
                    };
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp = if noconj {
                    temp * a[ix(k, k, lda)]
                } else {
                    temp * a[ix(k, k, lda)].conj()
                };
            }
            if !temp.feq(ONE) {
                for i in 1..=m {
                    b[ix(i, k, ldb)] = temp * b[ix(i, k, ldb)];
                }
            }
        }
    } else {
        // B := alpha*B*A**T or alpha*B*A**H, lower (ztrmm.f:415-441)
        for k in (1..=n).rev() {
            for j in k + 1..=n {
                if !a[ix(j, k, lda)].is_zero() {
                    let temp = if noconj {
                        alpha * a[ix(j, k, lda)]
                    } else {
                        alpha * a[ix(j, k, lda)].conj()
                    };
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp = if noconj {
                    temp * a[ix(k, k, lda)]
                } else {
                    temp * a[ix(k, k, lda)].conj()
                };
            }
            if !temp.feq(ONE) {
                for i in 1..=m {
                    b[ix(i, k, ldb)] = temp * b[ix(i, k, ldb)];
                }
            }
        }
    }
    Ok(())
}

/// `ZTRMV` (`BLAS/SRC/ztrmv.f`) with `INCX = 1`: `x = op(A)*x`, `A`
/// triangular, `op(A) = A`, `A**T` or `A**H`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
pub fn ztrmv(
    uplo: u8,
    trans: u8,
    diag: u8,
    n: usize,
    a: &[Cplx],
    lda: usize,
    x: &mut [Cplx],
) -> Result<(), LapackError> {
    // ztrmv.f:184-208
    if !lsame(uplo, b'U') && !lsame(uplo, b'L') {
        return Err(bad("ZTRMV ", 1));
    } else if !lsame(trans, b'N') && !lsame(trans, b'T') && !lsame(trans, b'C')
    {
        return Err(bad("ZTRMV ", 2));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("ZTRMV ", 3));
    } else if lda < n.max(1) {
        return Err(bad("ZTRMV ", 6));
    }
    if n == 0 {
        return Ok(());
    }
    let noconj = lsame(trans, b'T');
    let nounit = lsame(diag, b'N');
    if lsame(trans, b'N') {
        if lsame(uplo, b'U') {
            // x := A*x, upper (ztrmv.f:231-239)
            for j in 1..=n {
                if !x[j - 1].is_zero() {
                    let temp = x[j - 1];
                    for i in 1..j {
                        x[i - 1] = x[i - 1] + temp * a[ix(i, j, lda)];
                    }
                    if nounit {
                        x[j - 1] = x[j - 1] * a[ix(j, j, lda)];
                    }
                }
            }
        } else {
            // x := A*x, lower (ztrmv.f:257-265)
            for j in (1..=n).rev() {
                if !x[j - 1].is_zero() {
                    let temp = x[j - 1];
                    for i in (j + 1..=n).rev() {
                        x[i - 1] = x[i - 1] + temp * a[ix(i, j, lda)];
                    }
                    if nounit {
                        x[j - 1] = x[j - 1] * a[ix(j, j, lda)];
                    }
                }
            }
        }
    } else if lsame(uplo, b'U') {
        // x := A**T*x or A**H*x, upper (ztrmv.f:289-303)
        for j in (1..=n).rev() {
            let mut temp = x[j - 1];
            if noconj {
                if nounit {
                    temp = temp * a[ix(j, j, lda)];
                }
                for i in (1..j).rev() {
                    temp = temp + a[ix(i, j, lda)] * x[i - 1];
                }
            } else {
                if nounit {
                    temp = temp * a[ix(j, j, lda)].conj();
                }
                for i in (1..j).rev() {
                    temp = temp + a[ix(i, j, lda)].conj() * x[i - 1];
                }
            }
            x[j - 1] = temp;
        }
    } else {
        // x := A**T*x or A**H*x, lower (ztrmv.f:328-342)
        for j in 1..=n {
            let mut temp = x[j - 1];
            if noconj {
                if nounit {
                    temp = temp * a[ix(j, j, lda)];
                }
                for i in j + 1..=n {
                    temp = temp + a[ix(i, j, lda)] * x[i - 1];
                }
            } else {
                if nounit {
                    temp = temp * a[ix(j, j, lda)].conj();
                }
                for i in j + 1..=n {
                    temp = temp + a[ix(i, j, lda)].conj() * x[i - 1];
                }
            }
            x[j - 1] = temp;
        }
    }
    Ok(())
}
