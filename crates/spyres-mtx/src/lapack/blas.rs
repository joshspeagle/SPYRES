// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference BLAS 3.12.0 routines (`BLAS/SRC/*.f`, `*.f90`, modified BSD
//! licence), double precision, as the MESA SDK `26.6.1` builds them
//! (`gfortran -O2 -fPIC`).
//!
//! Vectors are slices starting at `X(1)` with a positive increment.
//! Unrolled loops are kept as upstream writes them: the unrolling does not
//! change any single operation, but keeping it makes the transcription
//! line-checkable.

use super::{ix, lsame, LapackError};
use spyres_math::{
    f_add_mesa, f_div_mesa, f_mul_mesa, f_sqrt_mesa, f_sub_mesa,
};

fn bad(routine: &'static str, info: i32) -> LapackError {
    LapackError::IllegalArgument { routine, info }
}


/// `DASUM` (`BLAS/SRC/dasum.f`): sum of absolute values.
#[must_use]
pub fn dasum(n: usize, dx: &[f64], incx: usize) -> f64 {
    let mut dtemp = 0.0_f64;
    if n == 0 || incx == 0 {
        return 0.0;
    }
    if incx == 1 {
        let m = n % 6;
        if m != 0 {
            for x in &dx[..m] {
                dtemp += x.abs();
            }
            if n < 6 {
                return dtemp;
            }
        }
        let mut i = m;
        while i < n {
            dtemp = dtemp
                + dx[i].abs()
                + dx[i + 1].abs()
                + dx[i + 2].abs()
                + dx[i + 3].abs()
                + dx[i + 4].abs()
                + dx[i + 5].abs();
            i += 6;
        }
    } else {
        let mut i = 0;
        while i < n * incx {
            dtemp += dx[i].abs();
            i += incx;
        }
    }
    dtemp
}

/// `DAXPY` (`BLAS/SRC/daxpy.f`): `y = y + da*x`.
pub fn daxpy(
    n: usize,
    da: f64,
    dx: &[f64],
    incx: usize,
    dy: &mut [f64],
    incy: usize,
) {
    if n == 0 || da == 0.0 {
        return;
    }
    if incx == 1 && incy == 1 {
        let m = n % 4;
        for i in 0..m {
            dy[i] += da * dx[i];
        }
        if n < 4 {
            return;
        }
        let mut i = m;
        while i < n {
            dy[i] += da * dx[i];
            dy[i + 1] += da * dx[i + 1];
            dy[i + 2] += da * dx[i + 2];
            dy[i + 3] += da * dx[i + 3];
            i += 4;
        }
    } else {
        for i in 0..n {
            dy[i * incy] += da * dx[i * incx];
        }
    }
}

/// `DCOPY` (`BLAS/SRC/dcopy.f`).
pub fn dcopy(n: usize, dx: &[f64], incx: usize, dy: &mut [f64], incy: usize) {
    for i in 0..n {
        dy[i * incy] = dx[i * incx];
    }
}

/// `DDOT` (`BLAS/SRC/ddot.f`): dot product `dx . dy` with the 5-way unroll
/// order of the netlib source.
#[must_use]
pub fn ddot(n: usize, dx: &[f64], incx: usize, dy: &[f64], incy: usize) -> f64 {
    let mut dtemp = 0.0_f64;
    if n == 0 {
        return 0.0;
    }
    if incx == 1 && incy == 1 {
        let m = n % 5;
        if m != 0 {
            for i in 0..m {
                dtemp += dx[i] * dy[i];
            }
            if n < 5 {
                return dtemp;
            }
        }
        let mut i = m;
        while i < n {
            dtemp = dtemp
                + dx[i] * dy[i]
                + dx[i + 1] * dy[i + 1]
                + dx[i + 2] * dy[i + 2]
                + dx[i + 3] * dy[i + 3]
                + dx[i + 4] * dy[i + 4];
            i += 5;
        }
    } else {
        for i in 0..n {
            dtemp += dx[i * incx] * dy[i * incy];
        }
    }
    dtemp
}

/// `DSCAL` (`BLAS/SRC/dscal.f`): `x = da*x` (returns early when `da == 1`).
pub fn dscal(n: usize, da: f64, dx: &mut [f64], incx: usize) {
    if n == 0 || incx == 0 || da == 1.0 {
        return;
    }
    if incx == 1 {
        // `libblas.a(dscal.o)` (`gfortran -O2 -fPIC`): scalar `m = n % 5` head
        // computes `dx * da`; 10-element SIMD pairs compute `dx * da`; when
        // `(n / 5) % 2 == 1`, the remaining 5-element chunk executes
        // `[da*dx, da*dx, dx*da, dx*da, da*dx]` (#1606).
        let rem = n % 5;
        for v in &mut dx[..rem] {
            *v = f_mul_mesa(*v, da);
        }
        let n_chunks = n / 5;
        let pair_end = rem + (n_chunks / 2) * 10;
        for v in &mut dx[rem..pair_end] {
            *v = f_mul_mesa(*v, da);
        }
        if n_chunks % 2 == 1 {
            let tail = &mut dx[pair_end..pair_end + 5];
            tail[0] = f_mul_mesa(da, tail[0]);
            tail[1] = f_mul_mesa(da, tail[1]);
            tail[2] = f_mul_mesa(tail[2], da);
            tail[3] = f_mul_mesa(tail[3], da);
            tail[4] = f_mul_mesa(da, tail[4]);
        }
        return;
    }
    for i in 0..n {
        // `dscal.o`: `mulsd %xmm6,%xmm0`, `dx(i) * da` (#1491).
        dx[i * incx] = f_mul_mesa(dx[i * incx], da);
    }
}

/// `DSWAP` (`BLAS/SRC/dswap.f`) on two vectors of one array (`x` at
/// offset `ox`, `y` at offset `oy`), as `DBDSQR` calls it on rows/columns
/// of the same matrix.
pub fn dswap_in(
    n: usize,
    a: &mut [f64],
    ox: usize,
    incx: usize,
    oy: usize,
    incy: usize,
) {
    for i in 0..n {
        a.swap(ox + i * incx, oy + i * incy);
    }
}

/// `DROT` (`BLAS/SRC/drot.f`) on two vectors of one array:
/// `x' = c*x + s*y`, `y' = c*y - s*x`.
///
/// Follows the MESA SDK `drot.o` operand order (packed unit-stride pairs vs
/// scalar/strided loops) so NaN inputs match bit for bit (#1606).
pub fn drot_in(
    n: usize,
    a: &mut [f64],
    ox: usize,
    incx: usize,
    oy: usize,
    incy: usize,
    c: f64,
    s: f64,
) {
    if n == 0 {
        return;
    }
    if incx == 1 && incy == 1 {
        let even = n & !1;
        for i in 0..even {
            let px = ox + i;
            let py = oy + i;
            let x = a[px];
            let y = a[py];
            // `drot.o:0x114..0x128`: `mulpd y, c`, `mulpd x, s`, `mulpd s, y`,
            // `mulpd c, x`, `subpd`, `addpd`.
            a[py] = f_sub_mesa(f_mul_mesa(c, y), f_mul_mesa(s, x));
            a[px] = f_add_mesa(f_mul_mesa(y, s), f_mul_mesa(x, c));
        }
        if n % 2 == 1 {
            let px = ox + even;
            let py = oy + even;
            let x = a[px];
            let y = a[py];
            // `drot.o:0x164..0x178`: odd tail / `n == 1`.
            a[py] = f_sub_mesa(f_mul_mesa(y, c), f_mul_mesa(x, s));
            a[px] = f_add_mesa(f_mul_mesa(y, s), f_mul_mesa(x, c));
        }
    } else {
        for i in 0..n {
            let px = ox + i * incx;
            let py = oy + i * incy;
            let x = a[px];
            let y = a[py];
            // `drot.o:0x95..0xa9`: strided loop.
            let dtemp = f_add_mesa(f_mul_mesa(x, c), f_mul_mesa(y, s));
            a[py] = f_sub_mesa(f_mul_mesa(y, c), f_mul_mesa(x, s));
            a[px] = dtemp;
        }
    }
}

/// `IDAMAX` (`BLAS/SRC/idamax.f`): 1-based index of the first maximal
/// `|x(i)|`; 0 for `n == 0`.
#[must_use]
pub fn idamax(n: usize, dx: &[f64], incx: usize) -> usize {
    if n == 0 || incx == 0 {
        return 0;
    }
    let mut imax = 1;
    if n == 1 {
        return 1;
    }
    let mut dmax = dx[0].abs();
    for i in 2..=n {
        let v = dx[(i - 1) * incx].abs();
        if v > dmax {
            imax = i;
            dmax = v;
        }
    }
    imax
}

/// `DNRM2` (`BLAS/SRC/dnrm2.f90`, Blue's algorithm, Anderson 2017).
#[must_use]
pub fn dnrm2(n: usize, x: &[f64], incx: usize) -> f64 {
    // Blue's scaling constants for binary64 (dnrm2.f90:103-110)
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
    for i in 0..n {
        let xi = x[i * incx];
        let ax = xi.abs();
        if ax > TBIG {
            let t = f_mul_mesa(ax, SBIG);
            abig = f_add_mesa(abig, f_mul_mesa(t, t));
            notbig = false;
        } else if ax < TSML {
            if notbig {
                let t = f_mul_mesa(ax, SSML);
                asml = f_add_mesa(asml, f_mul_mesa(t, t));
            }
        } else {
            // `dnrm2.o:0x120..0x124`: squares original signed `x[i]`.
            amed = f_add_mesa(amed, f_mul_mesa(xi, xi));
        }
    }
    let (scl, sumsq);
    if abig > 0.0 {
        #[allow(clippy::eq_op)]
        if amed > 0.0 || amed > MAXN || amed != amed {
            abig = f_add_mesa(f_mul_mesa(f_mul_mesa(amed, SBIG), SBIG), abig);
        }
        scl = f_div_mesa(1.0, SBIG);
        sumsq = abig;
    } else if asml > 0.0 {
        #[allow(clippy::eq_op)]
        if amed > 0.0 || amed > MAXN || amed != amed {
            let amed2 = f_sqrt_mesa(amed);
            let asml2 = f_div_mesa(f_sqrt_mesa(asml), SSML);
            let (ymin, ymax) = if asml2 > amed2 {
                (amed2, asml2)
            } else {
                (asml2, amed2)
            };
            scl = 1.0;
            let r = f_div_mesa(ymin, ymax);
            sumsq = f_mul_mesa(
                f_mul_mesa(ymax, ymax),
                f_add_mesa(f_mul_mesa(r, r), 1.0),
            );
        } else {
            scl = f_div_mesa(1.0, SSML);
            sumsq = asml;
        }
    } else {
        scl = 1.0;
        sumsq = amed;
    }
    f_mul_mesa(f_sqrt_mesa(sumsq), scl)
}

/// `DGEMV` (`BLAS/SRC/dgemv.f`): `y = alpha*op(A)*x + beta*y`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dgemv(
    trans: u8,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    x: &[f64],
    incx: usize,
    beta: f64,
    y: &mut [f64],
    incy: usize,
) -> Result<(), LapackError> {
    let notrans = lsame(trans, b'N');
    if !notrans && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(bad("DGEMV", 1));
    } else if lda < m.max(1) {
        return Err(bad("DGEMV", 6));
    } else if incx == 0 {
        return Err(bad("DGEMV", 8));
    } else if incy == 0 {
        return Err(bad("DGEMV", 11));
    }
    if m == 0 || n == 0 || (alpha == 0.0 && beta == 1.0) {
        return Ok(());
    }
    let leny = if notrans { m } else { n };
    if beta != 1.0 {
        if beta == 0.0 {
            for i in 0..leny {
                y[i * incy] = 0.0;
            }
        } else {
            for i in 0..leny {
                y[i * incy] = f_mul_mesa(y[i * incy], beta);
            }
        }
    }
    if alpha == 0.0 {
        return Ok(());
    }
    if notrans {
        // y := alpha*A*x + y (dgemv.f:277-296, dgemv.o:0x260, 0x550)
        if incy == 1 {
            let even = m & !1;
            for j in 1..=n {
                let temp = f_mul_mesa(x[(j - 1) * incx], alpha);
                for i in 1..=even {
                    y[i - 1] = f_add_mesa(
                        f_mul_mesa(a[ix(i, j, lda)], temp),
                        y[i - 1],
                    );
                }
                if m % 2 == 1 {
                    y[m - 1] = f_add_mesa(
                        f_mul_mesa(temp, a[ix(m, j, lda)]),
                        y[m - 1],
                    );
                }
            }
        } else {
            for j in 1..=n {
                let temp = f_mul_mesa(x[(j - 1) * incx], alpha);
                for i in 1..=m {
                    let yi = &mut y[(i - 1) * incy];
                    *yi = f_add_mesa(f_mul_mesa(a[ix(i, j, lda)], temp), *yi);
                }
            }
        }
    } else {
        // y := alpha*A**T*x + y (dgemv.f:301-322, dgemv.o:0x460, 0x640)
        for j in 1..=n {
            let mut temp = 0.0_f64;
            for i in 1..=m {
                temp = f_add_mesa(
                    temp,
                    f_mul_mesa(a[ix(i, j, lda)], x[(i - 1) * incx]),
                );
            }
            let yj = &mut y[(j - 1) * incy];
            *yj = f_add_mesa(f_mul_mesa(temp, alpha), *yj);
        }
    }
    Ok(())
}

/// `DGER` (`BLAS/SRC/dger.f`): `A = alpha*x*y**T + A`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream's argument checks.
#[allow(clippy::too_many_arguments)]
pub fn dger(
    m: usize,
    n: usize,
    alpha: f64,
    x: &[f64],
    incx: usize,
    y: &[f64],
    incy: usize,
    a: &mut [f64],
    lda: usize,
) -> Result<(), LapackError> {
    if incx == 0 {
        return Err(bad("DGER", 5));
    } else if incy == 0 {
        return Err(bad("DGER", 7));
    } else if lda < m.max(1) {
        return Err(bad("DGER", 9));
    }
    if m == 0 || n == 0 || alpha == 0.0 {
        return Ok(());
    }
    for j in 1..=n {
        let yj = y[(j - 1) * incy];
        if yj != 0.0 {
            // `dger.o`: `temp = y(jy) * alpha` (`mulsd %xmm3,%xmm1`), then
            // `a(i,j) = x(i) * temp + a(i,j)` (`mulsd %xmm1,%xmm0`,
            // `addsd`) (#1491).
            let temp = f_mul_mesa(yj, alpha);
            if incx == 1 {
                // `libblas.a(dger.o)` (`gfortran -O2 -fPIC`): even SIMD pairs
                // evaluate `x(i) * temp + a(i,j)`, while an odd tail (`m % 2
                // == 1`) evaluates `temp * x(m) + a(m,j)` (#1606).
                let even = m & !1;
                for i in 1..=even {
                    let k = ix(i, j, lda);
                    a[k] = f_add_mesa(f_mul_mesa(x[i - 1], temp), a[k]);
                }
                if m % 2 == 1 {
                    let k = ix(m, j, lda);
                    a[k] = f_add_mesa(f_mul_mesa(temp, x[m - 1]), a[k]);
                }
            } else {
                for i in 1..=m {
                    let k = ix(i, j, lda);
                    a[k] = f_add_mesa(f_mul_mesa(x[(i - 1) * incx], temp), a[k]);
                }
            }
        }
    }
    Ok(())
}

/// `DTRSV` (`BLAS/SRC/dtrsv.f`): solve `op(A)*x = b`, `INCX > 0`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream. A positive `incx` runs the
/// strided loops (`dtrsv.f:235-249, 261-275, 291-304, 315-329`), which
/// perform the unit-stride arithmetic on `X(1 + (i-1)*INCX)`.
pub fn dtrsv(
    uplo: u8,
    trans: u8,
    diag: u8,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &mut [f64],
    incx: usize,
) -> Result<(), LapackError> {
    let upper = lsame(uplo, b'U');
    if !upper && !lsame(uplo, b'L') {
        return Err(bad("DTRSV", 1));
    } else if !lsame(trans, b'N') && !lsame(trans, b'T') && !lsame(trans, b'C')
    {
        return Err(bad("DTRSV", 2));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("DTRSV", 3));
    } else if lda < n.max(1) {
        return Err(bad("DTRSV", 6));
    } else if incx == 0 {
        return Err(bad("DTRSV", 8));
    }
    if n == 0 {
        return Ok(());
    }
    // INCX > 0: KX = 1 and the strided loops visit X(1 + (i-1)*INCX) in
    // the same order as the INCX = 1 loops.
    let nounit = lsame(diag, b'N');
    if lsame(trans, b'N') {
        if upper {
            for j in (1..=n).rev() {
                if x[(j - 1) * incx] != 0.0 {
                    if nounit {
                        x[(j - 1) * incx] /= a[ix(j, j, lda)];
                    }
                    let temp = x[(j - 1) * incx];
                    for i in (1..j).rev() {
                        x[(i - 1) * incx] -= temp * a[ix(i, j, lda)];
                    }
                }
            }
        } else {
            for j in 1..=n {
                if x[(j - 1) * incx] != 0.0 {
                    if nounit {
                        x[(j - 1) * incx] /= a[ix(j, j, lda)];
                    }
                    let temp = x[(j - 1) * incx];
                    for i in j + 1..=n {
                        x[(i - 1) * incx] -= temp * a[ix(i, j, lda)];
                    }
                }
            }
        }
    } else if upper {
        for j in 1..=n {
            let mut temp = x[(j - 1) * incx];
            for i in 1..j {
                temp -= a[ix(i, j, lda)] * x[(i - 1) * incx];
            }
            if nounit {
                temp /= a[ix(j, j, lda)];
            }
            x[(j - 1) * incx] = temp;
        }
    } else {
        for j in (1..=n).rev() {
            let mut temp = x[(j - 1) * incx];
            for i in (j + 1..=n).rev() {
                temp -= a[ix(i, j, lda)] * x[(i - 1) * incx];
            }
            if nounit {
                temp /= a[ix(j, j, lda)];
            }
            x[(j - 1) * incx] = temp;
        }
    }
    Ok(())
}

/// `DGEMM` (`BLAS/SRC/dgemm.f:186-380`): `C = alpha*op(A)*op(B) + beta*C`
/// for every `TRANSA`/`TRANSB` combination (`'C'` is `'T'` for real data).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dgemm.f:243-268`).
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dgemm(
    transa: u8,
    transb: u8,
    m: usize,
    n: usize,
    k: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &[f64],
    ldb: usize,
    beta: f64,
    c: &mut [f64],
    ldc: usize,
) -> Result<(), LapackError> {
    let nota = lsame(transa, b'N');
    let notb = lsame(transb, b'N');
    let nrowa = if nota { m } else { k };
    let nrowb = if notb { k } else { n };
    if !nota && !lsame(transa, b'C') && !lsame(transa, b'T') {
        return Err(bad("DGEMM", 1));
    } else if !notb && !lsame(transb, b'C') && !lsame(transb, b'T') {
        return Err(bad("DGEMM", 2));
    } else if lda < nrowa.max(1) {
        return Err(bad("DGEMM", 8));
    } else if ldb < nrowb.max(1) {
        return Err(bad("DGEMM", 10));
    } else if ldc < m.max(1) {
        return Err(bad("DGEMM", 13));
    }
    if m == 0 || n == 0 || ((alpha == 0.0 || k == 0) && beta == 1.0) {
        return Ok(());
    }
    if alpha == 0.0 {
        // dgemm.f:275-290
        for j in 1..=n {
            for i in 1..=m {
                c[ix(i, j, ldc)] = if beta == 0.0 {
                    0.0
                } else {
                    f_mul_mesa(c[ix(i, j, ldc)], beta)
                };
            }
        }
        return Ok(());
    }
    let even_m = m & !1;
    if notb {
        if nota {
            // C := alpha*A*B + beta*C (dgemm.f:297-314, dgemm.o:0x470..0x57f)
            for j in 1..=n {
                if beta == 0.0 {
                    for i in 1..=m {
                        c[ix(i, j, ldc)] = 0.0;
                    }
                } else if beta != 1.0 {
                    for i in 1..=m {
                        c[ix(i, j, ldc)] = f_mul_mesa(c[ix(i, j, ldc)], beta);
                    }
                }
                for l in 1..=k {
                    let temp = f_mul_mesa(b[ix(l, j, ldb)], alpha);
                    for i in 1..=even_m {
                        let cij = &mut c[ix(i, j, ldc)];
                        *cij = f_add_mesa(f_mul_mesa(a[ix(i, l, lda)], temp), *cij);
                    }
                    if m % 2 == 1 {
                        let cmj = &mut c[ix(m, j, ldc)];
                        *cmj = f_add_mesa(f_mul_mesa(temp, a[ix(m, l, lda)]), *cmj);
                    }
                }
            }
        } else {
            // C := alpha*A**T*B + beta*C (dgemm.f:318-333, dgemm.o:0x85b..0x964)
            for j in 1..=n {
                for i in 1..=m {
                    let mut temp = 0.0_f64;
                    for l in 1..=k {
                        temp = f_add_mesa(
                            temp,
                            f_mul_mesa(a[ix(l, i, lda)], b[ix(l, j, ldb)]),
                        );
                    }
                    let prod = f_mul_mesa(temp, alpha);
                    c[ix(i, j, ldc)] = if beta == 0.0 {
                        prod
                    } else {
                        f_add_mesa(prod, f_mul_mesa(c[ix(i, j, ldc)], beta))
                    };
                }
            }
        }
    } else if nota {
        // C := alpha*A*B**T + beta*C (dgemm.f:337-354, dgemm.o:0x640..0x772)
        for j in 1..=n {
            if beta == 0.0 {
                for i in 1..=m {
                    c[ix(i, j, ldc)] = 0.0;
                }
            } else if beta != 1.0 {
                for i in 1..=m {
                    c[ix(i, j, ldc)] = f_mul_mesa(c[ix(i, j, ldc)], beta);
                }
            }
            for l in 1..=k {
                let temp = f_mul_mesa(b[ix(j, l, ldb)], alpha);
                for i in 1..=even_m {
                    let cij = &mut c[ix(i, j, ldc)];
                    *cij = f_add_mesa(f_mul_mesa(a[ix(i, l, lda)], temp), *cij);
                }
                if m % 2 == 1 {
                    let cmj = &mut c[ix(m, j, ldc)];
                    *cmj = f_add_mesa(f_mul_mesa(temp, a[ix(m, l, lda)]), *cmj);
                }
            }
        }
    } else {
        // C := alpha*A**T*B**T + beta*C (dgemm.f:358-373, dgemm.o:0x966..0xa3c)
        for j in 1..=n {
            for i in 1..=m {
                let mut temp = 0.0_f64;
                for l in 1..=k {
                    temp = f_add_mesa(
                        temp,
                        f_mul_mesa(a[ix(l, i, lda)], b[ix(j, l, ldb)]),
                    );
                }
                let prod = f_mul_mesa(temp, alpha);
                c[ix(i, j, ldc)] = if beta == 0.0 {
                    prod
                } else {
                    f_add_mesa(prod, f_mul_mesa(c[ix(i, j, ldc)], beta))
                };
            }
        }
    }
    Ok(())
}

/// `SIDE = 'R'` branch of `DTRSM` (`BLAS/SRC/dtrsm.f:337-435`).
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
fn dtrsm_right(
    upper: bool,
    notrans: bool,
    nounit: bool,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) {
    if notrans {
        // B := alpha*B*inv(A) (dtrsm.f:338-384)
        let js: Vec<usize> = if upper {
            (1..=n).collect()
        } else {
            (1..=n).rev().collect()
        };
        for j in js {
            if alpha != 1.0 {
                for i in 1..=m {
                    b[ix(i, j, ldb)] = alpha * b[ix(i, j, ldb)];
                }
            }
            let ks: Vec<usize> =
                if upper { (1..j).collect() } else { (j + 1..=n).collect() };
            for k in ks {
                let akj = a[ix(k, j, lda)];
                if akj != 0.0 {
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] - akj * b[ix(i, k, ldb)];
                    }
                }
            }
            if nounit {
                let temp = 1.0 / a[ix(j, j, lda)];
                for i in 1..=m {
                    b[ix(i, j, ldb)] = temp * b[ix(i, j, ldb)];
                }
            }
        }
    } else {
        // B := alpha*B*inv(A**T) (dtrsm.f:385-434)
        let ks: Vec<usize> = if upper {
            (1..=n).rev().collect()
        } else {
            (1..=n).collect()
        };
        for k in ks {
            if nounit {
                let temp = 1.0 / a[ix(k, k, lda)];
                for i in 1..=m {
                    b[ix(i, k, ldb)] = temp * b[ix(i, k, ldb)];
                }
            }
            let js: Vec<usize> =
                if upper { (1..k).collect() } else { (k + 1..=n).collect() };
            for j in js {
                let ajk = a[ix(j, k, lda)];
                if ajk != 0.0 {
                    let temp = ajk;
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] - temp * b[ix(i, k, ldb)];
                    }
                }
            }
            if alpha != 1.0 {
                for i in 1..=m {
                    b[ix(i, k, ldb)] = alpha * b[ix(i, k, ldb)];
                }
            }
        }
    }
}

/// `DTRSM` (`BLAS/SRC/dtrsm.f`): solve `op(A)*X = alpha*B` (`SIDE = 'L'`)
/// or `X*op(A) = alpha*B` (`SIDE = 'R'`, `dtrsm.f:337-435`), overwriting
/// `B`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dtrsm(
    side: u8,
    uplo: u8,
    transa: u8,
    diag: u8,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) -> Result<(), LapackError> {
    let lside = lsame(side, b'L');
    let nrowa = if lside { m } else { n };
    let nounit = lsame(diag, b'N');
    let upper = lsame(uplo, b'U');
    if !lside && !lsame(side, b'R') {
        return Err(bad("DTRSM", 1));
    } else if !upper && !lsame(uplo, b'L') {
        return Err(bad("DTRSM", 2));
    } else if !lsame(transa, b'N')
        && !lsame(transa, b'T')
        && !lsame(transa, b'C')
    {
        return Err(bad("DTRSM", 3));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("DTRSM", 4));
    } else if lda < nrowa.max(1) {
        return Err(bad("DTRSM", 9));
    } else if ldb < m.max(1) {
        return Err(bad("DTRSM", 11));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == 0.0 {
        for j in 1..=n {
            for i in 1..=m {
                b[ix(i, j, ldb)] = 0.0;
            }
        }
        return Ok(());
    }
    if !lside {
        dtrsm_right(upper, lsame(transa, b'N'), nounit, m, n, alpha, a, lda, b, ldb);
        return Ok(());
    }
    if lsame(transa, b'N') {
        // B := alpha*inv(A)*B (dtrsm.f:276-307)
        for j in 1..=n {
            if alpha != 1.0 {
                for i in 1..=m {
                    b[ix(i, j, ldb)] *= alpha;
                }
            }
            if upper {
                for k in (1..=m).rev() {
                    if b[ix(k, j, ldb)] != 0.0 {
                        if nounit {
                            b[ix(k, j, ldb)] /= a[ix(k, k, lda)];
                        }
                        let bkj = b[ix(k, j, ldb)];
                        for i in 1..k {
                            b[ix(i, j, ldb)] -= bkj * a[ix(i, k, lda)];
                        }
                    }
                }
            } else {
                for k in 1..=m {
                    if b[ix(k, j, ldb)] != 0.0 {
                        if nounit {
                            b[ix(k, j, ldb)] /= a[ix(k, k, lda)];
                        }
                        let bkj = b[ix(k, j, ldb)];
                        for i in k + 1..=m {
                            b[ix(i, j, ldb)] -= bkj * a[ix(i, k, lda)];
                        }
                    }
                }
            }
        }
    } else if upper {
        // B := alpha*inv(A**T)*B (dtrsm.f:313-323)
        for j in 1..=n {
            for i in 1..=m {
                let mut temp = alpha * b[ix(i, j, ldb)];
                for k in 1..i {
                    temp -= a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                }
                if nounit {
                    temp /= a[ix(i, i, lda)];
                }
                b[ix(i, j, ldb)] = temp;
            }
        }
    } else {
        for j in 1..=n {
            for i in (1..=m).rev() {
                let mut temp = alpha * b[ix(i, j, ldb)];
                for k in i + 1..=m {
                    temp -= a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                }
                if nounit {
                    temp /= a[ix(i, i, lda)];
                }
                b[ix(i, j, ldb)] = temp;
            }
        }
    }
    Ok(())
}

/// `DTRMV` (`BLAS/SRC/dtrmv.f:146-341`), `INCX > 0`:
/// `x := op(A)*x` for triangular `A`.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dtrmv.f:184-204`). A
/// positive `incx` runs the strided loops (`dtrmv.f:239-253, 265-280,
/// 296-309, 320-333`) with the unit-stride arithmetic on
/// `X(1 + (i-1)*INCX)`.
#[allow(clippy::many_single_char_names)]
pub fn dtrmv(
    uplo: u8,
    trans: u8,
    diag: u8,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &mut [f64],
    incx: usize,
) -> Result<(), LapackError> {
    if !lsame(uplo, b'U') && !lsame(uplo, b'L') {
        return Err(bad("DTRMV", 1));
    } else if !lsame(trans, b'N') && !lsame(trans, b'T') && !lsame(trans, b'C')
    {
        return Err(bad("DTRMV", 2));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("DTRMV", 3));
    } else if lda < n.max(1) {
        return Err(bad("DTRMV", 6));
    } else if incx == 0 {
        return Err(bad("DTRMV", 8));
    }
    if n == 0 {
        return Ok(());
    }
    // INCX > 0: KX = 1 and the strided loops visit X(1 + (i-1)*INCX) in
    // the same order as the INCX = 1 loops.
    let nounit = lsame(diag, b'N');
    if lsame(trans, b'N') {
        // x := A*x (dtrmv.f:224-282)
        if lsame(uplo, b'U') {
            for j in 1..=n {
                if x[(j - 1) * incx] != 0.0 {
                    let temp = x[(j - 1) * incx];
                    for i in 1..j {
                        x[(i - 1) * incx] = x[(i - 1) * incx] + temp * a[ix(i, j, lda)];
                    }
                    if nounit {
                        x[(j - 1) * incx] = x[(j - 1) * incx] * a[ix(j, j, lda)];
                    }
                }
            }
        } else {
            for j in (1..=n).rev() {
                if x[(j - 1) * incx] != 0.0 {
                    let temp = x[(j - 1) * incx];
                    for i in (j + 1..=n).rev() {
                        x[(i - 1) * incx] = x[(i - 1) * incx] + temp * a[ix(i, j, lda)];
                    }
                    if nounit {
                        x[(j - 1) * incx] = x[(j - 1) * incx] * a[ix(j, j, lda)];
                    }
                }
            }
        }
    } else if lsame(uplo, b'U') {
        // x := A**T*x (dtrmv.f:284-338)
        for j in (1..=n).rev() {
            let mut temp = x[(j - 1) * incx];
            if nounit {
                temp = temp * a[ix(j, j, lda)];
            }
            for i in (1..j).rev() {
                temp = temp + a[ix(i, j, lda)] * x[(i - 1) * incx];
            }
            x[(j - 1) * incx] = temp;
        }
    } else {
        for j in 1..=n {
            let mut temp = x[(j - 1) * incx];
            if nounit {
                temp = temp * a[ix(j, j, lda)];
            }
            for i in j + 1..=n {
                temp = temp + a[ix(i, j, lda)] * x[(i - 1) * incx];
            }
            x[(j - 1) * incx] = temp;
        }
    }
    Ok(())
}

/// `DTRMM` (`BLAS/SRC/dtrmm.f:176-413`): `B := alpha*op(A)*B` or
/// `B := alpha*B*op(A)` for triangular `A`, every `SIDE`/`UPLO`/`TRANSA`/
/// `DIAG` combination.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] as upstream (`dtrmm.f:224-248`).
#[allow(
    clippy::too_many_arguments,
    clippy::many_single_char_names,
    clippy::too_many_lines
)]
pub fn dtrmm(
    side: u8,
    uplo: u8,
    transa: u8,
    diag: u8,
    m: usize,
    n: usize,
    alpha: f64,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
    ldb: usize,
) -> Result<(), LapackError> {
    let lside = lsame(side, b'L');
    let nrowa = if lside { m } else { n };
    let nounit = lsame(diag, b'N');
    let upper = lsame(uplo, b'U');
    if !lside && !lsame(side, b'R') {
        return Err(bad("DTRMM", 1));
    } else if !upper && !lsame(uplo, b'L') {
        return Err(bad("DTRMM", 2));
    } else if !lsame(transa, b'N')
        && !lsame(transa, b'T')
        && !lsame(transa, b'C')
    {
        return Err(bad("DTRMM", 3));
    } else if !lsame(diag, b'U') && !lsame(diag, b'N') {
        return Err(bad("DTRMM", 4));
    } else if lda < nrowa.max(1) {
        return Err(bad("DTRMM", 9));
    } else if ldb < m.max(1) {
        return Err(bad("DTRMM", 11));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    if alpha == 0.0 {
        for j in 1..=n {
            for i in 1..=m {
                b[ix(i, j, ldb)] = 0.0;
            }
        }
        return Ok(());
    }
    if lside {
        if lsame(transa, b'N') {
            // B := alpha*A*B (dtrmm.f:270-298)
            if upper {
                for j in 1..=n {
                    for k in 1..=m {
                        if b[ix(k, j, ldb)] != 0.0 {
                            let mut temp = alpha * b[ix(k, j, ldb)];
                            for i in 1..k {
                                b[ix(i, j, ldb)] =
                                    b[ix(i, j, ldb)] + temp * a[ix(i, k, lda)];
                            }
                            if nounit {
                                temp = temp * a[ix(k, k, lda)];
                            }
                            b[ix(k, j, ldb)] = temp;
                        }
                    }
                }
            } else {
                for j in 1..=n {
                    for k in (1..=m).rev() {
                        if b[ix(k, j, ldb)] != 0.0 {
                            let temp = alpha * b[ix(k, j, ldb)];
                            b[ix(k, j, ldb)] = temp;
                            if nounit {
                                b[ix(k, j, ldb)] =
                                    b[ix(k, j, ldb)] * a[ix(k, k, lda)];
                            }
                            for i in k + 1..=m {
                                b[ix(i, j, ldb)] =
                                    b[ix(i, j, ldb)] + temp * a[ix(i, k, lda)];
                            }
                        }
                    }
                }
            }
        } else if upper {
            // B := alpha*A**T*B (dtrmm.f:301-326)
            for j in 1..=n {
                for i in (1..=m).rev() {
                    let mut temp = b[ix(i, j, ldb)];
                    if nounit {
                        temp = temp * a[ix(i, i, lda)];
                    }
                    for k in 1..i {
                        temp = temp + a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                    }
                    b[ix(i, j, ldb)] = alpha * temp;
                }
            }
        } else {
            for j in 1..=n {
                for i in 1..=m {
                    let mut temp = b[ix(i, j, ldb)];
                    if nounit {
                        temp = temp * a[ix(i, i, lda)];
                    }
                    for k in i + 1..=m {
                        temp = temp + a[ix(k, i, lda)] * b[ix(k, j, ldb)];
                    }
                    b[ix(i, j, ldb)] = alpha * temp;
                }
            }
        }
    } else if lsame(transa, b'N') {
        // B := alpha*B*A (dtrmm.f:330-364)
        if upper {
            for j in (1..=n).rev() {
                let mut temp = alpha;
                if nounit {
                    temp = temp * a[ix(j, j, lda)];
                }
                for i in 1..=m {
                    b[ix(i, j, ldb)] = temp * b[ix(i, j, ldb)];
                }
                for k in 1..j {
                    if a[ix(k, j, lda)] != 0.0 {
                        let temp = alpha * a[ix(k, j, lda)];
                        for i in 1..=m {
                            b[ix(i, j, ldb)] =
                                b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                        }
                    }
                }
            }
        } else {
            for j in 1..=n {
                let mut temp = alpha;
                if nounit {
                    temp = temp * a[ix(j, j, lda)];
                }
                for i in 1..=m {
                    b[ix(i, j, ldb)] = temp * b[ix(i, j, ldb)];
                }
                for k in j + 1..=n {
                    if a[ix(k, j, lda)] != 0.0 {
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
        // B := alpha*B*A**T (dtrmm.f:367-406)
        for k in 1..=n {
            for j in 1..k {
                if a[ix(j, k, lda)] != 0.0 {
                    let temp = alpha * a[ix(j, k, lda)];
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp = temp * a[ix(k, k, lda)];
            }
            if temp != 1.0 {
                for i in 1..=m {
                    b[ix(i, k, ldb)] = temp * b[ix(i, k, ldb)];
                }
            }
        }
    } else {
        for k in (1..=n).rev() {
            for j in k + 1..=n {
                if a[ix(j, k, lda)] != 0.0 {
                    let temp = alpha * a[ix(j, k, lda)];
                    for i in 1..=m {
                        b[ix(i, j, ldb)] =
                            b[ix(i, j, ldb)] + temp * b[ix(i, k, ldb)];
                    }
                }
            }
            let mut temp = alpha;
            if nounit {
                temp = temp * a[ix(k, k, lda)];
            }
            if temp != 1.0 {
                for i in 1..=m {
                    b[ix(i, k, ldb)] = temp * b[ix(i, k, ldb)];
                }
            }
        }
    }
    Ok(())
}
