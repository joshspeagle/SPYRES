// SPDX-License-Identifier: GPL-3.0-or-later
//! Reference LAPACK 3.12.0 auxiliary routines (`SRC/*.f`, `*.f90`, modified
//! BSD licence), double precision, as the MESA SDK `26.6.1` builds them
//! (`gfortran -O2 -fPIC`).

use super::blas::{
    dasum, daxpy, dcopy, ddot, dgemv, dger, dnrm2, dscal, dtrsv, idamax,
};
use super::{dlamch, ix, lsame, LapackError};


/// gfortran `MAX(a, b)` for non-NaN reals.
#[inline]
#[must_use]
pub fn fmax(a: f64, b: f64) -> f64 {
    if a > b {
        a
    } else {
        b
    }
}

/// gfortran `MIN(a, b)` for non-NaN reals.
#[inline]
#[must_use]
pub fn fmin(a: f64, b: f64) -> f64 {
    if a < b {
        a
    } else {
        b
    }
}

/// Fortran `SIGN(a, b)` (`-fsign-zero`, the default): `|a|` with the sign
/// bit of `b`.
#[inline]
#[must_use]
pub fn sign(a: f64, b: f64) -> f64 {
    a.abs().copysign(b)
}

/// `DLAPY2` (`SRC/dlapy2.f`): `sqrt(x**2 + y**2)` avoiding overflow.
#[must_use]
pub fn dlapy2(x: f64, y: f64) -> f64 {
    let x_is_nan = x.is_nan();
    let y_is_nan = y.is_nan();
    let mut value = 0.0;
    if x_is_nan {
        value = x;
    }
    if y_is_nan {
        value = y;
    }
    let hugeval = dlamch::RMAX;
    if !(x_is_nan || y_is_nan) {
        let xabs = x.abs();
        let yabs = y.abs();
        let w = fmax(xabs, yabs);
        let z = fmin(xabs, yabs);
        if z == 0.0 || w > hugeval {
            value = w;
        } else {
            let r = z / w;
            value = w * (1.0 + r * r).sqrt();
        }
    }
    value
}

/// `DLARTG` (`SRC/dlartg.f90`): plane rotation with `c*f + s*g = r`,
/// `-s*f + c*g = 0`. Returns `(c, s, r)`.
#[must_use]
pub fn dlartg(f: f64, g: f64) -> (f64, f64, f64) {
    // la_constants: safmin = 2**-1022, safmax = 1/safmin
    let safmin = dlamch::SFMIN;
    let safmax = 1.0 / safmin;
    let rtmin = safmin.sqrt();
    let rtmax = (safmax / 2.0).sqrt();
    let f1 = f.abs();
    let g1 = g.abs();
    if g == 0.0 {
        (1.0, 0.0, f)
    } else if f == 0.0 {
        (0.0, sign(1.0, g), g1)
    } else if f1 > rtmin && f1 < rtmax && g1 > rtmin && g1 < rtmax {
        let d = (f * f + g * g).sqrt();
        let c = f1 / d;
        let r = sign(d, f);
        (c, g / r, r)
    } else {
        let u = fmin(safmax, fmax(fmax(safmin, f1), g1));
        let fs = f / u;
        let gs = g / u;
        let d = (fs * fs + gs * gs).sqrt();
        let c = fs.abs() / d;
        let r = sign(d, f);
        let s = gs / r;
        (c, s, r * u)
    }
}

/// `DLAS2` (`SRC/dlas2.f`): singular values of `[[f, g], [0, h]]`.
/// Returns `(ssmin, ssmax)`.
#[must_use]
pub fn dlas2(f: f64, g: f64, h: f64) -> (f64, f64) {
    let fa = f.abs();
    let ga = g.abs();
    let ha = h.abs();
    let fhmn = fmin(fa, ha);
    let fhmx = fmax(fa, ha);
    if fhmn == 0.0 {
        let ssmax = if fhmx == 0.0 {
            ga
        } else {
            let r = fmin(fhmx, ga) / fmax(fhmx, ga);
            fmax(fhmx, ga) * (1.0 + r * r).sqrt()
        };
        (0.0, ssmax)
    } else if ga < fhmx {
        let as_ = 1.0 + fhmn / fhmx;
        let at = (fhmx - fhmn) / fhmx;
        let t = ga / fhmx;
        let au = t * t;
        let c = 2.0 / ((as_ * as_ + au).sqrt() + (at * at + au).sqrt());
        (fhmn * c, fhmx / c)
    } else {
        let au = fhmx / ga;
        if au == 0.0 {
            ((fhmn * fhmx) / ga, ga)
        } else {
            let as_ = 1.0 + fhmn / fhmx;
            let at = (fhmx - fhmn) / fhmx;
            let p = as_ * au;
            let q = at * au;
            let c = 1.0 / ((1.0 + p * p).sqrt() + (1.0 + q * q).sqrt());
            let mut ssmin = (fhmn * c) * au;
            ssmin += ssmin;
            (ssmin, ga / (c + c))
        }
    }
}

/// Output of [`dlasv2`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Svd2 {
    /// Smaller singular value (signed).
    pub ssmin: f64,
    /// Larger singular value (signed).
    pub ssmax: f64,
    /// Right rotation sine.
    pub snr: f64,
    /// Right rotation cosine.
    pub csr: f64,
    /// Left rotation sine.
    pub snl: f64,
    /// Left rotation cosine.
    pub csl: f64,
}

/// `DLASV2` (`SRC/dlasv2.f`): SVD of the 2x2 upper triangle
/// `[[f, g], [0, h]]`.
#[must_use]
#[allow(clippy::many_single_char_names, clippy::similar_names)]
pub fn dlasv2(f: f64, g: f64, h: f64) -> Svd2 {
    let mut ft = f;
    let mut fa = ft.abs();
    let mut ht = h;
    let mut ha = h.abs();
    let mut pmax = 1;
    let swap = ha > fa;
    if swap {
        pmax = 3;
        std::mem::swap(&mut ft, &mut ht);
        std::mem::swap(&mut fa, &mut ha);
    }
    let gt = g;
    let ga = gt.abs();
    let (mut ssmin, mut ssmax, clt, crt, slt, srt);
    if ga == 0.0 {
        ssmin = ha;
        ssmax = fa;
        clt = 1.0;
        crt = 1.0;
        slt = 0.0;
        srt = 0.0;
    } else {
        let mut gasmal = true;
        let (mut c_lt, mut c_rt, mut s_lt, mut s_rt) = (0.0, 0.0, 0.0, 0.0);
        ssmin = 0.0;
        ssmax = 0.0;
        if ga > fa {
            pmax = 2;
            if (fa / ga) < dlamch::EPS {
                gasmal = false;
                ssmax = ga;
                ssmin = if ha > 1.0 {
                    fa / (ga / ha)
                } else {
                    (fa / ga) * ha
                };
                c_lt = 1.0;
                s_lt = ht / gt;
                s_rt = 1.0;
                c_rt = ft / gt;
            }
        }
        if gasmal {
            let d = fa - ha;
            let mut l = if d == fa { 1.0 } else { d / fa };
            let m = gt / ft;
            let mut t = 2.0 - l;
            let mm = m * m;
            let tt = t * t;
            let s = (tt + mm).sqrt();
            let r = if l == 0.0 {
                m.abs()
            } else {
                (l * l + mm).sqrt()
            };
            let a = 0.5 * (s + r);
            ssmin = ha / a;
            ssmax = fa * a;
            if mm == 0.0 {
                t = if l == 0.0 {
                    sign(2.0, ft) * sign(1.0, gt)
                } else {
                    gt / sign(d, ft) + m / t
                };
            } else {
                t = (m / (s + t) + m / (r + l)) * (1.0 + a);
            }
            l = (t * t + 4.0).sqrt();
            c_rt = 2.0 / l;
            s_rt = t / l;
            c_lt = (c_rt + s_rt * m) / a;
            s_lt = (ht / ft) * s_rt / a;
        }
        clt = c_lt;
        crt = c_rt;
        slt = s_lt;
        srt = s_rt;
    }
    let (csl, snl, csr, snr) = if swap {
        (srt, crt, slt, clt)
    } else {
        (clt, slt, crt, srt)
    };
    let tsign = match pmax {
        1 => sign(1.0, csr) * sign(1.0, csl) * sign(1.0, f),
        2 => sign(1.0, snr) * sign(1.0, csl) * sign(1.0, g),
        _ => sign(1.0, snr) * sign(1.0, snl) * sign(1.0, h),
    };
    ssmax = sign(ssmax, tsign);
    ssmin = sign(ssmin, tsign * sign(1.0, f) * sign(1.0, h));
    Svd2 {
        ssmin,
        ssmax,
        snr,
        csr,
        snl,
        csl,
    }
}

/// `DLASR` (`SRC/dlasr.f:198-433`): apply the plane rotations
/// `(c(j), s(j))` from the left (`side = 'L'`) or right (`'R'`), for a
/// variable (`pivot = 'V'`), top (`'T'`) or bottom (`'B'`) pivot, forward
/// (`direct = 'F'`) or backward (`'B'`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] for invalid options
/// (`dlasr.f:236-255`).
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn dlasr(
    side: u8,
    pivot: u8,
    direct: u8,
    m: usize,
    n: usize,
    c: &[f64],
    s: &[f64],
    a: &mut [f64],
    lda: usize,
) -> Result<(), LapackError> {
    let bad = |info: i32| LapackError::IllegalArgument {
        routine: "DLASR",
        info,
    };
    let left = lsame(side, b'L');
    let pv = lsame(pivot, b'V');
    let pt = lsame(pivot, b'T');
    let pb = lsame(pivot, b'B');
    let fwd = lsame(direct, b'F');
    if !left && !lsame(side, b'R') {
        return Err(bad(1));
    } else if !(pv || pt || pb) {
        return Err(bad(2));
    } else if !fwd && !lsame(direct, b'B') {
        return Err(bad(3));
    } else if lda < m.max(1) {
        return Err(bad(9));
    }
    if m == 0 || n == 0 {
        return Ok(());
    }
    // A rotation of `(x, y) = (A(p), A(q))` in the variable/top form:
    // x' = c*x - s*y, y' = s*x + c*y (dlasr.f:272-274, 298-300, ...).
    let rot_vt = |a: &mut [f64], ctemp: f64, stemp: f64, p: usize, q: usize| {
        let temp = a[p];
        a[p] = ctemp * temp - stemp * a[q];
        a[q] = stemp * temp + ctemp * a[q];
    };
    // Bottom-pivot form: A(j) = s*A(m) + c*temp, A(m) = c*A(m) - s*temp
    // (dlasr.f:324-326, 407-409).
    let rot_b = |a: &mut [f64], ctemp: f64, stemp: f64, p: usize, q: usize| {
        let temp = a[p];
        a[p] = stemp * a[q] + ctemp * temp;
        a[q] = ctemp * a[q] - stemp * temp;
    };
    let len = if left { m } else { n };
    let other = if left { n } else { m };
    // Index of element `k` along the rotated dimension and `i` along the
    // other one.
    let at = |k: usize, i: usize| if left { ix(k, i, lda) } else { ix(i, k, lda) };
    if pv {
        // dlasr.f:265-290 (left), 348-373 (right)
        let js: Vec<usize> = if fwd {
            (1..len).collect()
        } else {
            (1..len).rev().collect()
        };
        for j in js {
            let (ctemp, stemp) = (c[j - 1], s[j - 1]);
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 1..=other {
                    rot_vt(a, ctemp, stemp, at(j + 1, i), at(j, i));
                }
            }
        }
    } else if pt {
        // dlasr.f:291-316 (left), 374-399 (right)
        let js: Vec<usize> = if fwd {
            (2..=len).collect()
        } else {
            (2..=len).rev().collect()
        };
        for j in js {
            let (ctemp, stemp) = (c[j - 2], s[j - 2]);
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 1..=other {
                    rot_vt(a, ctemp, stemp, at(j, i), at(1, i));
                }
            }
        }
    } else {
        // dlasr.f:317-342 (left), 400-425 (right)
        let js: Vec<usize> = if fwd {
            (1..len).collect()
        } else {
            (1..len).rev().collect()
        };
        for j in js {
            let (ctemp, stemp) = (c[j - 1], s[j - 1]);
            if ctemp != 1.0 || stemp != 0.0 {
                for i in 1..=other {
                    rot_b(a, ctemp, stemp, at(j, i), at(len, i));
                }
            }
        }
    }
    Ok(())
}

/// `DLASWP` (`SRC/dlaswp.f`): row interchanges `k1..k2` of `ipiv`
/// (1-based) on the `n` columns of `A`, forward (`incx = 1`) or backward
/// (`incx = -1`).
pub fn dlaswp(
    n: usize,
    a: &mut [f64],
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

/// `DLACPY` (`SRC/dlacpy.f`): copy all (`uplo` other than `U`/`L`), the
/// upper (`U`) or the lower (`L`) triangle of `A` to `B`.
pub fn dlacpy(
    uplo: u8,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
    b: &mut [f64],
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

/// `DLASSQ` (`SRC/dlassq.f90`, LAPACK 3.12.0): updates `(scale, sumsq)` so
/// that `scale**2 * sumsq` gains `sum(x(i)**2)`, with Blue's scaling
/// constants of `SRC/la_constants.f90:119-127` (`tsml = 2**-511`,
/// `tbig = 2**486`, `ssml = 2**537`, `sbig = 2**-538`). `incx >= 1`.
pub fn dlassq(n: usize, x: &[f64], incx: usize, scale: &mut f64, sumsq: &mut f64) {
    const TSML: f64 = f64::from_bits(0x2000_0000_0000_0000);
    const TBIG: f64 = f64::from_bits(0x5E50_0000_0000_0000);
    const SSML: f64 = f64::from_bits(0x6180_0000_0000_0000);
    const SBIG: f64 = f64::from_bits(0x1E50_0000_0000_0000);
    // dlassq.f90:142-151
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
    // dlassq.f90:157-178
    let mut notbig = true;
    let mut asml = 0.0_f64;
    let mut amed = 0.0_f64;
    let mut abig = 0.0_f64;
    for i in 0..n {
        let ax = x[i * incx].abs();
        if ax > TBIG {
            let t = ax * SBIG;
            abig += t * t;
            notbig = false;
        } else if ax < TSML {
            if notbig {
                let t = ax * SSML;
                asml += t * t;
            }
        } else {
            amed += ax * ax;
        }
    }
    // dlassq.f90:182-209: put the existing sum of squares into the
    // appropriate accumulator.
    if *sumsq > 0.0 {
        let ax = *scale * sumsq.sqrt();
        if ax > TBIG {
            if *scale > 1.0 {
                *scale *= SBIG;
                abig += *scale * (*scale * *sumsq);
            } else {
                abig += *scale * (*scale * (SBIG * (SBIG * *sumsq)));
            }
        } else if ax < TSML {
            if notbig {
                if *scale < 1.0 {
                    *scale *= SSML;
                    asml += *scale * (*scale * *sumsq);
                } else {
                    asml += *scale * (*scale * (SSML * (SSML * *sumsq)));
                }
            }
        } else {
            amed += *scale * (*scale * *sumsq);
        }
    }
    // dlassq.f90:213-245: combine the accumulators.
    if abig > 0.0 {
        if amed > 0.0 || amed.is_nan() {
            abig += (amed * SBIG) * SBIG;
        }
        *scale = 1.0 / SBIG;
        *sumsq = abig;
    } else if asml > 0.0 {
        if amed > 0.0 || amed.is_nan() {
            let amed2 = amed.sqrt();
            let asml2 = asml.sqrt() / SSML;
            let (ymin, ymax) = if asml2 > amed2 {
                (amed2, asml2)
            } else {
                (asml2, amed2)
            };
            *scale = 1.0;
            let r = ymin / ymax;
            *sumsq = (ymax * ymax) * (1.0 + r * r);
        } else {
            *scale = 1.0 / SSML;
            *sumsq = asml;
        }
    } else {
        *scale = 1.0;
        *sumsq = amed;
    }
}

/// `DLANGE` (`SRC/dlange.f:136-185`): `'M'` max-abs, `'1'`/`'O'` one-norm,
/// `'I'` infinity-norm (row sums accumulated column by column in `WORK`)
/// and `'F'`/`'E'` Frobenius norm (`DLASSQ` per column, then
/// `SCALE*SQRT(SUM)`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] (`info = -1`) for any other `norm`:
/// upstream returns `VALUE` unset there (`dlange.f:136-185`), an unset read
/// (#169), as in [`crate::band_lapack::dlangb()`].
pub fn dlange(
    norm: u8,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
) -> Result<f64, LapackError> {
    let mut value = 0.0_f64;
    if m.min(n) == 0 {
        return Ok(0.0);
    }
    if lsame(norm, b'M') {
        for j in 1..=n {
            for i in 1..=m {
                let temp = a[ix(i, j, lda)].abs();
                if value < temp || temp.is_nan() {
                    value = temp;
                }
            }
        }
    } else if lsame(norm, b'O') || norm == b'1' {
        for j in 1..=n {
            let mut sum = 0.0_f64;
            for i in 1..=m {
                sum += a[ix(i, j, lda)].abs();
            }
            if value < sum || sum.is_nan() {
                value = sum;
            }
        }
    } else if lsame(norm, b'I') {
        let mut work = vec![0.0_f64; m];
        for j in 1..=n {
            for i in 1..=m {
                work[i - 1] += a[ix(i, j, lda)].abs();
            }
        }
        for &temp in &work {
            if value < temp || temp.is_nan() {
                value = temp;
            }
        }
    } else if lsame(norm, b'F') || lsame(norm, b'E') {
        let mut scale = 0.0_f64;
        let mut sum = 1.0_f64;
        for j in 1..=n {
            dlassq(m, &a[ix(1, j, lda)..], 1, &mut scale, &mut sum);
        }
        value = scale * sum.sqrt();
    } else {
        return Err(LapackError::IllegalArgument {
            routine: "DLANGE",
            info: -1,
        });
    }
    Ok(value)
}

/// `DLANTR` (`SRC/dlantr.f:139-349`): `'M'`, `'1'`/`'O'`, `'I'` and
/// `'F'`/`'E'` norms of an `m`-by-`n` upper (`uplo = 'U'`) or lower
/// trapezoidal matrix, with a unit (`diag = 'U'`) or stored diagonal.
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] (`info = -1`) for any other `norm`:
/// upstream returns `VALUE` unset there (`dlantr.f:177-345`), an unset read
/// (#169), as in [`crate::band_lapack::dlangb()`].
#[allow(clippy::too_many_lines)]
pub fn dlantr(
    norm: u8,
    uplo: u8,
    diag: u8,
    m: usize,
    n: usize,
    a: &[f64],
    lda: usize,
) -> Result<f64, LapackError> {
    let upper = lsame(uplo, b'U');
    let unit = lsame(diag, b'U');
    let upd = |value: &mut f64, sum: f64| {
        if *value < sum || sum.is_nan() {
            *value = sum;
        }
    };
    let mut value;
    if m.min(n) == 0 {
        value = 0.0;
    } else if lsame(norm, b'M') {
        // dlantr.f:179-217
        value = if unit { 1.0 } else { 0.0 };
        for j in 1..=n {
            let (lo, hi) = match (upper, unit) {
                (true, true) => (1, m.min(j - 1)),
                (true, false) => (1, m.min(j)),
                (false, true) => (j + 1, m),
                (false, false) => (j, m),
            };
            for i in lo..=hi {
                upd(&mut value, a[ix(i, j, lda)].abs());
            }
        }
    } else if lsame(norm, b'O') || norm == b'1' {
        // dlantr.f:218-254
        value = 0.0;
        for j in 1..=n {
            let mut sum;
            if upper {
                if unit && j <= m {
                    sum = 1.0;
                    for i in 1..j {
                        sum += a[ix(i, j, lda)].abs();
                    }
                } else {
                    sum = 0.0;
                    for i in 1..=m.min(j) {
                        sum += a[ix(i, j, lda)].abs();
                    }
                }
            } else if unit {
                sum = 1.0;
                for i in (j + 1)..=m {
                    sum += a[ix(i, j, lda)].abs();
                }
            } else {
                sum = 0.0;
                for i in j..=m {
                    sum += a[ix(i, j, lda)].abs();
                }
            }
            upd(&mut value, sum);
        }
    } else if lsame(norm, b'I') {
        // dlantr.f:255-307
        let mut work = vec![0.0_f64; m];
        if upper {
            if unit {
                work.fill(1.0);
                for j in 1..=n {
                    for i in 1..=m.min(j - 1) {
                        work[i - 1] += a[ix(i, j, lda)].abs();
                    }
                }
            } else {
                for j in 1..=n {
                    for i in 1..=m.min(j) {
                        work[i - 1] += a[ix(i, j, lda)].abs();
                    }
                }
            }
        } else if unit {
            for w in work.iter_mut().take(m.min(n)) {
                *w = 1.0;
            }
            for j in 1..=n {
                for i in (j + 1)..=m {
                    work[i - 1] += a[ix(i, j, lda)].abs();
                }
            }
        } else {
            for j in 1..=n {
                for i in j..=m {
                    work[i - 1] += a[ix(i, j, lda)].abs();
                }
            }
        }
        value = 0.0;
        for &sum in &work {
            upd(&mut value, sum);
        }
    } else if lsame(norm, b'F') || lsame(norm, b'E') {
        // dlantr.f:308-342
        let (mut scale, mut sum);
        if upper {
            if unit {
                scale = 1.0_f64;
                sum = m.min(n) as f64;
                for j in 2..=n {
                    dlassq(m.min(j - 1), &a[ix(1, j, lda)..], 1, &mut scale, &mut sum);
                }
            } else {
                scale = 0.0;
                sum = 1.0;
                for j in 1..=n {
                    dlassq(m.min(j), &a[ix(1, j, lda)..], 1, &mut scale, &mut sum);
                }
            }
        } else if unit {
            scale = 1.0;
            sum = m.min(n) as f64;
            for j in 1..=n {
                dlassq(
                    m.saturating_sub(j),
                    &a[ix(m.min(j + 1), j, lda)..],
                    1,
                    &mut scale,
                    &mut sum,
                );
            }
        } else {
            scale = 0.0;
            sum = 1.0;
            for j in 1..=n {
                dlassq(
                    (m + 1).saturating_sub(j),
                    &a[ix(j.min(m), j, lda)..],
                    1,
                    &mut scale,
                    &mut sum,
                );
            }
        }
        value = scale * sum.sqrt();
    } else {
        return Err(LapackError::IllegalArgument {
            routine: "DLANTR",
            info: -1,
        });
    }
    Ok(value)
}

/// `ILADLC` (`SRC/iladlc.f`): last non-zero column of `A` (0 if none).
#[must_use]
pub fn iladlc(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if n == 0 {
        return 0;
    }
    if a[ix(1, n, lda)] != 0.0 || a[ix(m, n, lda)] != 0.0 {
        return n;
    }
    for j in (1..=n).rev() {
        for i in 1..=m {
            if a[ix(i, j, lda)] != 0.0 {
                return j;
            }
        }
    }
    0
}

/// `ILADLR` (`SRC/iladlr.f`): last non-zero row of `A` (0 if none).
#[must_use]
pub fn iladlr(m: usize, n: usize, a: &[f64], lda: usize) -> usize {
    if m == 0 {
        return 0;
    }
    if a[ix(m, 1, lda)] != 0.0 || a[ix(m, n, lda)] != 0.0 {
        return m;
    }
    let mut res = 0;
    for j in 1..=n {
        let mut i = m;
        while i >= 1 && a[ix(i.max(1), j, lda)] == 0.0 {
            i -= 1;
        }
        res = res.max(i);
    }
    res
}

/// `DLARFG` (`SRC/dlarfg.f`): elementary reflector `H` with
/// `H*(alpha; x) = (beta; 0)`. Updates `alpha` to `beta` and `x` to `v`;
/// returns `tau`.
pub fn dlarfg(n: usize, alpha: &mut f64, x: &mut [f64], incx: usize) -> f64 {
    if n <= 1 {
        return 0.0;
    }
    let mut xnorm = dnrm2(n - 1, x, incx);
    if xnorm == 0.0 {
        return 0.0;
    }
    let mut beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    let safmin = dlamch::SFMIN / dlamch::EPS;
    let mut knt = 0;
    if beta.abs() < safmin {
        let rsafmn = 1.0 / safmin;
        loop {
            knt += 1;
            dscal(n - 1, rsafmn, x, incx);
            beta *= rsafmn;
            *alpha *= rsafmn;
            if !(beta.abs() < safmin && knt < 20) {
                break;
            }
        }
        xnorm = dnrm2(n - 1, x, incx);
        beta = -sign(dlapy2(*alpha, xnorm), *alpha);
    }
    let tau = (beta - *alpha) / beta;
    dscal(n - 1, 1.0 / (*alpha - beta), x, incx);
    for _ in 0..knt {
        beta *= safmin;
    }
    *alpha = beta;
    tau
}

/// `DLARF` (`SRC/dlarf.f`): apply `H = I - tau*v*v**T` to `C` from the left
/// (`side = 'L'`) or right. `v` is passed as its own (copied) vector.
///
/// # Errors
///
/// Propagates [`dgemv`]/[`dger`] errors.
#[allow(clippy::too_many_arguments)]
pub fn dlarf(
    side: u8,
    m: usize,
    n: usize,
    v: &[f64],
    incv: usize,
    tau: f64,
    c: &mut [f64],
    ldc: usize,
    work: &mut [f64],
) -> Result<(), LapackError> {
    let applyleft = lsame(side, b'L');
    let mut lastv = 0;
    let mut lastc = 0;
    if tau != 0.0 {
        lastv = if applyleft { m } else { n };
        let mut i = 1 + (lastv - 1) * incv;
        while lastv > 0 && v[i - 1] == 0.0 {
            lastv -= 1;
            if lastv > 0 {
                i -= incv;
            }
        }
        lastc = if applyleft {
            iladlc(lastv, n, c, ldc)
        } else {
            iladlr(m, lastv, c, ldc)
        };
    }
    if lastv > 0 {
        if applyleft {
            dgemv(b'T', lastv, lastc, 1.0, c, ldc, v, incv, 0.0, work, 1)?;
            dger(lastv, lastc, -tau, v, incv, work, 1, c, ldc)?;
        } else {
            dgemv(b'N', lastc, lastv, 1.0, c, ldc, v, incv, 0.0, work, 1)?;
            dger(lastc, lastv, -tau, work, 1, v, incv, c, ldc)?;
        }
    }
    Ok(())
}

/// Output of [`dgeequ`].
#[derive(Debug, Clone, PartialEq)]
pub struct Equil {
    /// Row scale factors.
    pub r: Vec<f64>,
    /// Column scale factors.
    pub c: Vec<f64>,
    /// Ratio of smallest to largest row scale.
    pub rowcnd: f64,
    /// Ratio of smallest to largest column scale.
    pub colcnd: f64,
    /// Largest absolute element.
    pub amax: f64,
    /// `INFO` (`> 0`: an exactly zero row or column).
    pub info: usize,
}

/// `DGEEQU` (`SRC/dgeequ.f`): row and column equilibration factors.
#[must_use]
pub fn dgeequ(m: usize, n: usize, a: &[f64], lda: usize) -> Equil {
    let mut out = Equil {
        r: vec![0.0; m],
        c: vec![0.0; n],
        rowcnd: 0.0,
        colcnd: 0.0,
        amax: 0.0,
        info: 0,
    };
    if m == 0 || n == 0 {
        out.rowcnd = 1.0;
        out.colcnd = 1.0;
        return out;
    }
    let smlnum = dlamch::SFMIN;
    let bignum = 1.0 / smlnum;
    let r = &mut out.r;
    for j in 1..=n {
        for i in 1..=m {
            // `dgeequ_+0x1ce`: `maxsd (%r8,%rax,8), %xmm0` (`#1411`).
            r[i - 1] = fmax(a[ix(i, j, lda)].abs(), r[i - 1]);
        }
    }
    let mut rcmin = bignum;
    let mut rcmax = 0.0_f64;
    for &ri in r.iter() {
        rcmax = fmax(rcmax, ri);
        rcmin = fmin(rcmin, ri);
    }
    out.amax = rcmax;
    if rcmin == 0.0 {
        out.info = r.iter().position(|&v| v == 0.0).map_or(0, |p| p + 1);
        return out;
    }
    for ri in r.iter_mut() {
        *ri = 1.0 / fmin(fmax(*ri, smlnum), bignum);
    }
    out.rowcnd = fmax(rcmin, smlnum) / fmin(rcmax, bignum);
    let c = &mut out.c;
    for j in 1..=n {
        for i in 1..=m {
            c[j - 1] = fmax(c[j - 1], a[ix(i, j, lda)].abs() * out.r[i - 1]);
        }
    }
    let mut rcmin = bignum;
    let mut rcmax = 0.0_f64;
    for &cj in c.iter() {
        rcmin = fmin(rcmin, cj);
        rcmax = fmax(rcmax, cj);
    }
    if rcmin == 0.0 {
        out.info = m + c.iter().position(|&v| v == 0.0).map_or(0, |p| p + 1);
        return out;
    }
    for cj in c.iter_mut() {
        *cj = 1.0 / fmin(fmax(*cj, smlnum), bignum);
    }
    // `dgeequ_+0x4d4,+0x4d8`: `maxsd %xmm4 (rcmin), %xmm2 (SMLNUM)` (`#1411`).
    out.colcnd = fmax(smlnum, rcmin) / fmin(rcmax, bignum);
    out
}

/// `DLAQGE` (`SRC/dlaqge.f`): apply the equilibration; returns `EQUED`
/// (`b'N'`, `b'R'`, `b'C'` or `b'B'`).
#[allow(clippy::too_many_arguments)]
pub fn dlaqge(
    m: usize,
    n: usize,
    a: &mut [f64],
    lda: usize,
    r: &[f64],
    c: &[f64],
    rowcnd: f64,
    colcnd: f64,
    amax: f64,
) -> u8 {
    const THRESH: f64 = 0.1;
    if m == 0 || n == 0 {
        return b'N';
    }
    let small = dlamch::SFMIN / dlamch::PREC;
    let large = 1.0 / small;
    if rowcnd >= THRESH && amax >= small && amax <= large {
        if colcnd >= THRESH {
            b'N'
        } else {
            for j in 1..=n {
                let cj = c[j - 1];
                for i in 1..=m {
                    a[ix(i, j, lda)] = cj * a[ix(i, j, lda)];
                }
            }
            b'C'
        }
    } else if colcnd >= THRESH {
        for j in 1..=n {
            for i in 1..=m {
                a[ix(i, j, lda)] = r[i - 1] * a[ix(i, j, lda)];
            }
        }
        b'R'
    } else {
        for j in 1..=n {
            let cj = c[j - 1];
            for i in 1..=m {
                a[ix(i, j, lda)] = cj * r[i - 1] * a[ix(i, j, lda)];
            }
        }
        b'B'
    }
}

/// Reverse-communication state of [`dlacn2`] (`KASE`, `ISAVE`, `ISGN`).
#[derive(Debug, Clone, Default)]
pub struct Lacn2State {
    /// `KASE`: 0 on entry and on completion; 1 or 2 asks for `A*x` or
    /// `A**T*x`.
    pub kase: i32,
    isave: [usize; 3],
    isgn: Vec<i32>,
}

/// Fortran `NINT` of +-1.
#[allow(clippy::cast_possible_truncation)]
fn nint(x: f64) -> i32 {
    x.round() as i32
}

/// `DLACN2` (`SRC/dlacn2.f`): one-norm estimation by reverse
/// communication. `v` and `x` have length `n`; `est` is updated.
#[allow(clippy::cast_precision_loss)]
pub fn dlacn2(
    n: usize,
    v: &mut [f64],
    x: &mut [f64],
    est: &mut f64,
    st: &mut Lacn2State,
) {
    const ITMAX: usize = 5;
    if st.kase == 0 {
        for xi in x.iter_mut().take(n) {
            *xi = 1.0 / n as f64;
        }
        st.kase = 1;
        st.isave[0] = 1;
        st.isgn = vec![0; n];
        return;
    }
    // GO TO (20, 40, 70, 110, 140) ISAVE(1)
    let mut label = match st.isave[0] {
        1 => 20,
        2 => 40,
        3 => 70,
        4 => 110,
        _ => 140,
    };
    loop {
        match label {
            20 => {
                if n == 1 {
                    v[0] = x[0];
                    *est = v[0].abs();
                    label = 150;
                    continue;
                }
                *est = dasum(n, x, 1);
                for i in 0..n {
                    x[i] = if x[i] >= 0.0 { 1.0 } else { -1.0 };
                    st.isgn[i] = nint(x[i]);
                }
                st.kase = 2;
                st.isave[0] = 2;
                return;
            }
            40 => {
                st.isave[1] = idamax(n, x, 1);
                st.isave[2] = 2;
                label = 50;
            }
            50 => {
                for xi in x.iter_mut().take(n) {
                    *xi = 0.0;
                }
                x[st.isave[1] - 1] = 1.0;
                st.kase = 1;
                st.isave[0] = 3;
                return;
            }
            70 => {
                dcopy(n, x, 1, v, 1);
                let estold = *est;
                *est = dasum(n, v, 1);
                let mut differ = false;
                for i in 0..n {
                    let xs = if x[i] >= 0.0 { 1.0 } else { -1.0 };
                    if nint(xs) != st.isgn[i] {
                        differ = true;
                        break;
                    }
                }
                if !differ || *est <= estold {
                    label = 120;
                    continue;
                }
                for i in 0..n {
                    x[i] = if x[i] >= 0.0 { 1.0 } else { -1.0 };
                    st.isgn[i] = nint(x[i]);
                }
                st.kase = 2;
                st.isave[0] = 4;
                return;
            }
            110 => {
                let jlast = st.isave[1];
                st.isave[1] = idamax(n, x, 1);
                if x[jlast - 1] != x[st.isave[1] - 1].abs()
                    && st.isave[2] < ITMAX
                {
                    st.isave[2] += 1;
                    label = 50;
                    continue;
                }
                label = 120;
            }
            120 => {
                let mut altsgn = 1.0_f64;
                for i in 1..=n {
                    x[i - 1] = altsgn * (1.0 + (i - 1) as f64 / (n - 1) as f64);
                    altsgn = -altsgn;
                }
                st.kase = 1;
                st.isave[0] = 5;
                return;
            }
            140 => {
                let temp = 2.0 * (dasum(n, x, 1) / (3 * n) as f64);
                if temp > *est {
                    dcopy(n, x, 1, v, 1);
                    *est = temp;
                }
                label = 150;
            }
            _ => {
                st.kase = 0;
                return;
            }
        }
    }
}

/// `J = JFIRST, JLAST, JINC` as a vector of 1-based indices.
fn jseq(first: usize, last: usize, inc: isize) -> Vec<usize> {
    if inc > 0 {
        (first..=last).collect()
    } else {
        (last..=first).rev().collect()
    }
}

/// `DLATRS` (`SRC/dlatrs.f:236-846`, LAPACK 3.12.0): solve
/// `op(A)*x = s*b` for an `n`-by-`n` triangular `A` with the scale factor
/// `s` chosen to avoid overflow. Returns `scale`; `cnorm` is computed when
/// `normin = 'N'` and reused otherwise. Transcribed with the same structure
/// as [`crate::band_lapack::dlatbs()`]: column-norm scaling by `TSCAL` with
/// the `DLANGE('M')` fallback when a norm overflows (`dlatrs.f:344-409`),
/// the growth bounds (`:415-559`), `DTRSV` when the bound allows it
/// (`:561-566`), else the careful Level-1 solve (`:567-833`).
///
/// # Errors
///
/// [`LapackError::IllegalArgument`] with upstream's `INFO`
/// (`dlatrs.f:281-306`), and errors of `DTRSV`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn dlatrs(
    uplo: u8,
    trans: u8,
    diag: u8,
    normin: u8,
    n: usize,
    a: &[f64],
    lda: usize,
    x: &mut [f64],
    cnorm: &mut [f64],
) -> Result<f64, LapackError> {
    let bad = |info: i32| LapackError::IllegalArgument {
        routine: "DLATRS",
        info,
    };
    let upper = lsame(uplo, b'U');
    let notran = lsame(trans, b'N');
    let nounit = lsame(diag, b'N');
    if !upper && !lsame(uplo, b'L') {
        return Err(bad(-1));
    } else if !notran && !lsame(trans, b'T') && !lsame(trans, b'C') {
        return Err(bad(-2));
    } else if !nounit && !lsame(diag, b'U') {
        return Err(bad(-3));
    } else if !lsame(normin, b'Y') && !lsame(normin, b'N') {
        return Err(bad(-4));
    } else if lda < n.max(1) {
        return Err(bad(-7));
    }
    let mut scale = 1.0_f64;
    if n == 0 {
        return Ok(scale);
    }
    let smlnum = dlamch::SFMIN / dlamch::PREC;
    let bignum = 1.0 / smlnum;
    if lsame(normin, b'N') {
        if upper {
            for j in 1..=n {
                cnorm[j - 1] = dasum(j - 1, &a[ix(1, j, lda)..], 1);
            }
        } else {
            for j in 1..n {
                cnorm[j - 1] = dasum(n - j, &a[ix(j + 1, j, lda)..], 1);
            }
            cnorm[n - 1] = 0.0;
        }
    }
    // dlatrs.f:344-409: scale the column norms by TSCAL.
    let imax = idamax(n, cnorm, 1);
    let mut tmax = cnorm[imax - 1];
    let tscal;
    if tmax <= bignum {
        tscal = 1.0_f64;
    } else if tmax <= dlamch::RMAX {
        tscal = 1.0 / (smlnum * tmax);
        dscal(n, tscal, cnorm, 1);
    } else {
        // Some column norm overflowed: bound the off-diagonal entries.
        tmax = 0.0;
        if upper {
            for j in 2..=n {
                tmax = fmax(dlange(b'M', j - 1, 1, &a[ix(1, j, lda)..], 1)?, tmax);
            }
        } else {
            for j in 1..n {
                tmax = fmax(
                    dlange(b'M', n - j, 1, &a[ix(j + 1, j, lda)..], 1)?,
                    tmax,
                );
            }
        }
        if tmax <= dlamch::RMAX {
            tscal = 1.0 / (smlnum * tmax);
            for j in 1..=n {
                if cnorm[j - 1] <= dlamch::RMAX {
                    cnorm[j - 1] *= tscal;
                } else {
                    cnorm[j - 1] = 0.0;
                    if upper {
                        for i in 1..j {
                            cnorm[j - 1] += tscal * a[ix(i, j, lda)].abs();
                        }
                    } else {
                        for i in (j + 1)..=n {
                            cnorm[j - 1] += tscal * a[ix(i, j, lda)].abs();
                        }
                    }
                }
            }
        } else {
            // dlatrs.f:406-407: all entries infinite; DTRSV and return.
            dtrsv(uplo, trans, diag, n, a, lda, x, 1)?;
            return Ok(scale);
        }
    }
    // dlatrs.f:415-417
    let j = idamax(n, x, 1);
    let mut xmax = x[j - 1].abs();
    let mut xbnd = xmax;
    let mut grow;
    let (jfirst, jlast, jinc);
    if notran {
        if upper {
            jfirst = n;
            jlast = 1;
            jinc = -1_isize;
        } else {
            jfirst = 1;
            jlast = n;
            jinc = 1_isize;
        }
        let js = jseq(jfirst, jlast, jinc);
        if tscal != 1.0 {
            grow = 0.0;
        } else if nounit {
            // dlatrs.f:437-475
            grow = 1.0 / fmax(xbnd, smlnum);
            xbnd = grow;
            let mut exited = false;
            for &j in &js {
                if grow <= smlnum {
                    exited = true;
                    break;
                }
                let tjj = a[ix(j, j, lda)].abs();
                xbnd = fmin(xbnd, fmin(1.0, tjj) * grow);
                if tjj + cnorm[j - 1] >= smlnum {
                    grow *= tjj / (tjj + cnorm[j - 1]);
                } else {
                    grow = 0.0;
                }
            }
            if !exited {
                grow = xbnd;
            }
        } else {
            // dlatrs.f:476-488
            grow = fmin(1.0, 1.0 / fmax(xbnd, smlnum));
            for &j in &js {
                if grow <= smlnum {
                    break;
                }
                grow *= 1.0 / (1.0 + cnorm[j - 1]);
            }
        }
    } else {
        if upper {
            jfirst = 1;
            jlast = n;
            jinc = 1_isize;
        } else {
            jfirst = n;
            jlast = 1;
            jinc = -1_isize;
        }
        let js = jseq(jfirst, jlast, jinc);
        if tscal != 1.0 {
            grow = 0.0;
        } else if nounit {
            // dlatrs.f:510-543
            grow = 1.0 / fmax(xbnd, smlnum);
            xbnd = grow;
            let mut exited = false;
            for &j in &js {
                if grow <= smlnum {
                    exited = true;
                    break;
                }
                let xj = 1.0 + cnorm[j - 1];
                grow = fmin(grow, xbnd / xj);
                let tjj = a[ix(j, j, lda)].abs();
                if xj > tjj {
                    xbnd *= tjj / xj;
                }
            }
            if !exited {
                grow = fmin(grow, xbnd);
            }
        } else {
            // dlatrs.f:544-557
            grow = fmin(1.0, 1.0 / fmax(xbnd, smlnum));
            for &j in &js {
                if grow <= smlnum {
                    break;
                }
                let xj = 1.0 + cnorm[j - 1];
                grow /= xj;
            }
        }
    }

    if grow * tscal > smlnum {
        // dlatrs.f:561-566
        dtrsv(uplo, trans, diag, n, a, lda, x, 1)?;
    } else {
        // dlatrs.f:567-833: Level 1 BLAS solve, scaling intermediate results.
        if xmax > bignum {
            scale = bignum / xmax;
            dscal(n, scale, x, 1);
            xmax = bignum;
        }
        let js = jseq(jfirst, jlast, jinc);
        if notran {
            for &j in &js {
                let mut xj = x[j - 1].abs();
                if nounit || tscal != 1.0 {
                    let tjjs = if nounit {
                        a[ix(j, j, lda)] * tscal
                    } else {
                        tscal
                    };
                    let tjj = tjjs.abs();
                    if tjj > smlnum {
                        if tjj < 1.0 && xj > tjj * bignum {
                            let rec = 1.0 / xj;
                            dscal(n, rec, x, 1);
                            scale *= rec;
                            xmax *= rec;
                        }
                        x[j - 1] /= tjjs;
                        xj = x[j - 1].abs();
                    } else if tjj > 0.0 {
                        if xj > tjj * bignum {
                            let mut rec = (tjj * bignum) / xj;
                            if cnorm[j - 1] > 1.0 {
                                rec /= cnorm[j - 1];
                            }
                            dscal(n, rec, x, 1);
                            scale *= rec;
                            xmax *= rec;
                        }
                        x[j - 1] /= tjjs;
                        xj = x[j - 1].abs();
                    } else {
                        for xi in x.iter_mut().take(n) {
                            *xi = 0.0;
                        }
                        x[j - 1] = 1.0;
                        xj = 1.0;
                        scale = 0.0;
                        xmax = 0.0;
                    }
                }
                if xj > 1.0 {
                    let mut rec = 1.0 / xj;
                    if cnorm[j - 1] > (bignum - xmax) * rec {
                        rec *= 0.5;
                        dscal(n, rec, x, 1);
                        scale *= rec;
                    }
                } else if xj * cnorm[j - 1] > (bignum - xmax) {
                    dscal(n, 0.5, x, 1);
                    scale *= 0.5;
                }
                if upper {
                    if j > 1 {
                        let alpha = -x[j - 1] * tscal;
                        let (head, _) = x.split_at_mut(j - 1);
                        daxpy(j - 1, alpha, &a[ix(1, j, lda)..], 1, head, 1);
                        let i = idamax(j - 1, x, 1);
                        xmax = x[i - 1].abs();
                    }
                } else if j < n {
                    let alpha = -x[j - 1] * tscal;
                    let (_, tail) = x.split_at_mut(j);
                    daxpy(n - j, alpha, &a[ix(j + 1, j, lda)..], 1, tail, 1);
                    let i = j + idamax(n - j, &x[j..], 1);
                    xmax = x[i - 1].abs();
                }
            }
        } else {
            for &j in &js {
                let mut xj = x[j - 1].abs();
                let mut uscal = tscal;
                let mut rec = 1.0 / fmax(xmax, 1.0);
                let mut tjjs = tscal;
                if cnorm[j - 1] > (bignum - xj) * rec {
                    rec *= 0.5;
                    tjjs = if nounit {
                        a[ix(j, j, lda)] * tscal
                    } else {
                        tscal
                    };
                    let tjj = tjjs.abs();
                    if tjj > 1.0 {
                        rec = fmin(1.0, rec * tjj);
                        uscal /= tjjs;
                    }
                    if rec < 1.0 {
                        dscal(n, rec, x, 1);
                        scale *= rec;
                        xmax *= rec;
                    }
                }
                let mut sumj = 0.0_f64;
                if uscal == 1.0 {
                    if upper {
                        sumj = ddot(j - 1, &a[ix(1, j, lda)..], 1, x, 1);
                    } else if j < n {
                        sumj =
                            ddot(n - j, &a[ix(j + 1, j, lda)..], 1, &x[j..], 1);
                    }
                } else if upper {
                    for i in 1..j {
                        sumj += (a[ix(i, j, lda)] * uscal) * x[i - 1];
                    }
                } else if j < n {
                    for i in (j + 1)..=n {
                        sumj += (a[ix(i, j, lda)] * uscal) * x[i - 1];
                    }
                }
                if uscal == tscal {
                    x[j - 1] -= sumj;
                    xj = x[j - 1].abs();
                    if nounit || tscal != 1.0 {
                        let tjjs = if nounit {
                            a[ix(j, j, lda)] * tscal
                        } else {
                            tscal
                        };
                        let tjj = tjjs.abs();
                        if tjj > smlnum {
                            if tjj < 1.0 && xj > tjj * bignum {
                                let rec = 1.0 / xj;
                                dscal(n, rec, x, 1);
                                scale *= rec;
                                xmax *= rec;
                            }
                            x[j - 1] /= tjjs;
                        } else if tjj > 0.0 {
                            if xj > tjj * bignum {
                                let rec = (tjj * bignum) / xj;
                                dscal(n, rec, x, 1);
                                scale *= rec;
                                xmax *= rec;
                            }
                            x[j - 1] /= tjjs;
                        } else {
                            for xi in x.iter_mut().take(n) {
                                *xi = 0.0;
                            }
                            x[j - 1] = 1.0;
                            scale = 0.0;
                            xmax = 0.0;
                        }
                    }
                } else {
                    // dlatrs.f:828: TJJS from the rescaling test above.
                    x[j - 1] = x[j - 1] / tjjs - sumj;
                }
                xmax = fmax(xmax, x[j - 1].abs());
            }
        }
        scale /= tscal;
    }
    // dlatrs.f:838-840
    if tscal != 1.0 {
        dscal(n, 1.0 / tscal, cnorm, 1);
    }
    Ok(scale)
}

/// `DLADIV2` (`SRC/dladiv.f:215-251`).
#[allow(clippy::many_single_char_names)]
fn dladiv2(a: f64, b: f64, c: f64, d: f64, r: f64, t: f64) -> f64 {
    if r != 0.0 {
        let br = b * r;
        if br != 0.0 {
            (a + br) * t
        } else {
            a * t + (b * t) * r
        }
    } else {
        (a + d * (b / c)) * t
    }
}

/// `DLADIV1` (`SRC/dladiv.f:176-211`). Returns `(p, q)`.
#[allow(clippy::many_single_char_names)]
fn dladiv1(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    let r = d / c;
    let t = 1.0 / (c + d * r);
    let p = dladiv2(a, b, c, d, r, t);
    let q = dladiv2(b, -a, c, d, r, t);
    (p, q)
}

/// `DLADIV` (`SRC/dladiv.f:91-171`): robust `(a + i b)/(c + i d)`
/// (Baudin and Smith 2012). Returns `(p, q)`.
#[must_use]
#[allow(clippy::many_single_char_names)]
pub fn dladiv(a: f64, b: f64, c: f64, d: f64) -> (f64, f64) {
    const BS: f64 = 2.0;
    const HALF: f64 = 0.5;
    const TWO: f64 = 2.0;
    let mut aa = a;
    let mut bb = b;
    let mut cc = c;
    let mut dd = d;
    let ab = fmax(a.abs(), b.abs());
    let cd = fmax(c.abs(), d.abs());
    let mut s = 1.0_f64;
    let ov = dlamch::RMAX;
    let un = dlamch::SFMIN;
    let eps = dlamch::EPS;
    let be = BS / (eps * eps);
    // dladiv.f:138-157
    if ab >= HALF * ov {
        aa *= HALF;
        bb *= HALF;
        s *= TWO;
    }
    if cd >= HALF * ov {
        cc *= HALF;
        dd *= HALF;
        s *= HALF;
    }
    if ab <= un * BS / eps {
        aa *= be;
        bb *= be;
        s /= be;
    }
    if cd <= un * BS / eps {
        cc *= be;
        dd *= be;
        s *= be;
    }
    // dladiv.f:158-165
    let (p, mut q);
    if d.abs() <= c.abs() {
        (p, q) = dladiv1(aa, bb, cc, dd);
    } else {
        (p, q) = dladiv1(bb, aa, dd, cc);
        q = -q;
    }
    (p * s, q * s)
}
