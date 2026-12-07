//! `interp_2d/private/renka790_db.f` and `renka790_sg.f` (Renka, ACM
//! algorithm 790): `do_CSHEP2`, `do_CS2VAL`, `do_CS2GRD`, `CS2HES`,
//! `GETNP2`, `GIVENS`, `ROTATE`, `SETUP2`, `STORE2`.
//!
//! `LCELL(NR,NR)` is `lcell[(i-1) + nr*(j-1)]`, `A(9,N)` is
//! `a[(i-1) + 9*(k-1)]`, `B(10,10)` is `b[(i-1) + 10*(j-1)]`. Cell and
//! neighbour indices stored in `LCELL` and `LNEXT` are 1-based, as upstream.

use super::Real;

/// `LMX` (`renka790_db.f:46`).
const LMX: i32 = 40;

/// `1.1`, a default-real literal: widened to `double precision` in the `_db`
/// file, so it is the `f32` value of 1.1 in both kinds.
fn c11<T: Real>() -> T {
    T::c(f64::from(1.1_f32))
}

/// `INT(x)`: truncation toward zero.
#[allow(clippy::cast_possible_truncation)]
fn int_of<T: Real>(x: T) -> i32 {
    x.to_f64() as i32
}

/// `MIN` of nine values, left to right.
fn min9<T: Real>(v: [T; 9]) -> T {
    let mut m = v[0];
    for &x in &v[1..] {
        m = T::min2(m, x);
    }
    m
}

/// `do_CSHEP2` (`renka790_db.f:1-470`): modified Shepard interpolant.
/// Returns `ier`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity,
    clippy::items_after_statements
)]
pub fn do_cshep2<T: Real>(
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nc: i32,
    nw: i32,
    nr: usize,
    lcell: &mut [i32],
    lnext: &mut [i32],
    xmin: &mut T,
    ymin: &mut T,
    dx: &mut T,
    dy: &mut T,
    rmax: &mut T,
    rw: &mut [T],
    a: &mut [T],
) -> i32 {
    let rtol = T::c(1.0e-5);
    // db: DTOL/1.D-5/; sg: DTOL/.01/ (default real).
    let dtol = if T::IS_SINGLE {
        T::c(f64::from(0.01_f32))
    } else {
        T::c(1.0e-5)
    };
    let nn = n as i32;
    let nnr = nr as i32;
    let ncwmax = nc.max(nw);
    let lmax = LMX.min(nn - 1);
    if nc < 9 || nw < 1 || ncwmax > lmax || nnr < 1 {
        return 1;
    }
    let (mut xmn, mut ymn, mut ddx, mut ddy) =
        (T::zero(), T::zero(), T::zero(), T::zero());
    let ierr = store2(
        n, x, y, nr, lcell, lnext, &mut xmn, &mut ymn, &mut ddx, &mut ddy,
    );
    if ierr != 0 {
        *xmin = xmn;
        *ymin = ymn;
        *dx = ddx;
        *dy = ddy;
        return 3;
    }
    let zero = T::zero();
    let mut rsmx = T::c(0.0);
    let mut b = [zero; 100];
    let bi = |i: usize, j: usize| (i - 1) + 10 * (j - 1);
    let mut npts = [0_i32; LMX as usize];
    let mut neq = 0_i32;
    let mut sfs = zero;
    let mut rc;
    let mut rs;
    let mut rws;
    let mut lnp;
    for k in 1..=nn {
        let ku = k as usize;
        let xk = x[ku - 1];
        let yk = y[ku - 1];
        let fk = f[ku - 1];
        lnext[ku - 1] = -lnext[ku - 1];
        rs = T::c(0.0);
        let mut sum = T::c(0.0);
        rws = T::c(0.0);
        rc = T::c(0.0);
        lnp = 0_i32;
        // labels 1, 2 and 3
        loop {
            sum = sum + rs;
            if lnp == lmax {
                // label 2
                if rws == T::c(0.0) {
                    rws = c11::<T>() * rs;
                }
                if rc == T::c(0.0) {
                    neq = lmax;
                    rc = (c11::<T>() * rs).sqrt();
                    sfs = T::int(neq) / sum;
                }
                break;
            }
            lnp += 1;
            let rsold = rs;
            let mut np = 0_i32;
            getnp2(
                xk, yk, x, y, nr, lcell, lnext, xmn, ymn, ddx, ddy, &mut np,
                &mut rs,
            );
            if rs == T::c(0.0) {
                return 2;
            }
            npts[lnp as usize - 1] = np;
            if (rs - rsold) / rs < rtol {
                continue;
            }
            if rws == T::c(0.0) && lnp > nw {
                rws = rs;
            }
            if rc == T::c(0.0) && lnp > nc {
                neq = lnp - 1;
                rc = rs.sqrt();
                sfs = T::int(neq) / sum;
            }
            if lnp > ncwmax {
                break;
            }
        }
        // label 3
        rw[ku - 1] = rws.sqrt();
        if rws > rsmx {
            rsmx = rws;
        }
        let sf = sfs.sqrt();
        let sfc = sf * sfs;

        #[derive(Clone, Copy, PartialEq)]
        enum St {
            L4,
            L6,
            L7,
            L11,
        }
        let mut i = 0_i32;
        let mut st = St::L4;
        loop {
            match st {
                St::L4 => {
                    i += 1;
                    let np = npts[i as usize - 1] as usize;
                    let irow = (i as usize).min(10);
                    let mut row = [zero; 10];
                    setup2(
                        xk,
                        yk,
                        fk,
                        x[np - 1],
                        y[np - 1],
                        f[np - 1],
                        sf,
                        sfs,
                        sfc,
                        rc,
                        &mut row,
                    );
                    for (r, v) in row.iter().enumerate() {
                        b[bi(r + 1, irow)] = *v;
                    }
                    if i == 1 {
                        continue;
                    }
                    for j in 1..irow {
                        let (mut aa, mut bb) = (b[bi(j, j)], b[bi(j, irow)]);
                        let (mut c, mut s) = (zero, zero);
                        givens(&mut aa, &mut bb, &mut c, &mut s);
                        b[bi(j, j)] = aa;
                        b[bi(j, irow)] = bb;
                        for r in j + 1..=10 {
                            let (xi, yi) = (b[bi(r, j)], b[bi(r, irow)]);
                            b[bi(r, j)] = c * xi + s * yi;
                            b[bi(r, irow)] = -(s * xi) + c * yi;
                        }
                    }
                    if i < neq {
                        continue;
                    }
                    let dmin = min9([
                        b[bi(1, 1)].abs(),
                        b[bi(2, 2)].abs(),
                        b[bi(3, 3)].abs(),
                        b[bi(4, 4)].abs(),
                        b[bi(5, 5)].abs(),
                        b[bi(6, 6)].abs(),
                        b[bi(7, 7)].abs(),
                        b[bi(8, 8)].abs(),
                        b[bi(9, 9)].abs(),
                    ]);
                    st = if dmin * rc >= dtol {
                        St::L11
                    } else if neq == lmax {
                        St::L7
                    } else {
                        St::L6
                    };
                }
                St::L6 => {
                    let rsold = rs;
                    neq += 1;
                    if neq == lmax {
                        rc = (c11::<T>() * rs).sqrt();
                        st = St::L4;
                        continue;
                    }
                    if neq < lnp {
                        let np = npts[neq as usize] as usize;
                        let (ex, ey) = (x[np - 1] - xk, y[np - 1] - yk);
                        rs = ex * ex + ey * ey;
                        if (rs - rsold) / rs < rtol {
                            continue;
                        }
                        rc = rs.sqrt();
                        st = St::L4;
                        continue;
                    }
                    lnp += 1;
                    let mut np = 0_i32;
                    getnp2(
                        xk, yk, x, y, nr, lcell, lnext, xmn, ymn, ddx, ddy,
                        &mut np, &mut rs,
                    );
                    if np == 0 {
                        return 2;
                    }
                    npts[lnp as usize - 1] = np;
                    if (rs - rsold) / rs < rtol {
                        continue;
                    }
                    rc = rs.sqrt();
                    st = St::L4;
                }
                St::L7 => {
                    let stf = T::int(1) / rc;
                    for ii in 1..=4_usize {
                        b[bi(ii, 10)] = stf;
                        for j in ii + 1..=10 {
                            b[bi(j, 10)] = T::c(0.0);
                        }
                        for j in ii..=9 {
                            let (mut aa, mut bb) = (b[bi(j, j)], b[bi(j, 10)]);
                            let (mut c, mut s) = (zero, zero);
                            givens(&mut aa, &mut bb, &mut c, &mut s);
                            b[bi(j, j)] = aa;
                            b[bi(j, 10)] = bb;
                            for r in j + 1..=10 {
                                let (xi, yi) = (b[bi(r, j)], b[bi(r, 10)]);
                                b[bi(r, j)] = c * xi + s * yi;
                                b[bi(r, 10)] = -(s * xi) + c * yi;
                            }
                        }
                    }
                    let dmin = min9_5([
                        b[bi(5, 5)].abs(),
                        b[bi(6, 6)].abs(),
                        b[bi(7, 7)].abs(),
                        b[bi(8, 8)].abs(),
                        b[bi(9, 9)].abs(),
                    ]);
                    if dmin * rc < dtol {
                        *xmin = xmn;
                        *ymin = ymn;
                        *dx = ddx;
                        *dy = ddy;
                        return 3;
                    }
                    st = St::L11;
                }
                St::L11 => break,
            }
        }
        // label 11
        for ii in (1..=9_usize).rev() {
            let mut t = T::c(0.0);
            if ii != 9 {
                for j in ii + 1..=9 {
                    t = t + b[bi(j, ii)] * a[(j - 1) + 9 * (ku - 1)];
                }
            }
            a[(ii - 1) + 9 * (ku - 1)] = (b[bi(10, ii)] - t) / b[bi(ii, ii)];
        }
        for ii in 0..4 {
            a[ii + 9 * (ku - 1)] = a[ii + 9 * (ku - 1)] * sfc;
        }
        a[4 + 9 * (ku - 1)] = a[4 + 9 * (ku - 1)] * sfs;
        a[5 + 9 * (ku - 1)] = a[5 + 9 * (ku - 1)] * sfs;
        a[6 + 9 * (ku - 1)] = a[6 + 9 * (ku - 1)] * sfs;
        a[7 + 9 * (ku - 1)] = a[7 + 9 * (ku - 1)] * sf;
        a[8 + 9 * (ku - 1)] = a[8 + 9 * (ku - 1)] * sf;
        lnext[ku - 1] = -lnext[ku - 1];
        for ii in 1..=lnp {
            let np = npts[ii as usize - 1] as usize;
            lnext[np - 1] = -lnext[np - 1];
        }
    }
    *xmin = xmn;
    *ymin = ymn;
    *dx = ddx;
    *dy = ddy;
    *rmax = rsmx.sqrt();
    0
}

/// `MIN` of five values, left to right.
fn min9_5<T: Real>(v: [T; 5]) -> T {
    let mut m = v[0];
    for &x in &v[1..] {
        m = T::min2(m, x);
    }
    m
}

/// Common prologue of `CS2VAL`, `CS2GRD` and `CS2HES`: the cell window.
#[allow(clippy::too_many_arguments)]
fn window<T: Real>(
    xp: T,
    yp: T,
    nr: usize,
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    rmax: T,
) -> (i32, i32, i32, i32) {
    let nr = nr as i32;
    let mut imin = int_of((xp - xmin - rmax) / dx) + 1;
    let mut imax = int_of((xp - xmin + rmax) / dx) + 1;
    if imin < 1 {
        imin = 1;
    }
    if imax > nr {
        imax = nr;
    }
    let mut jmin = int_of((yp - ymin - rmax) / dy) + 1;
    let mut jmax = int_of((yp - ymin + rmax) / dy) + 1;
    if jmin < 1 {
        jmin = 1;
    }
    if jmax > nr {
        jmax = nr;
    }
    (imin, imax, jmin, jmax)
}

/// `do_CS2VAL` (`renka790_db.f:458-637`): the interpolated value; `ier` is
/// the second element.
#[allow(clippy::too_many_arguments, clippy::many_single_char_names)]
pub fn do_cs2val<T: Real>(
    px: T,
    py: T,
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nr: usize,
    lcell: &[i32],
    lnext: &[i32],
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    rmax: T,
    rw: &[T],
    a: &[T],
) -> (T, i32) {
    let zero = T::c(0.0);
    let (xp, yp) = (px, py);
    if n < 10 || nr < 1 || dx <= zero || dy <= zero || rmax < zero {
        return (zero, -1);
    }
    let (imin, imax, jmin, jmax) = window(xp, yp, nr, xmin, ymin, dx, dy, rmax);
    if imin > imax || jmin > jmax {
        return (zero, 0);
    }
    let one = T::int(1);
    let ak = |i: usize, k: usize| a[(i - 1) + 9 * (k - 1)];
    let mut sw = zero;
    let mut swc = zero;
    for j in jmin..=jmax {
        for i in imin..=imax {
            let mut k =
                lcell[(i as usize - 1) + nr * (j as usize - 1)] as usize;
            if k == 0 {
                continue;
            }
            loop {
                let delx = xp - x[k - 1];
                let dely = yp - y[k - 1];
                let d = (delx * delx + dely * dely).sqrt();
                let r = rw[k - 1];
                let skip = d >= r;
                if !skip {
                    if d == zero {
                        return (f[k - 1], 0);
                    }
                    let t = one / d - one / r;
                    let w = t * t * t;
                    sw = sw + w;
                    swc = swc
                        + w * ((((ak(1, k) * delx
                            + ak(2, k) * dely
                            + ak(5, k))
                            * delx
                            + (ak(3, k) * dely + ak(6, k)) * dely
                            + ak(8, k))
                            * delx
                            + ((ak(4, k) * dely + ak(7, k)) * dely
                                + ak(9, k))
                                * dely)
                            + f[k - 1]);
                }
                let kp = k;
                k = lnext[kp - 1] as usize;
                if k == kp {
                    break;
                }
            }
        }
    }
    if sw == zero {
        return (zero, 0);
    }
    (swc / sw, 0)
}

/// `do_CS2GRD` (`renka790_db.f:639-878`): value and gradient. Returns `ier`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]
pub fn do_cs2grd<T: Real>(
    px: T,
    py: T,
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nr: usize,
    lcell: &[i32],
    lnext: &[i32],
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    rmax: T,
    rw: &[T],
    a: &[T],
    c: &mut T,
    cx: &mut T,
    cy: &mut T,
) -> i32 {
    let zero = T::c(0.0);
    let (xp, yp) = (px, py);
    if n < 10 || nr < 1 || dx <= zero || dy <= zero || rmax < zero {
        return 1;
    }
    let (imin, imax, jmin, jmax) = window(xp, yp, nr, xmin, ymin, dx, dy, rmax);
    let zeros = |c: &mut T, cx: &mut T, cy: &mut T| {
        *c = T::c(0.0);
        *cx = T::c(0.0);
        *cy = T::c(0.0);
    };
    if imin > imax || jmin > jmax {
        zeros(c, cx, cy);
        return 2;
    }
    let (one, two, three) = (T::int(1), T::c(2.0), T::c(3.0));
    let ak = |i: usize, k: usize| a[(i - 1) + 9 * (k - 1)];
    let (mut sw, mut swx, mut swy) = (zero, zero, zero);
    let (mut swc, mut swcx, mut swcy) = (zero, zero, zero);
    for j in jmin..=jmax {
        for i in imin..=imax {
            let mut k =
                lcell[(i as usize - 1) + nr * (j as usize - 1)] as usize;
            if k == 0 {
                continue;
            }
            loop {
                let delx = xp - x[k - 1];
                let dely = yp - y[k - 1];
                let d = (delx * delx + dely * dely).sqrt();
                let r = rw[k - 1];
                let skip = d >= r;
                if !skip {
                    if d == zero {
                        *c = f[k - 1];
                        *cx = ak(8, k);
                        *cy = ak(9, k);
                        return 0;
                    }
                    let mut t = one / d - one / r;
                    let w = t * t * t;
                    t = T::c(-3.0) * t * t / (d * d * d);
                    let wx = delx * t;
                    let wy = dely * t;
                    t = ak(2, k) * delx + ak(3, k) * dely + ak(6, k);
                    let cky = (three * ak(4, k) * dely
                        + ak(3, k) * delx
                        + two * ak(7, k))
                        * dely
                        + t * delx
                        + ak(9, k);
                    t = t * dely + ak(8, k);
                    let ckx = (three * ak(1, k) * delx
                        + ak(2, k) * dely
                        + two * ak(5, k))
                        * delx
                        + t;
                    let ck = ((ak(1, k) * delx + ak(5, k)) * delx + t) * delx
                        + ((ak(4, k) * dely + ak(7, k)) * dely + ak(9, k))
                            * dely
                        + f[k - 1];
                    sw = sw + w;
                    swx = swx + wx;
                    swy = swy + wy;
                    swc = swc + w * ck;
                    swcx = swcx + wx * ck + w * ckx;
                    swcy = swcy + wy * ck + w * cky;
                }
                let kp = k;
                k = lnext[kp - 1] as usize;
                if k == kp {
                    break;
                }
            }
        }
    }
    if sw == zero {
        zeros(c, cx, cy);
        return 2;
    }
    *c = swc / sw;
    let sws = sw * sw;
    *cx = (swcx * sw - swc * swx) / sws;
    *cy = (swcy * sw - swc * swy) / sws;
    0
}

/// `CS2HES` (`renka790_db.f:879-1169`): value, gradient and Hessian.
/// Returns `ier`.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::many_single_char_names
)]
pub fn cs2hes<T: Real>(
    px: T,
    py: T,
    n: usize,
    x: &[T],
    y: &[T],
    f: &[T],
    nr: usize,
    lcell: &[i32],
    lnext: &[i32],
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    rmax: T,
    rw: &[T],
    a: &[T],
    out: &mut [T; 6],
) -> i32 {
    // out = [C, CX, CY, CXX, CXY, CYY]
    let zero = T::c(0.0);
    let (xp, yp) = (px, py);
    if n < 10 || nr < 1 || dx <= zero || dy <= zero || rmax < zero {
        return 1;
    }
    let (imin, imax, jmin, jmax) = window(xp, yp, nr, xmin, ymin, dx, dy, rmax);
    if imin > imax || jmin > jmax {
        *out = [T::c(0.0); 6];
        return 2;
    }
    let (one, two, three) = (T::int(1), T::c(2.0), T::c(3.0));
    let ak = |i: usize, k: usize| a[(i - 1) + 9 * (k - 1)];
    let (mut sw, mut swx, mut swy) = (zero, zero, zero);
    let (mut swxx, mut swxy, mut swyy) = (zero, zero, zero);
    let (mut swc, mut swcx, mut swcy) = (zero, zero, zero);
    let (mut swcxx, mut swcxy, mut swcyy) = (zero, zero, zero);
    for j in jmin..=jmax {
        for i in imin..=imax {
            let mut k =
                lcell[(i as usize - 1) + nr * (j as usize - 1)] as usize;
            if k == 0 {
                continue;
            }
            loop {
                let delx = xp - x[k - 1];
                let dely = yp - y[k - 1];
                let dxsq = delx * delx;
                let dysq = dely * dely;
                let d = (dxsq + dysq).sqrt();
                let r = rw[k - 1];
                let skip = d >= r;
                if !skip {
                    if d == zero {
                        *out = [
                            f[k - 1],
                            ak(8, k),
                            ak(9, k),
                            two * ak(5, k),
                            ak(6, k),
                            two * ak(7, k),
                        ];
                        return 0;
                    }
                    let mut t1 = one / d - one / r;
                    let w = t1 * t1 * t1;
                    let t2a = T::c(-3.0) * t1 * t1 / (d * d * d);
                    let wx = delx * t2a;
                    let wy = dely * t2a;
                    let d6 = d * d * d * d * d * d;
                    t1 = three * t1 * (two + three * d * t1) / d6;
                    let wxx = t1 * dxsq + t2a;
                    let wxy = t1 * delx * dely;
                    let wyy = t1 * dysq + t2a;
                    let t1 = ak(1, k) * delx + ak(2, k) * dely + ak(5, k);
                    let t2 = t1 + t1 + ak(1, k) * delx;
                    let t3 = ak(4, k) * dely + ak(3, k) * delx + ak(7, k);
                    let t4 = t3 + t3 + ak(4, k) * dely;
                    let ck = (t1 * delx + ak(6, k) * dely + ak(8, k)) * delx
                        + (t3 * dely + ak(9, k)) * dely
                        + f[k - 1];
                    let ckx = t2 * delx
                        + (ak(3, k) * dely + ak(6, k)) * dely
                        + ak(8, k);
                    let cky = t4 * dely
                        + (ak(2, k) * delx + ak(6, k)) * delx
                        + ak(9, k);
                    let ckxx = t2 + three * ak(1, k) * delx;
                    let ckxy =
                        two * (ak(2, k) * delx + ak(3, k) * dely) + ak(6, k);
                    let ckyy = t4 + three * ak(4, k) * dely;
                    sw = sw + w;
                    swx = swx + wx;
                    swy = swy + wy;
                    swxx = swxx + wxx;
                    swxy = swxy + wxy;
                    swyy = swyy + wyy;
                    swc = swc + w * ck;
                    swcx = swcx + wx * ck + w * ckx;
                    swcy = swcy + wy * ck + w * cky;
                    swcxx = swcxx + w * ckxx + two * wx * ckx + ck * wxx;
                    swcxy = swcxy + w * ckxy + wx * cky + wy * ckx + ck * wxy;
                    swcyy = swcyy + w * ckyy + two * wy * cky + ck * wyy;
                }
                let kp = k;
                k = lnext[kp - 1] as usize;
                if k == kp {
                    break;
                }
            }
        }
    }
    if sw == zero {
        *out = [T::c(0.0); 6];
        return 2;
    }
    out[0] = swc / sw;
    let sws = sw * sw;
    out[1] = (swcx * sw - swc * swx) / sws;
    out[2] = (swcy * sw - swc * swy) / sws;
    out[3] = (sw * (swcxx - two * swx * out[1]) - swc * swxx) / sws;
    out[4] = (sw * (swcxy - swy * out[1] - swx * out[2]) - swc * swxy) / sws;
    out[5] = (sw * (swcyy - two * swy * out[2]) - swc * swyy) / sws;
    0
}

/// `GETNP2` (`renka790_db.f:1170-1399`): the nearest unmarked point to
/// `(px, py)`; marks it by negating its `LNEXT` entry. `np = 0` if none.
#[allow(
    clippy::too_many_arguments,
    clippy::too_many_lines,
    clippy::cognitive_complexity
)]
pub fn getnp2<T: Real>(
    px: T,
    py: T,
    x: &[T],
    y: &[T],
    nr: usize,
    lcell: &[i32],
    lnext: &mut [i32],
    xmin: T,
    ymin: T,
    dx: T,
    dy: T,
    np: &mut i32,
    dsq: &mut T,
) {
    let zero = T::c(0.0);
    let (xp, yp) = (px, py);
    if nr < 1 || dx <= zero || dy <= zero {
        *np = 0;
        *dsq = T::c(0.0);
        return;
    }
    let nr_i = nr as i32;
    let mut first = true;
    let (mut imin, mut imax, mut jmin, mut jmax) = (1_i32, nr_i, 1_i32, nr_i);
    let delx = xp - xmin;
    let dely = yp - ymin;
    let mut i0 = int_of(delx / dx) + 1;
    if i0 < 1 {
        i0 = 1;
    }
    if i0 > nr_i {
        i0 = nr_i;
    }
    let mut j0 = int_of(dely / dy) + 1;
    if j0 < 1 {
        j0 = 1;
    }
    if j0 > nr_i {
        j0 = nr_i;
    }
    let (mut i1, mut i2, mut j1, mut j2) = (i0, i0, j0, j0);
    let mut lmin = 0_i32;
    let mut rsmin = T::zero();
    loop {
        // label 1: the J loop (label 6); `GOTO 7` leaves it.
        'jloop: for j in j1..=j2 {
            if j > jmax {
                break 'jloop;
            }
            if j < jmin {
                continue;
            }
            for i in i1..=i2 {
                if i > imax {
                    break; // GOTO 6
                }
                if i < imin {
                    continue;
                }
                if j != j1 && j != j2 && i != i1 && i != i2 {
                    continue;
                }
                let mut l = lcell[(i as usize - 1) + nr * (j as usize - 1)];
                if l == 0 {
                    continue;
                }
                loop {
                    // label 2
                    let ln = lnext[l as usize - 1];
                    if ln >= 0 {
                        let ex = x[l as usize - 1] - xp;
                        let ey = y[l as usize - 1] - yp;
                        let rsq = ex * ex + ey * ey;
                        if first {
                            lmin = l;
                            rsmin = rsq;
                            let r = rsmin.sqrt();
                            imin = int_of((delx - r) / dx) + 1;
                            if imin < 1 {
                                imin = 1;
                            }
                            imax = int_of((delx + r) / dx) + 1;
                            if imax > nr_i {
                                imax = nr_i;
                            }
                            jmin = int_of((dely - r) / dy) + 1;
                            if jmin < 1 {
                                jmin = 1;
                            }
                            jmax = int_of((dely + r) / dy) + 1;
                            if jmax > nr_i {
                                jmax = nr_i;
                            }
                            first = false;
                        } else if rsq < rsmin {
                            lmin = l;
                            rsmin = rsq;
                        }
                    }
                    // label 4
                    if ln.abs() == l {
                        break;
                    }
                    l = ln.abs();
                }
            }
        }
        // label 7
        if i1 <= imin && i2 >= imax && j1 <= jmin && j2 >= jmax {
            break;
        }
        i1 -= 1;
        i2 += 1;
        j1 -= 1;
        j2 += 1;
    }
    // label 8
    if first {
        *np = 0;
        *dsq = T::c(0.0);
        return;
    }
    *np = lmin;
    *dsq = rsmin;
    lnext[lmin as usize - 1] = -lnext[lmin as usize - 1];
}

/// `GIVENS` (`renka790_db.f:1401-1502`): Givens rotation. `a` and `b` are
/// overwritten.
pub fn givens<T: Real>(a: &mut T, b: &mut T, c: &mut T, s: &mut T) {
    let aa = *a;
    let bb = *b;
    let quarter = T::c(0.25);
    let zero = T::c(0.0);
    if aa.abs() > bb.abs() {
        let u = aa + aa;
        let v = bb / u;
        let r = (quarter + v * v).sqrt() * u;
        *c = aa / r;
        *s = v * (*c + *c);
        *b = *s;
        *a = r;
        return;
    }
    if bb == zero {
        *c = T::c(1.0);
        *s = T::c(0.0);
        return;
    }
    let u = bb + bb;
    let v = aa / u;
    *a = (quarter + v * v).sqrt() * u;
    *s = bb / *a;
    *c = v * (*s + *s);
    *b = T::c(1.0);
    if *c != zero {
        *b = T::c(1.0) / *c;
    }
}

/// `ROTATE` (`renka790_db.f:1504-1558`): applies the rotation to `n`-vectors.
pub fn rotate<T: Real>(n: usize, c: T, s: T, x: &mut [T], y: &mut [T]) {
    for i in 0..n {
        let xi = x[i];
        let yi = y[i];
        x[i] = c * xi + s * yi;
        y[i] = -(s * xi) + c * yi;
    }
}

/// `SETUP2` (`renka790_db.f:1559-1654`): one row of the least-squares system.
#[allow(clippy::too_many_arguments)]
pub fn setup2<T: Real>(
    xk: T,
    yk: T,
    zk: T,
    xi: T,
    yi: T,
    zi: T,
    s1: T,
    s2: T,
    s3: T,
    r: T,
    row: &mut [T; 10],
) {
    let zero = T::c(0.0);
    let dx = xi - xk;
    let dy = yi - yk;
    let dxsq = dx * dx;
    let dysq = dy * dy;
    let d = (dxsq + dysq).sqrt();
    if d <= zero || d >= r {
        for v in row.iter_mut() {
            *v = T::c(0.0);
        }
        return;
    }
    let w = (r - d) / r / d;
    let w1 = s1 * w;
    let w2 = s2 * w;
    let w3 = s3 * w;
    row[0] = dxsq * dx * w3;
    row[1] = dxsq * dy * w3;
    row[2] = dx * dysq * w3;
    row[3] = dysq * dy * w3;
    row[4] = dxsq * w2;
    row[5] = dx * dy * w2;
    row[6] = dysq * w2;
    row[7] = dx * w1;
    row[8] = dy * w1;
    row[9] = (zi - zk) * w;
}

/// `STORE2` (`renka790_db.f:1656-1827`): builds the cell structure. Returns
/// `ier`.
#[allow(clippy::too_many_arguments)]
pub fn store2<T: Real>(
    n: usize,
    x: &[T],
    y: &[T],
    nr: usize,
    lcell: &mut [i32],
    lnext: &mut [i32],
    xmin: &mut T,
    ymin: &mut T,
    dx: &mut T,
    dy: &mut T,
) -> i32 {
    if n < 2 || nr < 1 {
        return 1;
    }
    let mut xmn = x[0];
    let mut xmx = xmn;
    let mut ymn = y[0];
    let mut ymx = ymn;
    for k in 2..=n {
        if x[k - 1] < xmn {
            xmn = x[k - 1];
        }
        if x[k - 1] > xmx {
            xmx = x[k - 1];
        }
        if y[k - 1] < ymn {
            ymn = y[k - 1];
        }
        if y[k - 1] > ymx {
            ymx = y[k - 1];
        }
    }
    *xmin = xmn;
    *ymin = ymn;
    let nnr = nr as i32;
    let delx = (xmx - xmn) / T::int(nnr);
    let dely = (ymx - ymn) / T::int(nnr);
    *dx = delx;
    *dy = dely;
    let zero = T::c(0.0);
    if delx == zero || dely == zero {
        return 2;
    }
    for v in lcell.iter_mut().take(nr * nr) {
        *v = 0;
    }
    for k in (1..=n).rev() {
        let mut i = int_of((x[k - 1] - xmn) / delx) + 1;
        if i > nnr {
            i = nnr;
        }
        let mut j = int_of((y[k - 1] - ymn) / dely) + 1;
        if j > nnr {
            j = nnr;
        }
        let cell = (i as usize - 1) + nr * (j as usize - 1);
        let l = lcell[cell];
        lnext[k - 1] = l;
        if l == 0 {
            lnext[k - 1] = k as i32;
        }
        lcell[cell] = k as i32;
    }
    0
}
