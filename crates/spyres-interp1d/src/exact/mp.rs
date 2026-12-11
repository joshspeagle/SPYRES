//! `interp_1d_mp.f90` (and `interp_1d_mp_sg.f90` through [`Real`]): Huynh
//! (1993) monotonicity-preserving cubic coefficients.

use super::misc::{median_w, minmod1, minmod4_w, minmod_w};
use super::pm::{cubic_c3, cubic_c4, end_c3_c4, mk_pmlinear, mk_pmquad};
use super::{fx, report_same_x, Real, AVERAGE, MP_WORK_SIZE, QUARTIC};

/// `f(2,i)` of the `average` limiter and of the quartic start, at the
/// interior point `i` (`interp_1d_mp.f90:138-142`).
fn avg_slope<T: Real>(
    w: &[T],
    i: usize,
    spl: usize,
    spr: usize,
    s: usize,
    t: usize,
) -> T {
    let (sp_l, sp_r, s_i, t_i) =
        (w[spl + i - 1], w[spr + i - 1], w[s + i - 1], w[t + i - 1]);
    t_i.sign1()
        * T::min2(
            sp_l.add_strict(sp_r).abs() / T::int(2),
            T::max2(T::int(3) * s_i.abs(), T::c(1.5) * t_i.abs()),
        )
}

/// The limiter selection shared by `m3` and `m3_on_uniform_grid`
/// (`interp_1d_mp.f90:136-192`), from the point where `s` and `t` are known.
/// `e_mid_fill` computes the quartic `e_mid` and `f(2,i)` for `i = 3..nx-2`.
#[allow(clippy::too_many_arguments)]
fn limiter<T: Real>(
    which: i32,
    nx: usize,
    f1: &mut [T],
    w: &mut [T],
    seg: &Seg,
    quartic_interior: &dyn Fn(&mut [T], &mut [T]),
) {
    let (sp_l, sp_r, s, t, tmax, tmp1, tmp2) = (
        seg.sp_l, seg.sp_r, seg.s, seg.t, seg.tmax, seg.tmp1, seg.tmp2,
    );
    if which == AVERAGE {
        for i in 2..nx {
            f1[fx(2, i)] = avg_slope(w, i, sp_l, sp_r, s, t);
        }
    } else if which == QUARTIC {
        quartic_interior(f1, w);
        f1[fx(2, 2)] = avg_slope(w, 2, sp_l, sp_r, s, t);
        f1[fx(2, nx - 1)] = avg_slope(w, nx - 1, sp_l, sp_r, s, t);
        for i in 2..nx {
            w[tmp1 + i - 1] = f1[fx(2, i)];
            w[tmp2 + i - 1] = w[tmp1 + i - 1];
        }
        // call median(tmp1(2:nx-1), nx-2, tmp2(2:nx-1), spL(2:nx-1), spR(2:nx-1))
        median_w(w, nx - 2, tmp1 + 1, tmp2 + 1, sp_l + 1, sp_r + 1);
        for i in 2..nx {
            f1[fx(2, i)] = w[tmp1 + i - 1];
        }
        for i in 2..nx {
            let (s_i, t_i) = (w[s + i - 1], w[t + i - 1]);
            w[tmax + i - 1] = t_i.sign1()
                * T::max2(T::int(3) * s_i.abs(), T::c(1.5) * t_i.abs());
        }
        for i in 2..nx {
            w[tmp1 + i - 1] = f1[fx(2, i)];
        }
        // call minmod(tmp2(2:nx-1), nx-2, tmp1(2:nx-1), tmax(2:nx-1))
        minmod_w(w, nx - 2, tmp2 + 1, tmp1 + 1, tmax + 1);
        for i in 2..nx {
            f1[fx(2, i)] = w[tmp2 + i - 1];
        }
    } else {
        // super_bee
        for i in 2..nx {
            let (l, r, s_i, t_i) =
                (w[sp_l + i - 1], w[sp_r + i - 1], w[s + i - 1], w[t + i - 1]);
            f1[fx(2, i)] = t_i.sign1()
                * T::min2(
                    T::max2(l.abs(), r.abs()),
                    T::max2(T::int(3) * s_i.abs(), T::c(1.5) * t_i.abs()),
                );
        }
    }
}

/// 0-based starts of the `nx`-long sections of `work1`.
struct Seg {
    h: usize,
    s_mid: usize,
    s: usize,
    d: usize,
    d_mid: usize,
    e_mid: usize,
    hd_mid: usize,
    sp_l: usize,
    sp_r: usize,
    t: usize,
    tmax: usize,
    tmp1: usize,
    tmp2: usize,
}

/// `m3(x, nx, f1, which, slope_only, nwork, work1, str, ierr)`
/// (`interp_1d_mp.f90:31-211`). Returns `ierr`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m3<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    which: i32,
    slope_only: bool,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    if nx < 2 {
        return 0;
    }
    if nx == 2 {
        return mk_pmlinear(x, f1, slope_only, nwork, work1, str);
    }
    if nx == 3 {
        return mk_pmquad(x, f1, slope_only, nwork, work1, str);
    }
    if nwork < MP_WORK_SIZE {
        return -1;
    }
    // h, s_mid, s, d, d_mid, e_mid, hd_mid, spL, spR, t, tmax, tmp, tmp1, tmp2
    let seg = Seg {
        h: 0,
        s_mid: nx,
        s: 2 * nx,
        d: 3 * nx,
        d_mid: 4 * nx,
        e_mid: 5 * nx,
        hd_mid: 6 * nx,
        sp_l: 7 * nx,
        sp_r: 8 * nx,
        t: 9 * nx,
        tmax: 10 * nx,
        tmp1: 12 * nx,
        tmp2: 13 * nx,
    };
    let w = work1;
    let xi = |i: usize| x[i - 1];
    for i in 1..nx {
        w[seg.h + i - 1] = xi(i + 1).sub_strict(xi(i));
    }
    for i in 1..nx {
        if w[seg.h + i - 1] == T::int(0) {
            report_same_x(i, i + 1, str);
            return -1;
        }
    }
    for i in 1..nx {
        w[seg.s_mid + i - 1] = f1[fx(1, i + 1)]
            .sub_strict(f1[fx(1, i)])
            .div_strict(w[seg.h + i - 1]); // eqn 2.1
    }
    for i in 2..nx {
        w[seg.d + i - 1] = w[seg.s_mid + i - 1]
            .sub_strict(w[seg.s_mid + i - 2])
            .div_strict(xi(i + 1).sub_strict(xi(i - 1))); // eqn 3.1
    }
    w[seg.d] = w[seg.d + 1];
    w[seg.d + nx - 1] = w[seg.d + nx - 2];
    for i in 1..nx {
        w[seg.tmp1 + i - 1] =
            (T::int(4) * w[seg.d + i]).sub_strict(w[seg.d + i - 1]);
        w[seg.tmp2 + i - 1] =
            (T::int(4) * w[seg.d + i - 1]).sub_strict(w[seg.d + i]);
    }
    minmod4_w(w, nx - 1, seg.d_mid, seg.d + 1, seg.d, seg.tmp1, seg.tmp2);
    for i in 1..nx {
        w[seg.hd_mid + i - 1] =
            w[seg.h + i - 1].mul_strict(w[seg.d_mid + i - 1]);
    }
    for i in 1..nx {
        w[seg.sp_l + i] =
            w[seg.s_mid + i - 1].add_strict(w[seg.hd_mid + i - 1]);
    }
    for i in 1..nx {
        w[seg.sp_r + i - 1] =
            w[seg.s_mid + i - 1].sub_strict(w[seg.hd_mid + i - 1]);
    }
    minmod_w(w, nx - 2, seg.s + 1, seg.s_mid, seg.s_mid + 1); // eqn (2.8)
    minmod_w(w, nx - 2, seg.t + 1, seg.sp_l + 1, seg.sp_r + 1);
    let (h, e_mid, d, s_mid) = (seg.h, seg.e_mid, seg.d, seg.s_mid);
    limiter(which, nx, f1, w, &seg, &|f1: &mut [T], w: &mut [T]| {
        for i in 2..=nx - 2 {
            w[e_mid + i - 1] = w[d + i]
                .sub_strict(w[d + i - 1])
                .div_strict(xi(i + 2).sub_strict(xi(i - 1))); // eqn 4.1
        }
        for i in 3..=nx - 2 {
            // Operand order of the scalar loop at `interp_1d_mp.o:0x47e0-
            // 0x4836`: each `x` difference is the destination of its
            // product with `e_mid`, and `h(i-1)`, `d(i)` and `h(i)` are the
            // sources of the operations that apply them (#1606).
            let quart = xi(i + 2)
                .sub_strict(xi(i))
                .mul_strict(w[e_mid + i - 2])
                .add_strict(
                    xi(i).sub_strict(xi(i - 2)).mul_strict(w[e_mid + i - 1]),
                );
            let corr = quart
                .mul_strict(w[h + i - 2])
                .div_strict(xi(i + 2).sub_strict(xi(i - 2)))
                .add_strict(w[d + i - 1])
                .mul_strict(w[h + i - 1]);
            f1[fx(2, i)] = w[s_mid + i - 1].sub_strict(corr);
        }
    });
    // stabilize the ends
    f1[fx(2, 1)] = minmod1(w[s_mid], w[s_mid + 1]);
    f1[fx(2, nx)] = minmod1(w[s_mid + nx - 3], w[s_mid + nx - 2]);
    if slope_only {
        return 0;
    }
    for i in 1..nx {
        let hi = w[h + i - 1];
        let sm = w[s_mid + i - 1];
        f1[fx(3, i)] = cubic_c3(sm, f1[fx(2, i)], f1[fx(2, i + 1)], hi);
        f1[fx(4, i)] =
            cubic_c4(sm, f1[fx(2, i)], f1[fx(2, i + 1)], hi.mul_strict(hi));
    }
    let hl = w[h + nx - 2];
    let (c3, c4) = end_c3_c4(f1, nx, hl, false);
    f1[fx(3, nx)] = c3.div_strict(hl.mul_strict(hl));
    f1[fx(4, nx)] = c4.div_strict(hl.mul_strict(hl).mul_strict(hl));
    0
}

/// `m3_on_uniform_grid(dx, nx, f1, which, slope_only, nwork, work1, str,
/// ierr)` (`interp_1d_mp.f90:214-385`). Returns `ierr`.
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn m3_on_uniform_grid<T: Real>(
    dx: T,
    nx: usize,
    f1: &mut [T],
    which: i32,
    slope_only: bool,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    if nx < 2 {
        return 0;
    }
    if nx == 2 {
        let x = [T::int(0), dx];
        return mk_pmlinear(&x, f1, slope_only, nwork, work1, str);
    }
    if nx == 3 {
        let x = [T::int(0), dx, T::int(2) * dx];
        return mk_pmquad(&x, f1, slope_only, nwork, work1, str);
    }
    if dx == T::int(0) {
        return -1;
    }
    if nwork < MP_WORK_SIZE {
        return -1;
    }
    // s_mid, s, d, d_mid, e_mid, spL, spR, t, tmax, tmp, tmp1, tmp2
    let seg = Seg {
        h: 0,
        s_mid: 0,
        s: nx,
        d: 2 * nx,
        d_mid: 3 * nx,
        e_mid: 4 * nx,
        hd_mid: 0,
        sp_l: 5 * nx,
        sp_r: 6 * nx,
        t: 7 * nx,
        tmax: 8 * nx,
        tmp1: 10 * nx,
        tmp2: 11 * nx,
    };
    let w = work1;
    for i in 1..nx {
        w[seg.s_mid + i - 1] =
            f1[fx(1, i + 1)].sub_strict(f1[fx(1, i)]).div_strict(dx); // eqn 2.1
    }
    for i in 2..nx {
        w[seg.d + i - 1] = w[seg.s_mid + i - 1]
            .sub_strict(w[seg.s_mid + i - 2])
            .div_strict(T::int(2) * dx); // eqn 3.1
    }
    w[seg.d] = w[seg.d + 1];
    w[seg.d + nx - 1] = w[seg.d + nx - 2];
    for i in 1..nx {
        w[seg.tmp1 + i - 1] =
            (T::int(4) * w[seg.d + i]).sub_strict(w[seg.d + i - 1]);
        w[seg.tmp2 + i - 1] =
            (T::int(4) * w[seg.d + i - 1]).sub_strict(w[seg.d + i]);
    }
    minmod4_w(w, nx - 1, seg.d_mid, seg.d + 1, seg.d, seg.tmp1, seg.tmp2);
    for i in 1..nx {
        w[seg.sp_l + i] = w[seg.s_mid + i - 1]
            .add_strict(dx.mul_strict(w[seg.d_mid + i - 1]));
    }
    for i in 1..nx {
        w[seg.sp_r + i - 1] = w[seg.s_mid + i - 1]
            .sub_strict(dx.mul_strict(w[seg.d_mid + i - 1]));
    }
    minmod_w(w, nx - 2, seg.s + 1, seg.s_mid, seg.s_mid + 1); // eqn (2.8)
    minmod_w(w, nx - 2, seg.t + 1, seg.sp_l + 1, seg.sp_r + 1);
    let (e_mid, d, s_mid) = (seg.e_mid, seg.d, seg.s_mid);
    limiter(which, nx, f1, w, &seg, &|f1: &mut [T], w: &mut [T]| {
        for i in 2..=nx - 2 {
            w[e_mid + i - 1] =
                w[d + i].sub_strict(w[d + i - 1]).div_strict(T::int(3) * dx); // eqn 4.1
        }
        for i in 3..=nx - 2 {
            let quart = w[e_mid + i - 2]
                .mul_strict(T::int(2) * dx)
                .add_strict(w[e_mid + i - 1].mul_strict(T::int(2) * dx));
            // `dx` and `d(i)` are the sources of the operations that apply
            // them (`interp_1d_mp.o:0x18e3-0x18f5`, `:0x2190-0x21a4`,
            // #1606).
            let corr = quart
                .mul_strict(dx)
                .div_strict(T::int(4) * dx)
                .add_strict(w[d + i - 1])
                .mul_strict(dx);
            f1[fx(2, i)] = w[s_mid + i - 1].sub_strict(corr);
        }
    });
    f1[fx(2, 1)] = minmod1(w[s_mid], w[s_mid + 1]);
    f1[fx(2, nx)] = minmod1(w[s_mid + nx - 3], w[s_mid + nx - 2]);
    if slope_only {
        return 0;
    }
    for i in 1..nx {
        let sm = w[s_mid + i - 1];
        f1[fx(3, i)] = cubic_c3(sm, f1[fx(2, i)], f1[fx(2, i + 1)], dx);
        f1[fx(4, i)] =
            cubic_c4(sm, f1[fx(2, i)], f1[fx(2, i + 1)], dx.mul_strict(dx));
    }
    let (c3, c4) = end_c3_c4(f1, nx, dx, false);
    f1[fx(3, nx)] = c3.div_strict(dx.mul_strict(dx));
    f1[fx(4, nx)] = c4.div_strict(dx.mul_strict(dx).mul_strict(dx));
    0
}
