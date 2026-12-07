//! `interp_1d_pm.f90` (and `interp_1d_pm_sg.f90` through [`Real`]): Steffen
//! (1990) piecewise-monotonic cubic coefficients.

use super::{fx, report_same_x, Real, PM_WORK_SIZE};

/// Which of the three near-identical general routines is transcribed.
#[derive(Clone, Copy, PartialEq, Eq)]
enum Kind {
    /// `mk_pmcub` (`interp_1d_pm.f90:35-145`), `nx > 4`: zeroes `h, s, p`.
    Cub,
    /// `mk_pmcub4` (`:149-231`), `nx = 4`.
    Cub4,
    /// `mk_pmquad` (`:235-317`), `nx = 3`.
    Quad,
}

/// The shared body of `mk_pmcub`, `mk_pmcub4` and `mk_pmquad`.
#[allow(clippy::too_many_arguments)]
fn pm_general<T: Real>(
    kind: Kind,
    x: &[T],
    nx: usize,
    f1: &mut [T],
    slope_only: bool,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    if nwork < PM_WORK_SIZE {
        return -1;
    }
    // h(1:nx) => work1(1:nx); s => work1(1+nx:2*nx); p => work1(1+2*nx:3*nx)
    let h = |i: usize| i - 1;
    let s = |i: usize| nx + i - 1;
    let p = |i: usize| 2 * nx + i - 1;
    if kind == Kind::Cub && !T::IS_AD {
        // The autodiff file has no such block.
        // logical, parameter :: dbg = .true.  (interp_1d_pm.f90:60-62)
        for v in &mut work1[..3 * nx] {
            *v = T::zero();
        }
    }
    if kind == Kind::Quad && T::IS_SINGLE {
        // interp_1d_pm_sg.f90:260-269: the zero test is inside the h loop.
        for i in 1..nx {
            work1[h(i)] = x[i] - x[i - 1];
            if work1[h(i)] == T::zero() {
                report_same_x(i, i + 1, str);
                return -1;
            }
        }
    } else {
        for i in 1..nx {
            work1[h(i)] = x[i] - x[i - 1];
        }
        for i in 1..nx {
            if work1[h(i)] == T::zero() {
                report_same_x(i, i + 1, str);
                return -1;
            }
        }
    }
    for i in 1..nx {
        work1[s(i)] = (f1[fx(1, i + 1)] - f1[fx(1, i)]) / work1[h(i)];
    }
    for i in 2..nx {
        work1[p(i)] = (work1[s(i - 1)] * work1[h(i)]
            + work1[s(i)] * work1[h(i - 1)])
            / (work1[h(i - 1)] + work1[h(i)]);
    }
    for i in 2..nx {
        let (s0, s1) = (work1[s(i - 1)], work1[s(i)]);
        f1[fx(2, i)] = (s0.sign1() + s1.sign1())
            * T::min2(
                T::min2(s0.abs(), s1.abs()),
                T::c(0.5) * work1[p(i)].abs(),
            );
    }
    work1[p(1)] = work1[s(1)]
        * (T::int(1) + work1[h(1)] / (work1[h(1)] + work1[h(2)]))
        - work1[s(2)] * work1[h(1)] / (work1[h(1)] + work1[h(2)]);
    let flat_1 = if kind == Kind::Quad && T::IS_SINGLE {
        // interp_1d_pm_sg.f90:289
        work1[p(1)].sign1() != work1[s(1)].sign1()
    } else {
        work1[p(1)] * work1[s(1)] <= T::zero()
    };
    if flat_1 {
        f1[fx(2, 1)] = T::zero();
    } else if work1[p(1)].abs() > T::int(2) * work1[s(1)].abs() {
        f1[fx(2, 1)] = T::int(2) * work1[s(1)];
    } else {
        f1[fx(2, 1)] = work1[p(1)];
    }
    work1[p(nx)] = work1[s(nx - 1)]
        * (T::int(1)
            + work1[h(nx - 1)] / (work1[h(nx - 1)] + work1[h(nx - 2)]))
        - work1[s(nx - 2)] * work1[h(nx - 1)]
            / (work1[h(nx - 1)] + work1[h(nx - 2)]);
    let flat_n = if kind == Kind::Quad && T::IS_SINGLE {
        // interp_1d_pm_sg.f90:300
        work1[p(nx)].sign1() != work1[s(nx - 1)].sign1()
    } else {
        work1[p(nx)] * work1[s(nx - 1)] <= T::zero()
    };
    if flat_n {
        f1[fx(2, nx)] = T::zero();
    } else if work1[p(nx)].abs() > T::int(2) * work1[s(nx - 1)].abs() {
        f1[fx(2, nx)] = T::int(2) * work1[s(nx - 1)];
    } else {
        f1[fx(2, nx)] = work1[p(nx)];
    }
    if slope_only {
        return 0;
    }
    for i in 1..nx {
        f1[fx(3, i)] = (T::int(3) * work1[s(i)]
            - T::int(2) * f1[fx(2, i)]
            - f1[fx(2, i + 1)])
            / work1[h(i)];
        f1[fx(4, i)] = (f1[fx(2, i)] + f1[fx(2, i + 1)]
            - T::int(2) * work1[s(i)])
            / (work1[h(i)] * work1[h(i)]);
    }
    f1[fx(3, nx)] = T::zero();
    f1[fx(4, nx)] = T::zero();
    0
}

/// `mk_pmcub(x, nx, f1, slope_only, nwork, work1, str, ierr)`
/// (`interp_1d_pm.f90:35-145`). Returns `ierr`.
pub fn mk_pmcub<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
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
    if nx == 4 {
        return mk_pmcub4(x, f1, slope_only, nwork, work1, str);
    }
    pm_general(Kind::Cub, x, nx, f1, slope_only, nwork, work1, str)
}

/// `mk_pmcub4` (`interp_1d_pm.f90:149-231`), `nx = 4`.
pub fn mk_pmcub4<T: Real>(
    x: &[T],
    f1: &mut [T],
    slope_only: bool,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    pm_general(Kind::Cub4, x, 4, f1, slope_only, nwork, work1, str)
}

/// `mk_pmquad` (`interp_1d_pm.f90:235-317`), `nx = 3`.
pub fn mk_pmquad<T: Real>(
    x: &[T],
    f1: &mut [T],
    slope_only: bool,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    pm_general(Kind::Quad, x, 3, f1, slope_only, nwork, work1, str)
}

/// `mk_pmlinear` (`interp_1d_pm.f90:321-360`), `nx = 2`.
pub fn mk_pmlinear<T: Real>(
    x: &[T],
    f1: &mut [T],
    slope_only: bool,
    nwork: i32,
    _work1: &mut [T],
    str: &str,
) -> i32 {
    if nwork < PM_WORK_SIZE {
        return -1;
    }
    let h = x[1] - x[0];
    if h == T::zero() {
        report_same_x(1, 2, str);
        return -1;
    }
    let s = (f1[fx(1, 2)] - f1[fx(1, 1)]) / h;
    f1[fx(2, 1)] = s;
    f1[fx(2, 2)] = T::zero();
    if slope_only {
        return 0;
    }
    for k in 1..=2 {
        f1[fx(3, k)] = T::zero();
        f1[fx(4, k)] = T::zero();
    }
    0
}

/// `mk_pmcub_uniform(dx, n, f1, slope_only, nwork, work1, str, ierr)`
/// (`interp_1d_pm.f90:363-455`). Returns `ierr`.
///
/// Upstream divides `f(3,n)` by `dx*dx*dx` here (`:452`) but by `dx*dx` in
/// `interp_1d_pm_sg.f90:447`; both are reproduced for their kinds.
pub fn mk_pmcub_uniform<T: Real>(
    dx: T,
    n: usize,
    f1: &mut [T],
    slope_only: bool,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    if n < 2 {
        return 0;
    }
    if n == 2 {
        let x = [T::zero(), dx];
        return mk_pmlinear(&x, f1, slope_only, nwork, work1, str);
    }
    if dx == T::zero() {
        return -1;
    }
    if nwork < PM_WORK_SIZE {
        return -1;
    }
    let s = |i: usize| i - 1;
    let p = |i: usize| n + i - 1;
    for i in 1..n {
        work1[s(i)] = f1[fx(1, i + 1)] - f1[fx(1, i)];
    }
    for i in 2..n {
        work1[p(i)] = T::c(0.5) * (work1[s(i - 1)] + work1[s(i)]);
    }
    for i in 2..n {
        let (s0, s1) = (work1[s(i - 1)], work1[s(i)]);
        f1[fx(2, i)] = (s0.sign1() + s1.sign1())
            * T::min2(
                T::min2(s0.abs(), s1.abs()),
                T::c(0.5) * work1[p(i)].abs(),
            );
    }
    work1[p(1)] = T::c(1.5) * work1[s(1)] - T::c(0.5) * work1[s(2)];
    if work1[p(1)] * work1[s(1)] <= T::zero() {
        f1[fx(2, 1)] = T::zero();
    } else if work1[p(1)].abs() > T::int(2) * work1[s(1)].abs() {
        f1[fx(2, 1)] = T::int(2) * work1[s(1)];
    } else {
        f1[fx(2, 1)] = work1[p(1)];
    }
    work1[p(n)] = T::c(1.5) * work1[s(n - 1)] - T::c(0.5) * work1[s(n - 2)];
    if work1[p(n)] * work1[s(n - 1)] <= T::zero() {
        f1[fx(2, n)] = T::zero();
    } else if work1[p(n)].abs() > T::int(2) * work1[s(n - 1)].abs() {
        f1[fx(2, n)] = T::int(2) * work1[s(n - 1)];
    } else {
        f1[fx(2, n)] = work1[p(n)];
    }
    for i in 1..=n {
        f1[fx(2, i)] = f1[fx(2, i)] / dx;
    }
    if slope_only {
        return 0;
    }
    for i in 1..n {
        f1[fx(3, i)] = (T::int(3) * work1[s(i)]
            - T::int(2) * f1[fx(2, i)]
            - f1[fx(2, i + 1)])
            / dx;
        f1[fx(4, i)] = (f1[fx(2, i)] + f1[fx(2, i + 1)]
            - T::int(2) * work1[s(i)])
            / (dx * dx);
    }
    let num3 = T::int(3) * f1[fx(1, n - 1)] - T::int(3) * f1[fx(1, n)]
        + (f1[fx(2, n - 1)] + T::int(2) * f1[fx(2, n)]) * dx;
    f1[fx(3, n)] = if T::IS_SINGLE {
        // Upstream bug reproduced: #1363 (interp_1d/private/interp_1d_pm_sg.f90:447 has dx*dx; the dp file has dx*dx*dx).
        num3 / (dx * dx)
    } else {
        // Upstream bug reproduced: #1363 (interp_1d/private/interp_1d_pm.f90:452).
        num3 / (dx * dx * dx)
    };
    f1[fx(4, n)] = (-T::int(2) * f1[fx(1, n - 1)] + T::int(2) * f1[fx(1, n)]
        - (f1[fx(2, n - 1)] + f1[fx(2, n)]) * dx)
        / (dx * dx * dx);
    0
}
