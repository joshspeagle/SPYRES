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
// The body mirrors the upstream routines one to one (`#145`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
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
            work1[h(i)] = x[i].sub_strict(x[i - 1]);
            if work1[h(i)] == T::zero() {
                report_same_x(i, i + 1, str);
                return -1;
            }
        }
    } else {
        for i in 1..nx {
            work1[h(i)] = x[i].sub_strict(x[i - 1]);
        }
        for i in 1..nx {
            if work1[h(i)] == T::zero() {
                report_same_x(i, i + 1, str);
                return -1;
            }
        }
    }
    for i in 1..nx {
        work1[s(i)] = f1[fx(1, i + 1)]
            .sub_strict(f1[fx(1, i)])
            .div_strict(work1[h(i)]);
    }
    for i in 2..nx {
        let (hm, hi) = (work1[h(i - 1)], work1[h(i)]);
        // `h(i)` is the destination of `h(i-1)+h(i)`
        // (`interp_1d_pm.o:0x2d6d`, `:0x1294`; `interp_1d_pm_sg.o:0x3208`).
        work1[p(i)] = work1[s(i - 1)]
            .mul_strict(hi)
            .add_strict(work1[s(i)].mul_strict(hm))
            .div_strict(hi.add_strict(hm));
    }
    for i in 2..nx {
        let (s0, s1) = (work1[s(i - 1)], work1[s(i)]);
        let order = match kind {
            Kind::Cub4 if !T::IS_SINGLE && !T::IS_AD => MinOrder::Swapped,
            Kind::Quad | Kind::Cub4 => MinOrder::Text,
            Kind::Cub => cub_min_order::<T>(nx, i, false),
        };
        f1[fx(2, i)] = steffen_slope(s0, s1, work1[p(i)], order);
    }
    let (h1, h2) = (work1[h(1)], work1[h(2)]);
    // `p(1)` and `p(nx)` in the order of `interp_1d_pm.o:0x3090-0x30bb`,
    // `:0x3128-0x3165` (also `mk_pmcub4` `0x1fee`, `mk_pmquad` `0x149e`,
    // `interp_1d_pm_sg.o:0x35d7`, `:0x3666`): the sum of widths keeps the
    // outer width as destination, `1 + h/(...)` is the destination of the
    // product with `s`, and `s(2)*h(1)` is computed as `h(1)*s(2)` (#1606).
    let den1 = h2.add_strict(h1);
    work1[p(1)] = (h1.div_strict(den1) + T::int(1))
        .mul_strict(work1[s(1)])
        .sub_strict(h1.mul_strict(work1[s(2)]).div_strict(den1));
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
    let (hl, hl2) = (work1[h(nx - 1)], work1[h(nx - 2)]);
    let denl = hl2.add_strict(hl);
    work1[p(nx)] = (hl.div_strict(denl) + T::int(1))
        .mul_strict(work1[s(nx - 1)])
        .sub_strict(hl.mul_strict(work1[s(nx - 2)]).div_strict(denl));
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
        let hi = work1[h(i)];
        f1[fx(3, i)] =
            cubic_c3(work1[s(i)], f1[fx(2, i)], f1[fx(2, i + 1)], hi);
        f1[fx(4, i)] = cubic_c4(
            work1[s(i)],
            f1[fx(2, i)],
            f1[fx(2, i + 1)],
            hi.mul_strict(hi),
        );
    }
    f1[fx(3, nx)] = T::zero();
    f1[fx(4, nx)] = T::zero();
    0
}

/// Steffen's limited slope `(sign(1,s0)+sign(1,s1))*min(|s0|,|s1|,|p|/2)`
/// (`interp_1d_pm.f90:110-111`, `:416-417`). The sign sum is `0` when the
/// slopes differ in sign, so `0*Inf` can create a NaN here (#1606).
///
/// The `MIN` of three is compiled to two `minsd` whose operand order (and so
/// which operand a NaN gives way to) differs between routines and, in
/// `mk_pmcub` and `mk_pmcub_uniform`, between the scalar loop, the
/// two-wide vector loop and its scalar remainder; `order` selects it.
#[inline]
fn steffen_slope<T: Real>(s0: T, s1: T, p: T, order: MinOrder) -> T {
    let (a0, a1, hp) = (s0.abs(), s1.abs(), T::c(0.5) * p.abs());
    let m = match order {
        MinOrder::Text => T::min2(T::min2(a0, a1), hp),
        MinOrder::Swapped => T::min2(T::min2(a1, a0), hp),
        MinOrder::HalfPFirst => T::min2(hp, T::min2(a1, a0)),
        MinOrder::HalfPFirstText => T::min2(hp, T::min2(a0, a1)),
        MinOrder::HalfPChain => T::min2(T::min2(hp, a0), a1),
    };
    (s0.sign1() + s1.sign1()).mul_strict(m)
}

/// The `minsd` operand orders of Steffen's `MIN(|s(i-1)|, |s(i)|, |p|/2)`
/// in the double-precision objects (`m = min2(dst, src)`, NaN gives `src`).
#[derive(Clone, Copy)]
enum MinOrder {
    /// `min2(min2(|s(i-1)|, |s(i)|), |p|/2)`: `mk_pmquad`
    /// (`interp_1d_pm.o:0x12dc-0x12e0`), the scalar `mk_pmcub` loop
    /// (`:0x3928-0x393d`), and every single-precision and autodiff copy
    /// (text order, not checked against those objects).
    Text,
    /// `min2(min2(|s(i)|, |s(i-1)|), |p|/2)`: `mk_pmcub4` (`:0x1f7f-0x1f94`).
    Swapped,
    /// `min2(|p|/2, min2(|s(i)|, |s(i-1)|))`: the vector loop of `mk_pmcub`
    /// (`:0x2f55`, `:0x2f9a`) and the scalar and vector loops of
    /// `mk_pmcub_uniform` (`:0xf8a-0xf8f`, `:0x5b5`, `:0x5e2`).
    HalfPFirst,
    /// `min2(|p|/2, min2(|s(i-1)|, |s(i)|))`: the vector-loop remainder of
    /// `mk_pmcub_uniform` (`:0x671-0x675`).
    HalfPFirstText,
    /// `min2(min2(|p|/2, |s(i-1)|), |s(i)|)`: the vector-loop remainder of
    /// `mk_pmcub` (`:0x3017-0x3027`).
    HalfPChain,
}

/// The `minsd` order used at interior point `i` of `mk_pmcub` (`uniform =
/// false`, `nx > 4`) or `mk_pmcub_uniform` (`uniform = true`). Both objects
/// take the scalar loop when `nx <= 6` (`interp_1d_pm.o:0x2d90`, `:0x3bd`)
/// and otherwise a two-wide loop over pairs of `i = 2..nx-1` with one scalar
/// remainder iteration at `i = nx-1` when `nx - 2` is odd. The vector lanes
/// were matched to `s(i-1)`/`s(i)` by load order, not by tracing the
/// address arithmetic (#1606).
fn cub_min_order<T: Real>(nx: usize, i: usize, uniform: bool) -> MinOrder {
    if T::IS_SINGLE || T::IS_AD {
        return MinOrder::Text;
    }
    let remainder = (nx - 2) % 2 == 1 && i == nx - 1;
    match (uniform, nx <= 6, remainder) {
        (false, true, _) => MinOrder::Text,
        (false, false, true) => MinOrder::HalfPChain,
        (true, false, true) => MinOrder::HalfPFirstText,
        (false, false, false) | (true, _, _) => MinOrder::HalfPFirst,
    }
}

/// `f(3,i) = (3*s - 2*f(2,i) - f(2,i+1))/h` (`interp_1d_pm.f90:139`,
/// `:448`; `interp_1d_mp.f90:204`, `:378`), with every operation that can
/// create a NaN given the x86 NaN result (#1606).
#[inline]
pub(crate) fn cubic_c3<T: Real>(s: T, d0: T, d1: T, h: T) -> T {
    (T::int(3) * s)
        .sub_strict(T::int(2) * d0)
        .sub_strict(d1)
        .div_strict(h)
}

/// `f(4,i) = (f(2,i) + f(2,i+1) - 2*s)/hh` with `hh = h*h`
/// (`interp_1d_pm.f90:140`, `:449`; `interp_1d_mp.f90:205`, `:379`).
#[inline]
pub(crate) fn cubic_c4<T: Real>(s: T, d0: T, d1: T, hh: T) -> T {
    d0.add_strict(d1).sub_strict(T::int(2) * s).div_strict(hh)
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
    let h = x[1].sub_strict(x[0]);
    if h == T::zero() {
        report_same_x(1, 2, str);
        return -1;
    }
    let s = f1[fx(1, 2)].sub_strict(f1[fx(1, 1)]).div_strict(h);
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
        work1[s(i)] = f1[fx(1, i + 1)].sub_strict(f1[fx(1, i)]);
    }
    for i in 2..n {
        work1[p(i)] = T::c(0.5) * work1[s(i - 1)].add_strict(work1[s(i)]);
    }
    for i in 2..n {
        let (s0, s1) = (work1[s(i - 1)], work1[s(i)]);
        let order = cub_min_order::<T>(n, i, true);
        f1[fx(2, i)] = steffen_slope(s0, s1, work1[p(i)], order);
    }
    work1[p(1)] = (T::c(1.5) * work1[s(1)]).sub_strict(T::c(0.5) * work1[s(2)]);
    if work1[p(1)] * work1[s(1)] <= T::zero() {
        f1[fx(2, 1)] = T::zero();
    } else if work1[p(1)].abs() > T::int(2) * work1[s(1)].abs() {
        f1[fx(2, 1)] = T::int(2) * work1[s(1)];
    } else {
        f1[fx(2, 1)] = work1[p(1)];
    }
    work1[p(n)] =
        (T::c(1.5) * work1[s(n - 1)]).sub_strict(T::c(0.5) * work1[s(n - 2)]);
    if work1[p(n)] * work1[s(n - 1)] <= T::zero() {
        f1[fx(2, n)] = T::zero();
    } else if work1[p(n)].abs() > T::int(2) * work1[s(n - 1)].abs() {
        f1[fx(2, n)] = T::int(2) * work1[s(n - 1)];
    } else {
        f1[fx(2, n)] = work1[p(n)];
    }
    for i in 1..=n {
        f1[fx(2, i)] = f1[fx(2, i)].div_strict(dx);
    }
    if slope_only {
        return 0;
    }
    for i in 1..n {
        f1[fx(3, i)] =
            cubic_c3(work1[s(i)], f1[fx(2, i)], f1[fx(2, i + 1)], dx);
        f1[fx(4, i)] = cubic_c4(
            work1[s(i)],
            f1[fx(2, i)],
            f1[fx(2, i + 1)],
            dx.mul_strict(dx),
        );
    }
    let (c3, c4) = end_c3_c4(f1, n, dx, !T::IS_SINGLE);
    f1[fx(3, n)] = if T::IS_SINGLE {
        // Upstream bug reproduced: #1363 (interp_1d/private/interp_1d_pm_sg.f90:447 has dx*dx; the dp file has dx*dx*dx).
        c3.div_strict(dx.mul_strict(dx))
    } else {
        // Upstream bug reproduced: #1363 (interp_1d/private/interp_1d_pm.f90:452).
        c3.div_strict(dx.mul_strict(dx).mul_strict(dx))
    };
    f1[fx(4, n)] = c4.div_strict(dx.mul_strict(dx).mul_strict(dx));
    0
}

/// The numerators of `f(3,n)` and `f(4,n)` on the last point
/// (`interp_1d_pm.f90:452-453`, `interp_1d_mp.f90:208-209`, `:382-383`):
/// `3*f(1,n-1) - 3*f(1,n) + (f(2,n-1) + 2*f(2,n))*h` and
/// `-2*f(1,n-1) + 2*f(1,n) - (f(2,n-1) + f(2,n))*h` (#1606).
///
/// The operand order is that of every compiled copy
/// (`interp_1d_mp.o:0x35b3-0x3641`, `:0x10c7-0x1139`,
/// `interp_1d_mp_sg.o:0x3ea4-0x3f29`, `interp_1d_pm.o:0xc49-0xce9`,
/// `interp_1d_pm_sg.o:0x1058-0x10c8`): `2*f(2,n)` is the destination of
/// its sum with `f(2,n-1)`, and `f(4,n)` is evaluated as
/// `2*f(1,n) - 2*f(1,n-1) - ...`. Only `mk_pmcub_uniform` in the double
/// object multiplies `h*(f(2,n-1) + f(2,n))` with `h` as the destination
/// (`interp_1d_pm.o:0xcdd`), selected by `h_first_c4`.
pub(crate) fn end_c3_c4<T: Real>(
    f1: &[T],
    n: usize,
    h: T,
    h_first_c4: bool,
) -> (T, T) {
    let (y0, y1) = (f1[fx(1, n - 1)], f1[fx(1, n)]);
    let (d0, d1) = (f1[fx(2, n - 1)], f1[fx(2, n)]);
    let c3 = (T::int(3) * y0)
        .sub_strict(T::int(3) * y1)
        .add_strict((T::int(2) * d1).add_strict(d0).mul_strict(h));
    let sum = d0.add_strict(d1);
    let t = if h_first_c4 {
        h.mul_strict(sum)
    } else {
        sum.mul_strict(h)
    };
    let c4 = (T::int(2) * y1).sub_strict(T::int(2) * y0).sub_strict(t);
    (c3, c4)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `y = [1, 2.5, 4, Inf]` on a unit grid: `f(2,4) = Inf`, so
    /// `f(3,3) = (3*s(3) - 2*f(2,3) - f(2,4))/h(3)` and `f(4,3)` both
    /// evaluate `Inf - Inf`. On x86 that NaN is `0xFFF8000000000000`; the
    /// routed subtraction must give the same bits on every host (#1606).
    #[test]
    fn mk_pmcub_inf_minus_inf_gives_x86_default_nan_f64() {
        let x = [0.0_f64, 1.0, 2.0, 3.0];
        let mut f1 = [0.0_f64; 16];
        for (i, y) in [1.0, 2.5, 4.0, f64::INFINITY].into_iter().enumerate() {
            f1[fx(1, i + 1)] = y;
        }
        let mut work1 = [0.0_f64; 12];
        let ierr = mk_pmcub(&x, 4, &mut f1, false, 3, &mut work1, "test");
        assert_eq!(ierr, 0);
        assert_eq!(f1[fx(3, 3)].to_bits(), 0xFFF8_0000_0000_0000);
        assert_eq!(f1[fx(4, 3)].to_bits(), 0xFFF8_0000_0000_0000);
    }

    /// The single-precision twin of the test above: `0xFFC00000` (#1606).
    #[test]
    fn mk_pmcub_inf_minus_inf_gives_x86_default_nan_f32() {
        let x = [0.0_f32, 1.0, 2.0, 3.0];
        let mut f1 = [0.0_f32; 16];
        for (i, y) in [1.0, 2.5, 4.0, f32::INFINITY].into_iter().enumerate() {
            f1[fx(1, i + 1)] = y;
        }
        let mut work1 = [0.0_f32; 12];
        let ierr = mk_pmcub(&x, 4, &mut f1, false, 3, &mut work1, "test");
        assert_eq!(ierr, 0);
        assert_eq!(f1[fx(3, 3)].to_bits(), 0xFFC0_0000);
        assert_eq!(f1[fx(4, 3)].to_bits(), 0xFFC0_0000);
    }
}
