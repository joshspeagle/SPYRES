//! `interp_1d_lib.f90` (and `interp_1d_lib_sg.f90` through [`Real`]): the
//! public entry points, thin wrappers over [`super::misc`], [`super::pm`] and
//! [`super::mp`].

use super::misc::{
    do_integrate_values, do_interp2_values_and_slopes,
    do_interp3_values_and_slopes, do_interp6_values_and_slopes,
    do_interp_values, do_interp_values_and_slopes,
};
use super::mp::{m3, m3_on_uniform_grid};
use super::pm::{cubic_c3, cubic_c4, mk_pmcub, mk_pmcub_uniform};
use super::{fx, Real, AVERAGE, PM_WORK_SIZE, QUARTIC, SUPER_BEE};

/// The `interp_vec` argument of `interpolate_vector`: `(x, nx, f1, nwork,
/// work1, str) -> ierr`.
pub type InterpVec<'a, T> =
    dyn FnMut(&[T], usize, &mut [T], i32, &mut [T], &str) -> i32 + 'a;

/// `interpolate_vector(n_old, x_old, n_new, x_new, v_old, v_new, interp_vec,
/// nwork, work1, str, ierr)` (`interp_1d_lib.f90:29-70`). `interp_vec` makes
/// the interpolant `(x, nx, f1, nwork, work1, str) -> ierr`. Returns `ierr`.
#[allow(clippy::too_many_arguments)]
pub fn interpolate_vector<T: Real>(
    n_old: usize,
    x_old: &[T],
    n_new: usize,
    x_new: &[T],
    v_old: &[T],
    v_new: &mut [T],
    interp_vec: &mut InterpVec<'_, T>,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    let mut f1 = vec![T::zero(); 4 * n_old];
    for k in 1..=n_old {
        f1[fx(1, k)] = v_old[k - 1];
    }
    let ierr = interp_vec(x_old, n_old, &mut f1, nwork, work1, str);
    if ierr != 0 {
        return ierr;
    }
    interp_values(x_old, n_old, &f1, n_new, x_new, v_new)
}

/// `interpolate_vector_pm` (`interp_1d_lib.f90:118-145`).
#[allow(clippy::too_many_arguments)]
pub fn interpolate_vector_pm<T: Real>(
    n_old: usize,
    x_old: &[T],
    n_new: usize,
    x_new: &[T],
    v_old: &[T],
    v_new: &mut [T],
    work1: &mut [T],
    str: &str,
) -> i32 {
    let mut f1 = vec![T::zero(); 4 * n_old];
    for k in 1..=n_old {
        f1[fx(1, k)] = v_old[k - 1];
    }
    let ierr = interp_pm(x_old, n_old, &mut f1, PM_WORK_SIZE, work1, str);
    if ierr != 0 {
        return ierr;
    }
    interp_values(x_old, n_old, &f1, n_new, x_new, v_new)
}

/// `interp_4_to_1` (`interp_1d_lib.f90:148-176`): 4 points in, 1 out,
/// piecewise-monotonic cubic. Returns `(nf00, ierr)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn interp_4_to_1<T: Real>(
    pdqm1: T,
    pdq00: T,
    pdqp1: T,
    ndq00: T,
    pfm1: T,
    pf00: T,
    pfp1: T,
    pfp2: T,
    str: &str,
) -> (T, i32) {
    let mut work1 = [T::zero(); 4 * PM_WORK_SIZE as usize];
    let x_old = [
        T::zero(),
        pdqm1,
        pdqm1.add_strict(pdq00),
        pdqm1.add_strict(pdq00).add_strict(pdqp1),
    ];
    let v_old = [pfm1, pf00, pfp1, pfp2];
    let x_new = [ndq00];
    let mut v_new = [T::zero(); 1];
    let ierr = interpolate_vector_pm(
        4, &x_old, 1, &x_new, &v_old, &mut v_new, &mut work1, str,
    );
    (v_new[0], ierr)
}

/// `interp_3_to_1` (`interp_1d_lib.f90:179-205`). Returns `(nf00, ierr)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn interp_3_to_1<T: Real>(
    pdqm1: T,
    pdq00: T,
    ndqm1: T,
    pfm1: T,
    pf00: T,
    pfp1: T,
    str: &str,
) -> (T, i32) {
    let mut work1 = [T::zero(); 3 * PM_WORK_SIZE as usize];
    let x_old = [T::zero(), pdqm1, pdqm1.add_strict(pdq00)];
    let v_old = [pfm1, pf00, pfp1];
    let x_new = [ndqm1];
    let mut v_new = [T::zero(); 1];
    let ierr = interpolate_vector_pm(
        3, &x_old, 1, &x_new, &v_old, &mut v_new, &mut work1, str,
    );
    (v_new[0], ierr)
}

/// `interp_3_to_2` (`interp_1d_lib.f90:208-236`). Returns
/// `(nf00, nfp1, ierr)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn interp_3_to_2<T: Real>(
    pdqm1: T,
    pdq00: T,
    ndqm1: T,
    ndq00: T,
    pfm1: T,
    pf00: T,
    pfp1: T,
    str: &str,
) -> (T, T, i32) {
    let mut work1 = [T::zero(); 3 * PM_WORK_SIZE as usize];
    let x_old = [T::zero(), pdqm1, pdqm1.add_strict(pdq00)];
    let v_old = [pfm1, pf00, pfp1];
    // `ndq00` is the `addsd` destination (`interp_1d_lib.o:0x44e2`, #1606).
    let x_new = [ndqm1, ndq00.add_strict(ndqm1)];
    let mut v_new = [T::zero(); 2];
    let ierr = interpolate_vector_pm(
        3, &x_old, 2, &x_new, &v_old, &mut v_new, &mut work1, str,
    );
    (v_new[0], v_new[1], ierr)
}

/// `interp_values` (`interp_1d_lib.f90:245-258`).
pub fn interp_values<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    nv: usize,
    x: &[T],
    vals: &mut [T],
) -> i32 {
    do_interp_values(init_x, nx, f1, nv, x, vals)
}

/// `interp_value` (`interp_1d_lib.f90:276-290`). Returns `(val, ierr)`.
#[must_use]
pub fn interp_value<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    xval: T,
) -> (T, i32) {
    let x = [xval];
    let mut vals = [T::zero()];
    let ierr = do_interp_values(init_x, nx, f1, 1, &x, &mut vals);
    (vals[0], ierr)
}

/// `interp_values_and_slopes` (`interp_1d_lib.f90:293-307`).
pub fn interp_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    nv: usize,
    x: &[T],
    vals: &mut [T],
    slopes: &mut [T],
) -> i32 {
    do_interp_values_and_slopes(init_x, nx, f1, nv, x, vals, slopes)
}

/// `interp_value_and_slope` (`interp_1d_lib.f90:310-325`). Returns
/// `(val, slope, ierr)`.
#[must_use]
pub fn interp_value_and_slope<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    xval: T,
) -> (T, T, i32) {
    let x = [xval];
    let (mut vals, mut slopes) = ([T::zero()], [T::zero()]);
    let ierr = do_interp_values_and_slopes(
        init_x,
        nx,
        f1,
        1,
        &x,
        &mut vals,
        &mut slopes,
    );
    (vals[0], slopes[0], ierr)
}

/// `interp2_values_and_slopes` (`interp_1d_lib.f90:328-344`); `out` is
/// `vals_1, slopes_1, vals_2, slopes_2`.
pub fn interp2_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 2],
    nv: usize,
    x: &[T],
    out: [&mut [T]; 4],
) -> i32 {
    do_interp2_values_and_slopes(init_x, nx, f1, nv, x, out)
}

/// `interp2_value_and_slope` (`interp_1d_lib.f90:347-365`). Returns
/// `([val_1, slope_1, val_2, slope_2], ierr)`.
#[must_use]
pub fn interp2_value_and_slope<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 2],
    xval: T,
) -> ([T; 4], i32) {
    let x = [xval];
    let mut o = [[T::zero()]; 4];
    let [a, b, c, d] = &mut o;
    let ierr =
        do_interp2_values_and_slopes(init_x, nx, f1, 1, &x, [a, b, c, d]);
    ([o[0][0], o[1][0], o[2][0], o[3][0]], ierr)
}

/// `interp3_values_and_slopes` (`interp_1d_lib.f90:368-386`); `out` is
/// `vals_1, slopes_1, ..., vals_3, slopes_3`.
pub fn interp3_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 3],
    nv: usize,
    x: &[T],
    out: [&mut [T]; 6],
) -> i32 {
    do_interp3_values_and_slopes(init_x, nx, f1, nv, x, out)
}

/// `interp3_value_and_slope` (`interp_1d_lib.f90:389-412`). Returns the six
/// `val_j, slope_j` and `ierr`.
#[must_use]
pub fn interp3_value_and_slope<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 3],
    xval: T,
) -> ([T; 6], i32) {
    let x = [xval];
    let mut o = [[T::zero()]; 6];
    let [a, b, c, d, e, f] = &mut o;
    let ierr =
        do_interp3_values_and_slopes(init_x, nx, f1, 1, &x, [a, b, c, d, e, f]);
    (std::array::from_fn(|i| o[i][0]), ierr)
}

/// `interp6_values_and_slopes` (`interp_1d_lib.f90:415-438`); `out` is
/// `vals_1, slopes_1, ..., vals_6, slopes_6`.
pub fn interp6_values_and_slopes<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 6],
    nv: usize,
    x: &[T],
    out: [&mut [T]; 12],
) -> i32 {
    do_interp6_values_and_slopes(init_x, nx, f1, nv, x, out)
}

/// `interp6_value_and_slope` (`interp_1d_lib.f90:441-472`). Returns the
/// twelve `val_j, slope_j` and `ierr`.
#[must_use]
pub fn interp6_value_and_slope<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: [&[T]; 6],
    xval: T,
) -> ([T; 12], i32) {
    let x = [xval];
    let mut o = [[T::zero()]; 12];
    let [a, b, c, d, e, f, g, h, i, j, k, l] = &mut o;
    let ierr = do_interp6_values_and_slopes(
        init_x,
        nx,
        f1,
        1,
        &x,
        [a, b, c, d, e, f, g, h, i, j, k, l],
    );
    (std::array::from_fn(|i| o[i][0]), ierr)
}

/// `integrate_values` (`interp_1d_lib.f90:475-492`).
pub fn integrate_values<T: Real>(
    init_x: &[T],
    nx: usize,
    f1: &[T],
    nv: usize,
    x: &[T],
    vals: &mut [T],
) -> i32 {
    do_integrate_values(init_x, nx, f1, nv, x, vals)
}

/// `interp_pm` (`interp_1d_lib.f90:507-518`).
pub fn interp_pm<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    mk_pmcub(x, nx, f1, false, nwork, work1, str)
}

/// `interp_pm_slopes_only` (`interp_1d_lib.f90:533-546`).
pub fn interp_pm_slopes_only<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    mk_pmcub(x, nx, f1, true, nwork, work1, str)
}

/// `interp_4pt_pm(x, y, a)` (`interp_1d_lib.f90:549-572`): the three cubic
/// coefficients `a` on the middle interval of four points.
pub fn interp_4pt_pm<T: Real>(x: &[T; 4], y: &[T; 4], a: &mut [T; 3]) {
    let h1 = x[1].sub_strict(x[0]);
    let h2 = x[2].sub_strict(x[1]);
    let h3 = x[3].sub_strict(x[2]);
    let s1 = y[1].sub_strict(y[0]).div_strict(h1);
    let s2 = y[2].sub_strict(y[1]).div_strict(h2);
    let s3 = y[3].sub_strict(y[2]).div_strict(h3);
    // Operand order of `interp_1d_lib.o:0xb60-0xcd9` (and the same sequence
    // in `interp_1d_lib_sg.o:0x3b0-0x4f1`): each product of `p2` and `p3`
    // keeps the `h` factor as the `mulsd` destination, `h2+h3` keeps `h3`,
    // and `yp3`'s `MIN` keeps `abs(s3)` and then `0.5*abs(p3)` as the
    // `minsd` destination (#1606).
    let p2 = h2
        .mul_strict(s1)
        .add_strict(h1.mul_strict(s2))
        .div_strict(h1.add_strict(h2));
    let p3 = h3
        .mul_strict(s2)
        .add_strict(h2.mul_strict(s3))
        .div_strict(h3.add_strict(h2));
    let as2 = s2.abs();
    let ss2 = s2.sign1();
    let yp2 = (s1.sign1() + ss2)
        .mul_strict(T::min2(T::min2(s1.abs(), as2), T::c(0.5) * p2.abs()));
    let yp3 = (ss2 + s3.sign1())
        .mul_strict(T::min2(T::c(0.5) * p3.abs(), T::min2(s3.abs(), as2)));
    a[0] = yp2;
    a[1] = cubic_c3(s2, yp2, yp3, h2);
    a[2] = cubic_c4(s2, yp2, yp3, h2.mul_strict(h2));
}

/// `interp_pm_on_uniform_grid` (`interp_1d_lib.f90:575-587`).
pub fn interp_pm_on_uniform_grid<T: Real>(
    dx: T,
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    mk_pmcub_uniform(dx, nx, f1, false, nwork, work1, str)
}

/// `interp_m3(x, nx, f1, which, nwork, work1, str, ierr)`
/// (`interp_1d_lib.f90:599-612`).
pub fn interp_m3<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    which: i32,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3(x, nx, f1, which, false, nwork, work1, str)
}

/// `interp_m3a` (`interp_1d_lib.f90:615-627`).
pub fn interp_m3a<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3(x, nx, f1, AVERAGE, false, nwork, work1, str)
}

/// `interp_m3q` (`interp_1d_lib.f90:630-642`).
pub fn interp_m3q<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3(x, nx, f1, QUARTIC, false, nwork, work1, str)
}

/// `interp_m3b` (`interp_1d_lib.f90:645-657`).
pub fn interp_m3b<T: Real>(
    x: &[T],
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3(x, nx, f1, SUPER_BEE, false, nwork, work1, str)
}

/// `interp_m3_on_uniform_grid` (`interp_1d_lib.f90:660-673`).
pub fn interp_m3_on_uniform_grid<T: Real>(
    dx: T,
    nx: usize,
    f1: &mut [T],
    which: i32,
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3_on_uniform_grid(dx, nx, f1, which, false, nwork, work1, str)
}

/// `interp_m3a_on_uniform_grid` (`interp_1d_lib.f90:676-688`).
pub fn interp_m3a_on_uniform_grid<T: Real>(
    dx: T,
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3_on_uniform_grid(dx, nx, f1, AVERAGE, false, nwork, work1, str)
}

/// `interp_m3b_on_uniform_grid` (`interp_1d_lib.f90:691-703`).
pub fn interp_m3b_on_uniform_grid<T: Real>(
    dx: T,
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3_on_uniform_grid(dx, nx, f1, SUPER_BEE, false, nwork, work1, str)
}

/// `interp_m3q_on_uniform_grid` (`interp_1d_lib.f90:706-718`).
pub fn interp_m3q_on_uniform_grid<T: Real>(
    dx: T,
    nx: usize,
    f1: &mut [T],
    nwork: i32,
    work1: &mut [T],
    str: &str,
) -> i32 {
    m3_on_uniform_grid(dx, nx, f1, QUARTIC, false, nwork, work1, str)
}

/// `interp_weights_lp3(x, x1, x2, x3, c1, c2, c3)`
/// (`interp_1d_lib.f90:846-865`): Lagrange weights; returns `[c1, c2, c3]`.
#[must_use]
pub fn interp_weights_lp3<T: Real>(x: T, x1: T, x2: T, x3: T) -> [T; 3] {
    let dx1 = x.sub_strict(x1);
    let dx2 = x.sub_strict(x2);
    let dx3 = x.sub_strict(x3);
    let dx12i = T::int(1) / x1.sub_strict(x2);
    let dx13i = T::int(1) / x1.sub_strict(x3);
    let dx23i = T::int(1) / x2.sub_strict(x3);
    // Operand order of `interp_1d_lib.o:0x187-0x1b6`: `c2` starts with
    // `dx3*dx1` (`dx3` the `mulsd` destination); the rest is left to right
    // (#1606).
    [
        prod4(dx2, dx3, dx12i, dx13i),
        -prod4(dx3, dx1, dx12i, dx23i),
        prod4(dx1, dx2, dx13i, dx23i),
    ]
}

/// `a*b*c*d` left to right; `0*Inf` can create a NaN (#1606).
#[inline]
fn prod4<T: Real>(a: T, b: T, c: T, d: T) -> T {
    a.mul_strict(b).mul_strict(c).mul_strict(d)
}

/// `a*b*c*d*e*f` left to right (#1606).
#[inline]
fn prod6<T: Real>(a: T, b: T, c: T, d: T, e: T, f: T) -> T {
    prod4(a, b, c, d).mul_strict(e).mul_strict(f)
}

/// `interp_weights_lp4(x, x1, x2, x3, x4, c1, c2, c3, c4)`
/// (`interp_1d_lib.f90:868-892`); returns `[c1, c2, c3, c4]`.
#[must_use]
pub fn interp_weights_lp4<T: Real>(x: T, x1: T, x2: T, x3: T, x4: T) -> [T; 4] {
    let dx1 = x.sub_strict(x1);
    let dx2 = x.sub_strict(x2);
    let dx3 = x.sub_strict(x3);
    let dx4 = x.sub_strict(x4);
    let dx12i = T::int(1) / x1.sub_strict(x2);
    let dx13i = T::int(1) / x1.sub_strict(x3);
    let dx14i = T::int(1) / x1.sub_strict(x4);
    let dx23i = T::int(1) / x2.sub_strict(x3);
    let dx24i = T::int(1) / x2.sub_strict(x4);
    let dx34i = T::int(1) / x3.sub_strict(x4);
    // Operand order of `interp_1d_lib.o:0xa0-0x115`: `c3` multiplies
    // `dx4*(dx1*dx2)` (`dx4` the `mulsd` destination); the rest is left to
    // right (#1606).
    [
        prod6(dx2, dx3, dx4, dx12i, dx13i, dx14i),
        -prod6(dx1, dx3, dx4, dx12i, dx23i, dx24i),
        dx4.mul_strict(dx1.mul_strict(dx2))
            .mul_strict(dx13i)
            .mul_strict(dx23i)
            .mul_strict(dx34i),
        -prod6(dx1, dx2, dx3, dx14i, dx24i, dx34i),
    ]
}
