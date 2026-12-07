//! `interp_1d_lib.f90` (and `interp_1d_lib_sg.f90` through [`Real`]): the
//! public entry points, thin wrappers over [`super::misc`], [`super::pm`] and
//! [`super::mp`].

use super::misc::{
    do_integrate_values, do_interp2_values_and_slopes,
    do_interp3_values_and_slopes, do_interp6_values_and_slopes,
    do_interp_values, do_interp_values_and_slopes,
};
use super::mp::{m3, m3_on_uniform_grid};
use super::pm::{mk_pmcub, mk_pmcub_uniform};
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
    let mut f1 = vec![T::int(0); 4 * n_old];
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
    let mut f1 = vec![T::int(0); 4 * n_old];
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
    let mut work1 = [T::int(0); 4 * PM_WORK_SIZE as usize];
    let x_old = [T::c(0.0), pdqm1, pdqm1 + pdq00, pdqm1 + pdq00 + pdqp1];
    let v_old = [pfm1, pf00, pfp1, pfp2];
    let x_new = [ndq00];
    let mut v_new = [T::int(0); 1];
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
    let mut work1 = [T::int(0); 3 * PM_WORK_SIZE as usize];
    let x_old = [T::c(0.0), pdqm1, pdqm1 + pdq00];
    let v_old = [pfm1, pf00, pfp1];
    let x_new = [ndqm1];
    let mut v_new = [T::int(0); 1];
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
    let mut work1 = [T::int(0); 3 * PM_WORK_SIZE as usize];
    let x_old = [T::c(0.0), pdqm1, pdqm1 + pdq00];
    let v_old = [pfm1, pf00, pfp1];
    let x_new = [ndqm1, ndqm1 + ndq00];
    let mut v_new = [T::int(0); 2];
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
    let mut vals = [T::int(0)];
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
    let (mut vals, mut slopes) = ([T::int(0)], [T::int(0)]);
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
    let mut o = [[T::int(0)]; 4];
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
    let mut o = [[T::int(0)]; 6];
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
    let mut o = [[T::int(0)]; 12];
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
    let h1 = x[1] - x[0];
    let h2 = x[2] - x[1];
    let h3 = x[3] - x[2];
    let s1 = (y[1] - y[0]) / h1;
    let s2 = (y[2] - y[1]) / h2;
    let s3 = (y[3] - y[2]) / h3;
    let p2 = (s1 * h2 + s2 * h1) / (h1 + h2);
    let p3 = (s2 * h3 + s3 * h2) / (h2 + h3);
    let as2 = s2.abs();
    let ss2 = s2.sign1();
    let yp2 = (s1.sign1() + ss2)
        * T::min2(T::min2(s1.abs(), as2), T::c(0.5) * p2.abs());
    let yp3 = (ss2 + s3.sign1())
        * T::min2(T::min2(as2, s3.abs()), T::c(0.5) * p3.abs());
    a[0] = yp2;
    a[1] = (T::int(3) * s2 - T::int(2) * yp2 - yp3) / h2;
    a[2] = (yp2 + yp3 - T::int(2) * s2) / (h2 * h2);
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
    let dx1 = x - x1;
    let dx2 = x - x2;
    let dx3 = x - x3;
    let dx12i = T::int(1) / (x1 - x2);
    let dx13i = T::int(1) / (x1 - x3);
    let dx23i = T::int(1) / (x2 - x3);
    [
        dx2 * dx3 * dx12i * dx13i,
        -(dx1 * dx3 * dx12i * dx23i),
        dx1 * dx2 * dx13i * dx23i,
    ]
}

/// `interp_weights_lp4(x, x1, x2, x3, x4, c1, c2, c3, c4)`
/// (`interp_1d_lib.f90:868-892`); returns `[c1, c2, c3, c4]`.
#[must_use]
pub fn interp_weights_lp4<T: Real>(x: T, x1: T, x2: T, x3: T, x4: T) -> [T; 4] {
    let dx1 = x - x1;
    let dx2 = x - x2;
    let dx3 = x - x3;
    let dx4 = x - x4;
    let dx12i = T::int(1) / (x1 - x2);
    let dx13i = T::int(1) / (x1 - x3);
    let dx14i = T::int(1) / (x1 - x4);
    let dx23i = T::int(1) / (x2 - x3);
    let dx24i = T::int(1) / (x2 - x4);
    let dx34i = T::int(1) / (x3 - x4);
    [
        dx2 * dx3 * dx4 * dx12i * dx13i * dx14i,
        -(dx1 * dx3 * dx4 * dx12i * dx23i * dx24i),
        dx1 * dx2 * dx4 * dx13i * dx23i * dx34i,
        -(dx1 * dx2 * dx3 * dx14i * dx24i * dx34i),
    ]
}
