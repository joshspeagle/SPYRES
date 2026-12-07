//! `interp_2d/private/bipm_db.f90` and `bipm_sg.f90`: piecewise monotonic
//! bicubic interpolation built from `interp_1d`'s `interp_pm`.

use spyres_interp1d::exact::lib_api::{interp_pm, interp_values};
use spyres_interp1d::exact::PM_WORK_SIZE;

use super::{binary_search, Real};

/// `do_mkbipm` (`bipm_db.f90:28-49`): `f1` is `(4,nf2,ny)` with the data in
/// `f(1,:,:)`; fills the interpolant coefficients along `x` for each `y`.
/// Returns `ierr`.
pub fn do_mkbipm<T: Real>(
    x: &[T],
    nx: usize,
    ny: usize,
    f1: &mut [T],
    nf2: usize,
) -> i32 {
    let nwork = PM_WORK_SIZE;
    let mut work = vec![T::zero(); nx * nwork as usize];
    let mut ierr = 0;
    for i in 1..=ny {
        let f = &mut f1[(i - 1) * 4 * nf2..i * 4 * nf2];
        ierr = interp_pm(x, nx, f, nwork, &mut work, "do_mkbipm_db");
        if ierr != 0 {
            break;
        }
    }
    ierr
}

/// `do_evbipm` (`bipm_db.f90:51-118`): evaluates the interpolant at
/// `(xget, yget)`. `fin1` is `fin(4,nf2,ny)`. On error `f` is left
/// unchanged, as upstream leaves its `intent(out)` argument unset.
#[allow(clippy::too_many_arguments)]
pub fn do_evbipm<T: Real>(
    xget: T,
    yget: T,
    x: &[T],
    nx: usize,
    y: &[T],
    ny: usize,
    fin1: &[T],
    nf2: usize,
    f: &mut T,
) -> i32 {
    let nwork = PM_WORK_SIZE;
    let mut work = vec![T::zero(); 4 * nwork as usize];
    let mut ff1 = [T::zero(); 16];
    let fin = |k: usize, ix: i32, j: i32| {
        fin1[(k - 1) + 4 * ((ix as usize - 1) + nf2 * (j as usize - 1))]
    };
    let nx_i = nx as i32;
    let ny_i = ny as i32;
    let ix = binary_search(nx_i, x, 0, xget);
    if ix < 1 || ix >= nx_i {
        return -1;
    }
    let jy = binary_search(ny_i, y, 0, yget);
    if jy < 1 || jy >= ny_i {
        return -1;
    }
    let x0 = x[ix as usize - 1];
    let y0 = y[jy as usize - 1];
    let y1 = y[jy as usize];
    let dx = xget - x0;
    let dy = yget - y0;
    let beta = dy / (y1 - y0);
    let _alfa = T::int(1) - beta;
    let ynew = [yget];
    let jlo = if jy == 1 {
        1
    } else if jy >= ny_i - 1 {
        jy - 2
    } else {
        jy - 1
    };
    let mut ys = [T::zero(); 4];
    for i in 1..=4_i32 {
        let j = jlo + i - 1;
        ys[i as usize - 1] = y[j as usize - 1];
        ff1[4 * (i as usize - 1)] = fin(1, ix, j)
            + dx * (fin(2, ix, j) + dx * (fin(3, ix, j) + dx * fin(4, ix, j)));
    }
    let ierr = interp_pm(&ys, 4, &mut ff1, nwork, &mut work, "do_evbipm_db");
    if ierr != 0 {
        return ierr;
    }
    let mut val = [T::zero()];
    let ierr = interp_values(&ys, 4, &ff1, 1, &ynew, &mut val);
    if ierr != 0 {
        return ierr;
    }
    *f = val[0];
    0
}
