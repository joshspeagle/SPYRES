// SPDX-License-Identifier: GPL-3.0-or-later
//! The opacity tables' bicubic evaluation on one cell whose corner
//! coefficients have been combined beforehand (#2225, K3).
//!
//! The formulas are those of `do_kap_interpolations`
//! (`kap/private/kap_eval_support.f90`), which is linear in the corner
//! coefficients: a weighted sum of tables on one grid is evaluated once on
//! the weighted sum of their coefficients.

use spyres_const::ONE_SIXTH;

const Z36TH: f64 = 1.0 / 36.0;

/// Corner coefficients of a cell: `[c00, c01, c10, c11]` for the corners
/// `(i, j)`, `(i, j + 1)`, `(i + 1, j)`, `(i + 1, j + 1)`, each the four
/// spline coefficients `(f, f_xx, f_yy, f_xxyy)`.
pub type Cell = [[f64; 4]; 4];

/// The corner coefficients of cell `(i, j)` of a table with `ny` points in y,
/// scaled by `w` and added to `acc`.
#[inline]
pub fn accumulate(
    acc: &mut Cell,
    coeffs: &[[f64; 4]],
    ny: usize,
    i: usize,
    j: usize,
    w: f64,
) {
    let at = [
        i * ny + j,
        i * ny + j + 1,
        (i + 1) * ny + j,
        (i + 1) * ny + j + 1,
    ];
    for (a, &k) in acc.iter_mut().zip(&at) {
        for (ac, &c) in a.iter_mut().zip(&coeffs[k]) {
            *ac += w * c;
        }
    }
}

/// `(f, df/dx, df/dy)` at `(x, y)` in the cell `[x0, x1] x [y0, y1]`.
#[allow(clippy::many_single_char_names, clippy::similar_names)]
#[must_use]
pub fn eval(
    c: &Cell,
    x0: f64,
    x: f64,
    x1: f64,
    y0: f64,
    y: f64,
    y1: f64,
) -> (f64, f64, f64) {
    let hx = x1 - x0;
    let hxi = 1.0 / hx;
    let hx2 = hx * hx;
    let xp = (x - x0) * hxi;
    let xpi = 1.0 - xp;
    let xp2 = xp * xp;
    let xpi2 = xpi * xpi;
    let cx = xp * (xp2 - 1.0);
    let cxi = xpi * (xpi2 - 1.0);
    let cxd = 3.0 * xp2 - 1.0;
    let cxdi = -3.0 * xpi2 + 1.0;
    let hy = y1 - y0;
    let hyi = 1.0 / hy;
    let hy2 = hy * hy;
    let yp = (y - y0) * hyi;
    let ypi = 1.0 - yp;
    let yp2 = yp * yp;
    let ypi2 = ypi * ypi;
    let cy = yp * (yp2 - 1.0);
    let cyi = ypi * (ypi2 - 1.0);
    let cyd = 3.0 * yp2 - 1.0;
    let cydi = -3.0 * ypi2 + 1.0;
    let [a, b, d, e] = c; // (i,j), (i,j+1), (i+1,j), (i+1,j+1)
    let f = xpi * (ypi * a[0] + yp * b[0])
        + xp * (ypi * d[0] + yp * e[0])
        + ONE_SIXTH
            * hx2
            * (cxi * (ypi * a[1] + yp * b[1]) + cx * (ypi * d[1] + yp * e[1]))
        + ONE_SIXTH
            * hy2
            * (xpi * (cyi * a[2] + cy * b[2]) + xp * (cyi * d[2] + cy * e[2]))
        + Z36TH
            * hx2
            * hy2
            * (cxi * (cyi * a[3] + cy * b[3]) + cx * (cyi * d[3] + cy * e[3]));
    let fx = hxi * (-(ypi * a[0] + yp * b[0]) + (ypi * d[0] + yp * e[0]))
        + ONE_SIXTH
            * hx
            * (cxdi * (ypi * a[1] + yp * b[1])
                + cxd * (ypi * d[1] + yp * e[1]))
        + ONE_SIXTH
            * hxi
            * hy2
            * (-(cyi * a[2] + cy * b[2]) + (cyi * d[2] + cy * e[2]))
        + Z36TH
            * hx
            * hy2
            * (cxdi * (cyi * a[3] + cy * b[3])
                + cxd * (cyi * d[3] + cy * e[3]));
    let fy = hyi * (xpi * (-a[0] + b[0]) + xp * (-d[0] + e[0]))
        + ONE_SIXTH * hx2 * hyi * (cxi * (-a[1] + b[1]) + cx * (-d[1] + e[1]))
        + ONE_SIXTH
            * hy
            * (xpi * (cydi * a[2] + cyd * b[2])
                + xp * (cydi * d[2] + cyd * e[2]))
        + Z36TH
            * hx2
            * hy
            * (cxi * (cydi * a[3] + cyd * b[3])
                + cx * (cydi * d[3] + cyd * e[3]));
    (f, fx, fy)
}
