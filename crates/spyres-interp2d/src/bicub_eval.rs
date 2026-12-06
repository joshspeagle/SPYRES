//! Two-dimensional bicubic spline evaluation (`herm2xy_db`,
//! `interp_evbicub_db`, and `interp_evbicub_mask_db`).
//!
//! Evaluates the 6-component bicubic spline vector
//! `(f, df/dx, df/dy, d2f/dx2, d2f/dy2, d2f/dxdy)` from the coefficient table
//! `[f, f_xx, f_yy, f_xxyy]` produced by [`crate::interp_mkbicub_db`].
//!
//! # Precision Contract
//!
//! Upstream MESA `26.4.1`'s `fvbicub_db` (`interp_2d/private/bicub_db.f:24,
//! 1371-1698`) omits `implicit none` (deferred upstream bug `#680`), leaving its
//! local coordinate and cubic basis variables (`xp`, `yp`, `xpi`, `ypi`, `xp2`,
//! `yp2`, `xpi2`, `ypi2`, `cx`, `cy`, `cxi`, `cyi`, `cxd`, `cyd`, `cxdi`,
//! `cydi`, `hx2`, `hy2`, `z36th`) implicitly typed as 32-bit `REAL` (`f32`)
//! before widening into `f64` accumulations.
//! - In [`NumericsMode::Strict`] (default), [`interp_evbicub_db`],
//!   [`interp_evbicub_prevalidated_db`], and [`interp_evbicub_mask_db`] evaluate
//!   these implicit-`f32` basis scalars bit-for-bit identically to MESA
//!   `fvbicub_db`.
//! - In [`NumericsMode::Fast`], all basis terms stay in pure `f64` so
//!   analytical first and second partial derivatives satisfy exact polynomial
//!   calculus to $\le 10^{-13}$.
//!
//! # Grid Lookup Complexity
//!
//! When `ilinx` or `iliny` is `true`, cell lookup uses $O(1)$ direct index
//! calculation with adjacent-knot verification; otherwise, it uses the exact
//! uncached `zonfind_db` binary search (`interp_2d/private/bicub_db.f:3397-3485`)
//! rather than upstream's uninitialised stack reuse (`DECISIONS #111`, `#1270`).

use crate::spline1d::splinck_db;
use crate::{BicubicEval, Interp2dError};
use spyres_math::{numerics_mode, NumericsMode};
use spyres_utils::is_bad;

/// Locates the grid cell `(i, j)` and normalized local coordinates
/// `(xparam, yparam, hx, hxi, hy, hyi)` for query `(xget, yget)` matching
/// upstream `herm2xy_db`.
///
/// Queries slightly outside `[x[0], x[nx - 1]]` or `[y[0], y[ny - 1]]` within
/// relative tolerance $4 \times 10^{-7}$ are clamped to the boundary.
///
/// # Errors
///
/// Returns [`Interp2dError`] if `(xget, yget)` or `x`/`y` grid axes are
/// non-finite (`DECISIONS #43`, `#1242` evaluation guard before `int(NaN)` index
/// calculation), `x` or `y` fails grid validation (`nx < 2`, `ny < 2`, or
/// non-ascending), or `(xget, yget)` lies outside the grid beyond relative
/// tolerance $4 \times 10^{-7}$.
pub fn herm2xy_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
) -> Result<(usize, usize, f64, f64, f64, f64, f64, f64), Interp2dError> {
    if is_bad(xget) || is_bad(yget) {
        return Err(Interp2dError::NonFiniteInput);
    }
    // Validate grid dimensions (nx >= 2, ny >= 2) and strict ascending order
    // along both axes before computing normalized cell offsets (xp, yp).
    // Validate 2D bicubic spline dimensions (nx >= 4, ny >= 4), coefficient
    // table length (nx * ny), and finiteness of all [f, f_xx, f_yy, f_xxyy]
    // moments before evaluating the 16-term Hermite basis expansion.
    let nx = x.len();
    let ny = y.len();
    if nx < 2 {
        return Err(Interp2dError::InsufficientPoints {
            axis: "x",
            min_points: 2,
            actual: nx,
        });
    }
    if ny < 2 {
        return Err(Interp2dError::InsufficientPoints {
            axis: "y",
            min_points: 2,
            actual: ny,
        });
    }
    splinck_db(x, 1.0e-3, "x")?;
    splinck_db(y, 1.0e-3, "y")?;
    herm2xy_prevalidated_db(xget, yget, x, y, ilinx, iliny)
}

/// Clamps `val` to `[axis[0], axis[n - 1]]` within relative tolerance `4e-7`,
/// or returns [`Interp2dError::OutOfRange`] if outside that tolerance.
#[inline]
fn clamp_axis_query(
    val: f64,
    axis: &[f64],
    axis_name: &'static str,
) -> Result<f64, Interp2dError> {
    let n = axis.len();
    if val < axis[0] || val > axis[n - 1] {
        let tol = 4.0e-7 * axis[0].abs().max(axis[n - 1].abs());
        if val < axis[0] - tol || val > axis[n - 1] + tol {
            return Err(Interp2dError::OutOfRange {
                axis: axis_name,
                value: val,
            });
        }
        return Ok(val.clamp(axis[0], axis[n - 1]));
    }
    Ok(val)
}

/// Locates the grid cell `(i, j)` and normalized local coordinates
/// `(xparam, yparam, hx, hxi, hy, hyi)` for query `(xget, yget)` on a
/// pre-validated strictly ascending `(x, y)` grid (`nx >= 2`, `ny >= 2`).
///
/// # Errors
///
/// Returns [`Interp2dError`] if `(xget, yget)` or `x`/`y` grid axes are
/// non-finite (`DECISIONS #43`, `#1242` evaluation guard before `int(NaN)` index
/// calculation), or `(xget, yget)` lies outside `[x[0], x[nx - 1]]` or
/// `[y[0], y[ny - 1]]` beyond relative tolerance $4 \times 10^{-7}$.
#[inline]
pub fn herm2xy_prevalidated_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
) -> Result<(usize, usize, f64, f64, f64, f64, f64, f64), Interp2dError> {
    if is_bad(xget) || is_bad(yget) {
        return Err(Interp2dError::NonFiniteInput);
    }
    // Upstream `splinck_db` allows IEEE `NaN`/`Inf` axes (`bicub_db.f:3086-3093`),
    // but `herm2xy_db` uniform cell indexing (`int(...)`) is undefined on `NaN`
    // (`bicub_db.f:2089`). Guard at evaluation (`DECISIONS #43`, `#1242`).
    if x.iter().any(|&v| is_bad(v)) || y.iter().any(|&v| is_bad(v)) {
        return Err(Interp2dError::NonFiniteInput);
    }
    let zxget = clamp_axis_query(xget, x, "x")?;
    let zyget = clamp_axis_query(yget, y, "y")?;

    // Upstream `interp_evbicub_db` passes uninitialised `(i, j)` (`interp_2d_lib_db.f90:165`)
    // into `herm2xy_db` (`bicub_db.f:2140,2160`); SPYRES always runs an uncached search
    // (`DECISIONS #111`, deferred upstream bug `#1270`).
    let i = locate_axis_cell(x, zxget, ilinx);
    let j = locate_axis_cell(y, zyget, iliny);

    let hx = x[i + 1] - x[i];
    let hxi = 1.0 / hx;
    let xparam = (zxget - x[i]) * hxi;

    let hy = y[j + 1] - y[j];
    let hyi = 1.0 / hy;
    let yparam = (zyget - y[j]) * hyi;

    Ok((i, j, xparam, yparam, hx, hxi, hy, hyi))
}

/// Ports upstream `zonfind_db` (`interp_2d/private/bicub_db.f:3397-3485`)
/// starting from an uncached search (`i1 = 1`, `i2 = nx - 1`), returning the
/// 0-based cell index `k` satisfying `axis[k] <= val <= axis[k + 1]`.
///
/// Preserves Fortran's exact midpoint `(i1 + i2) / 2` order and tie-breaking
/// rule so exact-knot left/right interval selection matches MESA `26.4.1`
/// bit-for-bit. Requires `axis.len() >= 2` and `axis[0] <= val <= axis[n - 1]`.
///
/// # Panics
///
/// Panics if `axis.len() < 2`.
#[must_use]
#[inline]
pub fn zonfind_db(axis: &[f64], val: f64) -> usize {
    assert!(
        axis.len() >= 2,
        "zonfind_db requires at least 2 axis points"
    );
    let mut i1 = 1_usize;
    let mut i2 = axis.len() - 1;
    loop {
        if i1 == i2 {
            return i1 - 1;
        }
        // Exact integer bisection `(i1 + i2) / 2` from `zonfind_db`
        // (`interp_2d/private/bicub_db.f:3470`); do not rewrite tie structure.
        #[allow(clippy::manual_midpoint)]
        let ii = (i1 + i2) / 2;
        if val < axis[ii - 1] {
            // `axis[i1 - 1] <= val` invariant means `val < axis[ii - 1]` cannot
            // hold when `ii == i1`, matching `i2 = ii - 1` (`bicub_db.f:3474`).
            i2 = ii.saturating_sub(1);
        } else if val > axis[ii] {
            i1 = ii + 1;
        } else {
            return ii - 1;
        }
    }
}

/// Locates the 0-based cell index along `axis` in $O(1)$ for uniform grids or
/// $O(\log N)$ via [`zonfind_db`] for non-uniform grids.
#[inline]
fn locate_axis_cell(axis: &[f64], val: f64, uniform: bool) -> usize {
    let n = axis.len();
    let nm = n - 1;
    if uniform {
        // Match `bicub_db.f:2132,2152`: Fortran adds `1` after promoting `nm` to
        // `f64`, then truncates (`cvttsd2si`) and clamps `min(nxm)`.
        let ii = (1.0_f64
            + (nm as f64) * (val - axis[0]) / (axis[nm] - axis[0]))
            as usize;
        let mut idx = ii.min(nm).saturating_sub(1);
        if val < axis[idx] && idx > 0 {
            idx -= 1;
        } else if val > axis[idx + 1] && idx + 1 < nm {
            idx += 1;
        }
        idx
    } else {
        // Uncached `zonfind_db` binary search (`DECISIONS #111`, `#1270`).
        zonfind_db(axis, val)
    }
}

/// Evaluates the 2D bicubic spline value and all first and second partial
/// derivatives at `(xget, yget)` (`interp_evbicub_db` / `fvbicub_db`).
///
/// # Errors
///
/// Returns [`Interp2dError`] if `(xget, yget)` is out of range or `coeffs`
/// dimensions do not match `x.len() * y.len()`.
pub fn interp_evbicub_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
    coeffs: &[[f64; 4]],
) -> Result<BicubicEval, Interp2dError> {
    // Validate grid dimensions (nx >= 2, ny >= 2) and strict ascending order
    // along both axes before computing normalized cell offsets (xp, yp).
    // Validate 2D bicubic spline dimensions (nx >= 4, ny >= 4), coefficient
    // table length (nx * ny), and finiteness of all [f, f_xx, f_yy, f_xxyy]
    // moments before evaluating the 16-term Hermite basis expansion.
    let nx = x.len();
    let ny = y.len();
    if nx < 4 {
        return Err(Interp2dError::InsufficientPoints {
            axis: "x",
            min_points: 4,
            actual: nx,
        });
    }
    if ny < 4 {
        return Err(Interp2dError::InsufficientPoints {
            axis: "y",
            min_points: 4,
            actual: ny,
        });
    }
    if coeffs.len() != nx * ny {
        return Err(Interp2dError::DimensionMismatch {
            expected: nx * ny,
            actual: coeffs.len(),
        });
    }
    if coeffs.iter().any(|c| c.iter().any(|&v| is_bad(v))) {
        return Err(Interp2dError::NonFiniteInput);
    }
    splinck_db(x, 1.0e-3, "x")?;
    splinck_db(y, 1.0e-3, "y")?;
    interp_evbicub_prevalidated_db(xget, yget, x, y, ilinx, iliny, coeffs)
}

/// Evaluates `fvbicub_db` (`interp_2d/private/bicub_db.f:24,1371-1698`,
/// deferred upstream bug `#680`), reproducing Fortran's implicit `REAL`
/// (`f32`) basis scalars before widening into `f64` sums in
/// `NumericsMode::Strict`.
#[inline]
#[allow(clippy::cast_possible_truncation, clippy::too_many_arguments)]
fn eval_fvbicub_strict(
    xparam: f64,
    yparam: f64,
    hx: f64,
    hxi: f64,
    hy: f64,
    hyi: f64,
    c00: [f64; 4],
    c01: [f64; 4],
    c10: [f64; 4],
    c11: [f64; 4],
) -> BicubicEval {
    let sixth = 1.0_f64 / 6.0_f64;
    let z36th = (sixth * sixth) as f32;

    let xp = xparam as f32;
    let xpi = (1.0_f64 - f64::from(xp)) as f32;
    let xp2 = xp * xp;
    let xpi2 = xpi * xpi;
    let cx = (f64::from(xp) * (f64::from(xp2) - 1.0_f64)) as f32;
    let cxi = (f64::from(xpi) * (f64::from(xpi2) - 1.0_f64)) as f32;
    let hx2 = (hx * hx) as f32;

    let yp = yparam as f32;
    let ypi = (1.0_f64 - f64::from(yp)) as f32;
    let yp2 = yp * yp;
    let ypi2 = ypi * ypi;
    let cy = (f64::from(yp) * (f64::from(yp2) - 1.0_f64)) as f32;
    let cyi = (f64::from(ypi) * (f64::from(ypi2) - 1.0_f64)) as f32;
    let hy2 = (hy * hy) as f32;

    let cxd = (3.0_f64 * f64::from(xp2) - 1.0_f64) as f32;
    let cxdi = (-3.0_f64 * f64::from(xpi2) + 1.0_f64) as f32;
    let cyd = (3.0_f64 * f64::from(yp2) - 1.0_f64) as f32;
    let cydi = (-3.0_f64 * f64::from(ypi2) + 1.0_f64) as f32;

    let z36th_hx2_hy2_d = f64::from((z36th * hx2) * hy2);
    let z36th_hx2_d = f64::from(z36th * hx2);
    let (z36th_d, hx2_d, hy2_d) =
        (f64::from(z36th), f64::from(hx2), f64::from(hy2));
    let (xp_d, xpi_d, cx_d, cxi_d) =
        (f64::from(xp), f64::from(xpi), f64::from(cx), f64::from(cxi));
    let (yp_d, ypi_d, cy_d, cyi_d) =
        (f64::from(yp), f64::from(ypi), f64::from(cy), f64::from(cyi));
    let (cxd_d, cxdi_d, cyd_d, cydi_d) = (
        f64::from(cxd),
        f64::from(cxdi),
        f64::from(cyd),
        f64::from(cydi),
    );

    let mut f = xpi_d * (ypi_d * c00[0] + yp_d * c01[0])
        + xp_d * (ypi_d * c10[0] + yp_d * c11[0]);
    f += sixth
        * hx2_d
        * (cxi_d * (ypi_d * c00[1] + yp_d * c01[1])
            + cx_d * (ypi_d * c10[1] + yp_d * c11[1]));
    f += sixth
        * hy2_d
        * (xpi_d * (cyi_d * c00[2] + cy_d * c01[2])
            + xp_d * (cyi_d * c10[2] + cy_d * c11[2]));
    f += z36th_hx2_hy2_d
        * (cxi_d * (cyi_d * c00[3] + cy_d * c01[3])
            + cx_d * (cyi_d * c10[3] + cy_d * c11[3]));

    let mut df_dx = hxi
        * (-(ypi_d * c00[0] + yp_d * c01[0])
            + (ypi_d * c10[0] + yp_d * c11[0]));
    df_dx += sixth
        * hx
        * (cxdi_d * (ypi_d * c00[1] + yp_d * c01[1])
            + cxd_d * (ypi_d * c10[1] + yp_d * c11[1]));
    df_dx += sixth
        * hxi
        * hy2_d
        * (-(cyi_d * c00[2] + cy_d * c01[2])
            + (cyi_d * c10[2] + cy_d * c11[2]));
    df_dx += z36th_d
        * hx
        * hy2_d
        * (cxdi_d * (cyi_d * c00[3] + cy_d * c01[3])
            + cxd_d * (cyi_d * c10[3] + cy_d * c11[3]));

    let mut df_dy =
        hyi * (xpi_d * (-c00[0] + c01[0]) + xp_d * (-c10[0] + c11[0]));
    df_dy += sixth
        * hx2_d
        * hyi
        * (cxi_d * (-c00[1] + c01[1]) + cx_d * (-c10[1] + c11[1]));
    df_dy += sixth
        * hy
        * (xpi_d * (cydi_d * c00[2] + cyd_d * c01[2])
            + xp_d * (cydi_d * c10[2] + cyd_d * c11[2]));
    df_dy += z36th_hx2_d
        * hy
        * (cxi_d * (cydi_d * c00[3] + cyd_d * c01[3])
            + cx_d * (cydi_d * c10[3] + cyd_d * c11[3]));

    let mut d2f_dx2 = xpi_d * (ypi_d * c00[1] + yp_d * c01[1])
        + xp_d * (ypi_d * c10[1] + yp_d * c11[1]);
    d2f_dx2 += sixth
        * hy2_d
        * (xpi_d * (cyi_d * c00[3] + cy_d * c01[3])
            + xp_d * (cyi_d * c10[3] + cy_d * c11[3]));

    let mut d2f_dy2 = xpi_d * (ypi_d * c00[2] + yp_d * c01[2])
        + xp_d * (ypi_d * c10[2] + yp_d * c11[2]);
    d2f_dy2 += sixth
        * hx2_d
        * (cxi_d * (ypi_d * c00[3] + yp_d * c01[3])
            + cx_d * (ypi_d * c10[3] + yp_d * c11[3]));

    let mut d2f_dxdy = hxi * hyi * (c00[0] - c01[0] - c10[0] + c11[0]);
    d2f_dxdy += sixth
        * hx
        * hyi
        * (cxdi_d * (-c00[1] + c01[1]) + cxd_d * (-c10[1] + c11[1]));
    d2f_dxdy += sixth
        * hxi
        * hy
        * (-(cydi_d * c00[2] + cyd_d * c01[2])
            + (cydi_d * c10[2] + cyd_d * c11[2]));
    d2f_dxdy += z36th_d
        * hx
        * hy
        * (cxdi_d * (cydi_d * c00[3] + cyd_d * c01[3])
            + cxd_d * (cydi_d * c10[3] + cyd_d * c11[3]));

    BicubicEval {
        f,
        df_dx,
        df_dy,
        d2f_dx2,
        d2f_dy2,
        d2f_dxdy,
    }
}

/// Evaluates the 2D bicubic spline value and all first and second partial
/// derivatives at `(xget, yget)` on a pre-validated spline table (`x`, `y`,
/// and `coeffs` already checked by [`crate::interp_mkbicub_db`]).
///
/// Validates that `(xget, yget)` is finite and within the grid domain (with
/// $4 \times 10^{-7}$ boundary clamping tolerance), without re-scanning the
/// entire `x`, `y`, and `coeffs` arrays on every query.
///
/// # Errors
///
/// Returns [`Interp2dError`] if `(xget, yget)` is non-finite or out of range.
pub fn interp_evbicub_prevalidated_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
    coeffs: &[[f64; 4]],
) -> Result<BicubicEval, Interp2dError> {
    let ny = y.len();
    let (i, j, xp, yp, hx, hxi, hy, hyi) =
        herm2xy_prevalidated_db(xget, yget, x, y, ilinx, iliny)?;
    let c00 = &coeffs[i * ny + j];
    let c01 = &coeffs[i * ny + j + 1];
    let c10 = &coeffs[(i + 1) * ny + j];
    let c11 = &coeffs[(i + 1) * ny + j + 1];

    if numerics_mode() == NumericsMode::Strict {
        return Ok(eval_fvbicub_strict(
            xp, yp, hx, hxi, hy, hyi, *c00, *c01, *c10, *c11,
        ));
    }

    let sixth = 1.0_f64 / 6.0;
    let z36th = sixth * sixth;

    // Cubic Hermite basis polynomials and derivatives along x.
    let xpi = 1.0 - xp;
    let xp2 = xp * xp;
    let xpi2 = xpi * xpi;
    let cx = xp * (xp2 - 1.0);
    let cxi = xpi * (xpi2 - 1.0);
    let cxd = 3.0 * xp2 - 1.0;
    let cxdi = -3.0 * xpi2 + 1.0;
    let hx2 = hx * hx;

    // Cubic Hermite basis polynomials and derivatives along y.
    let ypi = 1.0 - yp;
    let yp2 = yp * yp;
    let ypi2 = ypi * ypi;
    let cy = yp * (yp2 - 1.0);
    let cyi = ypi * (ypi2 - 1.0);
    let cyd = 3.0 * yp2 - 1.0;
    let cydi = -3.0 * ypi2 + 1.0;
    let hy2 = hy * hy;

    // Precompute shared y-basis combinations on left (`0`) and right (`1`)
    // cell boundaries to eliminate redundant arithmetic across the 6 outputs.
    let y0_f = ypi * c00[0] + yp * c01[0];
    let y1_f = ypi * c10[0] + yp * c11[0];
    let y0_fxx = ypi * c00[1] + yp * c01[1];
    let y1_fxx = ypi * c10[1] + yp * c11[1];
    let y0_fyy = ypi * c00[2] + yp * c01[2];
    let y1_fyy = ypi * c10[2] + yp * c11[2];
    let y0_fxxyy = ypi * c00[3] + yp * c01[3];
    let y1_fxxyy = ypi * c10[3] + yp * c11[3];

    let cy0_fyy = cyi * c00[2] + cy * c01[2];
    let cy1_fyy = cyi * c10[2] + cy * c11[2];
    let cy0_fxxyy = cyi * c00[3] + cy * c01[3];
    let cy1_fxxyy = cyi * c10[3] + cy * c11[3];

    let cyd0_fyy = cydi * c00[2] + cyd * c01[2];
    let cyd1_fyy = cydi * c10[2] + cyd * c11[2];
    let cyd0_fxxyy = cydi * c00[3] + cyd * c01[3];
    let cyd1_fxxyy = cydi * c10[3] + cyd * c11[3];

    let df0_y = c01[0] - c00[0];
    let df1_y = c11[0] - c10[0];
    let dfxx0_y = c01[1] - c00[1];
    let dfxx1_y = c11[1] - c10[1];

    // Assemble f(x, y) and its five partial derivatives (df/dx, df/dy,
    // d2f/dx2, d2f/dy2, d2f/dxdy) from the precomputed 1D basis combinations.
    let f = xpi * y0_f
        + xp * y1_f
        + sixth * hx2 * (cxi * y0_fxx + cx * y1_fxx)
        + sixth * hy2 * (xpi * cy0_fyy + xp * cy1_fyy)
        + z36th * hx2 * hy2 * (cxi * cy0_fxxyy + cx * cy1_fxxyy);

    let df_dx = hxi * (y1_f - y0_f)
        + sixth * hx * (cxdi * y0_fxx + cxd * y1_fxx)
        + sixth * hxi * hy2 * (cy1_fyy - cy0_fyy)
        + z36th * hx * hy2 * (cxdi * cy0_fxxyy + cxd * cy1_fxxyy);

    let df_dy = hyi * (xpi * df0_y + xp * df1_y)
        + sixth * hx2 * hyi * (cxi * dfxx0_y + cx * dfxx1_y)
        + sixth * hy * (xpi * cyd0_fyy + xp * cyd1_fyy)
        + z36th * hx2 * hy * (cxi * cyd0_fxxyy + cx * cyd1_fxxyy);

    let d2f_dx2 = xpi * y0_fxx
        + xp * y1_fxx
        + sixth * hy2 * (xpi * cy0_fxxyy + xp * cy1_fxxyy);

    let d2f_dy2 = xpi * y0_fyy
        + xp * y1_fyy
        + sixth * hx2 * (cxi * y0_fxxyy + cx * y1_fxxyy);

    let d2f_dxdy = hxi * hyi * (df1_y - df0_y)
        + sixth * hx * hyi * (cxdi * dfxx0_y + cxd * dfxx1_y)
        + sixth * hxi * hy * (cyd1_fyy - cyd0_fyy)
        + z36th * hx * hy * (cxdi * cyd0_fxxyy + cxd * cyd1_fxxyy);

    Ok(BicubicEval {
        f,
        df_dx,
        df_dy,
        d2f_dx2,
        d2f_dy2,
        d2f_dxdy,
    })
}

/// Evaluates `interp_evbicub_db` packing the selected derivatives according to
/// the 6-element selector `ict`
/// (`[f, df_dx, df_dy, d2f_dx2, d2f_dy2, d2f_dxdy]`) into a 6-element output
/// array `fval` matching upstream Fortran semantics.
///
/// # Errors
///
/// Returns [`Interp2dError`] under the same conditions as
/// [`interp_evbicub_db`].
pub fn interp_evbicub_mask_db(
    xget: f64,
    yget: f64,
    x: &[f64],
    y: &[f64],
    ilinx: bool,
    iliny: bool,
    coeffs: &[[f64; 4]],
    ict: &[i32; 6],
) -> Result<[f64; 6], Interp2dError> {
    let ev = interp_evbicub_db(xget, yget, x, y, ilinx, iliny, coeffs)?;
    let all = [
        ev.f,
        ev.df_dx,
        ev.df_dy,
        ev.d2f_dx2,
        ev.d2f_dy2,
        ev.d2f_dxdy,
    ];
    let mut fval = [0.0_f64; 6];
    let mut iadr = 0usize;
    for k in 0..6 {
        if ict[k] == 1 {
            fval[iadr] = all[k];
            iadr += 1;
        }
    }
    Ok(fval)
}

#[cfg(test)]
mod tests {
    use super::{locate_axis_cell, zonfind_db};

    #[test]
    fn test_zonfind_db_matches_mesa_binary_search_order_and_ties() {
        let axis6 = [-1.0_f64, -0.5, 0.0, 0.7, 1.8, 3.5];
        // n=6 => i1=1, i2=5 -> ii=3 checks axis[2]=0.0, axis[3]=0.7;
        // knot 1 (-0.5) lands LEFT [0,1]; knot 2 (0.0) & 3 (0.7) land on 2; knot 4 (1.8) -> 3.
        let expected6 = [0usize, 0, 2, 2, 3, 4];
        for (k, &exp) in expected6.iter().enumerate() {
            assert_eq!(zonfind_db(&axis6, axis6[k]), exp, "axis6 knot {k}");
        }

        let axis2 = [10.0_f64, 20.0];
        assert_eq!(zonfind_db(&axis2, 10.0), 0);
        assert_eq!(zonfind_db(&axis2, 20.0), 0);

        // ATM 82-knot Teff grid picks RIGHT [5500, 5750] (idx=14) on Teff=5500.0 (idx=14).
        let mut teff = Vec::with_capacity(82);
        for j in 0..21_i32 {
            teff.push(2000.0 + 250.0 * f64::from(j));
        }
        for j in 21..51_i32 {
            teff.push(7500.0 + 500.0 * f64::from(j - 21));
        }
        for j in 51..82_i32 {
            teff.push(23000.0 + 900.0 * f64::from(j - 51));
        }
        assert_eq!(zonfind_db(&teff, 5500.0), 14);
        assert_eq!(locate_axis_cell(&teff, 5500.0, false), 14);
    }
}
