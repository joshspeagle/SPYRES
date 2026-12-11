// SPDX-License-Identifier: GPL-3.0-or-later
//! Interpolant setup and bicubic evaluation helpers of the `weaklib` rate
//! table (`rates/private/weaklib_tables.f90`, `#1301`).
//!
//! `weaklib_rate_table` holds `data(4, num_T9, num_lYeRho, 3)` (Fortran,
//! column-major) with the three tabulated quantities `ldecay`, `lcapture`
//! and `lneutrino` in the last index. [`WeaklibRateTable`] keeps the same
//! layout in one `Vec`; [`WeaklibRateTable::index`] is the 0-based offset of
//! `data(m + 1, n + 1, j + 1, ii + 1)`.
//!
//! `weak_bicubic` (`rates_def.f90:242`) is `.false.` and nothing in MESA
//! 26.4.1 sets it, so the bicubic routines are only reachable by a user
//! program that writes the module variable; the flag is an argument here.

use std::fmt;

use spyres_interp1d::{interp_pm, Interp1dError};
use spyres_interp2d::{interp_mkbicub_db, BicubicBc, Interp2dError};

/// `i_ldecay` (`weaklib_tables.f90:25`), 1-based last index of `data`.
pub const I_LDECAY: usize = 1;
/// `i_lcapture` (`weaklib_tables.f90:26`).
pub const I_LCAPTURE: usize = 2;
/// `i_lneutrino` (`weaklib_tables.f90:27`).
pub const I_LNEUTRINO: usize = 3;

/// Error of the interpolant setup routines (`ierr /= 0` upstream).
#[derive(Debug, Clone, PartialEq)]
pub enum WeaklibSetupError {
    /// `interp_pm` failed in `create_pm_T9_interpolant`
    /// (`weaklib_tables.f90:110-111`).
    Pm(Interp1dError),
    /// `interp_mkbicub_db` failed in `create_bicubic_interpolant`
    /// (`weaklib_tables.f90:174-178`).
    Bicubic(Interp2dError),
    /// A table with fewer than two points on an axis: `find_location`
    /// reads `T9s(0)` or `lYeRhos(0)` (`weaklib_tables.f90:276-290`),
    /// outside the array (deferred issue #1442).
    TooFewPoints,
    /// `x_alfa` outside `[0, 1]` in `setup_for_linear_interp`, where
    /// upstream calls `mesa_error` (`weaklib_tables.f90:416-422`).
    XAlfa(f64),
}

impl fmt::Display for WeaklibSetupError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Pm(e) => write!(f, "interp_pm failed: {e}"),
            Self::Bicubic(e) => write!(f, "interp_mkbicub_db failed: {e}"),
            Self::TooFewPoints => {
                write!(f, "weaklib table has fewer than two points on an axis")
            }
            Self::XAlfa(v) => write!(f, "weaklib: x_alfa {v} outside [0, 1]"),
        }
    }
}

impl std::error::Error for WeaklibSetupError {}

/// `type weaklib_rate_table` (`weaklib_tables.f90:22-34`).
#[derive(Debug, Clone, PartialEq)]
pub struct WeaklibRateTable {
    /// `num_T9`.
    pub num_t9: usize,
    /// `num_lYeRho`.
    pub num_ly_e_rho: usize,
    /// `T9s(num_T9)`.
    pub t9s: Vec<f64>,
    /// `lYeRhos(num_lYeRho)`.
    pub ly_e_rhos: Vec<f64>,
    /// `data(4, num_T9, num_lYeRho, 3)`, column-major.
    pub data: Vec<f64>,
}

impl WeaklibRateTable {
    /// `new_weaklib_rate_table` (`weaklib_tables.f90:50-65`). Upstream
    /// `allocate`s `data` and leaves it unset; here it is zero-filled, and
    /// every caller writes `data(1, :, :, :)` before `setup`.
    #[must_use]
    pub fn new(t9s: &[f64], ly_e_rhos: &[f64]) -> Self {
        Self {
            num_t9: t9s.len(),
            num_ly_e_rho: ly_e_rhos.len(),
            t9s: t9s.to_vec(),
            ly_e_rhos: ly_e_rhos.to_vec(),
            data: vec![0.0; 4 * t9s.len() * ly_e_rhos.len() * 3],
        }
    }

    /// 0-based offset of `data(m + 1, n + 1, j + 1, ii + 1)`.
    #[must_use]
    pub fn index(&self, m: usize, n: usize, j: usize, ii: usize) -> usize {
        m + 4 * (n + self.num_t9 * (j + self.num_ly_e_rho * ii))
    }
}

/// `setup_weaklib_table` (`weaklib_tables.f90:68-183`); `ii` runs over the
/// three tabulated quantities.
///
/// Upstream assigns `ierr` in every pass of the `do ii` loop, so an error of
/// an earlier pass is lost when a later one succeeds (`:73-79`); the result
/// here is the last pass's, as upstream (deferred issue #1441).
///
/// # Errors
/// The error of the last pass (`create_pm_T9_interpolant` or
/// `create_bicubic_interpolant`).
pub fn setup_weaklib_table(
    table: &mut WeaklibRateTable,
    weak_bicubic: bool,
) -> Result<(), WeaklibSetupError> {
    let mut ierr = Ok(());
    for ii in 0..3 {
        ierr = if weak_bicubic {
            create_bicubic_interpolant(table, ii)
        } else {
            create_pm_t9_interpolant(table, ii)
        };
    }
    ierr
}

/// `create_pm_T9_interpolant` (`weaklib_tables.f90:83-123`): piecewise
/// monotonic interpolation in `T9` for each `lYeRho`; `ii` is 0-based.
///
/// # Errors
/// [`WeaklibSetupError::Pm`] if `interp_pm` fails; upstream then returns
/// at once, leaving the columns before it already replaced (`:110-111`).
pub fn create_pm_t9_interpolant(
    table: &mut WeaklibRateTable,
    ii: usize,
) -> Result<(), WeaklibSetupError> {
    let nx = table.num_t9;
    let x = table.t9s.clone();
    for j in 0..table.num_ly_e_rho {
        let f1: Vec<f64> = (0..nx)
            .map(|m| table.data[table.index(0, m, j, ii)])
            .collect();
        let f = interp_pm(&x, &f1).map_err(WeaklibSetupError::Pm)?;
        for (n, fn_) in f.iter().enumerate() {
            for (m, &v) in fn_.iter().enumerate() {
                let at = table.index(m, n, j, ii);
                table.data[at] = v;
            }
        }
    }
    Ok(())
}

/// `create_bicubic_interpolant` (`weaklib_tables.f90:126-181`): "not a
/// knot" boundary conditions on all four edges; `ii` is 0-based.
///
/// # Errors
/// [`WeaklibSetupError::Bicubic`] if `interp_mkbicub_db` fails; upstream
/// then still copies the work array back into `data` (`:171-176`), which
/// holds the unchanged input when the setup fails before any output.
pub fn create_bicubic_interpolant(
    table: &mut WeaklibRateTable,
    ii: usize,
) -> Result<(), WeaklibSetupError> {
    let (nt, ny) = (table.num_t9, table.num_ly_e_rho);
    let zero_y = vec![0.0; ny];
    let zero_x = vec![0.0; nt];
    // `f3(j,k,m) = data(j,k,m,ii)` and only `f3(1,:,:)` is read by
    // `interp_mkbicub_db`; its z array runs over (T9, lYeRho) row-major.
    let z: Vec<f64> = (0..nt)
        .flat_map(|k| (0..ny).map(move |m| (k, m)))
        .map(|(k, m)| table.data[table.index(0, k, m, ii)])
        .collect();
    let (coeffs, _, _) = interp_mkbicub_db(
        &table.t9s,
        &table.ly_e_rhos,
        &z,
        BicubicBc::NotAKnot,
        &zero_y,
        BicubicBc::NotAKnot,
        &zero_y,
        BicubicBc::NotAKnot,
        &zero_x,
        BicubicBc::NotAKnot,
        &zero_x,
    )
    .map_err(WeaklibSetupError::Bicubic)?;
    for k in 0..nt {
        for m in 0..ny {
            for (j, &v) in coeffs[k * ny + m].iter().enumerate() {
                let at = table.index(j, k, m, ii);
                table.data[at] = v;
            }
        }
    }
    Ok(())
}

/// Location and factors set by `setup_for_bicubic_interpolations`
/// (`weaklib_tables.f90:294-338`), 0-based `ix`, `jy`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct BicubicFactors {
    /// `ix`: `x0 = T9s(ix)`.
    pub ix: usize,
    /// `jy`: `y0 = lYeRhos(jy)`.
    pub jy: usize,
    /// `hx = x1 - x0`.
    pub hx: f64,
    /// `hxi`.
    pub hxi: f64,
    /// `hx2`.
    pub hx2: f64,
    /// `xp`.
    pub xp: f64,
    /// `xpi`.
    pub xpi: f64,
    /// `cx`.
    pub cx: f64,
    /// `cxi`.
    pub cxi: f64,
    /// `cxd`.
    pub cxd: f64,
    /// `cxdi`.
    pub cxdi: f64,
    /// `hy = y1 - y0`.
    pub hy: f64,
    /// `hyi`.
    pub hyi: f64,
    /// `hy2`.
    pub hy2: f64,
    /// `yp`.
    pub yp: f64,
    /// `ypi`.
    pub ypi: f64,
    /// `cy`.
    pub cy: f64,
    /// `cyi`.
    pub cyi: f64,
    /// `cyd`.
    pub cyd: f64,
    /// `cydi`.
    pub cydi: f64,
}

/// `find_location` (`weaklib_tables.f90:268-292`): 0-based `(ix, jy)` with
/// `x0 <= T9 <= x1` and `y0 <= lYeRho <= y1`.
fn find_location(
    table: &WeaklibRateTable,
    t9: f64,
    ly_e_rho: f64,
) -> Result<(usize, usize), WeaklibSetupError> {
    if table.num_t9 < 2 || table.num_ly_e_rho < 2 {
        return Err(WeaklibSetupError::TooFewPoints);
    }
    // Fortran `ix = num_T9 - 1` (1-based); the loop is `do i = 2, num_T9-1`.
    let mut ix = table.num_t9 - 1;
    for i in 2..table.num_t9 {
        if t9 > table.t9s[i - 1] {
            continue;
        }
        ix = i - 1;
        break;
    }
    let mut jy = table.num_ly_e_rho - 1;
    for j in 2..table.num_ly_e_rho {
        if ly_e_rho > table.ly_e_rhos[j - 1] {
            continue;
        }
        jy = j - 1;
        break;
    }
    Ok((ix - 1, jy - 1))
}

/// `setup_for_bicubic_interpolations` (`weaklib_tables.f90:294-338`).
///
/// # Errors
/// [`WeaklibSetupError::TooFewPoints`] where upstream indexes `T9s(0)`.
pub fn setup_for_bicubic_interpolations(
    table: &WeaklibRateTable,
    t9: f64,
    ly_e_rho: f64,
) -> Result<BicubicFactors, WeaklibSetupError> {
    let (ix, jy) = find_location(table, t9, ly_e_rho)?;
    let (x0, x1) = (table.t9s[ix], table.t9s[ix + 1]);
    let (y0, y1) = (table.ly_e_rhos[jy], table.ly_e_rhos[jy + 1]);

    let hx = x1 - x0;
    let hxi = 1.0 / hx;
    let hx2 = hx * hx;

    let xp = (t9 - x0) * hxi;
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

    let yp = (ly_e_rho - y0) * hyi;
    let ypi = 1.0 - yp;
    let yp2 = yp * yp;
    let ypi2 = ypi * ypi;

    let cy = yp * (yp2 - 1.0);
    let cyi = ypi * (ypi2 - 1.0);
    let cyd = 3.0 * yp2 - 1.0;
    let cydi = -3.0 * ypi2 + 1.0;

    Ok(BicubicFactors {
        ix,
        jy,
        hx,
        hxi,
        hx2,
        xp,
        xpi,
        cx,
        cxi,
        cxd,
        cxdi,
        hy,
        hyi,
        hy2,
        yp,
        ypi,
        cy,
        cyi,
        cyd,
        cydi,
    })
}

/// `do_bicubic_interpolations` (`weaklib_tables.f90:340-407`): returns
/// `(fval, df_dx, df_dy)` for quantity `ii` (0-based). The expression order
/// is upstream's.
#[must_use]
pub fn do_bicubic_interpolations(
    table: &WeaklibRateTable,
    ii: usize,
    s: &BicubicFactors,
) -> (f64, f64, f64) {
    let one_sixth = 1.0 / 6.0;
    let z36th = 1.0 / 36.0;
    let (ix, jy) = (s.ix, s.jy);
    let fin = |m: usize, dx: usize, dy: usize| -> f64 {
        table.data[table.index(m, ix + dx, jy + dy, ii)]
    };
    let (xp, xpi, yp, ypi) = (s.xp, s.xpi, s.yp, s.ypi);
    let (hx, hxi, hx2, hy, hyi, hy2) = (s.hx, s.hxi, s.hx2, s.hy, s.hyi, s.hy2);
    let (cx, cxi, cxd, cxdi) = (s.cx, s.cxi, s.cxd, s.cxdi);
    let (cy, cyi, cyd, cydi) = (s.cy, s.cyi, s.cyd, s.cydi);

    let fval = xpi * (ypi * fin(0, 0, 0) + yp * fin(0, 0, 1))
        + xp * (ypi * fin(0, 1, 0) + yp * fin(0, 1, 1))
        + one_sixth
            * hx2
            * (cxi * (ypi * fin(1, 0, 0) + yp * fin(1, 0, 1))
                + cx * (ypi * fin(1, 1, 0) + yp * fin(1, 1, 1)))
        + one_sixth
            * hy2
            * (xpi * (cyi * fin(2, 0, 0) + cy * fin(2, 0, 1))
                + xp * (cyi * fin(2, 1, 0) + cy * fin(2, 1, 1)))
        + z36th
            * hx2
            * hy2
            * (cxi * (cyi * fin(3, 0, 0) + cy * fin(3, 0, 1))
                + cx * (cyi * fin(3, 1, 0) + cy * fin(3, 1, 1)));

    let df_dx = hxi
        * (-(ypi * fin(0, 0, 0) + yp * fin(0, 0, 1))
            + (ypi * fin(0, 1, 0) + yp * fin(0, 1, 1)))
        + one_sixth
            * hx
            * (cxdi * (ypi * fin(1, 0, 0) + yp * fin(1, 0, 1))
                + cxd * (ypi * fin(1, 1, 0) + yp * fin(1, 1, 1)))
        + one_sixth
            * hxi
            * hy2
            * (-(cyi * fin(2, 0, 0) + cy * fin(2, 0, 1))
                + (cyi * fin(2, 1, 0) + cy * fin(2, 1, 1)))
        + z36th
            * hx
            * hy2
            * (cxdi * (cyi * fin(3, 0, 0) + cy * fin(3, 0, 1))
                + cxd * (cyi * fin(3, 1, 0) + cy * fin(3, 1, 1)));

    let df_dy = hyi
        * (xpi * (-fin(0, 0, 0) + fin(0, 0, 1))
            + xp * (-fin(0, 1, 0) + fin(0, 1, 1)))
        + one_sixth
            * hx2
            * hyi
            * (cxi * (-fin(1, 0, 0) + fin(1, 0, 1))
                + cx * (-fin(1, 1, 0) + fin(1, 1, 1)))
        + one_sixth
            * hy
            * (xpi * (cydi * fin(2, 0, 0) + cyd * fin(2, 0, 1))
                + xp * (cydi * fin(2, 1, 0) + cyd * fin(2, 1, 1)))
        + z36th
            * hx2
            * hy
            * (cxi * (cydi * fin(3, 0, 0) + cyd * fin(3, 0, 1))
                + cx * (cydi * fin(3, 1, 0) + cyd * fin(3, 1, 1)));

    (fval, df_dx, df_dy)
}

/// Result of [`interpolate_weaklib_table`]: upstream's six `intent(out)`
/// values and `ierr`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WeaklibInterp {
    /// `lambda`.
    pub lambda: f64,
    /// `dlambda_dlnT`.
    pub dlambda_dln_t: f64,
    /// `dlambda_dlnRho`.
    pub dlambda_dln_rho: f64,
    /// `Qneu`.
    pub qneu: f64,
    /// `dQneu_dlnT`.
    pub dqneu_dln_t: f64,
    /// `dQneu_dlnRho`.
    pub dqneu_dln_rho: f64,
    /// `ierr` of the last `do_*_interp` call (`-1` when the linear `lneutrino`
    /// value is bad, `weaklib_tables.f90:478-480`).
    pub ierr: i32,
}

/// Linear-interpolation weights of `setup_for_linear_interp`
/// (`weaklib_tables.f90:409-453`), 0-based cell.
struct LinearCell {
    ix: usize,
    jy: usize,
    x0: f64,
    x1: f64,
    y0: f64,
    y1: f64,
    x_alfa: f64,
    x_beta: f64,
    y_alfa: f64,
    y_beta: f64,
}

/// `do_linear_interp` (`weaklib_tables.f90:455-493`) for quantity `ii`.
fn do_linear_interp(
    table: &WeaklibRateTable,
    ii: usize,
    c: &LinearCell,
) -> (f64, f64, f64, i32) {
    let f = |dx: usize, dy: usize| {
        table.data[table.index(0, c.ix + dx, c.jy + dy, ii)]
    };
    let fx0 = c.y_alfa * f(0, 0) + c.y_beta * f(0, 1);
    let fx1 = c.y_alfa * f(1, 0) + c.y_beta * f(1, 1);
    let fy0 = c.x_alfa * f(0, 0) + c.x_beta * f(1, 0);
    let fy1 = c.x_alfa * f(0, 1) + c.x_beta * f(1, 1);
    let fval = c.x_alfa * fx0 + c.x_beta * fx1;
    let df_dx = (fx1 - fx0) / (c.x1 - c.x0);
    let df_dy = (fy1 - fy0) / (c.y1 - c.y0);
    let ierr = if spyres_utils::is_bad(fval) { -1 } else { 0 };
    (fval, df_dx, df_dy, ierr)
}

/// `interpolate_weaklib_table(table, T9, lYeRho, lambda, dlambda_dlnT,
/// dlambda_dlnRho, Qneu, dQneu_dlnT, dQneu_dlnRho, ierr)`
/// (`rates/private/weaklib_tables.f90:185-495`), with the module variable
/// `weak_bicubic` (`rates/public/rates_def.f90:242`) as an argument: the
/// bicubic path (`:213-231`, [`setup_for_bicubic_interpolations`],
/// [`do_bicubic_interpolations`]) or the linear one (`:215, 233-244`), then
/// `lambda`, `Qneu` and their derivatives (`:248-264`).
///
/// # Errors
/// [`WeaklibSetupError::TooFewPoints`] where `find_location` reads
/// `T9s(0)` (deferred `#1442`), and [`WeaklibSetupError::XAlfa`] for the
/// `x_alfa` outside `[0, 1]` that upstream stops on with `mesa_error`
/// (`:416-422`).
pub fn interpolate_weaklib_table(
    table: &WeaklibRateTable,
    t9: f64,
    ly_e_rho: f64,
    weak_bicubic: bool,
) -> Result<WeaklibInterp, WeaklibSetupError> {
    let mut ierr = 0;
    let mut chan = [(0.0, 0.0, 0.0); 3];
    if weak_bicubic {
        // weaklib_tables.f90:213-231
        let s = setup_for_bicubic_interpolations(table, t9, ly_e_rho)?;
        for (ii, out) in chan.iter_mut().enumerate() {
            *out = do_bicubic_interpolations(table, ii, &s);
            ierr = 0;
        }
    } else {
        // setup_for_linear_interp (weaklib_tables.f90:409-453)
        let (ix, jy) = find_location(table, t9, ly_e_rho)?;
        let (x0, x1) = (table.t9s[ix], table.t9s[ix + 1]);
        let (y0, y1) = (table.ly_e_rhos[jy], table.ly_e_rhos[jy + 1]);
        let x_beta = (t9 - x0) / (x1 - x0);
        let x_alfa = 1.0 - x_beta;
        if x_alfa < 0.0 || x_alfa > 1.0 {
            return Err(WeaklibSetupError::XAlfa(x_alfa));
        }
        let y_beta = (ly_e_rho - y0) / (y1 - y0);
        let y_alfa = 1.0 - y_beta;
        // :427-440 only writes diagnostics (the mesa_error is commented out).
        let c = LinearCell {
            ix,
            jy,
            x0,
            x1,
            y0,
            y1,
            x_alfa,
            x_beta,
            y_alfa,
            y_beta,
        };
        for (ii, out) in chan.iter_mut().enumerate() {
            let (v, dx, dy, e) = do_linear_interp(table, ii, &c);
            *out = (v, dx, dy);
            ierr = e;
        }
    }
    let [(ldecay, d_ldecay_dt9, d_ldecay_dly), (lcapture, d_lcapture_dt9, d_lcapture_dly), (lneutrino, d_lneutrino_dt9, d_lneutrino_dly)] =
        chan;
    // weaklib_tables.f90:248-264
    let ln10 = spyres_const::LN10;
    let decay = spyres_math::exp10(ldecay);
    let capture = spyres_math::exp10(lcapture);
    let lambda = decay + capture;
    let dlambda_dln_t =
        ln10 * t9 * (decay * d_ldecay_dt9 + capture * d_lcapture_dt9);
    let dlambda_dln_rho = decay * d_ldecay_dly + capture * d_lcapture_dly;
    let qneu = spyres_math::exp10(lneutrino) / lambda;
    let dqneu_dln_t =
        ln10 * t9 * qneu * d_lneutrino_dt9 - dlambda_dln_t * qneu / lambda;
    let dqneu_dln_rho =
        qneu * d_lneutrino_dly - dlambda_dln_rho * qneu / lambda;
    Ok(WeaklibInterp {
        lambda,
        dlambda_dln_t,
        dlambda_dln_rho,
        qneu,
        dqneu_dln_t,
        dqneu_dln_rho,
        ierr,
    })
}
