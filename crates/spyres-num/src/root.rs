//! Bracketed and derivative-assisted root-finding with implicit autodiff.
//!
//! Ports `num/private/mod_root.f90` (`do_look_for_brackets`,
//! `do_safe_root_with_brackets`, `do_safe_root_with_guess`) into Safe Rust in
//! `f64` precision and adds [`safe_root_dual`] for implicit differentiation of
//! $f(x^*(p), p) = 0$ via the implicit function theorem:
//! $$\frac{\partial x^*}{\partial p_m}
//!   = -\left(\frac{\partial f}{\partial x}\right)^{-1}
//!     \frac{\partial f}{\partial p_m}$$
//!
//! # Safeguards & Error Handling
//!
//! - [`look_for_brackets`] is `do_look_for_brackets` as upstream writes it:
//!   no bounds and no finiteness tests, with the default-integer `2**i` of
//!   the reference object (see [`gfortran_pow2_i32`], #669).
//! - [`safe_root_with_brackets`] delegates to
//!   [`crate::brent::eval_brent_safe_zero`], which has no iteration cap
//!   (`mod_root.f90:27-45`, #667).
//! - [`safe_root_with_guess`] tries guarded Newton steps before bracketing.

use crate::brent::eval_brent_safe_zero;
use crate::NumError;
use spyres_autodiff::{f_max_mesa, DualOrder1};

/// Bracket pair `((x1, x3), (y1, y3))` returned by [`look_for_brackets`].
pub type BracketPair = ((f64, f64), (f64, f64));

/// The default-integer `2**i` (`i >= 1`) as gfortran compiles it in the
/// MESA 26.4.1 reference objects, converted to `real(dp)` for `(2**i)*dx`.
///
/// `__mod_root_MOD_do_look_for_brackets` (`libnum.a` `mod_root.o`,
/// `+0x1cb..+0x29a`) and `__mod_solout_root_MOD_do_solout_brackets`
/// (`mod_solout_root.o`, `+0x245..+0x33e`) compute `2**i` for `i <= 31` as a
/// 32-bit `shl` of `1` followed by `cvtsi2sd`, so `i = 31` gives
/// `-2147483648`, and for `i > 31` multiply `dx` by `0.0` (#669). Upstream's
/// integer overflow is reproduced from the object rather than rejected.
pub(crate) fn gfortran_pow2_i32(i: usize) -> f64 {
    match u32::try_from(i) {
        // Bit 31 of the 32-bit `shl` wraps to `i32::MIN`.
        Ok(shift) if shift <= 31 => f64::from(1_i32.wrapping_shl(shift)),
        _ => 0.0,
    }
}

/// `do_look_for_brackets` as upstream writes it
/// (`num/private/mod_root.f90:168-256`): starting from `x1 = x3 = x`, widen
/// by `jump = 2**i*dx` for `i = 1..imax`, moving both ends at `i = 1` and
/// then the end whose value is nearer zero, until `y1*y3 <= 0`. No bounds,
/// no finiteness test (a NaN value just fails `y1*y3 <= 0`), and `dx` is
/// used with its sign.
///
/// # Errors
///
/// Propagates an error from `func` (upstream returns on `ierr /= 0`), and
/// returns [`NumError::BracketingFailed`] after `imax` tries
/// (`ierr = -1`). Upstream evaluates `2**i` in default 32-bit integer;
/// the jump for `i >= 31` follows the reference object through
/// [`gfortran_pow2_i32`] (#669).
pub fn look_for_brackets<F>(
    x: f64,
    dx: f64,
    mut func: F,
    imax: usize,
) -> Result<BracketPair, NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    let mut y1 = 0.0_f64;
    let mut y3 = 0.0_f64;
    let mut x1 = x;
    let mut x3 = x;
    for i in 1..=imax {
        // `jump = (2**i)*dx` (`num/private/mod_root.f90:199`).
        let jump = gfortran_pow2_i32(i) * dx;
        let (move_x1, move_x3);
        if i == 1 {
            x1 -= jump;
            x3 += jump;
            move_x1 = true;
            move_x3 = true;
        } else if y1 > 0.0 {
            if y1 < y3 {
                x1 -= jump;
                move_x1 = true;
                move_x3 = false;
            } else {
                x3 += jump;
                move_x3 = true;
                move_x1 = false;
            }
        } else if y1 > y3 {
            x1 -= jump;
            move_x1 = true;
            move_x3 = false;
        } else {
            x3 += jump;
            move_x3 = true;
            move_x1 = false;
        }
        if move_x1 {
            y1 = func(x1)?.0;
        }
        if move_x3 {
            y3 = func(x3)?.0;
        }
        if y1 * y3 <= 0.0 {
            return Ok(((x1, x3), (y1, y3)));
        }
    }
    Err(NumError::BracketingFailed(
        "failed to bracket root in look_for_brackets",
    ))
}

/// Finds a root $x \in [\min(x_1, x_3), \max(x_1, x_3)]$ of $f(x) = 0$ by
/// delegating to [`eval_brent_safe_zero`] with relative tolerance `1e-14`,
/// matching `do_safe_root_with_brackets` in `num/private/mod_root.f90:27-45`.
/// Like upstream, it does no sign check of its own, and `imax` is unused.
///
/// # Errors
///
/// Returns whatever [`eval_brent_safe_zero`] returns, and any error from
/// `func`.
pub fn safe_root_with_brackets<F>(
    mut func: F,
    x1_in: f64,
    x3_in: f64,
    y1_in: f64,
    y3_in: f64,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    // `do_safe_root_with_brackets` ignores `imax`
    // (`num/private/mod_root.f90:42-43`).
    let _ = imax;
    eval_brent_safe_zero(
        x1_in,
        x3_in,
        1.0e-14,
        epsx,
        epsy,
        |x| Ok(func(x)?.0),
        y1_in,
        y3_in,
    )
}

/// `do_safe_root` (`num/private/mod_root.f90:258-275`):
/// `eval_brent_safe_zero(x1_in, x3_in, 1d-14, epsx, epsy, f, y1_in, y3_in)`.
/// `x_guess` and `imax` are unused upstream.
///
/// # Errors
///
/// Errors of [`eval_brent_safe_zero`] and `func`.
#[allow(clippy::too_many_arguments)]
pub fn do_safe_root<F>(
    func: F,
    _x_guess: f64,
    x1_in: f64,
    x3_in: f64,
    y1_in: f64,
    y3_in: f64,
    _imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    let mut func = func;
    eval_brent_safe_zero(
        x1_in,
        x3_in,
        1.0e-14,
        epsx,
        epsy,
        |x| Ok(func(x)?.0),
        y1_in,
        y3_in,
    )
}

/// `safe_root` (`num/public/num_safe_root.dek:75-95`): `do_safe_root` with
/// `x_guess = arg_not_provided`.
///
/// # Errors
///
/// Errors of [`do_safe_root`].
#[allow(clippy::too_many_arguments)]
pub fn safe_root<F>(
    func: F,
    x1: f64,
    x3: f64,
    y1: f64,
    y3: f64,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    // arg_not_provided = -9d99 (const_def)
    do_safe_root(func, -9.0e99, x1, x3, y1, y3, imax, epsx, epsy)
}

/// `safe_root_with_initial_guess` (`num/public/num_safe_root.dek:98-118`).
///
/// # Errors
///
/// Errors of [`do_safe_root`].
#[allow(clippy::too_many_arguments)]
pub fn safe_root_with_initial_guess<F>(
    func: F,
    x_guess: f64,
    x1: f64,
    x3: f64,
    y1: f64,
    y3: f64,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    do_safe_root(func, x_guess, x1, x3, y1, y3, imax, epsx, epsy)
}

/// `do_safe_root_with_guess` (`num/private/mod_root.f90:47-164`): up to
/// `newt_imax` Newton steps from `x_guess`, then Brent on a bracket.
///
/// As upstream (#663): no bounds or clamp on `x`; the only convergence test
/// is `abs(y) < max(epsy, abs(dydx)*epsx)` (`:102`); Newton stops on an
/// `f` error, on `dydx == 0` or when `abs(y)` grows (`:89-108`), and
/// continues through NaN values as the Fortran comparisons do. Newton
/// records `x1, y1` (for `y < 0`) or `x3, y3` and marks only `have_x1` or
/// `have_x3` (`:109-114`). Without both `x1` and `x3`, [`look_for_brackets`]
/// starts from `x_guess` (`:118-127`); otherwise `f(x1)` and `f(x3)` are
/// evaluated again unless the caller supplied `y1`/`y3` (`:131-147`), and the
/// pair goes to [`safe_root_with_brackets`] with no sign check (`:150`).
/// Returns `(x, f(x))` where upstream returns `x`.
///
/// # Errors
///
/// Propagates an error from `func` outside the Newton steps, from
/// [`look_for_brackets`] or from [`safe_root_with_brackets`], where upstream
/// returns with `ierr /= 0`.
#[allow(clippy::too_many_arguments)]
pub fn safe_root_with_guess<F>(
    mut func: F,
    x_guess: f64,
    dx: f64,
    x1_in: Option<f64>,
    x3_in: Option<f64>,
    y1_in: Option<f64>,
    y3_in: Option<f64>,
    newt_imax: usize,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    // `have_x1 = (x1 /= arg_not_provided)` etc. (`:80-83`).
    let mut have_x1 = x1_in.is_some();
    let mut have_x3 = x3_in.is_some();
    let have_y1 = y1_in.is_some();
    let have_y3 = y3_in.is_some();
    let mut x1 = x1_in.unwrap_or(0.0);
    let mut x3 = x3_in.unwrap_or(0.0);
    let mut y1 = y1_in.unwrap_or(0.0);
    let mut y3 = y3_in.unwrap_or(0.0);
    let mut x = x_guess;
    let mut absy_prev = 0.0_f64;

    for i in 1..=newt_imax {
        // `if (ierr /= 0) ... exit ! try safe_root` (`:89-96`).
        let Ok((y, dydx)) = func(x) else {
            break;
        };
        let absy = y.abs();
        // `maxsd` of `mod_root.o` (`__mod_root_MOD_do_safe_root_with_guess
        // +0x18e`): the destination is `abs(dydx)*epsx`.
        if absy < f_max_mesa(dydx.abs() * epsx, epsy) {
            return Ok((x, y));
        }
        if dydx == 0.0 {
            break;
        }
        if i > 1 && absy > absy_prev {
            break;
        }
        absy_prev = absy;
        if y < 0.0 {
            x1 = x;
            y1 = y;
            have_x1 = true;
        } else {
            x3 = x;
            y3 = y;
            have_x3 = true;
        }
        x -= y / dydx;
    }

    if !(have_x1 && have_x3) {
        ((x1, x3), (y1, y3)) = look_for_brackets(x_guess, dx, &mut func, imax)?;
    } else {
        if !have_y1 {
            y1 = func(x1)?.0;
        }
        if !have_y3 {
            y3 = func(x3)?.0;
        }
    }

    safe_root_with_brackets(func, x1, x3, y1, y3, imax, epsx, epsy)
}

/// `safe_root_without_brackets` (`num/public/num_safe_root.dek:120-144`):
/// [`safe_root_with_guess`] with no brackets and
/// `newt_imax = min(imax, newt_imax)` (`:143`).
///
/// # Errors
///
/// Propagates any error from [`safe_root_with_guess`].
pub fn safe_root_without_brackets<F>(
    func: F,
    x_guess: f64,
    dx: f64,
    newt_imax: usize,
    imax: usize,
    epsx: f64,
    epsy: f64,
) -> Result<(f64, f64), NumError>
where
    F: FnMut(f64) -> Result<(f64, f64), NumError>,
{
    safe_root_with_guess(
        func,
        x_guess,
        dx,
        None,
        None,
        None,
        None,
        imax.min(newt_imax),
        imax,
        epsx,
        epsy,
    )
}

/// Solves for the root $x^*(p) \in [x_1, x_3]$ of $f(x, p) = 0$ and propagates
/// first-order forward-mode dual numbers [`DualOrder1<K>`] via the implicit
/// function theorem:
/// $$\frac{\partial x^*}{\partial p_m}
///   = -\left(\frac{\partial f}{\partial x}(x^*, p)\right)^{-1}
///     \frac{\partial f}{\partial p_m}(x^*, p)$$
///
/// Here:
/// - `f_primal(x)` evaluates $(f(x, p), \partial f/\partial x(x, p))$ at the
///   primal parameter vector $p$.
/// - `f_param_dual(x_star)` evaluates $f(x^*, p)$ as a [`DualOrder1<K>`] at
///   fixed $x = x^*$ with respect to the $K$ parameters $p$.
///
/// # Errors
///
/// Propagates any root-finding error or returns [`NumError::NonFiniteValue`]
/// if $\partial f/\partial x(x^*, p) = 0$.
pub fn safe_root_dual<const K: usize, FPrimal, FDual>(
    mut f_primal: FPrimal,
    mut f_param_dual: FDual,
    x1: f64,
    x3: f64,
    epsx: f64,
    epsy: f64,
) -> Result<DualOrder1<K>, NumError>
where
    FPrimal: FnMut(f64) -> Result<(f64, f64), NumError>,
    FDual: FnMut(f64) -> DualOrder1<K>,
{
    let (y1, _) = f_primal(x1)?;
    let (y3, _) = f_primal(x3)?;
    let (x_star, _) = eval_brent_safe_zero(
        x1,
        x3,
        1.0e-14,
        epsx,
        epsy,
        |x| Ok(f_primal(x)?.0),
        y1,
        y3,
    )?;
    let (_, df_dx) = f_primal(x_star)?;
    if df_dx == 0.0 || !df_dx.is_finite() {
        return Err(NumError::NonFiniteValue(
            "zero or non-finite df/dx at root in safe_root_dual",
        ));
    }
    let f_p = f_param_dual(x_star);
    let mut d1 = [0.0_f64; K];
    for m in 0..K {
        d1[m] = -f_p.d1[m] / df_dx;
    }
    Ok(DualOrder1::new(x_star, d1))
}
