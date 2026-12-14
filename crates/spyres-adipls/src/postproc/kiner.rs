// SPDX-License-Identifier: GPL-3.0-or-later
//! Kinetic energy integration (`kiner.n.d.f`).

use spyres_const::PI4;
use spyres_math::{f_add_mesa, f_div_mesa, f_mul_mesa};

use crate::error::AdiplsError;
use crate::gensr::{lir, vinta_checked, LirState};
use crate::model::AmdlAa;
use crate::rhs::sp_radial_eps;
use crate::tap::{AdiplsTapEvent, AdiplsTapObserver, NoopTapObserver};

/// Result returned by [`kiner`] and [`kiner_with_observer`]
/// (`adipls/adipack.c/adipls/kiner.n.d.f:83`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct KinerOutput {
    /// Normalization squared displacement `ynorm`.
    pub ynorm: f64,
    /// Normalized dimensionless kinetic energy `ekin`.
    pub ekin: f64,
}

/// Compute dimensionless mode kinetic energy integral `ekin` and normalization
/// `ynorm`, matching `kiner` (`adipls/adipack.c/adipls/kiner.n.d.f:1-85`).
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when `nn == 0` (`kiner.n.d.f:83`, #1483),
/// [`AdiplsError::InvalidModel`] when upstream leaves `wrk(2, nn)` or `SAVE`
/// `yi(1:2)` unset on a `vinta` early exit or `lir` `-1` return (`#1191`,
/// `#169`), or propagates [`AdiplsError::UnsetAmdlRow`] /
/// [`AdiplsError::InvalidAmdlIndex`] from `aa`. Slice lengths are the
/// caller's contract and are not checked.
#[allow(clippy::too_many_arguments)]
pub fn kiner(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    iekinr: i32,
    eprufl: f64,
) -> Result<KinerOutput, AdiplsError> {
    let mut obs = NoopTapObserver;
    kiner_with_observer(x, y, aa, el, iy, nn, iplneq, iekinr, eprufl, &mut obs)
}

/// Compute mode kinetic energy integral and emit [`AdiplsTapEvent::Kiner`],
/// matching `kiner` (`adipls/adipack.c/adipls/kiner.n.d.f:1-85`).
///
/// # Errors
/// Returns [`AdiplsError::Solver`] when `nn == 0` (`kiner.n.d.f:83`, #1483),
/// [`AdiplsError::InvalidModel`] when upstream leaves `wrk(2, nn)` or `SAVE`
/// `yi(1:2)` unset on a `vinta` early exit or `lir` `-1` return (`#1191`,
/// `#169`), or propagates [`AdiplsError`] from `aa`. Slice lengths are the
/// caller's contract and are not checked.
///
/// # Panics
///
/// When `y` is shorter than `(nn - 1) * iy + 2` (caller contract).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn kiner_with_observer(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    iekinr: i32,
    eprufl: f64,
    observer: &mut (impl AdiplsTapObserver + ?Sized),
) -> Result<KinerOutput, AdiplsError> {
    kiner_with_state(
        x,
        y,
        aa,
        el,
        iy,
        nn,
        iplneq,
        iekinr,
        eprufl,
        &mut LirState::default(),
        observer,
    )
}

/// [`kiner_with_observer`] with the scan cursor of its `lir` call supplied by
/// the caller, which upstream keeps between calls (`lir.d.f:41`).
///
/// # Errors
/// As [`kiner_with_observer`].
///
/// # Panics
/// As [`kiner_with_observer`].
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn kiner_with_state(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    iekinr: i32,
    eprufl: f64,
    lir_state: &mut LirState,
    observer: &mut (impl AdiplsTapObserver + ?Sized),
) -> Result<KinerOutput, AdiplsError> {
    // `kiner.n.d.f:83` reads `wrk(2, nn)` before `common/worksp/` is set when
    // `nn = 0` (#1483); `:73` tests `y1`, which is `save`d and so unset only
    // on the first call. The slice lengths below are the caller's
    // dimension contract (`y(iy, nn)`, `aa(ia, nn)`).
    if nn == 0 {
        return Err(AdiplsError::Solver {
            routine: "kiner",
            message:
                "nn = 0 reads wrk(2,0) outside worksp (kiner.n.d.f:83, #1483)"
                    .to_string(),
        });
    }
    assert!(
        y.len() >= (nn - 1) * iy + 2,
        "kiner: y({}) must cover nn = {nn}, iy = {iy}",
        y.len()
    );

    let mut wrk1 = vec![0.0_f64; nn];
    let mut wrk2 = vec![0.0_f64; nn];
    let (elli, mut y1) = compute_kiner_integrand(
        x, y, aa, el, iy, nn, iplneq, eprufl, &mut wrk1,
    )?;

    if !vinta_checked(x, &wrk1, &mut wrk2, nn, 1, 1) {
        // `kiner.n.d.f:19, 68, 83`, `vinta.d.f:51-52, 66, 96` (`#1191`,
        // `#169`): `vinta` exits early without setting `wrk(2, nn)`,
        // so upstream reads stale `common/worksp/` memory.
        return Err(AdiplsError::InvalidModel {
            message: format!(
                "kiner vinta early exit on non-monotonic or degenerate grid \
                 (nn={nn}, x[0]={}, x[nn-1]={}) leaves wrk(2, nn) unset \
                 (#1191, #169)",
                x[0],
                x[nn - 1],
            ),
        });
    }

    let ynorm = if iekinr == 1 {
        let mut yi = [0.0_f64; 2];
        let inter = lir(1.0_f64, x, &mut yi, y, 2, iy, nn, 1, lir_state);
        if inter < 0 {
            // `kiner.n.d.f:25, 76-82`, `lir.d.f:51, 60, 68, 101-102` (`#1191`,
            // `#169`): `lir` returns `-1` without setting `yi(1:2)`,
            // so upstream reads unset/stale `SAVE` `.bss` memory.
            return Err(AdiplsError::InvalidModel {
                message: format!(
                    "kiner iekinr=1 with lir inter={inter} \
                     (nn={nn}, x[0]={}, x[nn-1]={}) leaves SAVE yi unset \
                     (#1191, #169)",
                    x[0],
                    x[nn - 1],
                ),
            });
        }
        if el <= sp_radial_eps() {
            yi[0] * yi[0]
        } else {
            // `kiner.n.d.o` +0x6a8..+0x6b8: `yi(2)` is the destination of
            // both products and the product of the sum (#1606).
            f_add_mesa(
                f_mul_mesa(yi[1], f_mul_mesa(yi[1], elli)),
                yi[0] * yi[0],
            )
        }
    } else {
        if y1 == 0.0_f64 {
            y1 = 1.0_f64;
        }
        y1 * y1
    };

    // `kiner.n.d.o` +0x6f8, +0x6fc: `ynorm` is the destination of the
    // product.
    let ekin = f_div_mesa(wrk2[nn - 1], f_mul_mesa(ynorm, PI4));
    observer.on_tap(AdiplsTapEvent::Kiner { el, ynorm, ekin });
    Ok(KinerOutput { ynorm, ekin })
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn compute_kiner_integrand(
    x: &[f64],
    y: &[f64],
    aa: &AmdlAa,
    el: f64,
    iy: usize,
    nn: usize,
    iplneq: i32,
    eprufl: f64,
    wrk1: &mut [f64],
) -> Result<(f64, f64), AdiplsError> {
    let mut y1 = 0.0_f64;
    let mut elli = 0.0_f64;

    if iplneq == 1 {
        elli = 1.0_f64 / (el * el);
        let a5 = aa.row(5)?;
        for n in 0..nn {
            y1 = y[n * iy];
            let mut y2 = y[n * iy + 1];
            if y1.abs() < eprufl {
                y1 = 0.0_f64;
            }
            if y2.abs() < eprufl {
                y2 = 0.0_f64;
            }
            // `kiner.n.d.o` +0x1ce..+0x214: `elli*y2` (destination `elli`,
            // `Inf*0` at `el = 0`), then `y2*(...)`, the sum keeps it as
            // destination and `aa(5,n)` is the destination of the last
            // product (#1606).
            wrk1[n] = f_mul_mesa(
                a5[n],
                f_add_mesa(f_mul_mesa(y2, f_mul_mesa(elli, y2)), y1 * y1),
            );
        }
    } else if el > sp_radial_eps() {
        elli = 1.0_f64 / (el * (el + 1.0_f64));
        let a1 = aa.row(1)?;
        let a5 = aa.row(5)?;
        let a10 = aa.row(10)?;
        for n in 0..nn {
            y1 = y[n * iy];
            let mut y2 = y[n * iy + 1];
            if y1.abs() < eprufl {
                y1 = 0.0_f64;
            }
            if y2.abs() < eprufl {
                y2 = 0.0_f64;
            }
            let xx = x[n];
            // `kiner.n.d.o` +0x384..+0x43a: `elli*(y2*y2)` with `elli` as
            // destination, the running product as destination of each
            // factor, and `xx` as destination of the last one (#1606).
            let sum = f_add_mesa(f_mul_mesa(elli, y2 * y2), y1 * y1);
            wrk1[n] = f_mul_mesa(
                xx,
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(f_mul_mesa(sum, a1[n]), a5[n]),
                        a10[n],
                    ),
                    xx,
                ),
            );
        }
    } else {
        let a1 = aa.row(1)?;
        let a5 = aa.row(5)?;
        let a10 = aa.row(10)?;
        for n in 0..nn {
            let xx = x[n];
            y1 = y[n * iy];
            // `kiner.n.d.o` +0x4da..+0x568: same order as the nonradial case.
            wrk1[n] = f_mul_mesa(
                xx,
                f_mul_mesa(
                    f_mul_mesa(
                        f_mul_mesa(f_mul_mesa(y1 * y1, a1[n]), a5[n]),
                        a10[n],
                    ),
                    xx,
                ),
            );
        }
    }

    Ok((elli, y1))
}
