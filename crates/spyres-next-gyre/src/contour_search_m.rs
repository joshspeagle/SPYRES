// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `contour_search_m` (`gyre/gyre/src/search/contour_search_m.fypp`):
//! the nonadiabatic `CONTOUR` search. The discriminant is evaluated on the
//! complex grid `omega_re` x `omega_im`; each intersection of a zero
//! contour of its real part with one of its imaginary part seeds a pair of
//! starting frequencies for the proximity search.

use std::sync::atomic::{AtomicI32, Ordering};

use crate::context::StateC;
use crate::contour_map_m::ContourMap;
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::mode::Mode;
use crate::nad::NadBvp;
use crate::par::NumPar;
use crate::prox::{eval_discrim_st, prox_search_pairs};
use crate::rad::GyreTap;
use crate::util::{log_on, FLine, SystemClock};
use crate::GyreError;

/// `contour_search_m`'s `integer, save :: id_m = 0`
/// (`gyre/gyre/src/search/contour_search_m.fypp:44`): process-wide, and
/// separate from the counters of the other searches.
static ID_M: AtomicI32 = AtomicI32::new(0);

/// `contour_search(bp, omega_re, omega_im, omega_min, omega_max, i, nm_p,
/// process_mode)` (`gyre/gyre/src/search/contour_search_m.fypp:56-92`);
/// `i` is the mode-parameter index used in the contour dump file name.
///
/// # Errors
///
/// BVP, mode-construction and HDF5 errors; upstream `ASSERT`/`ABORT`s.
#[allow(clippy::too_many_arguments)]
pub fn contour_search<'a>(
    bp: &mut NadBvp<'a>,
    omega_re: &[f64],
    omega_im: &[f64],
    omega_min: f64,
    omega_max: f64,
    i: i32,
    nm_p: &NumPar,
    tap: &mut dyn GyreTap,
    process_mode: &mut dyn FnMut(&Mode<'a>, i32, ExtR) -> Result<(), GyreError>,
) -> Result<(), GyreError> {
    let (omega_in_a, omega_in_b, id_in) =
        find_isects(bp, omega_re, omega_im, i, nm_p, tap)?;
    prox_search_pairs(
        bp,
        &omega_in_a,
        &omega_in_b,
        &id_in,
        omega_min,
        omega_max,
        nm_p,
        tap,
        process_mode,
    )
}

/// `eval_discrim(bp, state_ct(omega, omega_r=omega_r), discrim)`.
fn discrim(
    bp: &mut NadBvp<'_>,
    omega: Cplx,
    omega_r: f64,
    tap: &mut dyn GyreTap,
) -> Result<ExtC, GyreError> {
    eval_discrim_st(bp, &StateC { omega, omega_r }, tap)
}

/// The starting pairs and ids of [`find_isects`].
type Isects = (Vec<Cplx>, Vec<Cplx>, Vec<i32>);

/// `find_isects_(bp, omega_re, omega_im, i, nm_p, omega_in_a, omega_in_b,
/// id_in)` (`gyre/gyre/src/search/contour_search_m.fypp:96-259`).
fn find_isects(
    bp: &mut NadBvp<'_>,
    omega_re: &[f64],
    omega_im: &[f64],
    i: i32,
    nm_p: &NumPar,
    tap: &mut dyn GyreTap,
) -> Result<Isects, GyreError> {
    if log_on("INFO") {
        FLine::new().a("Evaluating discriminant").write();
    }
    let n_omega_re = omega_re.len();
    let n_omega_im = omega_im.len();
    let mut discrim_map = Vec::with_capacity(n_omega_re * n_omega_im);
    let mut n_percent = 0;
    let clock = SystemClock::start();
    for (j_im, &w_im) in omega_im.iter().enumerate() {
        for (j_re, &w_re) in omega_re.iter().enumerate() {
            discrim_map.push(discrim(bp, Cplx::new(w_re, w_im), w_re, tap)?);
            if log_on("DEBUG") {
                // FLOOR(100._RD*((j_im-1)*n_omega_re+j_re)/(n_omega_re*n_omega_im))
                // (:147), with 1-based j_re, j_im
                let k = i32::try_from(j_im * n_omega_re + j_re + 1).map_err(
                    |_| GyreError::Abort("discriminant map too large"),
                )?;
                let n =
                    i32::try_from(n_omega_re * n_omega_im).map_err(|_| {
                        GyreError::Abort("discriminant map too large")
                    })?;
                let i_percent = floor_i32(100.0 * f64::from(k) / f64::from(n));
                if i_percent > n_percent {
                    FLine::new()
                        .a("Percent complete: ")
                        .x(1)
                        .i0(i_percent)
                        .write();
                    n_percent = i_percent;
                }
            }
        }
    }
    if log_on("INFO") {
        FLine::new()
            .x(2)
            .a("Time elapsed :")
            .f(clock.elapsed(), 10, 3)
            .x(1)
            .a("s")
            .write_slash();
    }
    // Create the contour map (:166-178)
    let mut omega_in_a = Vec::new();
    let mut omega_in_b = Vec::new();
    let mut id_in = Vec::new();
    let cm = {
        // process_isect_ (:190-219)
        let mut process_isect = |omega_a_re: Cplx,
                                 omega_b_re: Cplx,
                                 omega_a_im: Cplx,
                                 omega_b_im: Cplx|
         -> Result<(), GyreError> {
            let id = ID_M.fetch_add(1, Ordering::Relaxed) + 1;
            omega_in_a.push(omega_init(
                bp,
                tap,
                omega_a_re,
                omega_b_re,
                Part::Im,
            )?);
            omega_in_b.push(omega_init(
                bp,
                tap,
                omega_a_im,
                omega_b_im,
                Part::Re,
            )?);
            id_in.push(id);
            Ok(())
        };
        ContourMap::new(omega_re, omega_im, &discrim_map, &mut process_isect)?
    };
    // Dump the map (:182)
    cm.dump(nm_p, i)?;
    Ok((omega_in_a, omega_in_b, id_in))
}

/// `FLOOR(x)` to a default integer, for the finite, in-range values of the
/// progress percentage.
#[allow(clippy::cast_possible_truncation)]
fn floor_i32(x: f64) -> i32 {
    x.floor() as i32
}

#[derive(Clone, Copy)]
enum Part {
    Re,
    Im,
}

/// `omega_init_(omega_a, omega_b, part)`
/// (`gyre/gyre/src/search/contour_search_m.fypp:223-257`): the point of the
/// segment where the real (`'re'`) or imaginary (`'im'`) part of the
/// discriminant changes sign.
fn omega_init(
    bp: &mut NadBvp<'_>,
    tap: &mut dyn GyreTap,
    omega_a: Cplx,
    omega_b: Cplx,
    part: Part,
) -> Result<Cplx, GyreError> {
    let discrim_a = discrim(bp, omega_a, omega_a.re, tap)?;
    let discrim_b = discrim(bp, omega_b, omega_b.re, tap)?;
    let (p_a, p_b) = match part {
        Part::Re => (discrim_a.real_part(), discrim_b.real_part()),
        Part::Im => (discrim_a.imag_part(), discrim_b.imag_part()),
    };
    // Fortran's unary minus binds after the division: -(a/(b - a))
    let w = (-(p_a / (p_b - p_a))).to_real();
    // omega_init = (1._RD-w)*omega_a + w*omega_b (:251). Each real*complex
    // product is the full complex product with a zero imaginary part; the
    // sum adds the real parts as (a + b) and the imaginary parts as (b + a)
    // (contour_search_m.o, omega_init_ +0x207 to +0x294).
    let pa = Cplx::real_mul(1.0 - w, omega_a);
    let pb = Cplx::real_mul(w, omega_b);
    Ok(Cplx::new(pa.re + pb.re, pb.im + pa.im))
}
