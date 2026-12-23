// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `minmod_search_m` (`gyre/gyre/src/search/minmod_search_m.fypp`):
//! the nonadiabatic `MINMOD` search. Local minima of the discriminant
//! modulus on the real frequency scan are refined by golden-section
//! minimization, and the minima seed a proximity search.

use std::sync::atomic::{AtomicI32, Ordering};

use crate::context::StateC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::minim_m::solve_minim;
use crate::mode::Mode;
use crate::nad::NadBvp;
use crate::par::NumPar;
use crate::prox::{eval_discrim_st, prox_search};
use crate::rad::GyreTap;
use crate::root_m::RootOpts;
use crate::search::Stat;
use crate::util::{log_on, FLine, SystemClock};
use crate::GyreError;

/// `minmod_search_m`'s `integer, save :: id_m = 0`
/// (`gyre/gyre/src/search/minmod_search_m.fypp:44`): process-wide, and
/// separate from the counters of the other searches.
static ID_M: AtomicI32 = AtomicI32::new(0);

/// `eval_discrim(bp, state_ct(CMPLX(omega_r), omega_r=omega_r), discrim)`
/// then `abs(discrim)`.
fn discrim_abs(
    bp: &mut NadBvp<'_>,
    omega_r: f64,
    tap: &mut dyn GyreTap,
) -> Result<ExtR, GyreError> {
    let st = StateC {
        omega: Cplx::new(omega_r, 0.0),
        omega_r,
    };
    Ok(eval_discrim_st(bp, &st, tap)?.abs())
}

/// The minimum brackets of `find_brackets_`: indices `i` (0-based) of
/// `omega` with `discrim(i)` below both neighbours, and `discrim`.
struct Brackets {
    i_brack: Vec<usize>,
    discrim: Vec<ExtR>,
}

/// `find_brackets_(bp, omega, ...)`
/// (`gyre/gyre/src/search/minmod_search_m.fypp:218-297`).
fn find_brackets(
    bp: &mut NadBvp<'_>,
    omega: &[f64],
    tap: &mut dyn GyreTap,
) -> Result<Brackets, GyreError> {
    if log_on("INFO") {
        FLine::new().a("Evaluating discriminant").write();
    }
    let clock = SystemClock::start();
    let mut discrim = Vec::with_capacity(omega.len());
    for &w in omega {
        let d = discrim_abs(bp, w, tap)?;
        if log_on("DEBUG") {
            FLine::new()
                .x(2)
                .e(w, 24, 16)
                .x(2)
                .f(d.fraction(), 19, 16)
                .x(2)
                .iw(d.exponent(), 7)
                .write();
        }
        discrim.push(d);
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
    // Find minimum brackets (:272-281)
    let mut i_brack = Vec::new();
    for i in 1..omega.len().saturating_sub(1) {
        if discrim[i].lt(discrim[i - 1]) && discrim[i].lt(discrim[i + 1]) {
            i_brack.push(i);
        }
    }
    Ok(Brackets { i_brack, discrim })
}

/// `minmod_search(bp, omega, omega_min, omega_max, nm_p, process_mode)`
/// (`gyre/gyre/src/search/minmod_search_m.fypp:56-214`).
///
/// # Errors
///
/// BVP and mode-construction errors; upstream `ASSERT`/`ABORT`s;
/// [`GyreError::UndefinedUpstream`] when a minimization fails: upstream
/// then skips the bracket with `cycle in_loop` (`:121-124`) but still passes
/// every element of `omega_in` and `id_in` to `prox_search` (`:135`), so it
/// reads the unset elements of the freshly allocated arrays.
#[allow(clippy::too_many_arguments)]
pub fn minmod_search<'a>(
    bp: &mut NadBvp<'a>,
    omega: &[f64],
    omega_min: f64,
    omega_max: f64,
    nm_p: &NumPar,
    tap: &mut dyn GyreTap,
    process_mode: &mut dyn FnMut(&Mode<'a>, i32, ExtR) -> Result<(), GyreError>,
) -> Result<(), GyreError> {
    let br = find_brackets(bp, omega, tap)?;
    let golden_r = bp.cx.k.math.golden_r;
    let n_in = br.i_brack.len();
    let mut omega_in = Vec::with_capacity(n_in);
    let mut id_in = Vec::with_capacity(n_in);
    let mut unset = false;
    for &i in &br.i_brack {
        let (omega_a, omega_b, omega_c) =
            (omega[i - 1], omega[i], omega[i + 1]);
        // eval_discrim_x_ (:143-178)
        let mut eval = |x: ExtR| -> Result<(ExtR, Stat), GyreError> {
            let omega_r = x.to_real();
            if omega_r >= omega_min && omega_r <= omega_max {
                Ok((discrim_abs(bp, omega_r, tap)?, Stat::Ok))
            } else {
                Ok((ExtR::from_real(0.0), Stat::OmegaDomain))
            }
        };
        let r = solve_minim(
            &mut eval,
            [
                ExtR::from_real(omega_a),
                ExtR::from_real(omega_b),
                ExtR::from_real(omega_c),
            ],
            ExtR::from_real(0.0),
            nm_p,
            golden_r,
            RootOpts {
                n_iter_max: Some(nm_p.n_iter_max),
                relative_tol: None,
            },
            [
                Some(br.discrim[i - 1]),
                Some(br.discrim[i]),
                Some(br.discrim[i + 1]),
            ],
        )?;
        if r.stat != Stat::Ok {
            // report_stat_(stat, 'solve') (:182-212); n_iter keeps the 0
            // it was set to when solve_minim leaves it unset
            report_stat(
                r.stat,
                r.n_iter.unwrap_or(0),
                omega_a,
                omega_b,
                omega_c,
            );
            unset = true;
            continue;
        }
        let x_minim =
            r.x_minim.ok_or(GyreError::Assert("solve_minim result"))?;
        let id = ID_M.fetch_add(1, Ordering::Relaxed) + 1;
        omega_in.push(Cplx::new(x_minim.to_real(), 0.0));
        id_in.push(id);
    }
    if unset {
        return Err(GyreError::UndefinedUpstream {
            what: "prox_search reads the omega_in and id_in elements of a \
                   failed minimization",
            at: "gyre/gyre/src/search/minmod_search_m.fypp:121-135",
        });
    }
    prox_search(
        bp,
        &omega_in,
        &id_in,
        omega_min,
        omega_max,
        nm_p,
        tap,
        process_mode,
    )
}

fn report_stat_lines(
    stat: Stat,
    n_iter: i32,
    omega_a: f64,
    omega_b: f64,
    omega_c: f64,
) -> (FLine, [FLine; 4]) {
    let warn = FLine::new()
        .a("Failed during ")
        .a("solve")
        .a(" : ")
        .a(stat.str());
    let info = [
        FLine::new().x(3).a("n_iter  :").x(1).i0(n_iter),
        FLine::new().x(3).a("omega_a :").x(1).e(omega_a, 24, 16),
        FLine::new().x(3).a("omega_b :").x(1).e(omega_b, 24, 16),
        FLine::new().x(3).a("omega_c :").x(1).e(omega_c, 24, 16),
    ];
    (warn, info)
}

/// `report_stat_(stat, stage_str)` of `minmod_search` with `stage_str =
/// 'solve'` (`gyre/gyre/src/search/minmod_search_m.fypp:182-212`).
fn report_stat(
    stat: Stat,
    n_iter: i32,
    omega_a: f64,
    omega_b: f64,
    omega_c: f64,
) {
    let (warn, info) =
        report_stat_lines(stat, n_iter, omega_a, omega_b, omega_c);
    if log_on("WARN") {
        warn.write();
    }
    if log_on("INFO") {
        for line in info {
            line.write();
        }
    }
}

#[cfg(test)]
mod tests {
    use super::{report_stat, report_stat_lines};
    use crate::search::Stat;

    #[test]
    fn report_stat_formats_non_ok_solve_status() {
        let (warn, info) = report_stat_lines(Stat::IterMax, 7, 1.0, 2.0, 3.0);
        assert_eq!(
            warn.text(),
            "Failed during solve : maximum iterations exceeded"
        );
        assert_eq!(info[0].text(), "   n_iter  : 7");
        assert_eq!(info[1].text(), "   omega_a :   0.1000000000000000E+01");
        assert_eq!(info[2].text(), "   omega_b :   0.2000000000000000E+01");
        assert_eq!(info[3].text(), "   omega_c :   0.3000000000000000E+01");
        report_stat(Stat::IterMax, 7, 1.0, 2.0, 3.0);
        let (warn_dom, _) =
            report_stat_lines(Stat::OmegaDomain, 0, 0.5, 1.5, 2.5);
        assert_eq!(
            warn_dom.text(),
            "Failed during solve : out-of-domain frequency"
        );
        report_stat(Stat::OmegaDomain, 0, 0.5, 1.5, 2.5);
    }
}
