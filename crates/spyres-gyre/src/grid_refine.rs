// SPDX-License-Identifier: GPL-3.0-only
//! GYRE grid refinement (`grid/grid_refine_m.fypp:61-699`).

use crate::context::Context;
use crate::grid::{Grid, Point};
use crate::model::idx;
use crate::par::{GridPar, OscPar};
use crate::util::{log_on, FLine};
use crate::GyreError;

fn sq(x: f64) -> f64 {
    x * x
}

/// `grid_spec_t(cx, omega)` (`grid/grid_spec_m.fypp`): a context and the
/// frequencies to resolve with it.
#[derive(Clone, Copy)]
pub struct GridSpec<'s, 'a> {
    /// Context `cx`.
    pub cx: &'s Context<'a>,
    /// Frequencies `omega`.
    pub omega: &'s [f64],
}

/// `refine_grid(gr, cx, omega, gr_p, os_p)` (`refine_grid_context_`,
/// `grid/grid_refine_m.fypp:61-80`): one `grid_spec_t(cx, omega)`.
///
/// # Errors
///
/// As [`refine_grid_spec`].
pub fn refine_grid(
    gr: &mut Grid,
    cx: &Context<'_>,
    omega: &[f64],
    gr_p: &GridPar,
    os_p: &OscPar,
) -> Result<(), GyreError> {
    refine_grid_spec(gr, &[GridSpec { cx, omega }], gr_p, os_p)
}

/// `refine_grid(gr, gs, gr_p, os_p)` (`refine_grid_spec_`,
/// `grid/grid_refine_m.fypp:84-161`). The `@:ASSERT_DEBUG` checks that
/// every spec shares one model are compiled out of the reference build.
///
/// # Errors
///
/// Model and context errors.
pub fn refine_grid_spec(
    gr: &mut Grid,
    gs: &[GridSpec<'_, '_>],
    gr_p: &GridPar,
    os_p: &OscPar,
) -> Result<(), GyreError> {
    if log_on("INFO") {
        FLine::new().a("Building spatial grid").write();
        match gr_p.scaffold_src.as_str() {
            "MODEL" => FLine::new().x(3).a("Scaffold grid from model").write(),
            "FILE" => FLine::new()
                .x(3)
                .a(&format!("Scaffold grid from file {}", gr_p.file.trim_end()))
                .write(),
            _ => {}
        }
    }
    add_points(gs, gr_p, os_p, gr)?;
    if log_on("INFO") {
        let n = i32::try_from(gr.n()).unwrap_or(i32::MAX);
        FLine::new()
            .x(3)
            .a("Final grid has")
            .x(1)
            .i0(gr.s_o() - gr.s_i() + 1)
            .x(1)
            .a("segment(s) and")
            .x(1)
            .i0(n)
            .x(1)
            .a("point(s):")
            .write();
        for s in gr.s_i()..=gr.s_o() {
            let j_i = gr.j_s_i(s);
            let j_o = gr.j_s_o(s);
            FLine::new()
                .x(6)
                .a("Segment")
                .x(1)
                .i0(s)
                .x(1)
                .a(": x range")
                .x(1)
                .f(gr.pt[j_i - 1].x, 6, 4)
                .x(1)
                .a("->")
                .x(1)
                .f(gr.pt[j_o - 1].x, 6, 4)
                .x(1)
                .a("(")
                .i0(i32::try_from(j_i).unwrap_or(i32::MAX))
                .x(1)
                .a("->")
                .x(1)
                .i0(i32::try_from(j_o).unwrap_or(i32::MAX))
                .a(")")
                .write();
        }
        // `write(OUTPUT_UNIT, *)`
        FLine::new().write();
    }
    Ok(())
}

/// `add_points_(gs, gr_p, os_p, gr)` (`grid/grid_refine_m.fypp:165-289`).
fn add_points(
    gs: &[GridSpec<'_, '_>],
    gr_p: &GridPar,
    os_p: &OscPar,
    gr: &mut Grid,
) -> Result<(), GyreError> {
    let mut n = gr.n();
    let mut split: Vec<bool> =
        (0..n - 1).map(|j| gr.pt[j + 1].s == gr.pt[j].s).collect();
    for i_iter in 1..=gr_p.n_iter_max {
        for j in 0..n - 1 {
            if !split[j] {
                continue;
            }
            let pt_a = gr.pt[j];
            let pt_b = gr.pt[j + 1];
            let dx = pt_b.x - pt_a.x;
            if dx > gr_p.dx_min {
                for g in gs {
                    let (cx, omega) = (g.cx, g.omega);
                    split[j] = if pt_a.x != 0.0 {
                        split_mech(cx, pt_a, pt_b, omega, gr_p, os_p)?
                            || split_therm(cx, pt_a, pt_b, omega, gr_p)?
                            || split_struct(cx, pt_a, pt_b, gr_p)?
                            || dx > gr_p.dx_max
                    } else {
                        split_center(cx, pt_a, pt_b, omega, gr_p)?
                            || dx > gr_p.dx_max
                    };
                    if split[j] {
                        break;
                    }
                }
            } else {
                split[j] = false;
            }
        }
        let n_split = split.iter().filter(|&&b| b).count();
        if log_on("INFO") {
            FLine::new()
                .x(3)
                .a("Split")
                .x(1)
                .i0(i32::try_from(n_split).unwrap_or(i32::MAX))
                .x(1)
                .a("subinterval(s) in iteration")
                .x(1)
                .i0(i_iter)
                .write();
        }
        if n_split == 0 {
            break;
        }
        *gr = Grid::split(gr, &split)?;
        let mut split_new = Vec::with_capacity(n + n_split - 1);
        for &sj in &split[..n - 1] {
            split_new.push(sj);
            if sj {
                split_new.push(sj);
            }
        }
        n += n_split;
        split = split_new;
    }
    Ok(())
}

/// `split_mech_` (`grid_refine_m.fypp:293-423`).
fn split_mech(
    cx: &Context<'_>,
    pt_a: Point,
    pt_b: Point,
    omega: &[f64],
    gr_p: &GridPar,
    os_p: &OscPar,
) -> Result<bool, GyreError> {
    if gr_p.w_osc == 0.0 && gr_p.w_exp == 0.0 {
        return Ok(false);
    }
    let pt = Point {
        s: pt_a.s,
        x: 0.5 * (pt_a.x + pt_b.x),
    };
    // math_m's LOG is CRMATH's correctly rounded log.
    let dlnx = spyres_math::log(pt_b.x) - spyres_math::log(pt_a.x);
    let ml = cx.ml;
    let v = ml.coeff(idx::V_2, pt)? * sq(pt.x);
    let a_s = ml.coeff(idx::AS, pt)?;
    let u = ml.coeff(idx::U, pt)?;
    let c_1 = ml.coeff(idx::C_1, pt)?;
    let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
    let omega_rot = cx.omega_rot(pt)?;
    let omega_rot_i = cx.omega_rot(cx.pt_i)?;
    let twopi = cx.k.math.twopi;
    let mut split = false;
    for &w in omega {
        let omega_c = cx.omega_c_r(omega_rot, w);
        let lambda = cx.lambda_r(omega_rot, w)?;
        let l_i = cx.l_e_r(omega_rot_i, w)?;
        let c_4 = -4.0 * v / gamma_1 * c_1 * os_p.alpha_gam;
        let c_2 = sq(a_s - v / gamma_1 - u + 4.0)
            + 4.0 * v / gamma_1 * a_s * os_p.alpha_gam * os_p.alpha_pi
            + 4.0 * lambda;
        let c_0 = -4.0 * lambda * a_s / c_1 * os_p.alpha_pi;
        let psi2 = if c_0 != 0.0 {
            let oc2 = sq(omega_c);
            (c_4 * sq(oc2) + c_2 * oc2 + c_0) / oc2
        } else {
            c_4 * sq(omega_c) + c_2
        };
        let (chi_r, chi_i) = if psi2 < 0.0 {
            (
                0.5 * (a_s + v / gamma_1 - u + 2.0 - 2.0 * l_i),
                0.5 * (-psi2).sqrt(),
            )
        } else {
            let chi_r_p =
                0.5 * (a_s + v / gamma_1 - u + 2.0 - 2.0 * l_i + psi2.sqrt());
            let chi_r_m =
                0.5 * (a_s + v / gamma_1 - u + 2.0 - 2.0 * l_i - psi2.sqrt());
            (
                if chi_r_p.abs() > chi_r_m.abs() {
                    chi_r_p
                } else {
                    chi_r_m
                },
                0.0,
            )
        };
        split = split
            || dlnx * gr_p.w_exp * chi_r.abs() > twopi
            || dlnx * gr_p.w_osc * chi_i.abs() > twopi;
        if split {
            break;
        }
    }
    Ok(split)
}

/// `split_therm_(cx, pt_a, pt_b, omega, gr_p)`
/// (`grid/grid_refine_m.fypp:427-508`): local analysis of the thermal
/// parts of the oscillation equations.
fn split_therm(
    cx: &Context<'_>,
    pt_a: Point,
    pt_b: Point,
    omega: &[f64],
    gr_p: &GridPar,
) -> Result<bool, GyreError> {
    if gr_p.w_thm == 0.0 {
        return Ok(false);
    }
    let pt = Point {
        s: pt_a.s,
        x: 0.5 * (pt_a.x + pt_b.x),
    };
    let dlnx = spyres_math::log(pt_b.x) - spyres_math::log(pt_a.x);
    let ml = cx.ml;
    let v = ml.coeff(idx::V_2, pt)? * sq(pt.x);
    let nabla = ml.coeff(idx::NABLA, pt)?;
    let c_rad = ml.coeff(idx::C_RAD, pt)?;
    let c_thk = ml.coeff(idx::C_THK, pt)?;
    let omega_rot = cx.omega_rot(pt)?;
    let twopi = cx.k.math.twopi;
    let mut split = false;
    for &w in omega {
        let omega_c = cx.omega_c_r(omega_rot, w);
        let tau = (v * nabla * omega_c * c_thk / c_rad).abs().sqrt();
        split = split || dlnx * gr_p.w_thm * tau.abs() > twopi;
        if split {
            break;
        }
    }
    Ok(split)
}

/// `split_struct_(cx, pt_a, pt_b, gr_p)` (`grid/grid_refine_m.fypp:512-574`):
/// local structure-gradient analysis.
///
/// Upstream sets `split` only when `pt_a%x /= 0` (`:562-568`); the caller
/// reaches it only then, and the other case is an undefined result.
fn split_struct(
    cx: &Context<'_>,
    pt_a: Point,
    pt_b: Point,
    gr_p: &GridPar,
) -> Result<bool, GyreError> {
    if gr_p.w_str == 0.0 {
        return Ok(false);
    }
    let pt = Point {
        s: pt_a.s,
        x: 0.5 * (pt_a.x + pt_b.x),
    };
    let dlnx = spyres_math::log(pt_b.x) - spyres_math::log(pt_a.x);
    let ml = cx.ml;
    let dv_2 = ml.dcoeff(idx::V_2, pt)?;
    let das = ml.dcoeff(idx::AS, pt)?;
    let du = ml.dcoeff(idx::U, pt)?;
    let dc_1 = ml.dcoeff(idx::C_1, pt)?;
    let dgamma_1 = ml.dcoeff(idx::GAMMA_1, pt)?;
    if pt_a.x == 0.0 {
        return Err(GyreError::UndefinedUpstream {
            what: "split_struct_ leaves its result unset for pt_a%x == 0",
            at: "grid/grid_refine_m.fypp:562-568",
        });
    }
    let f = dlnx * gr_p.w_str;
    Ok(f * dv_2.abs() > 1.0
        || f * das.abs() > 1.0
        || f * du.abs() > 1.0
        || f * dc_1.abs() > 1.0
        || f * dgamma_1.abs() > 1.0)
}

/// `split_center_` (`grid_refine_m.fypp:578-699`).
fn split_center(
    cx: &Context<'_>,
    pt_a: Point,
    pt_b: Point,
    omega: &[f64],
    gr_p: &GridPar,
) -> Result<bool, GyreError> {
    if !gr_p.resolve_ctr || gr_p.w_ctr == 0.0 {
        return Ok(false);
    }
    let pt = Point {
        s: pt_a.s,
        x: 0.5 * (pt_a.x + pt_b.x),
    };
    let ml = cx.ml;
    let v = ml.coeff(idx::V_2, pt)? * sq(pt.x);
    let a_s = ml.coeff(idx::AS, pt)?;
    let u = ml.coeff(idx::U, pt)?;
    let c_1 = ml.coeff(idx::C_1, pt)?;
    let gamma_1 = ml.coeff(idx::GAMMA_1, pt)?;
    let omega_rot = cx.omega_rot(pt)?;
    let omega_rot_i = cx.omega_rot(cx.pt_i)?;
    let mut split = false;
    for &w in omega {
        let omega_c = cx.omega_c_r(omega_rot, w);
        let lambda = cx.lambda_r(omega_rot, w)?;
        let l_i = cx.l_e_r(omega_rot_i, w)?;
        let c_4 = -4.0 * v / gamma_1 * c_1;
        let c_2 = sq(a_s - v / gamma_1 - u + 4.0)
            + 4.0 * v / gamma_1 * a_s
            + 4.0 * lambda;
        let c_0 = -4.0 * lambda * a_s / c_1;
        let psi2 = if c_0 != 0.0 {
            let oc2 = sq(omega_c);
            (c_4 * sq(oc2) + c_2 * oc2 + c_0) / oc2
        } else {
            c_4 * sq(omega_c) + c_2
        };
        let (chi_r, chi_i) = if psi2 < 0.0 {
            (
                0.5 * (a_s + v / gamma_1 - u + 2.0 - 2.0 * l_i),
                0.5 * (-psi2).sqrt(),
            )
        } else {
            (
                0.5 * (a_s + v / gamma_1 - u + 2.0 - 2.0 * l_i + psi2.sqrt()),
                0.0,
            )
        };
        split = split || chi_i != 0.0 || gr_p.w_ctr * chi_r.abs() > 1.0;
        if split {
            break;
        }
    }
    Ok(split)
}
