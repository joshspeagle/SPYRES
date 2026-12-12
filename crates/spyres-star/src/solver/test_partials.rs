// SPDX-License-Identifier: GPL-3.0-or-later
//! Solver partials self-test: compares the analytic Jacobian entries of one
//! cell with numerical derivatives by Ridders' extrapolation, prints the
//! comparison, and stops the run (`solver_test_partials`,
//! `test_cell_partials`, `test_equ_partials`, `test3_partials`,
//! `test1_partial`, `dfridr` and `dfridr_func` with the `get_*_partials`
//! helpers in `star/private/star_solver.f90:622-675, 1067-1642`).
//!
//! Variable, equation and cell indices are 1-based here, as upstream, and
//! converted only where the solver arrays are read.

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_eos::{I_GRAD_AD, I_LN_PGAS};
use spyres_math::safe_log10;

use crate::controls::StarError;
use crate::hydro::eqns::HenyeySystem;
use crate::solver::henyey::do_solver_equations;
use crate::solver::norms::{fortran_a, fortran_infnan};
use crate::solver::support::set_solver_vars;
use crate::state::model::StarModel;
use crate::state::star_ad::{
    I_LND_00, I_LND_M1, I_LNR_00, I_LNT_00, I_LNT_M1, I_L_00, I_W_00,
};
use crate::state::star_utils_ext::model_var_and_equ_names;

/// Fortran `Fw.d` output as `gfortran` writes it (asterisks on overflow).
pub(crate) fn fortran_f(v: f64, w: usize, d: usize) -> String {
    if let Some(s) = fortran_infnan(v, w) {
        return s;
    }
    // `-fno-sign-zero` (`utils/makefile_header:132`): no sign on zero.
    let v = if v == 0.0 { 0.0 } else { v };
    let body = format!("{v:.d$}");
    if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    }
}

/// Fortran `1PEw.d` output (`d.ddd...E+ee`, or `+eee` without the letter
/// past an exponent of 99).
fn fortran_1pe(v: f64, w: usize, d: usize) -> String {
    if let Some(s) = fortran_infnan(v, w) {
        return s;
    }
    let body = {
        let v = if v == 0.0 { 0.0 } else { v };
        let s = format!("{v:.d$e}");
        let (mant, e) = s.split_once('e').unwrap_or((s.as_str(), "0"));
        let exp: i64 = e.parse().unwrap_or(0);
        let es = if exp < 0 { '-' } else { '+' };
        let ea = exp.unsigned_abs();
        if ea > 99 {
            format!("{mant}{es}{ea:03}")
        } else {
            format!("{mant}E{es}{ea:02}")
        }
    };
    if body.len() > w {
        "*".repeat(w)
    } else {
        format!("{body:>w$}")
    }
}

/// `lookup_nameofvar` / `lookup_nameofequ` (`star/private/star_utils.f90:2724-2749`):
/// the 1-based index of the first name equal to `name` (Fortran comparison
/// ignores trailing blanks), or 0.
fn lookup(names: &[String], name: &str) -> i64 {
    let name = name.trim_end();
    names
        .iter()
        .position(|n| n.trim_end() == name)
        .map_or(0, |i| i as i64 + 1)
}

/// An explicit error for a read that upstream makes outside an array
/// (#169).
fn undefined(msg: &str) -> StarError {
    StarError::InvalidInput(format!(
        "solver_test_partials: {msg}; upstream reads outside the array here, \
         so there is no defined value to reproduce (#169)"
    ))
}

/// `mesa_error` from the self-test: fatal.
fn mesa_error(line: u32, what: &str) -> StarError {
    StarError::InvalidInput(format!(
        "mesa_error: {what} (star/private/star_solver.f90:{line})"
    ))
}

/// State shared by the self-test routines: the solver arrays upstream reaches
/// by host association in `do_solver_work`.
struct Ctx<'a> {
    include_chem: bool,
    sys: &'a mut HenyeySystem,
    xh_start: &'a [f64],
    solver_dx: &'a mut [f64],
    save_dx: Vec<f64>,
    vars: Vec<String>,
    equs: Vec<String>,
    nvar_hydro: i64,
}

impl Ctx<'_> {
    fn nvar(&self) -> usize {
        self.sys.nvar
    }

    /// `do_equations` (`star/private/star_solver.f90:712-719`) inside the
    /// iteration loop: `eval_equations` runs `set_solver_vars` first since
    /// `solver_iter > 0` (`star/private/solver_support.f90:109-118`).
    fn do_equations(&mut self, model: &mut StarModel) -> Result<(), StarError> {
        crate::controls::output::report_result_ierr(
            model.controls.output.report_ierr,
            set_solver_vars(
                model,
                self.include_chem,
                self.xh_start,
                self.solver_dx,
            ),
        )?;
        do_solver_equations(model, self.include_chem, self.sys)
    }

    /// `lblk`/`dblk`/`ublk(i_equ, i_var, k) / x_scale(i_var, k_var)`, all
    /// 1-based (`star/private/star_solver.f90:1362-1374`).
    fn blk_over_scale(
        &self,
        which: i32,
        i_equ: i64,
        i_var: i64,
        k: i64,
        k_var: i64,
    ) -> Result<f64, StarError> {
        let nvar = self.nvar() as i64;
        if i_equ < 1 || i_equ > nvar || i_var < 1 || i_var > nvar {
            return Err(undefined(&format!(
                "Jacobian entry ({i_equ}, {i_var}) outside the {nvar} solver variables"
            )));
        }
        let nv = self.nvar();
        let blk = match which {
            -1 => &self.sys.lblk,
            0 => &self.sys.dblk,
            _ => &self.sys.ublk,
        };
        let idx = (k as usize - 1) * nv * nv
            + (i_equ as usize - 1) * nv
            + (i_var as usize - 1);
        let sidx = (k_var as usize - 1) * nv + (i_var as usize - 1);
        Ok(blk[idx] / self.sys.x_scale[sidx])
    }

    fn dx_idx(&self, i_var: i64, k: i64) -> Result<usize, StarError> {
        solver_dx_index(self.nvar(), i_var, k)
    }
}

/// Index of `solver_dx(i_var, k)` (1-based) in a solver buffer of `nvar`
/// variables per cell. Upstream allocates `solver_dx` with all
/// `nvar_total` variables (`star/private/alloc.f90:192-194`), but a
/// structure-only solve (`nvar = nvar_hydro`,
/// `star/private/struct_burn_mix.f90:139-144`) never writes the abundance
/// rows, so they hold whatever earlier work left there; no test case reads
/// them, so this is an explicit error (#169).
fn solver_dx_index(
    nvar: usize,
    i_var: i64,
    k: i64,
) -> Result<usize, StarError> {
    let nvar_i = nvar as i64;
    if i_var < 1 || i_var > nvar_i || k < 1 {
        return Err(StarError::InvalidInput(format!(
            "solver_test_partials: solver_dx({i_var}, {k}) is not set by this \
             solve of {nvar_i} variables; upstream reads values left from \
             earlier work here, with no defined value to reproduce (#169)"
        )));
    }
    Ok((k as usize - 1) * nvar + (i_var as usize - 1))
}

/// The `solver_test_partials_show_dx_var_name` line of `set_vars_for_solver`
/// (`star/private/solver_support.f90:863-885`): when the self-test is
/// active for this call and iteration and the variable name is set, the
/// correction and the new value of that variable at the test cell,
/// `write(*,3)` with format `(a55,2i12,99(1pd26.16))` (`include/formats`).
/// `None` when the report is off or the name is not a solver variable
/// (`i_var = 0`).
///
/// # Errors
/// [`StarError::InvalidInput`] when the variable or cell lies outside the
/// solver buffers (see `solver_dx_index`, #169).
pub fn solver_test_partials_dx_line(
    model: &StarModel,
    include_chem: bool,
    xh_start: &[f64],
    solver_dx: &[f64],
) -> Result<Option<String>, StarError> {
    use spyres_kap::op_mono::fortran_write::{a55, d26_16};
    let name = model
        .controls
        .solver_test_partials_show_dx_var_name
        .as_str();
    if !solver_test_partials_active(model, model.aux.solver_iter)
        || name.trim_end().is_empty()
    {
        return Ok(None);
    }
    let k = model.controls.solver_test_partials_k;
    let (vars, _) = model_var_and_equ_names(model);
    let i_var = lookup(&vars, name);
    if i_var <= 0 {
        return Ok(None);
    }
    let nvar = model.layout.nvar(include_chem);
    let nvar_hydro = model.layout.nvar_hydro as i64;
    let idx = solver_dx_index(nvar, i_var, k)?;
    let dx_for_i_var = solver_dx[idx];
    let k0 = k as usize - 1;
    let start = if i_var > nvar_hydro {
        let j = (i_var - nvar_hydro - 1) as usize;
        model.xa_start.get(k0 * model.species + j).copied()
    } else {
        xh_start
            .get(k0 * model.layout.nvar_hydro + (i_var as usize - 1))
            .copied()
    };
    let Some(start) = start else {
        return Err(StarError::InvalidInput(format!(
            "solver_test_partials_show_dx_var_name: no start value for \
             variable {i_var} at k = {k} (star/private/solver_support.f90:874-880)"
        )));
    };
    let x_for_i_var = start + dx_for_i_var;
    Ok(Some(format!(
        "{}{:>12}{:>12}{}{}",
        a55(&format!("dx, x for var name {}", name.trim_end())),
        k,
        model.aux.solver_iter,
        d26_16(dx_for_i_var),
        d26_16(x_for_i_var)
    )))
}

/// Whether cell `k0` (0-based) is the self-test cell of this solver call and
/// iteration: `k == s% solver_test_partials_k .and. s% solver_call_number ==
/// s% solver_test_partials_call_number .and. s% solver_iter ==
/// s% solver_test_partials_iter_number`, the test each module hook makes
/// (`star/private/micro.f90:351-355`, `star/private/kap_support.f90:385-389,
/// 475-479`, `star/private/net.f90:212-215`).
///
/// Upstream stores the result in a module variable (`eos_test_partials`,
/// `kap_test_partials`, `net_test_partials`) that the OpenMP cell loops share
/// and that keeps its value for later calls; here it holds for this cell's
/// call only (#1713).
#[must_use]
pub(crate) fn is_test_partials_cell(model: &StarModel, k0: usize) -> bool {
    let c = &model.controls;
    i64::try_from(k0 + 1).is_ok_and(|k| k == c.solver_test_partials_k)
        && i64::try_from(model.solver_call_number)
            .is_ok_and(|n| n == c.solver_test_partials_call_number)
        && i64::try_from(model.aux.solver_iter)
            .is_ok_and(|n| n == c.solver_test_partials_iter_number)
}

/// Whether the self-test fires at this iteration
/// (`star/private/star_solver.f90:635-639`).
#[must_use]
pub fn solver_test_partials_active(model: &StarModel, iter: usize) -> bool {
    let c = &model.controls;
    c.solver_test_partials_dx_0 > 0.0
        && c.solver_test_partials_k > 0
        && i64::try_from(model.solver_call_number)
            .is_ok_and(|n| n == c.solver_test_partials_call_number)
        && i64::try_from(iter)
            .is_ok_and(|n| n == c.solver_test_partials_iter_number)
}

/// `solver_test_partials` (`star/private/star_solver.f90:622-675`), called at
/// the top of each solver iteration (`:332-337`) once
/// [`solver_test_partials_active`] holds.
///
/// Returns `Ok(msg)` when the first `do_equations` fails, which upstream
/// turns into a convergence failure with `msg` (`:333-336`). Otherwise the
/// self-test always ends in `mesa_error('done solver_test_partials')`
/// (`:673`), returned here as the fatal `Err`.
///
/// # Errors
/// The closing `mesa_error`, any `mesa_error` inside the self-test, and the
/// explicit errors on reads upstream makes outside its arrays (#169).
pub fn run_solver_test_partials(
    model: &mut StarModel,
    include_chem: bool,
    sys: &mut HenyeySystem,
    xh_start: &[f64],
    solver_dx: &mut [f64],
) -> Result<String, StarError> {
    let (vars, equs) = model_var_and_equ_names(model);
    let nvar_hydro = model.layout.nvar_hydro as i64;
    let mut cx = Ctx {
        include_chem,
        sys,
        xh_start,
        solver_dx,
        save_dx: Vec::new(),
        vars,
        equs,
        nvar_hydro,
    };
    if let Err(e) = cx.do_equations(model) {
        if !e.is_retriable() {
            return Err(e);
        }
        return Ok(String::from("solver_test_partials returned ierr /= 0"));
    }
    cx.save_dx = cx.solver_dx.to_vec();
    // `save_equ` is stored but never read (`:650`).
    model.aux.doing_check_partials = true;
    let nz = model.nz as i64;
    let k_lo = model.controls.solver_test_partials_k_low;
    if k_lo > 0 && k_lo <= nz {
        let k_hi = model.controls.solver_test_partials_k_high;
        let k_hi = if k_hi <= 0 { nz } else { k_hi.min(nz) };
        for k in k_lo..=k_hi {
            test_cell_partials(model, &mut cx, k)?;
        }
    } else {
        let k = model.controls.solver_test_partials_k;
        if k > nz {
            return Err(undefined(&format!(
                "solver_test_partials_k = {k} beyond nz = {nz}"
            )));
        }
        test_cell_partials(model, &mut cx, k)?;
    }
    Err(mesa_error(673, "done solver_test_partials"))
}

/// `test_cell_partials` (`star/private/star_solver.f90:1067-1129`).
fn test_cell_partials(
    model: &mut StarModel,
    cx: &mut Ctx<'_>,
    k: i64,
) -> Result<(), StarError> {
    println!();
    let equ_name = model.controls.solver_test_partials_equ_name.clone();
    let var_name = model.controls.solver_test_partials_var_name.clone();
    let sink_name = model.controls.solver_test_partials_sink_name.clone();
    let mut i_equ = lookup(&cx.equs, &equ_name);
    if i_equ == 0 && !equ_name.trim_end().is_empty() {
        i_equ = match equ_name.trim_end() {
            "lnE" => -1,
            "eps_nuc" => -2,
            "opacity" => -3,
            "lnP" => -4,
            "non_nuc_neu" => -5,
            "gradT" => -6,
            "mlt_vc" => -7,
            "grad_ad" => -8,
            _ => 0,
        };
    } else if i_equ != 0 {
        println!(
            "{}",
            fortran_a(&format!("equ name {}", equ_name.trim_end()), 55)
        );
    }
    let i_var = lookup(&cx.vars, &var_name);
    if i_var != 0 {
        println!(
            "{}",
            fortran_a(&format!("var name {}", var_name.trim_end()), 55)
        );
    }
    let i_var_xa_index = if i_var > cx.nvar_hydro {
        i_var - cx.nvar_hydro
    } else {
        0
    };
    let i_var_sink = lookup(&cx.vars, &sink_name);
    let mut i_var_sink_xa_index = 0;
    if i_var_sink > 0 && i_var > cx.nvar_hydro {
        println!(
            "{}",
            fortran_a(&format!("sink name {}", sink_name.trim_end()), 55)
        );
        if i_var_sink > cx.nvar_hydro {
            i_var_sink_xa_index = i_var_sink - cx.nvar_hydro;
        } else {
            println!(
                " ERROR: sink name must be a chem name for the current net"
            );
            return Err(mesa_error(1125, "failed solver_test_partials"));
        }
    }
    let ix = Indices {
        i_var,
        i_var_sink,
        i_var_xa_index,
        i_var_sink_xa_index,
        k,
    };
    if equ_name.trim_end() == "all" {
        for i in 1..=cx.nvar_hydro {
            test_equ_partials(model, cx, i, &ix)?;
        }
    } else {
        test_equ_partials(model, cx, i_equ, &ix)?;
    }
    Ok(())
}

/// The variable, sink and cell indices passed down the self-test.
#[derive(Clone, Copy)]
struct Indices {
    i_var: i64,
    i_var_sink: i64,
    i_var_xa_index: i64,
    i_var_sink_xa_index: i64,
    k: i64,
}

/// `test_equ_partials` (`star/private/star_solver.f90:1132-1196`).
fn test_equ_partials(
    model: &mut StarModel,
    cx: &mut Ctx<'_>,
    i_equ: i64,
    ix: &Indices,
) -> Result<(), StarError> {
    if i_equ != 0 {
        if model.controls.solver_test_partials_var_name.trim_end() == "all" {
            for i in 1..=cx.nvar_hydro {
                test3_partials(model, cx, i_equ, &Indices { i_var: i, ..*ix })?;
                println!();
            }
        } else if ix.i_var == 0 {
            println!(" failed to recognize variable name");
        } else {
            test3_partials(model, cx, i_equ, ix)?;
        }
    } else if ix.i_var != 0 {
        // `i_equ == 0` (`star/private/star_solver.f90:1162-1166`): the value
        // and its analytic derivative come from the EOS, opacity or network
        // self-test hook (`model.aux.solver_test_partials_*`).
        let dval = model.aux.solver_test_partials_dval_dx;
        test1_partial(model, cx, 0, ix, 0, dval)?;
    } else {
        // `star/private/star_solver.f90:1167-1188`.
        let var = model.aux.solver_test_partials_var;
        if var <= 0 {
            println!(
                "{}",
                crate::solver::progress::fmt2(
                    "need to set solver_test_partials_var",
                    var,
                    &[],
                )
            );
            println!(
                "{}",
                crate::solver::progress::fmt2(
                    "for solver_test_partials_k",
                    model.controls.solver_test_partials_k,
                    &[],
                )
            );
            return Err(mesa_error(1170, "failed solver_test_partials"));
        }
        let dx_sink = model.aux.solver_test_partials_dx_sink;
        let (j_var_xa, j_sink_xa) = if var > cx.nvar_hydro {
            if dx_sink > cx.nvar_hydro {
                (var - cx.nvar_hydro, dx_sink - cx.nvar_hydro)
            } else {
                println!(
                    "{}",
                    spyres_utils::fortran_write::write_list_directed(
                        &[
                            spyres_utils::fortran_format::FortranValue::Str(
                                "set solver_test_partials_dx_sink to variable \
                                 index, not to xa index"
                            ),
                            spyres_utils::fortran_format::FortranValue::Int(
                                dx_sink
                            ),
                        ],
                        false,
                    )
                    .unwrap_or_default()
                );
                return Err(mesa_error(1178, "failed solver_test_partials"));
            }
        } else {
            (0, 0)
        };
        let dval = model.aux.solver_test_partials_dval_dx;
        test1_partial(
            model,
            cx,
            0,
            &Indices {
                i_var: var,
                i_var_sink: dx_sink,
                i_var_xa_index: j_var_xa,
                i_var_sink_xa_index: j_sink_xa,
                k: ix.k,
            },
            0,
            dval,
        )?;
    }
    println!();
    Ok(())
}

/// The analytic `(d_m1, d_00, d_p1)` of a named quantity
/// (`get_lnE_partials` ... `get_opacity_partials`,
/// `star/private/star_solver.f90:1199-1350`).
fn named_partials(
    model: &StarModel,
    cx: &Ctx<'_>,
    i_equ: i64,
    ix: &Indices,
) -> Result<(f64, f64, f64), StarError> {
    let k0 = ix.k as usize - 1;
    let l = &model.layout;
    let i_lnd = l.i_lnd as i64 + 1;
    let i_lnt = l.i_lnt as i64 + 1;
    let i_lnr = l.i_lnr as i64 + 1;
    let i_lum = l.i_lum as i64 + 1;
    let i_w_div_wc = l.i_w_div_wc.map_or(0, |i| i as i64 + 1);
    let species = model.species;
    // `d_eos_dxa(i, j, k)` with `i` in `(i_lnPgas, i_lnE)` only
    // (`num_eos_d_dxa_results = 2`, `eos/public/eos_def.f90:168`).
    let d_eos_dxa = |row: usize, j: i64| -> Result<f64, StarError> {
        if row > 1 {
            return Err(undefined(
                "d_eos_dxa(i_grad_ad, j, k) past num_eos_d_dxa_results = 2",
            ));
        }
        if j < 1 || j as usize > species {
            return Err(undefined(&format!(
                "d_eos_dxa(:, {j}, k) outside the {species} species"
            )));
        }
        Ok(model.aux.d_eos_dxa[2 * (k0 * species + j as usize - 1) + row])
    };
    let mut out = (0.0, 0.0, 0.0);
    match i_equ {
        -1 => {
            // `get_lnE_partials` (`:1199-1214`).
            if ix.i_var_xa_index > 0 {
                out.1 = d_eos_dxa(1, ix.i_var_xa_index)?
                    - d_eos_dxa(1, ix.i_var_sink_xa_index)?;
            } else if ix.i_var == i_lnd {
                out.1 = model.aux.de_drho_for_partials[k0] * model.rho[k0]
                    / model.energy[k0];
            } else if ix.i_var == i_lnt {
                out.1 = model.aux.cv_for_partials[k0] * model.t[k0]
                    / model.energy[k0];
            }
        }
        -2 => {
            // `get_eps_nuc_partials` (`:1254-1268`).
            if ix.i_var > cx.nvar_hydro {
                let at = |j: i64| -> Result<f64, StarError> {
                    if j < 1 || j as usize > species {
                        return Err(undefined(&format!(
                            "d_epsnuc_dx({j}, k) outside the {species} species"
                        )));
                    }
                    Ok(model.d_epsnuc_dx[k0 * species + j as usize - 1])
                };
                out.1 = at(ix.i_var_xa_index)? - at(ix.i_var_sink_xa_index)?;
            } else if ix.i_var == i_lnd {
                out.1 = model.d_epsnuc_dlnd[k0];
            } else if ix.i_var == i_lnt {
                out.1 = model.d_epsnuc_dlnt[k0];
            }
        }
        -3 => {
            // `get_opacity_partials` (`:1337-1350`).
            if ix.i_var > cx.nvar_hydro {
                out.1 = 0.0;
            } else if ix.i_var == i_lnd {
                out.1 = model.d_opacity_dlnd[k0];
            } else if ix.i_var == i_lnt {
                out.1 = model.d_opacity_dlnt[k0];
            }
        }
        -4 => {
            // `get_lnP_partials` (`:1217-1233`); `chiRho_for_partials` and
            // `chiT_for_partials` as `do_eos_for_cell` stores them
            // (`star/private/micro.f90:497-498`).
            if ix.i_var_xa_index > 0 {
                out.1 = model.pgas[k0] / model.peos[k0]
                    * (d_eos_dxa(0, ix.i_var_xa_index)?
                        - d_eos_dxa(0, ix.i_var_sink_xa_index)?);
            } else if ix.i_var == i_lnd {
                out.1 = model.pgas[k0] * model.eos_d_dlnd[k0][I_LN_PGAS]
                    / model.peos[k0];
            } else if ix.i_var == i_lnt {
                out.1 = (model.pgas[k0] * model.eos_d_dlnt[k0][I_LN_PGAS]
                    + 4.0 * model.prad[k0])
                    / model.peos[k0];
            }
        }
        -5 => {
            // `get_non_nuc_neu_partials` (`:1271-1284`).
            if ix.i_var > cx.nvar_hydro {
                out.1 = 0.0;
            } else if ix.i_var == i_lnd {
                out.1 = model.d_non_nuc_neu_dlnd[k0];
            } else if ix.i_var == i_lnt {
                out.1 = model.d_non_nuc_neu_dlnt[k0];
            }
        }
        -6 | -7 => {
            // `get_gradT_partials` (`:1287-1308`) and `get_mlt_vc_partials`
            // (`:1311-1334`); `mlt_vc` has no `w_div_wc` branch.
            let ad = if i_equ == -6 {
                &model.gradt_ad[k0]
            } else {
                &model.mlt_vc_ad[k0]
            };
            if ix.i_var > cx.nvar_hydro {
                out.1 = 0.0;
            } else if ix.i_var == i_lnd {
                out.0 = ad.d1[I_LND_M1];
                out.1 = ad.d1[I_LND_00];
            } else if ix.i_var == i_lnt {
                out.0 = ad.d1[I_LNT_M1];
                out.1 = ad.d1[I_LNT_00];
            } else if ix.i_var == i_lnr {
                out.1 = ad.d1[I_LNR_00];
            } else if ix.i_var == i_lum {
                out.1 = ad.d1[I_L_00];
            } else if i_equ == -6 && ix.i_var == i_w_div_wc {
                // Upstream reads `d1Array(i_w_00)` here (`:1305-1306`).
                out.1 = ad.d1[I_W_00];
            }
        }
        -8 => {
            // `get_grad_ad_partials` (`:1236-1251`).
            if ix.i_var_xa_index > 0 {
                out.1 = d_eos_dxa(I_GRAD_AD, ix.i_var_xa_index)?;
            } else if ix.i_var == i_lnd {
                out.1 = model.eos_d_dlnd[k0][I_GRAD_AD];
            } else if ix.i_var == i_lnt {
                out.1 = model.eos_d_dlnt[k0][I_GRAD_AD];
            }
        }
        _ => {}
    }
    Ok(out)
}

/// `test3_partials` (`star/private/star_solver.f90:1353-1424`).
fn test3_partials(
    model: &mut StarModel,
    cx: &mut Ctx<'_>,
    i_equ: i64,
    ix: &Indices,
) -> Result<(), StarError> {
    let k = ix.k;
    let nz = model.nz as i64;
    let mut d = (0.0, 0.0, 0.0);
    if i_equ > 0 {
        if ix.i_var > cx.nvar_hydro {
            // Abundance: the sink column is read even when no sink is named
            // (`:1364-1369`).
            if k > 1 {
                d.0 = cx.blk_over_scale(-1, i_equ, ix.i_var, k, k - 1)?
                    - cx.blk_over_scale(-1, i_equ, ix.i_var_sink, k, k - 1)?;
            }
            d.1 = cx.blk_over_scale(0, i_equ, ix.i_var, k, k)?
                - cx.blk_over_scale(0, i_equ, ix.i_var_sink, k, k)?;
            if k < nz {
                d.2 = cx.blk_over_scale(1, i_equ, ix.i_var, k, k + 1)?
                    - cx.blk_over_scale(1, i_equ, ix.i_var_sink, k, k + 1)?;
            }
        } else {
            if k > 1 {
                d.0 = cx.blk_over_scale(-1, i_equ, ix.i_var, k, k - 1)?;
            }
            d.1 = cx.blk_over_scale(0, i_equ, ix.i_var, k, k)?;
            if k < nz {
                d.2 = cx.blk_over_scale(1, i_equ, ix.i_var, k, k + 1)?;
            }
        }
    } else {
        d = named_partials(model, cx, i_equ, ix)?;
    }
    if k > 1 {
        test1_partial(model, cx, i_equ, ix, -1, d.0)?;
    }
    test1_partial(model, cx, i_equ, ix, 0, d.1)?;
    if k < nz {
        test1_partial(model, cx, i_equ, ix, 1, d.2)?;
    }
    Ok(())
}

/// `test1_partial` for `i_equ /= 0` (`star/private/star_solver.f90:1427-1532`).
fn test1_partial(
    model: &mut StarModel,
    cx: &mut Ctx<'_>,
    i_equ: i64,
    ix: &Indices,
    k_off: i64,
    dvardx_0: f64,
) -> Result<(), StarError> {
    let k = ix.k;
    let k0 = k as usize - 1;
    let ctrl_dx_0 = model.controls.solver_test_partials_dx_0;
    let dx_kv = cx.solver_dx[cx.dx_idx(ix.i_var, k)?];
    let dx_0 = if ix.i_var > cx.nvar_hydro {
        let species = model.species;
        let xa_at = |j: i64| -> Result<f64, StarError> {
            if j < 1 || j as usize > species {
                return Err(undefined(&format!(
                    "xa_start({j}, k) outside the {species} species"
                )));
            }
            Ok(model.xa_start[k0 * species + j as usize - 1])
        };
        let xs = xa_at(ix.i_var_xa_index)?;
        let dx_0 = ctrl_dx_0
            * f_max_mesa(f_max_mesa((xs + dx_kv).abs(), xs.abs()), 1.0e-99);
        let name_of = |j: i64| -> Result<String, StarError> {
            if j < 1 || j as usize > species {
                return Err(undefined(&format!(
                    "chem_id({j}) outside the {species} species"
                )));
            }
            Ok(cx.vars[(cx.nvar_hydro + j - 1) as usize].clone())
        };
        println!(
            "{}",
            fortran_a(
                &format!("var name {}", name_of(ix.i_var_xa_index)?.trim_end()),
                55
            )
        );
        println!(
            "{}",
            fortran_a(
                &format!(
                    "sink name {}",
                    name_of(ix.i_var_sink_xa_index)?.trim_end()
                ),
                55
            )
        );
        dx_0
    } else {
        let nvh = cx.nvar_hydro as usize;
        let xs = cx.xh_start[k0 * nvh + ix.i_var as usize - 1];
        let dx_0 = ctrl_dx_0 * f_max_mesa((xs + dx_kv).abs(), xs.abs());
        if dx_0 == 0.0 {
            ctrl_dx_0
        } else {
            dx_0
        }
    };
    let (dvardx, err) = dfridr(model, cx, i_equ, ix, k_off, dx_0)?;
    let xdum = if (dvardx == 0.0 && dvardx_0.abs() < 1.0e-14)
        || (dvardx_0 == 0.0 && dvardx.abs() < 1.0e-14)
    {
        0.0
    } else if dvardx == 0.0 || dvardx_0 == 0.0 {
        1.0
    } else {
        (dvardx - dvardx_0).abs() / f_min_mesa(dvardx.abs(), dvardx_0.abs())
    };
    let k_off_str = match k_off {
        0 => ")",
        -1 => "-1)",
        _ => "+1)",
    };
    let uncertainty = if dvardx == 0.0 {
        0.0
    } else {
        (err / dvardx).abs()
    };
    let prefix = if xdum > 1.0e-5 && uncertainty < 1.0e-6 {
        "***** "
    } else if uncertainty > 1.0e-7 {
        "????? "
    } else {
        "      "
    };
    let equ_str: String = if i_equ > 0 {
        cx.equs[i_equ as usize - 1].chars().take(32).collect()
    } else {
        String::from(match i_equ {
            -1 => "lnE",
            -2 => "eps_nuc",
            -3 => "opacity",
            -4 => "lnP",
            -5 => "non_nuc_neu",
            -6 => "gradT",
            -7 => "mlt_vc",
            -8 => "grad_ad",
            _ => "unknown",
        })
    };
    let label = format!(
        "d_{}(k)/d_{}(k{}",
        equ_str.trim_end(),
        cx.vars[ix.i_var as usize - 1].trim_end(),
        k_off_str
    );
    println!(
        "{prefix}{}   {:>5}    lg rel diff{}    lg uncertainty{}    Analytic{}    Numeric{}",
        fortran_a(&label, 25),
        k,
        fortran_f(safe_log10(xdum), 12, 5),
        fortran_f(safe_log10(uncertainty), 12, 5),
        fortran_1pe(dvardx_0, 22, 12),
        fortran_1pe(dvardx, 22, 12),
    );
    Ok(())
}

/// `dfridr_func` (`star/private/star_solver.f90:1535-1590`).
fn dfridr_func(
    model: &mut StarModel,
    cx: &mut Ctx<'_>,
    i_equ: i64,
    ix: &Indices,
    k_off: i64,
    delta_x: f64,
) -> Result<f64, StarError> {
    let kk = ix.k + k_off;
    let iv = cx.dx_idx(ix.i_var, kk)?;
    cx.solver_dx[iv] = cx.save_dx[iv] + delta_x;
    if ix.i_var_xa_index > 0 {
        if ix.i_var_sink_xa_index <= 0
            || ix.i_var_sink_xa_index > model.species as i64
        {
            println!(
                "{}{:>12}",
                fortran_a("bad i_var_sink_xa_index", 55),
                ix.i_var_sink_xa_index
            );
            return Err(mesa_error(1553, "star_solver dfridr_func"));
        }
        let is = cx.dx_idx(ix.i_var_sink, kk)?;
        cx.solver_dx[is] = cx.save_dx[is] - delta_x;
    }
    if let Err(e) = cx.do_equations(model) {
        if !e.is_retriable() {
            return Err(e);
        }
        println!(
            "{}",
            fortran_a("call eval_equations failed in dfridr_func", 55)
        );
        return Err(mesa_error(1563, "setmatrix"));
    }
    let k0 = ix.k as usize - 1;
    let val = match i_equ {
        i if i > 0 => cx.sys.equ[k0 * cx.nvar() + i as usize - 1],
        // `s% solver_test_partials_val` (`star_solver.f90:1567-1568`).
        0 => model.aux.solver_test_partials_val,
        -1 => model.ln_e[k0],
        -2 => model.eps_nuc[k0],
        -3 => model.opacity[k0],
        -4 => model.ln_peos[k0],
        -5 => model.non_nuc_neu[k0],
        -6 => model.gradt[k0],
        -7 => model.mlt_vc[k0],
        -8 => model.grada[k0],
        _ => 0.0,
    };
    cx.solver_dx[iv] = cx.save_dx[iv];
    if ix.i_var_sink > 0 {
        let is = cx.dx_idx(ix.i_var_sink, kk)?;
        cx.solver_dx[is] = cx.save_dx[is];
    }
    Ok(val)
}

/// `dfridr`: Ridders' extrapolation of a central difference, returning the
/// derivative and its error estimate (`star/private/star_solver.f90:1593-1642`).
fn dfridr(
    model: &mut StarModel,
    cx: &mut Ctx<'_>,
    i_equ: i64,
    ix: &Indices,
    k_off: i64,
    hx: f64,
) -> Result<(f64, f64), StarError> {
    const NTAB: usize = 20;
    const CON2: f64 = 2.0;
    const BIG: f64 = 1.0e50;
    const SAFE: f64 = 2.0;
    // `con = sqrt(con2)`, a compile-time constant upstream; `sqrt` is
    // correctly rounded.
    let con = CON2.sqrt();
    let mut a = [[0.0_f64; NTAB]; NTAB];
    let mut out = 0.0;
    let mut hh = hx;
    let f1 = dfridr_func(model, cx, i_equ, ix, k_off, hh)?;
    let f2 = dfridr_func(model, cx, i_equ, ix, k_off, -hh)?;
    a[0][0] = (f1 - f2) / (2.0 * hh);
    let mut err = BIG;
    for i in 1..NTAB {
        hh /= con;
        let f1 = dfridr_func(model, cx, i_equ, ix, k_off, hh)?;
        let f2 = dfridr_func(model, cx, i_equ, ix, k_off, -hh)?;
        a[0][i] = (f1 - f2) / (2.0 * hh);
        let mut fac = CON2;
        for j in 1..=i {
            a[j][i] = (a[j - 1][i] * fac - a[j - 1][i - 1]) / (fac - 1.0);
            fac *= CON2;
            let errt = f_max_mesa(
                (a[j][i] - a[j - 1][i]).abs(),
                (a[j][i] - a[j - 1][i - 1]).abs(),
            );
            if errt <= err {
                err = errt;
                out = a[j][i];
            }
        }
        if (a[i][i] - a[i - 1][i - 1]).abs() >= SAFE * err {
            return Ok((out, err));
        }
    }
    Ok((out, err))
}
