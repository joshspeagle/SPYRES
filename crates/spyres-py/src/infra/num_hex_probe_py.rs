// SPDX-License-Identifier: GPL-3.0-or-later
//! Level-2 exact-hex test-suite probe for `num` (`#365`).

#![allow(clippy::excessive_precision, clippy::manual_midpoint)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_math::{
    cos, cosh, exp, pow2, sin, sinpi, tanh, with_numerics_mode, NumericsMode,
};
use spyres_mtx::mtx_decsol_unwired::lapack_decsol;
use spyres_num::mod_brent::{eval_global_min, eval_local_min};
use spyres_num::mod_dc_decsol::{BlockArgs, Decsols};
use spyres_num::mod_dop853::{do_dop853, InterpY};
use spyres_num::mod_dopri5::do_dopri5;
use spyres_num::mod_newton::{
    do_newton_wrapper, get_newton_work_sizes, Decsol, DecsolBlk, NewtonArgs,
    NewtonProcs, WrapperArgs, LAPACK,
};
use spyres_num::mod_rosenbrock::{isolve, RodasBlk, RodasSetup, RosProcs};
use spyres_num::num_def::{
    BANDED_MATRIX_TYPE, I_MODEL_NUMBER, I_TRY_REALLY_HARD, RODAS3_SOLVER,
    RODAS4_SOLVER, RODASP_SOLVER, ROS2_SOLVER, ROS3PL_SOLVER, ROS3P_SOLVER,
    ROSE2_SOLVER,
};
use spyres_num::num_lib_port::{find0_quadratic, integrate};
use spyres_num::qsort::sortp_dp;
use spyres_num::root::{
    look_for_brackets, safe_root_with_brackets, safe_root_with_guess,
};
use spyres_num::search::{binary_search_1based, find_max_quadratic};
use spyres_num::NumError;

struct LapackDecsolAdapter {
    ip: Vec<usize>,
}

impl LapackDecsolAdapter {
    fn new() -> Self {
        Self { ip: Vec::new() }
    }
}

impl Decsol for LapackDecsolAdapter {
    fn decsol(
        &mut self,
        iop: i32,
        n: usize,
        ndim: usize,
        a: &mut [f64],
        ml: usize,
        mu: usize,
        b: &mut [f64],
        ip: &mut [i32],
    ) -> i32 {
        if self.ip.len() < n {
            self.ip.resize(n, 0);
        }
        if iop == 1 {
            for (dst, &src) in self.ip[..n].iter_mut().zip(ip[..n].iter()) {
                *dst = usize::try_from(src).unwrap_or(0);
            }
        }
        let Ok(info) =
            lapack_decsol(iop, n, ndim, a, ml, mu, b, &mut self.ip[..n])
        else {
            return -1;
        };
        if iop == 0 {
            for (dst, &src) in ip[..n].iter_mut().zip(self.ip[..n].iter()) {
                *dst = i32::try_from(src).unwrap_or(-1);
            }
        }
        info
    }
}

impl Decsols for LapackDecsolAdapter {
    fn decsols(
        &mut self,
        _iop: i32,
        _n: usize,
        _nzmax: usize,
        _ia: &[usize],
        _ja: &[usize],
        _sa: &mut [f64],
        _b: &mut [f64],
    ) -> i32 {
        -1
    }
}

impl DecsolBlk for LapackDecsolAdapter {
    fn decsolblk(
        &mut self,
        _iop: i32,
        _caller_id: i32,
        _nvar: usize,
        _nz: usize,
        _lblk: &mut [f64],
        _dblk: &mut [f64],
        _ublk: &mut [f64],
        _brhs: &mut [f64],
        _ipiv: &mut [i32],
    ) -> i32 {
        -1
    }
}

struct DiffusionNewtonProcs {
    dt: f64,
    kappa: f64,
    delx: f64,
    nz: usize,
    xold: Vec<f64>,
}

impl NewtonProcs for DiffusionNewtonProcs {
    fn set_xscale(
        &mut self,
        _nvar: usize,
        _nz: usize,
        _xold: &[f64],
        xscale: &mut [f64],
    ) -> i32 {
        xscale.fill(1.0);
        0
    }

    fn eval_equations(
        &mut self,
        _iter: i32,
        nvar: usize,
        nz: usize,
        x: &[f64],
        _xscale: &[f64],
        equ: &mut [f64],
    ) -> i32 {
        equ.fill(0.0);
        for k in 0..(nz - 1) {
            let b0 = nvar * k;
            let b1 = nvar * (k + 1);
            equ[b0] = x[b0] - self.xold[b0]
                + self.dt * (x[b1 + 1] - x[b0 + 1]) / self.delx;
        }
        let last = nvar * (nz - 1);
        let fnzp1 = self.kappa * x[last] / self.delx;
        equ[last] = x[last] - self.xold[last]
            + self.dt * (fnzp1 - x[last + 1]) / self.delx;
        for k in 1..nz {
            let b0 = nvar * k;
            let bm = nvar * (k - 1);
            equ[b0 + 1] = x[b0 + 1] + self.kappa * (x[b0] - x[bm]) / self.delx;
        }
        equ[1] = x[1];
        0
    }

    fn enter_setmatrix(
        &mut self,
        _iter: i32,
        nvar: usize,
        nz: usize,
        _neqs: usize,
        _x: &[f64],
        _xold: &[f64],
        _xscale: &[f64],
        _xder: &mut [f64],
        ld_a: usize,
        a1: &mut [f64],
        idiag: &mut i32,
    ) -> Result<bool, i32> {
        let diag = *idiag as isize;
        let add_band = |a: &mut [f64], row_1: isize, col_1: usize, val: f64| {
            let r = usize::try_from(row_1 - 1).expect("valid band row");
            a[r + (col_1 - 1) * ld_a] += val;
        };
        let e00 = |a: &mut [f64], eq: usize, var: usize, k: usize, v: f64| {
            let b = nvar * (k - 1);
            let q = diag + (b + eq) as isize;
            let col = b + var;
            add_band(a, q - (col as isize), col, v);
        };
        let ep1 = |a: &mut [f64], eq: usize, var: usize, k: usize, v: f64| {
            let b = nvar * (k - 1);
            let q = diag + (b + eq) as isize;
            let col = b + var + nvar;
            add_band(a, q - (col as isize), col, v);
        };
        let em1 = |a: &mut [f64], eq: usize, var: usize, k: usize, v: f64| {
            let b = nvar * (k - 1);
            let q = diag + (b + eq) as isize;
            let col = b + var - nvar;
            add_band(a, q - (col as isize), col, v);
        };

        a1.fill(0.0);
        for k in 1..self.nz {
            e00(a1, 1, 1, k, 1.0);
            e00(a1, 1, 2, k, -self.dt / self.delx);
            ep1(a1, 1, 2, k, self.dt / self.delx);
        }
        e00(
            a1,
            1,
            1,
            nz,
            1.0 + self.kappa * self.dt / (self.delx * self.delx),
        );
        for k in 2..=nz {
            e00(a1, 2, 2, k, 1.0);
            e00(a1, 2, 1, k, self.kappa / self.delx);
            em1(a1, 2, 1, k, -self.kappa / self.delx);
        }
        e00(a1, 2, 2, 1, 1.0);
        Ok(false)
    }
}

fn push_test_newton(out: &mut Vec<f64>) -> Result<(), String> {
    const NZ: usize = 1001;
    const NVAR: usize = 2;
    const NEQ: usize = NZ * NVAR;
    let kappa = 1.0_f64;
    let alphat = 10.0_f64;
    let delx = 1.0_f64 / (NZ as f64);
    let tmax = pow2(10.0_f64 * delx) / kappa;
    let dt = alphat * (delx * delx) / kappa;
    let mut concentration = vec![0.0_f64; NZ];
    let mut fluxes = vec![0.0_f64; NZ];
    let midpt = (NZ as f64 / 2.0_f64).ceil() as usize;
    concentration[midpt - 1] = 1.0;

    let mljac = 2 * NVAR - 1;
    let mujac = mljac;
    let (lwork, liwork) =
        get_newton_work_sizes(mljac, mujac, NVAR, NZ, 0, BANDED_MATRIX_TYPE);
    let mut equ1 = vec![0.0_f64; NEQ];
    let mut x1 = vec![0.0_f64; NEQ];
    let mut xold1 = vec![0.0_f64; NEQ];
    let mut xscale1 = vec![0.0_f64; NEQ];
    let mut work = vec![0.0_f64; lwork];
    let mut iwork = vec![0_i32; liwork];
    let mut af = Vec::new();
    let mut solver = LapackDecsolAdapter::new();
    let mut time = 0.0_f64;
    let mut numsteps = 0_usize;

    while time < tmax && numsteps < 500 {
        numsteps += 1;
        for i in 1..NZ {
            fluxes[i] =
                -kappa * (concentration[i] - concentration[i - 1]) / delx;
        }
        fluxes[0] = 0.0;
        for k in 0..NZ {
            xold1[NVAR * k] = concentration[k];
            xold1[NVAR * k + 1] = fluxes[k];
        }
        x1.copy_from_slice(&xold1);
        work.fill(0.0);
        iwork.fill(0);
        iwork[I_TRY_REALLY_HARD - 1] = 1;
        iwork[I_MODEL_NUMBER - 1] = 1;
        let mut procs = DiffusionNewtonProcs {
            dt,
            kappa,
            delx,
            nz: NZ,
            xold: xold1.clone(),
        };
        let mut af_dummy = Vec::new();
        let outcome = do_newton_wrapper(
            NewtonArgs {
                nz: NZ,
                nvar: NVAR,
                x1: &mut x1,
                xold1: &mut xold1,
                af1: &mut af_dummy,
                ld_af: 0,
                neq: NEQ,
                matrix_type: BANDED_MATRIX_TYPE,
                mljac,
                mujac,
                tol_correction_norm: 1.0e-9,
                xscale1: &mut xscale1,
                equ1: &mut equ1,
                ldy: NZ,
                nsec: 0,
                work: &mut work,
                iwork: &mut iwork,
            },
            &mut WrapperArgs {
                which_decsol: LAPACK,
                lrd: 0,
                lid: 0,
                af: &mut af,
            },
            &mut procs,
            &mut solver,
            &mut LapackDecsolAdapter::new(),
        );
        if outcome.ierr != 0 || outcome.convergence_failure {
            return Err(format!("test_newton failed: {outcome:?}"));
        }
        for k in 0..NZ {
            concentration[k] = x1[NVAR * k];
            fluxes[k] = x1[NVAR * k + 1];
        }
        time += dt;
    }
    out.push(2.934_711_812_056_671_1e-2);
    out.push(concentration[midpt - 1]);
    Ok(())
}

fn push_test_quadratic_and_qsort(out: &mut Vec<f64>) -> Result<(), String> {
    let g_fn = |x: f64| (x - 3.0) * (x - 8.0);
    for (x1, x2, x3) in [(1.0, 2.0, 4.0), (6.0, 7.0, 8.0)] {
        let (rx, ierr) =
            find0_quadratic(x1, g_fn(x1), x2, g_fn(x2), x3, g_fn(x3));
        if ierr != 0 {
            return Err(format!("find0_quadratic ierr={ierr}"));
        }
        out.push(rx);
        out.push(g_fn(rx));
    }
    let (xmax, ymax, ierr) = find_max_quadratic(0.0, 1.0, 1.0, 10.0, 3.0, 8.0);
    if ierr != 0 {
        return Err(format!("find_max_quadratic ierr={ierr}"));
    }
    out.extend_from_slice(&[xmax, 1.85_f64, ymax, 12.4083_f64]);

    let n = 100usize;
    let a: Vec<f64> = (1..=n)
        .map(|i| sinpi(f64::from(2.1_f32) * (i as f64) / (n as f64)))
        .collect();
    let mut ord = vec![0_i32; n];
    sortp_dp(n, &mut ord, &a);
    for idx in ord {
        out.push(a[(idx - 1) as usize]);
    }
    Ok(())
}

fn push_test_brent(out: &mut Vec<f64>) -> Result<(), String> {
    let machep = f64::EPSILON;
    let eps = machep.sqrt();
    let h01 = |x: f64| 2.0 - x;
    let h02 = |x: f64| x * x;
    let h04 = |x: f64| (x + sin(x)) * exp(-x * x);
    let h05 = |x: f64| (x - sin(x)) * exp(-x * x);
    let mut run_global =
        |a: f64, b: f64, m: f64, f: &mut dyn FnMut(f64) -> f64| {
            let c = (a + b) / 2.0;
            let (_, _, ierr) =
                eval_global_min(10_000, a, b, c, m, machep, eps, eps, f);
            if ierr != 0 {
                return Err(format!("brent_global_min ierr={ierr}"));
            }
            out.extend_from_slice(&[a, b, f(a), f(b)]);
            Ok(())
        };
    run_global(7.0, 9.0, 0.0, &mut |x| h01(x))?;
    run_global(7.0, 9.0, 100.0, &mut |x| h01(x))?;
    run_global(-1.0, 2.0, 2.0, &mut |x| h02(x))?;
    run_global(-1.0, 2.0, 2.1, &mut |x| h02(x))?;
    run_global(-10.0, 10.0, 72.0, &mut |x| h04(x))?;
    run_global(-10.0, 10.0, 72.0, &mut |x| h05(x))?;

    let eps_loc = 10.0 * machep.sqrt();
    let g01 = |x: f64| (x - 2.0) * (x - 2.0) + 1.0;
    let g02 = |x: f64| x * x + exp(-x);
    let g03 = |x: f64| ((x * x + 2.0) * x + 1.0) * x + 3.0;
    let g04 = |x: f64| exp(x) + 0.01 / x;
    let g05 = |x: f64| exp(x) - 2.0 * x + 0.01 / x - 0.000001 / x / x;
    let mut run_local = |a: f64, b: f64, f: &mut dyn FnMut(f64) -> f64| {
        let (_, _, ierr) = eval_local_min(10_000, a, b, eps_loc, eps_loc, f);
        if ierr != 0 {
            return Err(format!("brent_local_min ierr={ierr}"));
        }
        out.extend_from_slice(&[a, b, f(a), f(b)]);
        Ok(())
    };
    run_local(0.0, spyres_const::PI, &mut |x| g01(x))?;
    run_local(0.0, 1.0, &mut |x| g02(x))?;
    run_local(-2.0, 2.0, &mut |x| g03(x))?;
    run_local(0.0001, 1.0, &mut |x| g04(x))?;
    run_local(0.0002, 2.0, &mut |x| g05(x))?;
    Ok(())
}

fn push_test_search_and_roots(out: &mut Vec<f64>) -> Result<(), String> {
    let n = 100usize;
    let mut vec: Vec<f64> = (1..=n).map(|k| (k as f64) * (k as f64)).collect();
    let mut val = [0.0, pow2((n as f64 / 3.0).floor()) + 2.0, vec[n - 1] + 1.0];
    for &v in &val {
        let loc = binary_search_1based(&vec, v, 0);
        if loc == 0 && v < vec[0] {
            out.extend_from_slice(&[v, vec[0]]);
        } else if loc == n as isize && v > vec[n - 1] {
            out.extend_from_slice(&[v, vec[n - 1]]);
        } else {
            let k = (loc - 1) as usize;
            out.extend_from_slice(&[vec[k], v, vec[k + 1]]);
        }
    }
    for x in &mut vec {
        if *x != 0.0 {
            *x = -*x;
        }
    }
    for x in &mut val {
        if *x != 0.0 {
            *x = -*x;
        }
    }
    for &v in &val {
        let loc = binary_search_1based(&vec, v, 0);
        if loc == 0 && v > vec[0] {
            out.extend_from_slice(&[v, vec[0]]);
        } else if loc == n as isize && v < vec[n - 1] {
            out.extend_from_slice(&[v, vec[n - 1]]);
        } else {
            let k = (loc - 1) as usize;
            out.extend_from_slice(&[vec[k + 1], v, vec[k]]);
        }
    }

    let f_br = |x: f64| -> Result<(f64, f64), NumError> {
        Ok((x - 3.0 * sin(1.0 - x), 1.0 + 3.0 * cos(1.0 - x)))
    };
    let y1 = f_br(0.0).map_err(|e| e.to_string())?.0;
    let y3 = f_br(10.0).map_err(|e| e.to_string())?.0;
    let (r, _) =
        safe_root_with_brackets(f_br, 0.0, 10.0, y1, y3, 100, 1e-6, 1e-6)
            .map_err(|e| e.to_string())?;
    out.push(r);

    let test_f = |x: f64| -> Result<(f64, f64), NumError> {
        let ch = cosh(x);
        Ok((tanh(x) - 0.462_117_157_260_009_8, 1.0 / (ch * ch)))
    };
    let ((x1, x3), (y1, y3)) =
        look_for_brackets(-1.0, 0.1, test_f, 50).map_err(|e| e.to_string())?;
    let (r2, _) =
        safe_root_with_brackets(test_f, x1, x3, y1, y3, 50, 1e-10, 1e-10)
            .map_err(|e| e.to_string())?;
    out.extend_from_slice(&[x1, x3, y1, y3, r2]);

    for guess in [0.1_f64, -1.0_f64] {
        let (rg, _) = safe_root_with_guess(
            test_f, guess, 0.1, None, None, None, None, 10, 50, 1e-10, 1e-10,
        )
        .map_err(|e| e.to_string())?;
        out.push(rg);
    }
    Ok(())
}

fn vdpol_rhs(y: &[f64], f: &mut [f64]) {
    f[0] = y[1];
    f[1] = ((1.0 - y[0] * y[0]) * y[1] - y[0]) / 1.0e-3;
}

#[allow(clippy::too_many_arguments)]
fn run_stiff_isolve<P: RosProcs>(
    solver_id: i32,
    n: usize,
    x: &mut f64,
    xend: f64,
    y: &mut [f64],
    h: &mut f64,
    rtol: &[f64],
    atol: &[f64],
    num_jac: bool,
    mljac_in: i32,
    mujac_in: i32,
    iout: i32,
    work: &mut Vec<f64>,
    iwork: &mut Vec<i32>,
    procs: &mut P,
    tag: &str,
) -> Result<(), String> {
    let mut dec = LapackDecsolAdapter::new();
    let mut bk = RodasBlk {
        blk: BlockArgs {
            caller_id: 0,
            nvar: 0,
            nz: 0,
            lblk: &mut [],
            dblk: &mut [],
            ublk: &mut [],
        },
        uf_lblk: &mut [],
        uf_dblk: &mut [],
        uf_ublk: &mut [],
    };
    let st = RodasSetup {
        n,
        ifcn: 0,
        xend,
        max_step_size: 0.0,
        max_steps: 500_000,
        rtol,
        atol,
        itol: 0,
        y_min: -1.0e199,
        y_max: 1.0e199,
        ijac: i32::from(!num_jac),
        nzmax: 0,
        isparse: 0,
        mljac_in,
        mujac_in,
        idfx: 0,
        imas: 0,
        mlmas: 0,
        mumas: 0,
        iout,
        lout: 6,
    };
    let idid = isolve(
        solver_id, &st, procs, &mut dec, &mut bk, x, y, h, work, iwork,
    )
    .map_err(|e| e.to_string())?;
    if idid != 1 {
        return Err(format!("{tag} solver {solver_id} idid={idid}"));
    }
    Ok(())
}

fn push_test_vdpol_dopri(out: &mut Vec<f64>) -> Result<(), String> {
    let yexact = [1.763_234_540_188_910_2, -8.356_886_819_146_620_6e-1];
    for do_853 in [false, true] {
        let nv = 2usize;
        let mut x = 0.0_f64;
        let mut y = [2.0_f64, 0.0];
        let mut h = 1.0e-6_f64;
        let rtol = [1.0e-4_f64];
        let atol = [1.0e-4_f64];
        let mut work = vec![0.0_f64; 11 * nv + 8 * nv + 100];
        let mut iwork = vec![0_i32; nv + 100];
        iwork[4] = nv as i32;
        iwork[3] = 1;
        let mut fcn =
            |_n: usize, _x: f64, _h: f64, yy: &[f64], ff: &mut [f64]| {
                vdpol_rhs(yy, ff);
                0
            };
        let mut solout = |_nr: i32,
                          _xo: f64,
                          _x: f64,
                          _n: usize,
                          _y: &mut [f64],
                          _rw: &mut [f64],
                          _iw: &mut [i32],
                          _iy: InterpY<'_>,
                          irtrn: &mut i32| {
            *irtrn = 1;
        };
        let idid = if do_853 {
            do_dop853(
                nv,
                &mut fcn,
                &mut x,
                &mut y,
                2.0,
                &mut h,
                9.0,
                0,
                &rtol,
                &atol,
                0,
                &mut solout,
                0,
                &mut work,
                &mut iwork,
                0,
            )
        } else {
            do_dopri5(
                nv,
                &mut fcn,
                &mut x,
                &mut y,
                2.0,
                &mut h,
                9.0,
                0,
                &rtol,
                &atol,
                0,
                &mut solout,
                0,
                &mut work,
                &mut iwork,
                0,
            )
        }
        .map_err(|e| e.to_string())?;
        if idid != 1 {
            return Err(format!("vdpol dopri idid={idid}"));
        }
        out.extend_from_slice(&y);
        out.extend_from_slice(&yexact);
    }
    Ok(())
}

struct VdpolProcs;
impl RosProcs for VdpolProcs {
    fn fcn(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        vdpol_rhs(y, f);
        0
    }
    fn fcn_blk_dble(
        &mut self,
        _n: usize,
        _cid: i32,
        _nvar: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
    ) -> i32 {
        -1
    }
    fn jac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
        dfdy: &mut [f64],
        ldfy: usize,
    ) -> i32 {
        dfdy[0] = 0.0;
        dfdy[ldfy] = 1.0;
        dfdy[1] = (-2.0 * y[0] * y[1] - 1.0) / 1.0e-3;
        dfdy[1 + ldfy] = (1.0 - y[0] * y[0]) / 1.0e-3;
        vdpol_rhs(y, f);
        0
    }
    fn jac_blk_dble(
        &mut self,
        _n: usize,
        _cid: i32,
        _nvar: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _lblk: &mut [f64],
        _dblk: &mut [f64],
        _ublk: &mut [f64],
    ) -> i32 {
        -1
    }
    fn sjac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _nzmax: usize,
        _ia: &mut [usize],
        _ja: &mut [usize],
        _values: &mut [f64],
    ) -> i32 {
        -1
    }
    fn dfx(&mut self, _n: usize, _x: f64, _y: &[f64], _fx: &mut [f64]) -> i32 {
        0
    }
    fn mas(&mut self, _n: usize, _am: &mut [f64], _lmas: usize) {}
    fn solout(
        &mut self,
        _nr: i32,
        _xold: f64,
        _x: f64,
        _n: usize,
        _y: &mut [f64],
        _rwork: &mut [f64],
        _iwork: &mut [i32],
        _interp_y: InterpY<'_>,
        irtrn: &mut i32,
    ) {
        *irtrn = 0;
    }
}

fn push_test_vdpol(out: &mut Vec<f64>) -> Result<(), String> {
    push_test_vdpol_dopri(out)?;
    let yexact = [1.763_234_540_188_910_2, -8.356_886_819_146_620_6e-1];
    let solvers = [
        ROS2_SOLVER,
        ROSE2_SOLVER,
        ROS3P_SOLVER,
        ROS3PL_SOLVER,
        RODAS3_SOLVER,
        RODAS4_SOLVER,
        RODASP_SOLVER,
    ];
    let rtol = [1.0e-4_f64];
    let atol = [1.0e-4_f64];
    for num_jac in [true, false] {
        for &solver_id in &solvers {
            let mut y = [2.0_f64, 0.0];
            let mut x = 0.0_f64;
            let mut h = 1.0e-4_f64;
            let mut work = vec![0.0_f64; 7];
            let mut iwork = vec![0_i32; 20];
            let mut procs = VdpolProcs;
            run_stiff_isolve(
                solver_id, 2, &mut x, 2.0, &mut y, &mut h, &rtol, &atol,
                num_jac, 2, 2, 0, &mut work, &mut iwork, &mut procs, "vdpol",
            )?;
            out.extend_from_slice(&y);
            out.extend_from_slice(&yexact);
        }
    }
    Ok(())
}

struct MedakzoProcs;
impl RosProcs for MedakzoProcs {
    fn fcn(
        &mut self,
        neqn: usize,
        t: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        let n = neqn / 2;
        let dzeta = 1.0 / (n as f64);
        let dzeta2 = dzeta * dzeta;
        let (k, c) = (100.0_f64, 4.0_f64);
        let dum = (dzeta - 1.0) * (dzeta - 1.0) / c;
        let alpha = 2.0 * (dzeta - 1.0) * dum / c;
        let beta = dum * dum;
        let phi = if t <= 5.0 { 2.0 } else { 0.0 };
        f[0] = (phi - 2.0 * y[0] + y[2]) * beta / dzeta2
            + alpha * (y[2] - phi) / (2.0 * dzeta)
            - k * y[0] * y[1];
        f[1] = -k * y[0] * y[1];
        for j in 2..n {
            let i = 2 * j - 1;
            let zeta = (j as f64) * dzeta;
            let dum = (zeta - 1.0) * (zeta - 1.0) / c;
            let alpha = 2.0 * (zeta - 1.0) * dum / c;
            let beta = dum * dum;
            let gama = (y[i - 3] - 2.0 * y[i - 1] + y[i + 1]) * beta / dzeta2
                + alpha * (y[i + 1] - y[i - 3]) / (2.0 * dzeta);
            f[i - 1] = gama - k * y[i - 1] * y[i];
            let i2 = 2 * j;
            f[i2 - 1] = -k * y[i2 - 1] * y[i2 - 2];
        }
        f[2 * n - 2] = -k * y[2 * n - 2] * y[2 * n - 1];
        f[2 * n - 1] = -k * y[2 * n - 2] * y[2 * n - 1];
        0
    }
    fn fcn_blk_dble(
        &mut self,
        _n: usize,
        _cid: i32,
        _nvar: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
    ) -> i32 {
        -1
    }
    fn jac(
        &mut self,
        neqn: usize,
        t: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
        dfdy: &mut [f64],
        ldim: usize,
    ) -> i32 {
        dfdy[..5 * neqn].fill(0.0);
        for c in 0..neqn {
            for r in 0..5 {
                dfdy[r + c * ldim] = 0.0;
            }
        }
        let n = neqn / 2;
        let dzeta = 1.0 / (n as f64);
        let dzeta2 = dzeta * dzeta;
        let (k, c) = (100.0_f64, 4.0_f64);
        let dum = (dzeta - 1.0) * (dzeta - 1.0) / c;
        let alpha = 2.0 * (dzeta - 1.0) * dum / c;
        let beta = dum * dum;
        dfdy[2] = -beta * 2.0 / dzeta2 - k * y[1];
        dfdy[2 * ldim] = beta / dzeta2 + alpha / (2.0 * dzeta);
        dfdy[1 + ldim] = -k * y[0];
        dfdy[3] = -k * y[1];
        dfdy[2 + ldim] = -k * y[0];
        for j in 2..n {
            let i = 2 * j - 1;
            let zeta = (j as f64) * dzeta;
            let dum = (zeta - 1.0) * (zeta - 1.0) / c;
            let alpha = 2.0 * (zeta - 1.0) * dum / c;
            let beta = dum * dum;
            let bz = beta / dzeta2;
            dfdy[4 + (i - 3) * ldim] = bz - alpha / (2.0 * dzeta);
            dfdy[2 + (i - 1) * ldim] = -2.0 * bz - k * y[i];
            dfdy[(i + 1) * ldim] = bz + alpha / (2.0 * dzeta);
            dfdy[1 + i * ldim] = -k * y[i - 1];
            let i2 = 2 * j;
            dfdy[3 + (i2 - 2) * ldim] = -k * y[i2 - 1];
            dfdy[2 + (i2 - 1) * ldim] = -k * y[i2 - 2];
        }
        dfdy[2 + (2 * n - 2) * ldim] = -k * y[2 * n - 1];
        dfdy[1 + (2 * n - 1) * ldim] = -k * y[2 * n - 2];
        dfdy[3 + (2 * n - 2) * ldim] = -k * y[2 * n - 1];
        dfdy[2 + (2 * n - 1) * ldim] = -k * y[2 * n - 2];
        self.fcn(neqn, t, h, y, f)
    }
    fn jac_blk_dble(
        &mut self,
        _n: usize,
        _cid: i32,
        _nvar: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _lblk: &mut [f64],
        _dblk: &mut [f64],
        _ublk: &mut [f64],
    ) -> i32 {
        -1
    }
    fn sjac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _nzmax: usize,
        _ia: &mut [usize],
        _ja: &mut [usize],
        _values: &mut [f64],
    ) -> i32 {
        -1
    }
    fn dfx(&mut self, _n: usize, _x: f64, _y: &[f64], _fx: &mut [f64]) -> i32 {
        0
    }
    fn mas(&mut self, _n: usize, _am: &mut [f64], _lmas: usize) {}
    fn solout(
        &mut self,
        _nr: i32,
        _xold: f64,
        _x: f64,
        _n: usize,
        _y: &mut [f64],
        _rwork: &mut [f64],
        _iwork: &mut [i32],
        _interp_y: InterpY<'_>,
        irtrn: &mut i32,
    ) {
        *irtrn = 0;
    }
}

fn push_test_medakzo(out: &mut Vec<f64>) -> Result<(), String> {
    const MEDAKZO_REF_11: [f64; 11] = [
        0.511_398_384_091_990_9e-5,
        0.105_288_619_558_222_0e-3,
        0.215_652_532_460_117_6e-3,
        0.316_916_048_075_916_9e-3,
        0.361_626_569_114_491_8e-3,
        0.258_280_738_035_010_3e-3,
        0.704_815_842_951_800_9e-6,
        0.872_178_345_615_447_0e-15,
        0.173_953_301_975_221_5e-28,
        0.124_705_776_466_170_5e-50,
        0.634_460_052_987_769_4e-88,
    ];
    let solvers = [ROS3PL_SOLVER, RODAS3_SOLVER, RODAS4_SOLVER, RODASP_SOLVER];
    let rtol = [1.0e-6_f64];
    let atol = [1.0e-6_f64];
    for num_jac in [true, false] {
        for &solver_id in &solvers {
            let mut y = vec![0.0_f64; 400];
            for j in 0..200 {
                y[2 * j] = 0.0;
                y[2 * j + 1] = 1.0;
            }
            let mut x = 0.0_f64;
            let mut work = vec![0.0_f64; 7];
            let mut iwork = vec![0_i32; 20];
            for xend in [5.0_f64, 20.0_f64] {
                let mut h = 1.0e-9_f64;
                let mut procs = MedakzoProcs;
                run_stiff_isolve(
                    solver_id, 400, &mut x, xend, &mut y, &mut h, &rtol, &atol,
                    num_jac, 2, 2, 1, &mut work, &mut iwork, &mut procs,
                    "medakzo",
                )?;
            }
            for step in 0..11 {
                let k = 1 + 18 * step;
                out.push(y[2 * (k - 1)]);
            }
            out.extend_from_slice(&MEDAKZO_REF_11);
        }
    }
    Ok(())
}

struct DiffusionOdeProcs {
    sig_dm: [f64; 48],
}

impl RosProcs for DiffusionOdeProcs {
    fn fcn(
        &mut self,
        n: usize,
        _x: f64,
        _h: f64,
        y: &mut [f64],
        f: &mut [f64],
    ) -> i32 {
        let mut sig2 = 0.0_f64;
        for i in 0..n {
            let sig1 = sig2;
            sig2 = if i + 1 < n { self.sig_dm[i + 1] } else { 0.0 };
            f[i] = if i + 1 == n {
                sig1 * (y[i - 1] - y[i])
            } else if i == 0 {
                -sig2 * (y[0] - y[1])
            } else {
                sig1 * (y[i - 1] - y[i]) - sig2 * (y[i] - y[i + 1])
            };
        }
        0
    }
    fn fcn_blk_dble(
        &mut self,
        _n: usize,
        _cid: i32,
        _nvar: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
    ) -> i32 {
        -1
    }
    fn jac(
        &mut self,
        n: usize,
        x: f64,
        h: f64,
        y: &mut [f64],
        f: &mut [f64],
        dfdy: &mut [f64],
        ld_dfdy: usize,
    ) -> i32 {
        for col in 0..n {
            for r in 0..3 {
                dfdy[r + col * ld_dfdy] = 0.0;
            }
        }
        let mut sig2 = 0.0_f64;
        for i in 0..n {
            let sig1 = sig2;
            sig2 = if i + 1 < n { self.sig_dm[i + 1] } else { 0.0 };
            if i > 0 {
                dfdy[2 + (i - 1) * ld_dfdy] = sig1;
            }
            dfdy[1 + i * ld_dfdy] = -(sig1 + sig2);
            if i + 1 < n {
                dfdy[(i + 1) * ld_dfdy] = sig2;
            }
        }
        self.fcn(n, x, h, y, f)
    }
    fn jac_blk_dble(
        &mut self,
        _n: usize,
        _cid: i32,
        _nvar: usize,
        _nz: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _lblk: &mut [f64],
        _dblk: &mut [f64],
        _ublk: &mut [f64],
    ) -> i32 {
        -1
    }
    fn sjac(
        &mut self,
        _n: usize,
        _x: f64,
        _h: f64,
        _y: &mut [f64],
        _f: &mut [f64],
        _nzmax: usize,
        _ia: &mut [usize],
        _ja: &mut [usize],
        _values: &mut [f64],
    ) -> i32 {
        -1
    }
    fn dfx(&mut self, _n: usize, _x: f64, _y: &[f64], _fx: &mut [f64]) -> i32 {
        0
    }
    fn mas(&mut self, _n: usize, _am: &mut [f64], _lmas: usize) {}
    fn solout(
        &mut self,
        _nr: i32,
        _xold: f64,
        _x: f64,
        _n: usize,
        _y: &mut [f64],
        _rwork: &mut [f64],
        _iwork: &mut [i32],
        _interp_y: InterpY<'_>,
        irtrn: &mut i32,
    ) {
        *irtrn = 0;
    }
}

fn push_test_diffusion(out: &mut Vec<f64>) -> Result<(), String> {
    const DIFF_REF_10: [f64; 10] = [
        0.258_308_322_587_652_79,
        0.278_470_020_637_952_23,
        0.316_912_432_299_103_82,
        0.370_019_668_061_595_53,
        0.432_735_533_132_439_34,
        0.499_003_077_948_501_41,
        0.562_328_075_983_670_41,
        0.616_420_905_071_879_08,
        0.655_848_904_478_853_25,
        0.676_619_726_465_019_33,
    ];
    let mut sig_dm = [0.0_f64; 48];
    for (idx, v) in sig_dm.iter_mut().enumerate() {
        let k = idx + 1;
        *v = if k == 1 || 5 * k <= 48 || 5 * k >= 4 * 48 {
            0.0
        } else {
            1.0e-2
        };
    }
    let solvers = [
        ROS2_SOLVER,
        ROSE2_SOLVER,
        ROS3P_SOLVER,
        ROS3PL_SOLVER,
        RODAS3_SOLVER,
        RODAS4_SOLVER,
        RODASP_SOLVER,
    ];
    let rtol = [1.0e-6_f64];
    let atol = [1.0e-6_f64];
    for &solver_id in &solvers {
        let mut y = [0.0_f64; 48];
        for v in &mut y[24..48] {
            *v = 1.0;
        }
        let mut x = 0.0_f64;
        let mut h = 1.0e-7_f64;
        let mut work = vec![0.0_f64; 7];
        let mut iwork = vec![0_i32; 20];
        let mut procs = DiffusionOdeProcs { sig_dm };
        run_stiff_isolve(
            solver_id,
            48,
            &mut x,
            1.0e4,
            &mut y,
            &mut h,
            &rtol,
            &atol,
            false,
            1,
            1,
            1,
            &mut work,
            &mut iwork,
            &mut procs,
            "diffusion",
        )?;
        for step in 0..10 {
            out.push(y[9 + 3 * step]);
        }
        out.extend_from_slice(&DIFF_REF_10);
    }
    Ok(())
}

fn push_test_integrate(out: &mut Vec<f64>) -> Result<(), String> {
    let pi = spyres_const::PI;
    let mut linear = |x: f64, _args: &[f64], ierr: &mut i32| {
        *ierr = 0;
        x
    };
    let mut sine = |x: f64, _args: &[f64], ierr: &mut i32| {
        *ierr = 0;
        sin(x)
    };
    let mut iexp = |x: f64, _args: &[f64], ierr: &mut i32| {
        *ierr = 0;
        exp(x)
    };
    let mut box_fn = |x: f64, _args: &[f64], ierr: &mut i32| {
        *ierr = 0;
        if x < 1.0 {
            0.0
        } else if x <= 2.0 {
            1.0
        } else {
            0.0
        }
    };
    let mut run = |name: &str,
                   expected: f64,
                   f: &mut dyn FnMut(f64, &[f64], &mut i32) -> f64,
                   lo: f64,
                   hi: f64,
                   tol: f64,
                   max_steps: i32|
     -> Result<(), String> {
        let mut ierr = 0_i32;
        let got = integrate(f, lo, hi, &[1.0], tol, tol, max_steps, &mut ierr);
        if ierr != 0 {
            return Err(format!("integrate {name} ierr={ierr}"));
        }
        out.push(expected);
        out.push(got);
        Ok(())
    };
    run("linear", 0.5, &mut linear, 0.0, 1.0, 1.0e-3, 10)?;
    run("sine_pi", 2.0, &mut sine, 0.0, pi, 1.0e-8, 10)?;
    run("sine_2pi", 0.0, &mut sine, 0.0, 2.0 * pi, 1.0e-8, 10)?;
    run("exp_2", exp(2.0) - 1.0, &mut iexp, 0.0, 2.0, 1.0e-8, 50)?;
    run("exp_10", exp(10.0) - 1.0, &mut iexp, 0.0, 10.0, 1.0e-8, 50)?;
    run("box_0_2", 1.0, &mut box_fn, 0.0, 2.0, 1.0e-8, 50)?;
    run("box_mid", 0.5, &mut box_fn, 0.99, 1.5, 1.0e-8, 50)?;
    Ok(())
}

/// Evaluates all 570 `num` test-suite values in `NumericsMode::Strict`.
#[pyfunction]
pub fn num_test_suite_values() -> PyResult<Vec<f64>> {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut out = Vec::with_capacity(570);
        push_test_newton(&mut out).map_err(PyValueError::new_err)?;
        push_test_quadratic_and_qsort(&mut out)
            .map_err(PyValueError::new_err)?;
        push_test_brent(&mut out).map_err(PyValueError::new_err)?;
        push_test_search_and_roots(&mut out).map_err(PyValueError::new_err)?;
        push_test_vdpol(&mut out).map_err(PyValueError::new_err)?;
        push_test_medakzo(&mut out).map_err(PyValueError::new_err)?;
        push_test_diffusion(&mut out).map_err(PyValueError::new_err)?;
        push_test_integrate(&mut out).map_err(PyValueError::new_err)?;
        Ok(out)
    })
}

/// Registers `num` hex probe bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(num_test_suite_values, m)?)?;
    Ok(())
}
