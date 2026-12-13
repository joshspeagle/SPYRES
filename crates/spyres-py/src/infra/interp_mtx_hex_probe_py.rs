// SPDX-License-Identifier: GPL-3.0-or-later
//! Level-2 exact-hex test-suite probes for `mtx`, `interp_1d`, and `interp_2d`.

#![allow(clippy::excessive_precision)]

use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use spyres_const::PI;
use spyres_interp1d::exact::lib_api::{
    integrate_values, interp_3_to_2, interp_4pt_pm, interp_m3q, interp_pm,
    interp_values,
};
use spyres_interp1d::exact::{Real, MP_WORK_SIZE, PM_WORK_SIZE};
use spyres_interp2d::exact::lib_api::{
    interp_evbicub_db, interp_evbicub_sg, interp_evbipm, interp_mkbicub_db,
    interp_mkbicub_sg, interp_mkbipm,
};
use spyres_math::{cos, exp, sin, with_numerics_mode, NumericsMode};
use spyres_mtx::lapack::blas::dgemv;

#[allow(clippy::excessive_precision)]
const TEST_DATA_U: [f64; 100] = [
    0.3691382918814334,
    0.3695899829574669,
    0.3699633032242006,
    0.3709860746618878,
    0.3724175838188959,
    0.3742482756438662,
    0.3764768199547272,
    0.3790910321656262,
    0.3820871425096383,
    0.3854500131142883,
    0.3891727128876379,
    0.3932377816410259,
    0.3976355585696444,
    0.4023461172079230,
    0.4073570798427897,
    0.4126461990878889,
    0.4181985492965749,
    0.4239897218739848,
    0.4300024071530404,
    0.4362102270543894,
    0.4425936978527515,
    0.4491247203356548,
    0.4557819260544076,
    0.4625358769752868,
    0.4693638888826394,
    0.4762362700345437,
    0.4831315999154387,
    0.4900124769496845,
    0.4968509249135122,
    0.5036231656397859,
    0.5102978108992456,
    0.5168503329341820,
    0.5232493058916751,
    0.5294708374154181,
    0.5354843215442489,
    0.5412671682413143,
    0.5467901937111218,
    0.5520326792853251,
    0.5569674077513700,
    0.5615760727117703,
    0.5658339305000317,
    0.5697255981615711,
    0.5732292848999179,
    0.5763330504836860,
    0.5790185013283228,
    0.5812774415045446,
    0.5830949206727917,
    0.5844671751637984,
    0.5853828024764719,
    0.5858432670435806,
    0.5858432670435451,
    0.5853828024764413,
    0.5844671751637710,
    0.5830949206727681,
    0.5812774415045240,
    0.5790185013283052,
    0.5763330504836706,
    0.5732292848999045,
    0.5697255981615594,
    0.5658339305000216,
    0.5615760727117616,
    0.5569674077513626,
    0.5520326792853185,
    0.5467901937111161,
    0.5412671682413093,
    0.5354843215442447,
    0.5294708374154145,
    0.5232493058916718,
    0.5168503329341793,
    0.5102978108992431,
    0.5036231656397836,
    0.4968509249135103,
    0.4900124769496828,
    0.4831315999154373,
    0.4762362700345427,
    0.4693638888826384,
    0.4625358769752859,
    0.4557819260544067,
    0.4491247203356541,
    0.4425936978527509,
    0.4362102270543888,
    0.4300024071530398,
    0.4239897218739841,
    0.4181985492965744,
    0.4126461990878886,
    0.4073570798427895,
    0.4023461172079228,
    0.3976355585696443,
    0.3932377816410258,
    0.3891727128876379,
    0.3854500131142883,
    0.3820871425096385,
    0.3790910321656264,
    0.3764768199547278,
    0.3742482756438669,
    0.3724175838188968,
    0.3709860746618888,
    0.3699633032242018,
    0.3695899829574566,
    0.3691382918814347,
];

const N_WORK_1D: i32 = if PM_WORK_SIZE > MP_WORK_SIZE {
    PM_WORK_SIZE
} else {
    MP_WORK_SIZE
};

fn build_1d_grid_and_coeffs<T: Real>(
    increasing: bool,
    use_m3q: bool,
    tag: &str,
) -> Result<(Vec<T>, Vec<T>), String> {
    let n = TEST_DATA_U.len();
    let dx = T::c(0.594_059_405_940_594);
    let mut init_xs = Vec::with_capacity(n);
    for i in 0..n {
        let x = dx.mul_strict(T::int(i as i32));
        init_xs.push(if increasing { x } else { -x });
    }
    let mut f1 = vec![T::zero(); 4 * n];
    for (k, &u) in TEST_DATA_U.iter().enumerate() {
        f1[4 * k] = T::c(u);
    }
    let mut work = vec![T::zero(); n * (N_WORK_1D as usize)];
    let ierr = if use_m3q {
        interp_m3q(&init_xs, n, &mut f1, N_WORK_1D, &mut work, tag)
    } else {
        interp_pm(&init_xs, n, &mut f1, N_WORK_1D, &mut work, tag)
    };
    if ierr != 0 {
        return Err(format!("{tag} failed with ierr={ierr}"));
    }
    Ok((init_xs, f1))
}

fn push_1d_slopes_and_vals<T: Real>(
    out: &mut Vec<f64>,
    increasing: bool,
    use_m3q: bool,
    tag: &str,
    slope_count: usize,
    xs_lit: &[f64],
) -> Result<(), String> {
    let (init_xs, f1) =
        build_1d_grid_and_coeffs::<T>(increasing, use_m3q, tag)?;
    for k in 0..slope_count {
        out.push(f1[4 * k + 1].to_f64());
    }
    let xs: Vec<T> = xs_lit
        .iter()
        .map(|&v| {
            let t = T::c(v);
            if increasing {
                t
            } else {
                -t
            }
        })
        .collect();
    let mut vals = vec![T::zero(); xs.len()];
    let ierr =
        interp_values(&init_xs, init_xs.len(), &f1, xs.len(), &xs, &mut vals);
    if ierr != 0 {
        return Err(format!("{tag} interp_values failed with ierr={ierr}"));
    }
    for v in vals {
        out.push(v.to_f64());
    }
    Ok(())
}

fn push_1d_test2<T: Real>(
    out: &mut Vec<f64>,
    increasing: bool,
) -> Result<(), String> {
    let n = 43usize;
    let dx = T::int(1).div_strict(T::int((n - 1) as i32));
    let four = T::int(4);
    let mut init_xs = Vec::with_capacity(n);
    let mut f1 = vec![T::zero(); 4 * n];
    for i in 0..n {
        let mut x = four.mul_strict(dx).mul_strict(T::int(i as i32));
        if !increasing {
            x = -x;
        }
        init_xs.push(x);
        f1[4 * i] = T::c(sin(x.to_f64()));
    }
    let mut work = vec![T::zero(); n * (N_WORK_1D as usize)];
    let ierr = interp_m3q(&init_xs, n, &mut f1, N_WORK_1D, &mut work, "test2");
    if ierr != 0 {
        return Err(format!("test2 interp_m3q failed with ierr={ierr}"));
    }
    let xs_raw = [
        0.0,
        PI / 4.0,
        PI / 3.0,
        PI / 2.0,
        2.0 * PI / 3.0,
        3.0 * PI / 4.0,
        19.0 * PI / 20.0,
    ];
    let xs: Vec<T> = xs_raw
        .iter()
        .map(|&v| {
            let t = T::c(v);
            if increasing {
                t
            } else {
                -t
            }
        })
        .collect();
    let mut vals = vec![T::zero(); xs.len()];
    let ierr = interp_values(&init_xs, n, &f1, xs.len(), &xs, &mut vals);
    if ierr != 0 {
        return Err(format!("test2 interp_values failed with ierr={ierr}"));
    }
    for (&x, &v) in xs.iter().zip(vals.iter()) {
        out.push(x.to_f64());
        out.push(v.to_f64());
        out.push(T::c(sin(x.to_f64())).to_f64());
    }
    let ierr = integrate_values(&init_xs, n, &f1, xs.len(), &xs, &mut vals);
    if ierr != 0 {
        return Err(format!("test2 integrate_values failed with ierr={ierr}"));
    }
    for i in 1..xs.len() {
        let exact =
            T::c(cos(xs[i - 1].to_f64())).sub_strict(T::c(cos(xs[i].to_f64())));
        out.push(xs[i].to_f64());
        out.push(vals[i].to_f64());
        out.push(exact.to_f64());
    }
    Ok(())
}

fn push_1d_4pt_and_3_to_2<T: Real>(out: &mut Vec<f64>) -> Result<(), String> {
    let x_pts = [
        T::c(PI / 4.0),
        T::c(PI / 3.0),
        T::c(PI / 2.0),
        T::c(2.0 * PI / 3.0),
        T::c(3.0 * PI / 4.0),
        T::c(19.0 * PI / 20.0),
    ];
    let y_pts = x_pts.map(|x| T::c(sin(x.to_f64())));
    let x_sub = [x_pts[1], x_pts[2], x_pts[3], x_pts[4]];
    let y_sub = [y_pts[1], y_pts[2], y_pts[3], y_pts[4]];
    let mut a = [T::zero(); 3];
    interp_4pt_pm(&x_sub, &y_sub, &mut a);
    let dx = x_pts[3].sub_strict(x_pts[2]).div_strict(T::int(2));
    let inner = a[1].add_strict(dx.mul_strict(a[2]));
    let mid = a[0].add_strict(dx.mul_strict(inner));
    let res = y_pts[2].add_strict(dx.mul_strict(mid));
    let exact = T::c(sin(x_pts[2].add_strict(dx).to_f64()));
    let err = res.sub_strict(exact).div_strict(exact).abs();
    out.push(res.to_f64());
    out.push(exact.to_f64());
    out.push(err.to_f64());

    let (nf00, nfp1, ierr) = interp_3_to_2(
        T::c(2.011_494_720_818_231_0e-3),
        T::c(2.009_730_737_308_361_9e-3),
        T::c(1.578_493_340_489_215_4e-3),
        T::c(1.327_058_290_478_661_6e-3),
        T::c(1.898_445_847_837_422_1e+30),
        T::c(1.457_973_823_386_626_0e+30),
        T::c(1.113_629_707_913_121_4e+30),
        "test_interp_3_to_2",
    );
    if ierr != 0 {
        return Err(format!("test_interp_3_to_2 failed with ierr={ierr}"));
    }
    out.push(nf00.to_f64());
    out.push(nfp1.to_f64());
    Ok(())
}

fn eval_interp_1d_precision<T: Real>(out: &mut Vec<f64>) -> Result<(), String> {
    for inc in [true, false] {
        push_1d_slopes_and_vals::<T>(
            out,
            inc,
            false,
            "test_min",
            2,
            &[10.0, 10.8],
        )?;
    }
    for inc in [true, false] {
        push_1d_slopes_and_vals::<T>(
            out,
            inc,
            true,
            "test1",
            3,
            &[10.0, 10.4, 10.8, 11.0],
        )?;
    }
    for inc in [true, false] {
        push_1d_test2::<T>(out, inc)?;
    }
    for inc in [true, false] {
        push_1d_slopes_and_vals::<T>(
            out,
            inc,
            false,
            "test3",
            3,
            &[10.0, 10.4, 10.8],
        )?;
    }
    push_1d_4pt_and_3_to_2::<T>(out)?;
    Ok(())
}

fn test_fcn_db(x: f64, y: f64) -> f64 {
    let r = (x * x + y * y).sqrt();
    let r0 = PI / 2.0;
    exp(-r / r0) * sin(x) * cos(y)
}

fn eval_interp_2d_db_case(
    out: &mut Vec<f64>,
    bicub: bool,
) -> Result<(), String> {
    let (nx, ny) = (31usize, 35usize);
    let dx = (PI - (-PI)) / ((nx - 1) as f64);
    let dy = (PI - (-PI)) / ((ny - 1) as f64);
    let mut xpts = vec![0.0_f64; nx];
    let mut ypts = vec![0.0_f64; ny];
    let mut f1 = vec![0.0_f64; 4 * nx * ny];
    for (i, xp) in xpts.iter_mut().enumerate() {
        let x = -PI + (i as f64) * dx;
        *xp = x;
        for (j, yp) in ypts.iter_mut().enumerate() {
            let y = -PI + (j as f64) * dy;
            if i == 0 {
                *yp = y;
            }
            f1[4 * (i + nx * j)] = test_fcn_db(x, y);
        }
    }
    let (mut ilinx, mut iliny) = (0_i32, 0_i32);
    if bicub {
        let (bcx, bcy) = (vec![0.0_f64; ny], vec![0.0_f64; nx]);
        let ier;
        (ilinx, iliny, ier) = interp_mkbicub_db(
            &xpts, nx as i32, &ypts, ny as i32, &mut f1, nx as i32, 0, &bcx, 0,
            &bcx, 0, &bcy, 0, &bcy,
        );
        if ier != 0 {
            return Err(format!("interp_mkbicub_db ier={ier}"));
        }
    } else {
        let ier = interp_mkbipm(&xpts, nx, ny, &mut f1, nx);
        if ier != 0 {
            return Err(format!("interp_mkbipm_db ier={ier}"));
        }
    }
    let mid_base = 4 * ((nx / 2 - 1) + nx * (ny / 2 - 1));
    out.extend_from_slice(&f1[mid_base..mid_base + 4]);

    let (x_min, x_max) = (0.1_f64, 0.8_f64 * PI);
    let (y_min, y_max) = (0.2_f64, 0.6_f64 * PI);
    let (qx_step, qy_step) = (x_max - x_min, (y_max - y_min) / 2.0);
    let ict = [1_i32, 1, 1, 0, 0, 0];
    for j in 0..3 {
        let y = y_min + f64::from(j) * qy_step;
        for i in 0..2 {
            let x = x_min + f64::from(i) * qx_step;
            out.push(x);
            out.push(y);
            if bicub {
                let mut fval = [0.0_f64; 6];
                let ier = interp_evbicub_db(
                    x, y, &xpts, nx as i32, &ypts, ny as i32, ilinx, iliny,
                    &f1, nx as i32, &ict, &mut fval,
                )
                .map_err(|e| e.to_string())?;
                if ier != 0 {
                    return Err(format!("interp_evbicub_db ier={ier}"));
                }
                out.extend_from_slice(&fval[0..3]);
            } else {
                let mut z = 0.0_f64;
                let ier =
                    interp_evbipm(x, y, &xpts, nx, &ypts, ny, &f1, nx, &mut z);
                if ier != 0 {
                    return Err(format!("interp_evbipm_db ier={ier}"));
                }
                out.push(z);
            }
        }
    }
    Ok(())
}

#[allow(clippy::cast_precision_loss)]
fn eval_interp_2d_sg_case(
    out: &mut Vec<f64>,
    bicub: bool,
) -> Result<(), String> {
    #[allow(clippy::approx_constant)]
    const PI_SG: f32 = 3.14159;
    let (nx, ny) = (31usize, 35usize);
    let dx = (PI_SG - (-PI_SG)) / ((nx - 1) as f32);
    let dy = (PI_SG - (-PI_SG)) / ((ny - 1) as f32);
    let mut xpts = vec![0.0_f32; nx];
    let mut ypts = vec![0.0_f32; ny];
    let mut f1 = vec![0.0_f32; 4 * nx * ny];
    for (i, xp) in xpts.iter_mut().enumerate() {
        let x = -PI_SG + (i as f32) * dx;
        *xp = x;
        for (j, yp) in ypts.iter_mut().enumerate() {
            let y = -PI_SG + (j as f32) * dy;
            if i == 0 {
                *yp = y;
            }
            f1[4 * (i + nx * j)] =
                test_fcn_db(f64::from(x), f64::from(y)) as f32;
        }
    }
    let (mut ilinx, mut iliny) = (0_i32, 0_i32);
    if bicub {
        let (bcx, bcy) = (vec![0.0_f32; ny], vec![0.0_f32; nx]);
        let ier;
        (ilinx, iliny, ier) = interp_mkbicub_sg(
            &xpts, nx as i32, &ypts, ny as i32, &mut f1, nx as i32, 0, &bcx, 0,
            &bcx, 0, &bcy, 0, &bcy,
        );
        if ier != 0 {
            return Err(format!("interp_mkbicub_sg ier={ier}"));
        }
    } else {
        let ier = interp_mkbipm(&xpts, nx, ny, &mut f1, nx);
        if ier != 0 {
            return Err(format!("interp_mkbipm_sg ier={ier}"));
        }
    }
    let (x_min, x_max) = (0.1_f32, 0.8_f32 * PI_SG);
    let (y_min, y_max) = (0.2_f32, 0.6_f32 * PI_SG);
    let (qx_step, qy_step) = (x_max - x_min, (y_max - y_min) / 2.0_f32);
    let ict = [1_i32, 1, 1, 0, 0, 0];
    for j in 0..3 {
        let y = y_min + (j as f32) * qy_step;
        for i in 0..2 {
            let x = x_min + (i as f32) * qx_step;
            out.push(f64::from(x));
            out.push(f64::from(y));
            if bicub {
                let mut fval = [0.0_f32; 6];
                let ier = interp_evbicub_sg(
                    x, y, &xpts, nx as i32, &ypts, ny as i32, ilinx, iliny,
                    &f1, nx as i32, &ict, &mut fval,
                )
                .map_err(|e| e.to_string())?;
                if ier != 0 {
                    return Err(format!("interp_evbicub_sg ier={ier}"));
                }
                for &v in &fval[0..3] {
                    out.push(f64::from(v));
                }
            } else {
                let mut z = 0.0_f32;
                let ier =
                    interp_evbipm(x, y, &xpts, nx, &ypts, ny, &f1, nx, &mut z);
                if ier != 0 {
                    return Err(format!("interp_evbipm_sg ier={ier}"));
                }
                out.push(f64::from(z));
            }
        }
    }
    Ok(())
}

/// Evaluates `y = A * vec_x` via `spyres_mtx::lapack::blas::dgemv('N', ...)`
/// in `NumericsMode::Strict` (`test_square.f90:72,88`).
#[pyfunction]
pub fn mtx_dgemv(
    n: usize,
    a_col_major: Vec<f64>,
    vec_x: Vec<f64>,
) -> PyResult<Vec<f64>> {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut out_y = vec![0.0_f64; n];
        dgemv(
            b'N',
            n,
            n,
            1.0_f64,
            &a_col_major,
            n,
            &vec_x,
            1,
            0.0_f64,
            &mut out_y,
            1,
        )
        .map_err(|e| PyValueError::new_err(e.to_string()))?;
        Ok(out_y)
    })
}

/// Evaluates all 234 `interp_1d` test-suite outputs (`117 f64 + 117 f32` widened losslessly to `f64`).
#[pyfunction]
pub fn interp_1d_test_suite_values() -> PyResult<Vec<f64>> {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut out = Vec::with_capacity(234);
        eval_interp_1d_precision::<f64>(&mut out)
            .map_err(PyValueError::new_err)?;
        eval_interp_1d_precision::<f32>(&mut out)
            .map_err(PyValueError::new_err)?;
        Ok(out)
    })
}

/// Evaluates all 104 `interp_2d` test-suite outputs (`56 f64 + 48 f32` widened losslessly to `f64`).
#[pyfunction]
pub fn interp_2d_test_suite_values() -> PyResult<Vec<f64>> {
    with_numerics_mode(NumericsMode::Strict, || {
        let mut out = Vec::with_capacity(104);
        eval_interp_2d_db_case(&mut out, true)
            .map_err(PyValueError::new_err)?;
        eval_interp_2d_db_case(&mut out, false)
            .map_err(PyValueError::new_err)?;
        eval_interp_2d_sg_case(&mut out, true)
            .map_err(PyValueError::new_err)?;
        eval_interp_2d_sg_case(&mut out, false)
            .map_err(PyValueError::new_err)?;
        Ok(out)
    })
}

/// Registers `mtx` and `interp_1d`/`interp_2d` hex probe bindings on `spyres._rust`.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_function(wrap_pyfunction!(mtx_dgemv, m)?)?;
    m.add_function(wrap_pyfunction!(interp_1d_test_suite_values, m)?)?;
    m.add_function(wrap_pyfunction!(interp_2d_test_suite_values, m)?)?;
    Ok(())
}
