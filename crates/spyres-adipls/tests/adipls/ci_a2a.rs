// SPDX-License-Identifier: GPL-3.0-or-later
//! Self-contained unit and synthetic-model integration tests for Package A2a
//! (`gensr/`, `rhs`, `solve`, `driver`) (`#171`, `#479`, `#147`).

use spyres_adipls::adipls_ofiles::{Cofile, UnitWrite};
use spyres_adipls::{
    adirhs, aramax, danorm, deriv2, derive, derivk, geninh, leq, leqdet, leqsd,
    lininh4, lir, lir1, mchcf1, mchcff, mchsol, notwin, notwni, order,
    parse_adipls_pruned_in, rdfrqr, rdfrqr_with_prev, res_adimod, rsnfit,
    sclasl, set_adipls_controls, setbcs, setlog, setups_adi, shtint, signew,
    sigscn, stevft, store, takata, vinta, vintk, xlmult, zero,
    AdiStatusLogEntry, AdiplsControlState, AdiplsError, AdiplsSolver,
    AdiplsTapEvent, AmdlAa, BcsDat, Cincnt, Cnrkbc, Cprcns, Csexpc, Csummm,
    DerivkCache, FrqRecord, FrqStream, LirState, NoopTapObserver, RdfrqrState,
    RhsDat, RotDat, SetbcsSaved, SignwPgState, SigoutArgs, SigoutHandler,
    SolverContext, TapRecorder, VintkCache, XlmultCache, ADIPLS_DEFAULT_EPSPRC,
    ADIPLS_DEFAULT_EPSUFL, IVARMD,
};
use spyres_adipls::{
    cont_rcore, delta2, reset_nfit_after_truncation, rhsnrm, stcvzb,
    Delta2State, RhsnrmMesh,
};
use spyres_const::STANDARD_CGRAV;
use spyres_math::{cos, sin};

const ADIPLS_PRUNED_IN: &str = "\
2  'amdl.mesa'
9  'ttt.adipls.prt'
11 'agsm.mesa'
15 'ttt.adipls.ssm'
16 'ttt.adipls.fsm'
-1 ''
mod.osc.cst.int.out
,,,,,,,
,,1,,,,,,,,,,,,,,,,,,,,
   0,3,0,1,,,,,,,
    1,  220,   ,    1,10,,,,,,,,
,2,100,1000,,,,,,,,,,,,
,,,,,,,,,,,,,,,,
6.67430e-8
,,0,,
1,,,,,,,,,,,,,,,
5,0,0.99,,,,,,,,,,,,,,
,,,,,-1,,,,,,,,,,,,,,
9,10,,20,1,,,,,,,,
1,,,,,,,,,,,,,,,
0,,,,6,,,,,,
,,,,,-5000,100,,,,,,,,,,,,,,,,,,,,,,,,
";

#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn build_polytrope_n3_amdl(nn: usize) -> ([f64; 8], Vec<f64>, AmdlAa) {
    // Solve Lane-Emden n = 3 (`theta'' + 2/xi * theta' + theta^3 = 0`) on a
    // fine RK4 grid so interpolated nodes at `nn` points reach `1e-12` accuracy.
    let sub = 10_000_usize;
    let dxi = 7.0_f64 / (sub as f64);
    let mut xis = Vec::with_capacity(sub + 1);
    let mut thetas = Vec::with_capacity(sub + 1);
    let mut dthetas = Vec::with_capacity(sub + 1);

    let mut xi = 0.0_f64;
    let mut th = 1.0_f64;
    let mut dth = 0.0_f64;
    xis.push(xi);
    thetas.push(th);
    dthetas.push(dth);

    let rhs_le = |r: f64, y1: f64, y2: f64| -> (f64, f64) {
        if r == 0.0_f64 {
            (0.0_f64, -1.0_f64 / 3.0_f64)
        } else {
            (y2, -2.0_f64 * y2 / r - y1 * y1 * y1)
        }
    };

    for step in 0..sub {
        // Use analytic power series across step 0 to avoid `0/0` at origin.
        if step == 0 {
            xi = dxi;
            let xi2 = xi * xi;
            let xi4 = xi2 * xi2;
            th = 1.0_f64 - xi2 / 6.0_f64 + xi4 / 40.0_f64;
            dth = -xi / 3.0_f64 + xi * xi2 / 10.0_f64;
        } else {
            let (k1a, k1b) = rhs_le(xi, th, dth);
            let (k2a, k2b) = rhs_le(
                xi + 0.5_f64 * dxi,
                th + 0.5_f64 * dxi * k1a,
                dth + 0.5_f64 * dxi * k1b,
            );
            let (k3a, k3b) = rhs_le(
                xi + 0.5_f64 * dxi,
                th + 0.5_f64 * dxi * k2a,
                dth + 0.5_f64 * dxi * k2b,
            );
            let (k4a, k4b) = rhs_le(xi + dxi, th + dxi * k3a, dth + dxi * k3b);
            xi += dxi;
            th += (dxi / 6.0_f64) * (k1a + 2.0_f64 * (k2a + k3a) + k4a);
            dth += (dxi / 6.0_f64) * (k1b + 2.0_f64 * (k2b + k3b) + k4b);
        }
        xis.push(xi);
        thetas.push(th);
        dthetas.push(dth);
        if th <= 0.0_f64 {
            break;
        }
    }

    // Refine root `theta(xi1) = 0` via secant / linear interpolation + 2 RK4 steps.
    let m = xis.len();
    assert!(m >= 4 && thetas[m - 1] <= 0.0_f64);
    let xi_a = xis[m - 2];
    let th_a = thetas[m - 2];
    let dth_a = dthetas[m - 2];
    let xi_b = xis[m - 1];
    let th_b = thetas[m - 1];
    let mut xi1 = xi_a - th_a * (xi_b - xi_a) / (th_b - th_a);
    let mut dth1 = dth_a;
    for _ in 0..4 {
        let h = xi1 - xi_a;
        let (k1a, k1b) = rhs_le(xi_a, th_a, dth_a);
        let (k2a, k2b) = rhs_le(
            xi_a + 0.5_f64 * h,
            th_a + 0.5_f64 * h * k1a,
            dth_a + 0.5_f64 * h * k1b,
        );
        let (k3a, k3b) = rhs_le(
            xi_a + 0.5_f64 * h,
            th_a + 0.5_f64 * h * k2a,
            dth_a + 0.5_f64 * h * k2b,
        );
        let (k4a, k4b) = rhs_le(xi1, th_a + h * k3a, dth_a + h * k3b);
        let th_end = th_a + (h / 6.0_f64) * (k1a + 2.0_f64 * (k2a + k3a) + k4a);
        dth1 = dth_a + (h / 6.0_f64) * (k1b + 2.0_f64 * (k2b + k3b) + k4b);
        xi1 -= th_end / dth1;
    }

    let rho_c_ratio = -xi1 / (3.0_f64 * dth1);
    let gamma1 = 5.0_f64 / 3.0_f64;
    let inv_gamma1 = 1.0_f64 / gamma1;

    let mut x = Vec::with_capacity(nn);
    let mut r1 = Vec::with_capacity(nn);
    let mut r2 = Vec::with_capacity(nn);
    let mut r3 = Vec::with_capacity(nn);
    let mut r4 = Vec::with_capacity(nn);
    let mut r5 = Vec::with_capacity(nn);
    let mut r10 = Vec::with_capacity(nn);

    let mut lir_th = LirState::default();
    let mut lir_deriv = LirState::default();
    let mut th_val = [0.0_f64; 1];
    let mut dth_val = [0.0_f64; 1];

    for idx in 0..nn {
        let xn = (idx as f64) / ((nn - 1) as f64);
        x.push(xn);
        r3.push(inv_gamma1);
        r10.push(1.0_f64);
        if idx == 0 {
            r1.push(rho_c_ratio);
            r2.push(0.0_f64);
            r4.push(0.0_f64);
            r5.push(3.0_f64);
        } else if idx == nn - 1 {
            r1.push(1.0_f64);
            r2.push(1.0e12_f64);
            r4.push(0.0_f64);
            r5.push(0.0_f64);
        } else {
            let xi_pt = xn * xi1;
            let _ = lir(
                xi_pt,
                &xis,
                &mut th_val,
                &thetas,
                1,
                1,
                xis.len(),
                1,
                &mut lir_th,
            );
            let _ = lir(
                xi_pt,
                &xis,
                &mut dth_val,
                &dthetas,
                1,
                1,
                xis.len(),
                1,
                &mut lir_deriv,
            );
            let thp = th_val[0];
            let deriv_pt = dth_val[0];
            let a1 = deriv_pt / (xn * dth1);
            let v_factor = -xi_pt * deriv_pt / thp;
            let vg = 4.0_f64 * inv_gamma1 * v_factor;
            let a_star = (3.0_f64 - 4.0_f64 * inv_gamma1) * v_factor;
            let u = -xi_pt * (thp * thp * thp) / deriv_pt;
            r1.push(a1);
            r2.push(vg);
            r4.push(a_star);
            r5.push(u);
        }
    }

    let mut aa = AmdlAa::new_unset(nn);
    aa.set_row(1, r1).unwrap();
    aa.set_row(2, r2).unwrap();
    aa.set_row(3, r3).unwrap();
    aa.set_row(4, r4).unwrap();
    aa.set_row(5, r5).unwrap();
    aa.set_row(10, r10).unwrap();

    let p2 = (4.0_f64 / 3.0_f64) * inv_gamma1 * (xi1 * xi1);
    let rh2 = xi1 * xi1;
    let data = [
        1.989e33_f64,
        6.957e10_f64,
        rho_c_ratio * 3.0_f64 * STANDARD_CGRAV * 1.989e33_f64
            / (6.957e10_f64 * 6.957e10_f64 * 6.957e10_f64),
        0.0_f64,
        p2,
        rh2,
        3.0_f64, // polytropic surface index n = 3 (`singsf = true`)
        0.0_f64, // `iggt = 0` so row 6 is untouched (#479)
    ];
    (data, x, aa)
}

#[test]
#[allow(clippy::too_many_lines, clippy::cast_precision_loss)]
fn test_gensr_linear_algebra_quadrature_diff_and_interp_identities() {
    // 1. `zero`, `store`, `notwin`, `notwni`
    let mut buf = [9.0_f64; 5];
    zero(&mut buf, 3);
    assert_eq!(buf, [0.0, 0.0, 0.0, 9.0, 9.0]);
    let mut dst = [-1.0_f64; 4];
    store(&[1.5, 2.5, 3.5], &mut dst, 3);
    assert_eq!(dst, [1.5, 2.5, 3.5, -1.0]);

    assert!(!notwin(1.0, 2.0, 1.5));
    assert!(notwin(1.0, 2.0, 2.1));
    assert!(!notwin(3.0, 1.0, 5.0)); // `xw1 > xw2` disables windowing
    assert!(!notwni(2, 5, 2));
    assert!(notwni(2, 5, 6));
    assert!(!notwni(5, 2, 10));

    // 2. `leq`, `leqdet`, `leqsd` against exact 3x3 closed-form solution and det
    // A = [[2, 1, -1], [-3, -1, 2], [-2, 1, 2]], det(A) = -1, x = [2, 3, -1]
    #[rustfmt::skip]
    let a_orig = [
        2.0_f64, -3.0, -2.0, // col 0
        1.0, -1.0, 1.0,      // col 1
        -1.0, 2.0, 2.0,      // col 2
    ];
    let mut a = a_orig;
    let mut b = [8.0_f64, -11.0, -3.0];
    let det = leq(&mut a, &mut b, 3, 1, 3, 3);
    assert!((det + 1.0_f64).abs() < 1.0e-13_f64);
    assert!((b[0] - 2.0_f64).abs() < 1.0e-13_f64);
    assert!((b[1] - 3.0_f64).abs() < 1.0e-13_f64);
    assert!((b[2] + 1.0_f64).abs() < 1.0e-13_f64);

    let mut a_det = a_orig;
    let mut dummy = [0.0_f64; 3];
    assert!(
        (leqdet(&mut a_det, &mut dummy, 3, 0, 3, 3) + 1.0_f64).abs()
            < 1.0e-13_f64
    );
    let mut a_sd = a_orig;
    let mut b_sd = [8.0_f64, -11.0, -3.0];
    assert!(
        (leqsd(&mut a_sd, &mut b_sd, 3, 1, 3, 3) + 1.0_f64).abs() < 1.0e-13_f64
    );

    // Singular matrix returns 0
    let mut a_sing = [1.0_f64, 2.0, 2.0, 4.0];
    let mut b_sing = [1.0_f64, 2.0];
    assert_eq!(leq(&mut a_sing, &mut b_sing, 2, 1, 2, 2).to_bits(), 0);

    // 3. `lininh4` solving `y1' = y2, y2' = -y1` forward & backward (`O(h^4)`)
    let n_ode = 401_usize;
    let x_ode: Vec<f64> = (0..n_ode).map(|i| (i as f64) / 400.0_f64).collect();
    let mut y_ode = vec![0.0_f64; 2 * n_ode];
    y_ode[0] = 0.0_f64;
    y_ode[1] = 1.0_f64;
    lininh4(
        &x_ode,
        &mut y_ode,
        2,
        2,
        1,
        1,
        1,
        n_ode,
        0,
        0,
        |_xv, fd, finh, _nd| {
            fd[0][0] = 0.0_f64;
            fd[0][1] = 1.0_f64;
            fd[1][0] = -1.0_f64;
            fd[1][1] = 0.0_f64;
            finh[0] = 0.0_f64;
            finh[1] = 0.0_f64;
            Ok(())
        },
    )
    .expect("lininh4 forward");
    let end_base = (n_ode - 1) * 2;
    assert!((y_ode[end_base] - sin(1.0_f64)).abs() < 1.0e-12_f64);
    assert!((y_ode[end_base + 1] - cos(1.0_f64)).abs() < 1.0e-12_f64);

    // Backward integration recovers initial state
    lininh4(
        &x_ode,
        &mut y_ode,
        2,
        2,
        1,
        -1,
        n_ode,
        n_ode,
        n_ode - 1,
        n_ode - 1,
        |_xv, fd, finh, _nd| {
            fd[0][0] = 0.0_f64;
            fd[0][1] = 1.0_f64;
            fd[1][0] = -1.0_f64;
            fd[1][1] = 0.0_f64;
            finh[0] = 0.0_f64;
            finh[1] = 0.0_f64;
            Ok(())
        },
    )
    .expect("lininh4 backward");
    assert!(y_ode[0].abs() < 1.0e-12_f64);
    assert!((y_ode[1] - 1.0_f64).abs() < 1.0e-12_f64);

    // 4. `derive`, `deriv2`, `derivk` on a non-uniform grid
    let xg: Vec<f64> = (0..11)
        .map(|i| {
            let t = 0.1_f64 * f64::from(i);
            t + 0.2_f64 * t * t
        })
        .collect();
    let y_quad: Vec<f64> = xg
        .iter()
        .map(|&x| 3.0_f64 * x * x - 5.0_f64 * x + 2.0_f64)
        .collect();
    let mut dy = vec![0.0_f64; 11];
    let mut d2y = vec![0.0_f64; 11];
    derive(&xg, &y_quad, &mut dy, 11, 1, 1, 1, 1);
    deriv2(&xg, &y_quad, &mut d2y, 11, 1, 1, 1, 1);
    for (&x, (&g1, &g2)) in xg.iter().zip(dy.iter().zip(d2y.iter())) {
        assert!((g1 - (6.0_f64 * x - 5.0_f64)).abs() < 1.0e-12_f64);
        assert!((g2 - 6.0_f64).abs() < 1.0e-11_f64);
    }

    let y_quart: Vec<f64> = xg
        .iter()
        .map(|&x| x * x * x * x - 2.0_f64 * x * x + 3.0_f64 * x)
        .collect();
    let mut dyk = vec![0.0_f64; 11];
    let mut dcache = DerivkCache::default();
    assert_eq!(
        derivk(&xg, &y_quart, &mut dyk, 1, 11, 1, 1, 2, &mut dcache).unwrap(),
        1
    );
    for (&x, &g) in xg.iter().zip(dyk.iter()) {
        let exact = 4.0_f64 * x * x * x - 4.0_f64 * x + 3.0_f64;
        assert!((g - exact).abs() < 1.0e-11_f64);
    }

    // 5. `vinta` and `vintk` on non-uniform grids (both odd and even length)
    for &nn_v in &[10_usize, 11_usize] {
        let xv: Vec<f64> = (0..nn_v)
            .map(|i| {
                let t = 0.1_f64 * (i as f64);
                t + 0.15_f64 * t * t
            })
            .collect();
        let fq: Vec<f64> = xv
            .iter()
            .map(|&x| 3.0_f64 * x * x - 2.0_f64 * x + 1.0_f64)
            .collect();
        let mut int_v = vec![0.0_f64; nn_v];
        vinta(&xv, &fq, &mut int_v, nn_v, 1, 1);
        for (&x, &got) in xv.iter().zip(int_v.iter()) {
            let exact = x * x * x - x * x + x;
            assert!((got - exact).abs() < 1.0e-12_f64);
        }

        let fc: Vec<f64> = xv
            .iter()
            .map(|&x| 4.0_f64 * x * x * x - 3.0_f64 * x * x + 2.0_f64 * x)
            .collect();
        let mut int_k = vec![0.0_f64; nn_v];
        let mut vcache = VintkCache::default();
        assert_eq!(
            vintk(&xv, &fc, &mut int_k, 1, nn_v, 1, 1, 2, &mut vcache),
            1
        );
        for (&x, &got) in xv.iter().zip(int_k.iter()) {
            let exact = x * x * x * x - x * x * x + x * x;
            assert!((got - exact).abs() < 1.0e-12_f64);
        }
        // Cached `karg = 0` reuse produces identical result
        let mut int_k2 = vec![0.0_f64; nn_v];
        assert_eq!(
            vintk(&xv, &fc, &mut int_k2, 1, nn_v, 1, 1, 0, &mut vcache),
            1
        );
        assert_eq!(int_k, int_k2);
    }

    // 6. `lir`, `lir1`, and `aramax`
    let y_cub: Vec<f64> = xg
        .iter()
        .map(|&x| 2.0_f64 * x * x * x - x * x + 3.0_f64 * x - 4.0_f64)
        .collect();
    let mut lstate = LirState::default();
    let mut y_out = [0.0_f64; 1];
    let zp = 0.55_f64;
    assert_eq!(
        lir(zp, &xg, &mut y_out, &y_cub, 1, 1, 11, 1, &mut lstate),
        1
    );
    let exact_cub = 2.0_f64 * zp * zp * zp - zp * zp + 3.0_f64 * zp - 4.0_f64;
    assert!((y_out[0] - exact_cub).abs() < 1.0e-12_f64);
    assert_eq!(
        lir(2.5_f64, &xg, &mut y_out, &y_cub, 1, 1, 11, 1, &mut lstate),
        0
    );

    let y_lin: Vec<f64> = xg.iter().map(|&x| 4.0_f64 * x - 1.0_f64).collect();
    let mut lstate1 = LirState::default();
    assert_eq!(
        lir1(0.42_f64, &xg, &mut y_out, &y_lin, 1, 1, 11, 1, &mut lstate1),
        1
    );
    assert!((y_out[0] - (4.0_f64 * 0.42_f64 - 1.0_f64)).abs() < 1.0e-13_f64);

    let xa = [0.0_f64, 0.2, 0.4, 0.6, 0.8];
    let ya: Vec<f64> = xa
        .iter()
        .map(|&x| {
            let d = x - 0.37_f64;
            10.0_f64 - d * d
        })
        .collect();
    let (xext, aext, d2ext) = aramax(&xa, &ya, 1, xa.len());
    assert!((xext - 0.37_f64).abs() < 1.0e-13_f64);
    assert!((aext - 10.0_f64).abs() < 1.0e-13_f64);
    assert!((d2ext + 2.0_f64).abs() < 1.0e-12_f64);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_479_unset_amdl_row6_errors_and_res_adimod_adirhs_setbcs() {
    let (data, x, aa) = build_polytrope_n3_amdl(101);
    let mut omgrtp = Vec::new();
    let mut iturpr = 0_i32;

    // `res_adimod` thinning with `in_step = 2` keeps endpoints & sets row 10 = 1
    let thinned = res_adimod(
        &x,
        &aa,
        data,
        x.len(),
        IVARMD,
        2,
        0,
        &mut iturpr,
        0,
        &mut omgrtp,
    )
    .expect("res_adimod with in_step=2 succeeds with rows 6..=9 unset");
    assert_eq!(thinned.nn, 51);
    assert_eq!(thinned.x[0].to_bits(), 0);
    assert!((thinned.x[thinned.nn - 1] - 1.0_f64).abs() < 1.0e-14_f64);
    assert!((thinned.aa.get(10, 10).unwrap() - 1.0_f64).abs() < 1.0e-15_f64);

    // `#479`: `iggt == 1` (`data[7] == 20.0`) reads unset row 6 cleanly with error
    let mut data_iggt = data;
    data_iggt[7] = 20.0_f64;
    let err_res = res_adimod(
        &x,
        &aa,
        data_iggt,
        x.len(),
        IVARMD,
        1,
        0,
        &mut iturpr,
        0,
        &mut omgrtp,
    )
    .expect_err("iggt=1 must fail on unset AMDL row 6 (#479)");
    assert!(matches!(err_res, AdiplsError::UnsetAmdlRow { row: 6 }));

    // `adirhs` analytical evaluation + `#479` `iturpr == 2` row 6 error
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let mut cincnt = Cincnt::from_input(&input);
    let rhs = RhsDat {
        el: 0.0_f64,
        ell: 0.0_f64,
        alb: 1.0_f64,
        els: 0.0_f64,
        el1: 0.0_f64,
        sig: 10.0_f64,
        anres: 0.0_f64,
        perfac: 1.0_f64,
        data,
    };
    let rot = RotDat::default();
    let csexpc = Csexpc::default();
    let mut fd = [[0.0_f64; 4]; 4];
    let mut finh = [0.0_f64; 8];
    let n_test = 50_usize;
    let x_pt = x[n_test - 1];
    adirhs(
        x_pt, &mut fd, &mut finh, n_test, &aa, &rhs, &rot, &cincnt, &csexpc,
    )
    .expect("radial adirhs");
    let vg = aa.get(2, n_test - 1).unwrap();
    let a = aa.get(4, n_test - 1).unwrap();
    let qx = aa.get(1, n_test - 1).unwrap();
    let u = aa.get(5, n_test - 1).unwrap();
    assert!((fd[0][0] - (vg - 2.0_f64) / x_pt).abs() < 1.0e-14_f64);
    assert!((fd[0][1] + vg * rhs.sig / (qx * x_pt * x_pt)).abs() < 1.0e-14_f64);
    assert!(
        (fd[1][0] - (1.0_f64 - (qx * a - qx * u) / rhs.sig)).abs()
            < 1.0e-14_f64
    );

    cincnt.iturpr = 2;
    let rhs_err = adirhs(
        x_pt, &mut fd, &mut finh, n_test, &aa, &rhs, &rot, &cincnt, &csexpc,
    )
    .expect_err("iturpr=2 must fail on unset AMDL row 6 (#479)");
    assert!(matches!(rhs_err, AdiplsError::UnsetAmdlRow { row: 6 }));

    // `setbcs`, `danorm`, `xlmult`, `sclasl`
    cincnt.iturpr = 0;
    let mut y = vec![0.0_f64; 8 * (x.len() + 2)];
    let mut bcs = BcsDat {
        fctsbc: input.int_ctrl.fctsbc,
        fcttbc: input.int_ctrl.fcttbc,
        istsbc: input.int_ctrl.istsbc,
        ibotbc: input.int_ctrl.ibotbc,
    };
    let mut istsb1 = bcs.istsbc;
    let mut nd = 0_usize;
    let mut ny = 0_usize;
    let mut csexpc_mut = Csexpc::default();
    let mut cnrkbc = Cnrkbc::default();
    let mut kdgbcs = 0_i32;
    setbcs(
        &x,
        &mut y,
        8,
        x.len(),
        2,
        1,
        &mut istsb1,
        2,
        1,
        &mut nd,
        &mut ny,
        0,
        0,
        &aa,
        &rhs,
        &mut bcs,
        &cincnt,
        &mut csexpc_mut,
        &mut cnrkbc,
        &mut kdgbcs,
        &mut SetbcsSaved::default(),
    )
    .expect("setbcs radial");
    assert_eq!(nd, x.len() - 1);
    assert_eq!(ny, x.len());
    assert_eq!(y[0].to_bits(), 0);
    assert!((y[1] - 1.0_f64).abs() < 1.0e-14_f64);
    assert!((y[9] - 1.0_f64).abs() < 1.0e-2_f64);

    assert!(
        (danorm(&[3.0, 4.0, 1.0e-25], 3, 1.0e-19_f64) - 5.0_f64).abs()
            < 1.0e-14_f64
    );

    let mut xcache = XlmultCache::default();
    assert_eq!(xlmult(0.0, 2.0, 3.0, 0, &mut xcache), (0.0, 0));
    assert_eq!(xlmult(2.0, 0.0, -1.0, 0, &mut xcache), (0.0, -2));
    assert_eq!(xlmult(2.0, -3.0, 0.5, 0, &mut xcache).1, -1);
    let (v_big, ierr_big) = xlmult(1.0e40, 2.0, 200.0, 1, &mut xcache);
    assert_eq!((v_big.to_bits(), ierr_big), (0, 1));
    let (v_ok, ierr_ok) = xlmult(2.0, 3.0, 4.0, 0, &mut xcache);
    assert_eq!(ierr_ok, 0);
    assert!((v_ok - 162.0_f64).abs() < 1.0e-12_f64);

    let mut y_sc = vec![2.0_f64; 8 * 5];
    let x_sc = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
    sclasl(&x_sc, &mut y_sc, 8, 5, 2, 4, 2, 3.0_f64, 0, &mut xcache);
    let ratio = 0.25_f64 / 0.75_f64;
    assert!((y_sc[8] - 2.0_f64 * (ratio * ratio)).abs() < 1.0e-14_f64);
    assert!((y_sc[24] - 2.0_f64).abs() < 1.0e-14_f64);
}

#[test]
#[allow(clippy::too_many_lines)]
fn test_solve_helpers_matching_rsnfit_f32_stevft_order_takata_signew_setlog() {
    // 1. `mchcf1`, `mchcff`, `mchsol` on an exact nullspace 4x4 system
    // Column vectors yL1, yL2, yR1, yR2 such that 2*yL1 + 1*yL2 = 1*yR1 + 3*yR2
    #[rustfmt::skip]
    let ds1 = [
        1.0_f64, 0.0, 1.0, 2.0, // yL1
        0.0, 1.0, 1.0, -1.0,    // yL2
        2.0, 1.0, 0.0, 0.0,     // yR1
        0.0, 0.0, 1.0, 1.0,     // yR2  (2*yL1 + yL2 = 2*(1,0,1,2)+(0,1,1,-1) = (2,1,3,3) = 1*(2,1,0,0) + 3*(0,0,1,1))
    ];
    let mut c = [0.0_f64; 4];
    let mut is = 1_i32;
    let mut js = 1_i32;
    let mut err = 1.0_f64;
    mchcff(&ds1, &mut c, &mut is, &mut js, 1, &mut err).unwrap();
    assert!((0.0_f64..1.0e-14_f64).contains(&err));
    let mut err1 = mchcf1(
        &ds1,
        &mut c,
        usize::try_from(is).unwrap(),
        usize::try_from(js).unwrap(),
    );
    assert!(err1 < 1.0e-14_f64);

    let mut y = vec![0.0_f64; 8 * 4];
    for i in 0..4 {
        y[8 + i] = ds1[i];
        y[8 + 4 + i] = ds1[4 + i];
        y[16 + i] = ds1[8 + i];
        y[16 + 4 + i] = ds1[12 + i];
    }
    let mut icry = 0_i32;
    let mut rec = TapRecorder::new();
    let mut ds1m = ds1;
    mchsol(
        &[0.0, 0.5, 1.0, 1.0],
        &mut y,
        8,
        1,
        1,
        3,
        1,
        4,
        2,
        2,
        0,
        &mut is,
        &mut js,
        1,
        0,
        &mut err1,
        &mut ds1m,
        &AmdlAa::new_unset(3),
        0.0,
        1.0,
        &mut icry,
        &mut rec,
    )
    .expect("mchsol");
    assert_eq!(icry, 0);
    assert_eq!(rec.events.len(), 1);
    assert_eq!(rec.events[0].tag(), "MATCH");

    // 2. `rsnfit` `f32` `0.05` behavior and parity preservation
    let x_grid: Vec<f64> =
        (0..=100).map(|i| f64::from(i) / 100.0_f64).collect();
    let mut nfit = 50_usize;
    let mut xfit1 = x_grid[nfit - 1];
    let mut nftcnt = 0_i32;
    rsnfit(&x_grid, 2, 101, &mut nfit, &mut xfit1, &mut nftcnt, 0).unwrap();
    assert_eq!(nftcnt, 1);
    #[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
    let expected_cand = ((50.0_f32 - (0.05_f32 * 1.0_f32) * 101.0_f32).round()
        as i32)
        .max(10) as usize;
    let expected_nfit = if (expected_cand.cast_signed() - 2).rem_euclid(2) != 0
    {
        expected_cand + 1
    } else {
        expected_cand
    };
    assert_eq!(nfit, expected_nfit);
    assert_eq!(xfit1.to_bits(), x_grid[nfit - 1].to_bits());

    // 3. `stevft`, `order`, `takata`, `signew`, `setlog`
    let (data, x, aa) = build_polytrope_n3_amdl(101);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let cincnt = Cincnt::from_input(&input);
    let rhs = RhsDat {
        el: 2.0_f64,
        ell: 6.0_f64,
        alb: 1.0_f64,
        els: 6.0_f64 / 15.0_f64,
        el1: 1.0_f64,
        sig: 15.0_f64,
        anres: 0.0_f64,
        perfac: 1.0_f64,
        data,
    };
    let mut nev1 = 2_i64;
    let mut nfit_st = 99_usize;
    let mut xfit_st = x[nfit_st - 1];
    stevft(
        &x,
        x.len(),
        2,
        &mut nfit_st,
        1,
        false,
        true,
        &mut nev1,
        &mut xfit_st,
        &aa,
        &rhs,
        &cincnt,
    )
    .expect("stevft");
    assert!(nev1 >= 2 && usize::try_from(nev1).unwrap() <= x.len() - 30);

    // Radial order counting on a 2-zero synthetic radial eigenfunction
    let mut y_ord = vec![0.0_f64; 8 * 101];
    for n in 0..101 {
        let phase = std::f64::consts::PI * 2.5_f64 * x[n];
        y_ord[n * 8] = x[n] * sin(phase);
        y_ord[n * 8 + 1] = -x[n] * cos(phase);
    }
    let mut iord = 0_i32;
    order(
        &x,
        &y_ord,
        &data,
        &aa,
        0.0_f64,
        20.0_f64,
        0,
        0,
        8,
        &mut iord,
        101,
        1,
        5,
        0,
        &mut spyres_adipls::OrderState::default(),
        ADIPLS_DEFAULT_EPSUFL.sqrt(),
        STANDARD_CGRAV,
    )
    .expect("radial order");
    // Two interior zeros at `x = 0.4, 0.8` plus initial `phx2 * phy2 < 0`
    // gives ADIPLS radial order `1 + 2 = 3` (`order.d.f:170`).
    assert_eq!(iord, 3);

    // Dipole `takata` classification executes cleanly with unset rows 6..=9
    let iord_tak =
        takata(&x, &y_ord, 101, 1, &data, &aa, 8, 15.0_f64, STANDARD_CGRAV)
            .expect("takata");
    assert!(iord_tak >= 0);

    // `signew` exact arithmetic and window bounds + `setlog`
    let mut cry = 0_i32;
    let mut saved = None;
    assert!(
        (signew(1, 4.0, 0.5, 0.0, 10.0, &mut cry, &mut saved).unwrap()
            - 4.5_f64)
            .abs()
            < 1.0e-14_f64
    );
    assert_eq!(cry, 1);
    assert_eq!(saved.map(f64::to_bits), Some(4.5_f64.to_bits()));
    assert!(
        (signew(2, 4.0, 0.5, 0.0, 10.0, &mut cry, &mut saved).unwrap()
            - 6.25_f64)
            .abs()
            < 1.0e-14_f64
    );
    // Outside the window `signew` leaves its value unset (icry = -1,
    // signew.n.d.f:128-135): explicit error (#1465).
    let err = signew(1, 9.8, 0.5, 0.0, 10.0, &mut cry, &mut saved)
        .expect_err("signew outside the window has no defined value");
    assert!(matches!(
        err,
        AdiplsError::Solver {
            routine: "signew",
            ..
        }
    ));
    assert_eq!(cry, -1);
    // `sign` is saved before the window test (signew.n.d.f:97-134).
    assert_eq!(saved.map(f64::to_bits), Some(10.3_f64.to_bits()));
    let mut kept = Some(1.0_f64);
    signew(9, 4.0, 0.5, 0.0, 10.0, &mut cry, &mut kept)
        .expect_err("nsig out of range");
    assert_eq!(kept, Some(1.0_f64), "out-of-range nsig leaves sign alone");

    let mut slog: Vec<AdiStatusLogEntry> = Vec::new();
    setlog(
        3,
        1.0,
        2,
        0,
        0,
        0,
        0.0,
        0.0,
        0.0,
        4.0,
        1.0e-8,
        1.0e-9,
        0.9,
        0.9,
        20.0,
        ADIPLS_DEFAULT_EPSUFL,
        &mut slog,
    );
    assert_eq!(slog.len(), 1);
    let entry = slog[0];
    assert!((entry.per_min - 10.0_f64).abs() < 1.0e-14_f64);
    assert!((entry.nu_uhz - 1666.6667_f64).abs() < 1.0e-12_f64);
    assert_eq!(setups_adi().nnmax, 20_000);
}

#[test]
#[allow(clippy::too_many_lines, clippy::similar_names)]
fn test_147_unsupported_controls_fail_loudly() {
    let (data, x, aa) = build_polytrope_n3_amdl(101);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let cprcns = Cprcns::default();
    let mut cincnt = Cincnt::from_input(&input);
    let mut rhs = RhsDat {
        el: 1.0,
        ell: 2.0,
        alb: 1.0,
        els: 2.0 / 10.0,
        sig: 10.0,
        data,
        ..RhsDat::default()
    };
    let mut rot = RotDat::default();
    let mut bcs = BcsDat::default();
    let mut csexpc = Csexpc::default();
    let mut cnrkbc = Cnrkbc::default();
    let mut kdgbcs = 0_i32;
    let mut nrkint_state = spyres_adipls::NrkintState::default();
    let mut sigsol_state = spyres_adipls::SigsolState::default();
    let mut xcache = XlmultCache::default();
    let mut order_state = spyres_adipls::OrderState::default();
    let mut pg_state = SignwPgState::default();
    let mut csummm = Csummm::zeroed();
    let mut slog = Vec::new();
    let mut y = vec![0.0_f64; 8 * 103];
    let mut ds1 = [0.0_f64; 16];
    let mut det = 0.0_f64;
    let mut ddsol = 0.0_f64;
    let mut iord = 0_i32;
    let mut icry = 0_i32;
    let mut istsb1 = 1_i32;
    let mut obs = NoopTapObserver;

    // 1. `geninh` mdintg = 3 stops upstream (`geninh.d.f:41-42`)
    let err_gen = geninh(
        &x, &mut y, 2, 8, 1, 1, 2, 10, 1, 1, 3, &aa, &rhs, &rot, &cincnt,
        &csexpc,
    )
    .expect_err("geninh mdintg=3 must fail loudly (#147)");
    assert!(matches!(
        err_gen,
        AdiplsError::Solver {
            routine: "geninh",
            ..
        }
    ));

    // 4. `sigint` mdintg == 3, `sigsol` iriche == 1 & nonradial icow == 1, `sigscn` bad nsig
    {
        let mut ctx = SolverContext {
            rhs: &mut rhs,
            rot: &mut rot,
            bcs: &mut bcs,
            cincnt: &mut cincnt,
            csexpc: &mut csexpc,
            cnrkbc: &mut cnrkbc,
            cprcns: &cprcns,
            kdgbcs: &mut kdgbcs,
            setbcs_saved: &mut SetbcsSaved::default(),
            cgrav: STANDARD_CGRAV,
            order_state: &mut order_state,
            sigsol_state: &mut sigsol_state,
            nrkint_state: &mut nrkint_state,
            xlmult_cache: &mut xcache,
            signw_pg_state: &mut pg_state,
            csummm: &mut csummm,
            iordtr: 0,
            npout: 0,
            status_log: &mut slog,
        };
        // `shtint` stride alignment check returns `icry = -1` cleanly
        shtint(
            &x, &mut y, 8, 1, 2, 101, 3, 100, 101, 2, 2, 1, 51, 5, &mut det,
            &mut ddsol, &mut ds1, &mut iord, &mut icry, &aa, &mut ctx,
        )
        .expect("shtint stride mismatch sets icry=-1");
        assert_eq!(icry, -1);
        ctx.cincnt.iriche = 1;
        let mut nev1 = 2;
        let mut nfit = 50;
        ctx.cincnt.icow = 0;
        let mut iscan = 20_i32;
        let mut bad_nsig = 9_i32;
        let mut noop_out = spyres_adipls::NoopSigoutHandler;
        let err_nsig = sigscn(
            5.0,
            20.0,
            &mut iscan,
            &mut bad_nsig,
            1,
            &x,
            &mut y,
            8,
            1,
            2,
            101,
            101,
            5,
            &mut nev1,
            &mut nfit,
            &mut istsb1,
            &mut icry,
            0,
            0.0,
            -1.0,
            &aa,
            &mut ctx,
            &mut obs,
            &mut noop_out,
            &mut None,
        )
        .expect_err("sigscn bad nsig is the upstream stop");
        // `nsig` outside 1..4 is upstream's `stop`
        // (`adipls/adipack.c/adipls/sigscn.c.d.f:131-135`), a solver error.
        assert!(
            matches!(err_nsig, AdiplsError::Solver { .. }),
            "{err_nsig:?}"
        );
    }

    // 5. `AdiplsSolver::run_call` with `xtrnct > 0` truncates through
    // `trnmod` (`adipls.c.d.f:1622-1627`): the first retained point is the
    // first with `x >= xtrnct` and the inner boundary condition moves there.
    let mut trn_input = input.clone();
    trn_input.mod_ctrl.xtrnct = 0.1;
    let controls = AdiplsControlState::from_input(&trn_input);
    let res_trn = AdiplsSolver::new(trn_input)
        .with_io_dir(crate::io_dir())
        .run_call(&controls, &x, &aa, data)
        .expect("xtrnct > 0 runs through trnmod");
    let n_trn = x.iter().position(|&xn| xn >= 0.1).unwrap() + 1;
    assert_eq!(res_trn.nw1, n_trn);
    assert_eq!(res_trn.nibc, n_trn);
    assert!(n_trn > 1);

    // 5a. `xtrnct` past the last mesh point with `iriche = 1` leaves a mesh
    // of one point; the run ends in an explicit error (here from `lininh4`,
    // #1463) rather than reading outside the mesh. `nibc > nn` itself
    // (`trnmod` moving the truncation point to `nn + 1`, where `setbcs`
    // reads `aa(., nibc)`, `setbcs.n.d.f:175-177`) is rejected by the
    // driver (#1483).
    let mut past_input = input.clone();
    past_input.mod_ctrl.xtrnct = 2.0;
    past_input.int_ctrl.iriche = 1;
    let controls = AdiplsControlState::from_input(&past_input);
    AdiplsSolver::new(past_input)
        .with_io_dir(crate::io_dir())
        .run_call(&controls, &x, &aa, data)
        .expect_err("xtrnct past the surface must fail loudly");

    // 5b. `itrsig = 4` reads the trial frequency from the short summary on
    // unit `itrds` (`signew.n.d.f`, `adipls.c.d.f:1835-1842`): the unit must
    // be provided, and the mode on it sets `el` and `sigma**2`.
    {
        let mut ctl = AdiplsControlState::from_input(&input);
        ctl.cadi_param.itrsig = 4;
        ctl.cadi_param.istsig = 1;
        ctl.cadi_param.iscan = 0;
        ctl.cadi_param.inomd1 = 1;
        let err_ids = AdiplsSolver::new(input.clone())
            .with_io_dir(crate::io_dir())
            .run_call(&ctl, &x, &aa, data)
            .expect_err("itrsig=4 needs the trial dataset");
        assert!(matches!(
            err_ids,
            AdiplsError::UnsupportedControl {
                control: "itrsig",
                ..
            }
        ));
        let ids = i64::from(input.osc.itrds);
        let end_of_file = FrqStream {
            records: vec![FrqRecord::Doubles(vec![
                2.0, 1.0, 4.5, 0.0, 0.0, 0.0, 0.0,
            ])],
            pos: 0,
        };
        let solver = AdiplsSolver::new(input.clone())
            .with_io_dir(crate::io_dir())
            .with_trial_stream(ids, end_of_file);
        let res = solver.run_call(&ctl, &x, &aa, data);
        assert!(res.is_ok(), "{res:?}");
    }

    // 6. `AdiplsSolver::run_call` with `istsig >= 2` and `itrsig == 0`,
    // `iscan <= 0`: upstream writes format 112 and, with
    // `i_paramset > 0`, goes to label 90 and returns with no mode computed
    // and `ierr_param` unchanged (`adipls/adipack.c/adipls/adipls.c.d.f:
    // 1297-1305`, `:2022-2042`).
    let controls_ist = AdiplsControlState::from_input(&input);
    let mut bad_c = controls_ist;
    bad_c.cadi_param.istsig = 2;
    bad_c.cadi_param.itrsig = 0;
    bad_c.cadi_param.iscan = 0;
    let res_ist = AdiplsSolver::new(input)
        .with_io_dir(crate::io_dir())
        .run_call(&bad_c, &x, &aa, data)
        .expect("istsig=2 itrsig=0 iscan=0 returns through label 90");
    assert_eq!(res_ist.ierr_param, 0);
    assert_eq!(res_ist.nn, 0);
    assert_eq!(res_ist.modes.records.len(), 0);
}

#[derive(Default)]
struct ModeCollector {
    modes: Vec<(i32, f64, i32, i32)>, // (iord, sig, isolcv, isigcv)
}

impl SigoutHandler for ModeCollector {
    fn on_sigout(
        &mut self,
        args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        self.modes
            .push((args.iord, args.sig, args.isolcv, args.isigcv));
        Ok(())
    }

    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State> {
        Some(state)
    }

    fn take_delta2(&mut self) -> Option<Delta2State> {
        None
    }

    fn install_saved(
        &mut self,
        saved: spyres_adipls::HandlerSaved,
    ) -> Option<spyres_adipls::HandlerSaved> {
        Some(saved)
    }

    fn install_cofile(&mut self, _cofile: &Cofile) {}

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        Vec::new()
    }

    fn take_saved(&mut self) -> Option<spyres_adipls::HandlerSaved> {
        None
    }
}

/// Handler standing in for `sigout`: records the `f3int` state it is given
/// and leaves a different one behind by running `delta2` on it, the way
/// `rotker` does upstream (`delta2.d.f:21`, `#1320`).
#[derive(Default)]
struct F3intProbe {
    installed: Vec<Delta2State>,
    current: Option<Delta2State>,
}

impl SigoutHandler for F3intProbe {
    fn on_sigout(
        &mut self,
        _args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        Ok(())
    }

    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State> {
        self.installed.push(state.clone());
        self.current = Some(state);
        None
    }

    fn install_saved(
        &mut self,
        saved: spyres_adipls::HandlerSaved,
    ) -> Option<spyres_adipls::HandlerSaved> {
        Some(saved)
    }

    fn install_cofile(&mut self, _cofile: &Cofile) {}

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        Vec::new()
    }

    fn take_saved(&mut self) -> Option<spyres_adipls::HandlerSaved> {
        None
    }

    #[allow(clippy::items_after_statements, clippy::cast_precision_loss)]
    fn take_delta2(&mut self) -> Option<Delta2State> {
        const NN: usize = 6;
        let mut state = self.current.take()?;
        let x: Vec<f64> = (0..NN).map(|n| 0.2 * (n as f64 + 1.0)).collect();
        let y: Vec<f64> = (0..2 * NN).map(|k| 0.3 + 0.1 * k as f64).collect();
        let aa: Vec<f64> = (0..5 * NN).map(|k| 1.0 + 0.05 * k as f64).collect();
        let om = vec![0.7_f64; NN];
        let mut cs = [0.0_f64; 50];
        cs[1] = 1.989e33;
        cs[2] = 6.96e10;
        cs[19] = 2.2;
        let _ =
            delta2(&cs, 0.7, &x, &y, &y, &aa, &om, 2, 5, NN, 2.0, &mut state);
        Some(state)
    }
}

#[test]
fn delta2_f3int_carries_from_one_adipls_call_to_the_next() {
    // Upstream's `f3int` is process-wide static (`delta2.d.f:21`, `#1320`),
    // so the second `adipls` call of one solver must see what the first left.
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let solver = AdiplsSolver::new(input.clone()).with_io_dir(crate::io_dir());
    let mut controls = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut controls,
        1,
        0,
        1.0,
        1.0,
        1,
        80,
        4.0,
        60.0,
        0.0,
        2,
        0,
        0,
        0,
        0,
    );
    let mut probe = F3intProbe::default();
    for _ in 0..3 {
        let mut recorder = TapRecorder::new();
        solver
            .run_call_with_hooks(
                &controls,
                &x,
                &aa,
                data,
                &mut recorder,
                &mut probe,
            )
            .unwrap();
    }
    assert_eq!(probe.installed.len(), 3);
    assert_eq!(probe.installed[0], Delta2State::default());
    assert_ne!(probe.installed[1], probe.installed[0]);
    assert_ne!(probe.installed[2], probe.installed[1]);

    // A second solver starts from zeros: the state belongs to the solver.
    let other = AdiplsSolver::new(input).with_io_dir(crate::io_dir());
    let mut probe2 = F3intProbe::default();
    let mut recorder = TapRecorder::new();
    other
        .run_call_with_hooks(
            &controls,
            &x,
            &aa,
            data,
            &mut recorder,
            &mut probe2,
        )
        .unwrap();
    assert_eq!(probe2.installed[0], Delta2State::default());
}

fn call<H: SigoutHandler>(
    solver: &AdiplsSolver,
    controls: &AdiplsControlState,
    model: (&[f64], &AmdlAa, [f64; 8]),
    h: &mut H,
) {
    let mut recorder = TapRecorder::new();
    solver
        .run_call_with_hooks(
            controls,
            model.0,
            model.1,
            model.2,
            &mut recorder,
            h,
        )
        .unwrap();
}

#[test]
fn delta2_f3int_survives_a_call_through_a_handler_that_ignores_it() {
    // A handler that hands the state straight back (`NoopSigoutHandler`)
    // must not make the solver lose it: the
    // call after it sees what the call before it left.
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let solver = AdiplsSolver::new(input.clone()).with_io_dir(crate::io_dir());
    let mut controls = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut controls,
        1,
        0,
        1.0,
        1.0,
        1,
        80,
        4.0,
        60.0,
        0.0,
        2,
        0,
        0,
        0,
        0,
    );
    let mut probe = F3intProbe::default();
    let mut noop = spyres_adipls::NoopSigoutHandler;
    let model = (x.as_slice(), &aa, data);
    call(&solver, &controls, model, &mut probe);
    call(&solver, &controls, model, &mut noop);
    call(&solver, &controls, model, &mut probe);
    assert_eq!(probe.installed.len(), 2);
    assert_eq!(probe.installed[0], Delta2State::default());
    assert_ne!(probe.installed[1], Delta2State::default());
}

#[test]
fn test_synthetic_polytrope_radial_and_nonradial_end_to_end_solve() {
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let solver = AdiplsSolver::new(input.clone()).with_io_dir(crate::io_dir());

    for &el in &[0_i32, 1_i32, 2_i32] {
        let mut controls = AdiplsControlState::from_input(&input);
        set_adipls_controls(
            &mut controls,
            el,
            0,
            f64::from(el),
            1.0,
            1,
            80,
            4.0,
            60.0,
            0.0,
            2,
            0,
            0,
            0,
            0,
        );

        let mut recorder = TapRecorder::new();
        let mut collector = ModeCollector::default();
        let res = solver
            .run_call_with_hooks(
                &controls,
                &x,
                &aa,
                data,
                &mut recorder,
                &mut collector,
            )
            .unwrap_or_else(|err| {
                panic!("polytrope solve failed for el={el}: {err}")
            });

        assert_eq!(res.ierr_param, 0);
        assert_eq!(res.nn, 401);
        assert!(
            !collector.modes.is_empty(),
            "expected converged modes for el={el}"
        );
        assert_eq!(recorder.events.first().unwrap().tag(), "ENTER");

        // Verify all converged `Itc` events and post-`order` `SigoutArgs` modes.
        let mut itc_count = 0_usize;
        for ev in &recorder.events {
            if let AdiplsTapEvent::Itc {
                ddsig,
                ddsol,
                isolcv,
                isigcv,
                ..
            } = *ev
            {
                itc_count += 1;
                assert_eq!(
                    isolcv, 1,
                    "expected converged solution for el={el}"
                );
                assert_eq!(
                    isigcv, 1,
                    "expected converged frequency for el={el}"
                );
                assert!(
                    ddsig < ADIPLS_DEFAULT_EPSPRC * 100.0_f64
                        || ddsig < 1.0e-10_f64,
                    "ddsig={ddsig} too large for el={el}"
                );
                assert!(
                    ddsol < 1.0e-8_f64,
                    "ddsol={ddsol} too large for el={el}"
                );
            }
        }
        assert_eq!(itc_count, collector.modes.len());

        let mut prev_sig = 0.0_f64;
        let mut prev_ord = i32::MIN;
        for &(iord, sig, isolcv, isigcv) in &collector.modes {
            assert_eq!(isolcv, 1);
            assert_eq!(isigcv, 1);
            assert!(
                sig > prev_sig,
                "frequencies not strictly increasing for el={el}: prev=({prev_ord},{prev_sig}), cur=({iord},{sig})"
            );
            if el == 0 {
                assert!(
                    iord > prev_ord,
                    "radial orders not strictly increasing for el=0: prev=({prev_ord},{prev_sig}), cur=({iord},{sig}), all={:?}",
                    collector.modes
                );
            } else {
                assert!(
                    iord >= prev_ord,
                    "orders decreased for el={el}: prev=({prev_ord},{prev_sig}), cur=({iord},{sig}), all={:?}",
                    collector.modes
                );
            }
            prev_sig = sig;
            prev_ord = iord;
        }
    }
}

#[test]
fn test_adipls_bounds_guards_return_errors_on_edge_nfit_and_small_nn() {
    let (data, x, aa) = build_polytrope_n3_amdl(401);

    // 1. Singular-surface model with xfit > x[nn - 1] returns InvalidModel rather than underflowing `shtint`.
    let mut input_hi = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    input_hi.int_ctrl.xfit = 1.05_f64;
    let solver_hi = AdiplsSolver::new(input_hi).with_io_dir(crate::io_dir());
    let ctrl_hi = AdiplsControlState::from_input(solver_hi.input());
    let err_hi = solver_hi
        .run_call(&ctrl_hi, &x, &aa, data)
        .expect_err("xfit > 1 on singular-surface model must fail loudly");
    assert!(matches!(
        err_hi,
        AdiplsError::Solver {
            routine: "shtint",
            ..
        }
    ));

    // 2. `mdintg = 1, iriche = 1` with `nfit == nn` and odd `nfit - nibc` must fail loudly instead of indexing `x[nn]`;
    //    on a non-singular model with `nfit == nn`, `lininh` is called with `nn = 1`, which upstream never leaves (explicit error).
    let mut input_iriche = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    input_iriche.int_ctrl.mdintg = 1;
    input_iriche.int_ctrl.iriche = 1;
    input_iriche.int_ctrl.xfit = 1.05_f64;
    let solver_iriche =
        AdiplsSolver::new(input_iriche).with_io_dir(crate::io_dir());
    let ctrl_iriche = AdiplsControlState::from_input(solver_iriche.input());
    let err_iriche = solver_iriche
        .run_call(&ctrl_iriche, &x, &aa, data)
        .expect_err("iriche parity shift past nn must fail loudly");
    assert!(matches!(err_iriche, AdiplsError::InvalidModel { .. }));

    let mut data_nonsing = data;
    data_nonsing[6] = -1.0_f64;
    let err_mdintg = solver_iriche
        .run_call(&ctrl_iriche, &x, &aa, data_nonsing)
        .expect_err("mdintg = 1 with nfit == nn integrates one point");
    assert!(matches!(
        err_mdintg,
        AdiplsError::Solver {
            routine: "lininh",
            ..
        }
    ));

    // 4. Small-model guards in `res_adimod`, `run_call` (`nn == 1`), and `rsnfit`.
    let x_tiny = [0.0_f64];
    let mut aa_tiny = AmdlAa::new_unset(1);
    for row in 1..=5 {
        aa_tiny.set_row(row, vec![1.0_f64]).unwrap();
    }
    let mut iturpr = 0_i32;
    let mut omgrtp = [0.0_f64; 1];
    // nn_in = 1 with iriche = 0 is defined upstream (nshift = 0, nn = 1).
    let tiny = res_adimod(
        &x_tiny,
        &aa_tiny,
        data,
        1,
        IVARMD,
        1,
        0,
        &mut iturpr,
        0,
        &mut omgrtp,
    )
    .expect("res_adimod nn_in = 1, iriche = 0");
    assert_eq!(tiny.nn, 1);
    let mut data_tiny_nonsing = data;
    data_tiny_nonsing[6] = -1.0_f64;
    assert!(matches!(
        solver_hi.run_call(&ctrl_hi, &x_tiny, &aa_tiny, data_tiny_nonsing),
        Err(AdiplsError::InvalidModel { .. })
    ));

    let x_short = [0.0_f64, 0.25, 0.5, 0.75, 1.0];
    let mut nfit = 3_usize;
    let mut xfit1 = 0.5_f64;
    let mut nftcnt = 0_i32;
    // nn - 10 < 1 puts x(nfit) outside the mesh upstream: explicit error.
    assert!(
        rsnfit(&x_short, 2, 5, &mut nfit, &mut xfit1, &mut nftcnt, 0).is_err()
    );
    assert!(
        rsnfit(&x_short, 2, 5, &mut nfit, &mut xfit1, &mut nftcnt, 1).is_err()
    );
}

#[test]
fn test_adipls_one_point_radial_xfit_minus_one_reads_x0_and_is_an_error() {
    // nn = 1, x(1) /= 0, radial, xfit = -1: `nfit = 0.5*nn = 0`
    // (adipls.c.d.f:1736), no parity shift without iriche = 1 (:1741), and
    // `xfit1 = x(0)` (:1745) is undefined (#1483).
    let (data, _, _) = build_polytrope_n3_amdl(401);
    let x_one = [0.5_f64];
    let mut aa_one = AmdlAa::new_unset(1);
    for row in 1..=5 {
        aa_one.set_row(row, vec![1.0_f64]).unwrap();
    }
    let mut input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    input.int_ctrl.xfit = -1.0_f64;
    input.int_ctrl.iriche = 0;
    let solver = AdiplsSolver::new(input).with_io_dir(crate::io_dir());
    let ctrl = AdiplsControlState::from_input(solver.input());
    let mut data_ns = data;
    data_ns[6] = -1.0_f64;
    let err = solver
        .run_call(&ctrl, &x_one, &aa_one, data_ns)
        .expect_err("nfit = 0 must be an explicit error");
    match err {
        AdiplsError::InvalidModel { message } => {
            assert!(message.contains("nfit=0"), "{message}");
            assert!(message.contains("#1483"), "{message}");
        }
        other => panic!("expected InvalidModel, got {other:?}"),
    }
}

#[test]
fn test_stcvzb_undefined_reads_return_cited_errors() {
    // aa(4, nn + 1) is read at the last point (srdist.c.d.f:1534, #1369).
    let mut x = vec![0.0_f64, 0.5, 1.0];
    let mut aa = vec![0.0_f64; 15];
    for n in 1..=3 {
        aa[(n - 1) * 5 + 3] = 1.0;
    }
    let (mut nn, mut ncb1) = (3_usize, 0_usize);
    let err = stcvzb(&mut x, &mut aa, &mut nn, 5, &mut ncb1)
        .expect_err("aa(4, nn + 1) read");
    assert!(format!("{err:?}").contains("#1369"), "{err:?}");

    // The added point is written past the declared arrays
    // (srdist.c.d.f:1568-1570, #1486).
    let mut x = vec![0.0_f64, 0.3, 0.6, 1.0];
    let mut aa = vec![0.0_f64; 20];
    aa[5 + 3] = 1.0; // aa(4, 2)
    let mut nn = 4_usize;
    let err = stcvzb(&mut x, &mut aa, &mut nn, 5, &mut ncb1)
        .expect_err("no room for the added point");
    assert!(format!("{err:?}").contains("#1486"), "{err:?}");
}

#[test]
fn test_cont_rcore_writes_past_the_arrays_return_a_cited_error() {
    // The two added points are written past the declared arrays
    // (srdist.c.d.f:1866-1880, #1486): x1 = 0.25 <= 0.5*x(2) and icase = 1.
    let mut x = vec![0.0_f64, 0.5, 0.8, 1.0];
    let mut aa = vec![0.0_f64; 20];
    for n in 1..=4 {
        aa[(n - 1) * 5] = 1.0;
        aa[(n - 1) * 5 + 3] = 1.0;
    }
    let mut xsi = vec![0.0_f64; 4];
    let mut nh = 4_usize;
    let err = cont_rcore(
        &mut x,
        &mut aa,
        &mut nh,
        5,
        3,
        0.5,
        &mut xsi,
        &[1, 9],
        0,
        1,
    )
    .expect_err("no room for two added points");
    assert!(format!("{err:?}").contains("#1486"), "{err:?}");
}

#[test]
fn test_adipls_frfit_reset_uses_single_precision_fraction() {
    // `nfit <= nibc` resets `nfit = nw1-1+frfit*(nn+1-nw1)` with
    // `frfit = nfit/float(nn)` in single precision, truncated toward zero
    // (adipls.c.d.f:1684-1690). For xfit = 1e-4 only x(1) lies below xfit,
    // so nfit = 1 and nw1 = 1: the new nfit is trunc(frfit*nn).
    // float(1)/float(101) times 101 evaluates to 0.99999998 (nfit = 0, so
    // `xfit1=x(nfit)` at :1696 is outside the model, #1464), while
    // float(1)/float(401) times 401 is 1.00000003 (nfit = 1).
    let run = |nn: usize| {
        let (data, x, aa) = build_polytrope_n3_amdl(nn);
        let mut input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
        input.int_ctrl.xfit = 1.0e-4_f64;
        let solver = AdiplsSolver::new(input).with_io_dir(crate::io_dir());
        let ctrl = AdiplsControlState::from_input(solver.input());
        solver.run_call(&ctrl, &x, &aa, data)
    };
    let err = run(101).expect_err("nfit = 0 reads x(0): explicit error");
    match err {
        AdiplsError::InvalidModel { message } => {
            assert!(message.contains("nfit=0"), "{message}");
            assert!(message.contains("#1464"), "{message}");
        }
        other => panic!("unexpected error {other:?}"),
    }
    if let Err(AdiplsError::InvalidModel { message }) = run(401) {
        assert!(!message.contains("#1464"), "{message}");
    }
}

#[test]
fn test_nfit_reset_truncates_the_whole_sum_once() {
    // adipls.c.d.f:1689-1690: `nfit = nw1-1+frfit*(nn+1-nw1)` is converted to
    // an integer after the addition. With nfit = -1, nw1 = 5, nn = 100:
    // frfit = -0.01 (single), the sum is 4 - 0.96 = 3.04, so nfit = 3
    // (truncating the product first would give 4). Expected values are the
    // formula evaluated by hand from the cited lines, not a MESA row.
    assert_eq!(reset_nfit_after_truncation(-1, 100, 5), 3);
    // nw1 = 1 (no truncation): nfit = trunc(-0.01 * 100) = -0.99999.. -> 0.
    assert_eq!(reset_nfit_after_truncation(-1, 100, 1), 0);
    // nfit >= 0: product and sum truncate alike.
    assert_eq!(reset_nfit_after_truncation(1, 401, 1), 1);
    assert_eq!(reset_nfit_after_truncation(3, 100, 5), 6); // 4 + 2.88
}

#[test]
fn test_setbcs_one_point_singular_surface_reads_x0_and_is_an_error() {
    // setbcs.n.d.f:508,514,518: `nd = nn-1 = 0`, then `x(nd)` and `aa(5,nd)`
    // lie before the arrays (#1483).
    let (mut data, _, _) = build_polytrope_n3_amdl(401);
    data[6] = 1.5_f64;
    let x_one = [0.5_f64];
    let mut aa_one = AmdlAa::new_unset(1);
    for row in 1..=10 {
        aa_one.set_row(row, vec![1.0_f64]).unwrap();
    }
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let cincnt = Cincnt::from_input(&input);
    let rhs = RhsDat {
        el: 2.0_f64,
        ell: 6.0_f64,
        alb: 1.0_f64,
        els: 6.0_f64.sqrt(),
        el1: 1.0_f64,
        sig: 10.0_f64,
        anres: 0.0_f64,
        perfac: 1.0_f64,
        data,
    };
    let mut bcs = BcsDat {
        fctsbc: 0.3_f64,
        fcttbc: 0.4_f64,
        istsbc: 1,
        ibotbc: 0,
    };
    let mut y = vec![0.0_f64; 8 * 3];
    let (mut nd, mut ny, mut istsb1, mut kdgbcs) = (0_usize, 0_usize, 1, 0_i32);
    let mut csexpc = Csexpc::default();
    let mut cnrkbc = Cnrkbc::default();
    let err = setbcs(
        &x_one,
        &mut y,
        8,
        1,
        1,
        1,
        &mut istsb1,
        4,
        1,
        &mut nd,
        &mut ny,
        0,
        0,
        &aa_one,
        &rhs,
        &mut bcs,
        &cincnt,
        &mut csexpc,
        &mut cnrkbc,
        &mut kdgbcs,
        &mut SetbcsSaved::default(),
    )
    .expect_err("nn = 1 with a singular surface reads before x and aa");
    assert!(format!("{err:?}").contains("#1483"), "{err:?}");
}

#[test]
fn test_rhsnrm_at_n_zero_uses_the_aliased_rhsdat_storage() {
    // #1487: with the `cnrkrh` mesh still zero, `n = 0` and `aa(., 0)` of
    // `common/rhsdat/` is `anres, perfac, data(1:8)`. rhsnrm must give what
    // adirhs gives on a one-point model holding exactly those ten values.
    let (data, x, aa) = build_polytrope_n3_amdl(101);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let cincnt = Cincnt::from_input(&input);
    let mut rhs = RhsDat {
        el: 2.0_f64,
        ell: 6.0_f64,
        alb: 1.0_f64,
        els: 0.0_f64,
        el1: 0.0_f64,
        sig: 10.0_f64,
        anres: 0.25_f64,
        perfac: 1.5_f64,
        data,
    };
    let rot = RotDat::default();
    let csexpc = Csexpc::default();
    let mesh = RhsnrmMesh {
        nibcc: 0,
        nev1c: 0,
        nfitc: 0,
        nev11: 0,
        nev12: 0,
        nfit11: 0,
        nfit12: 0,
        iasnc: 0,
    };
    let mut alias = AmdlAa::new_unset(1);
    let mut vals = vec![rhs.anres, rhs.perfac];
    vals.extend_from_slice(&rhs.data);
    for (i, v) in vals.iter().enumerate() {
        alias.set_row(i + 1, vec![*v]).unwrap();
    }
    let (mut fd_ref, mut finh) = ([[0.0_f64; 4]; 4], [0.0_f64; 8]);
    let mut rhs_ref = rhs;
    rhs_ref.el1 = 0.0;
    adirhs(
        0.3,
        &mut fd_ref,
        &mut finh,
        1,
        &alias,
        &rhs_ref,
        &rot,
        &cincnt,
        &csexpc,
    )
    .unwrap();
    let (mut f, mut fd) = (vec![0.0_f64; 4], vec![0.0_f64; 16]);
    let y = [0.3_f64, -0.7, 1.1, 0.4];
    rhsnrm(
        &mesh, 0.3, &y, &mut f, &mut fd, 4, 1, 4, &mut rhs, &aa, &rot, &cincnt,
        &csexpc,
    )
    .expect("n = 0 runs on the aliased storage");
    for j in 0..4 {
        for i in 0..4 {
            assert_eq!(fd[j * 4 + i].to_bits(), fd_ref[i][j].to_bits());
        }
    }
    let _ = &x;
}

#[test]
fn test_geninh_mdintg_outside_one_to_five_falls_through_to_lininh() {
    // `go to (10,20,30,40,50), mdintg` with an out-of-range index continues
    // at the next statement, label 10 = `lininh` (geninh.d.f:30-32).
    let (data, x, aa) = build_polytrope_n3_amdl(101);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let cincnt = Cincnt::from_input(&input);
    let rhs = RhsDat {
        el: 0.0_f64,
        ell: 0.0_f64,
        alb: 1.0_f64,
        els: 0.0_f64,
        el1: 0.0_f64,
        sig: 10.0_f64,
        anres: 0.0_f64,
        perfac: 1.0_f64,
        data,
    };
    let rot = RotDat::default();
    let csexpc = Csexpc::default();
    let run = |mdintg: i32| {
        let mut y = vec![0.0_f64; 8 * x.len()];
        y[8 * 10] = 1.0_f64;
        y[8 * 10 + 1] = 0.5_f64;
        let icls = geninh(
            &x, &mut y, 2, 8, 1, 1, 11, 20, 10, 10, mdintg, &aa, &rhs, &rot,
            &cincnt, &csexpc,
        )
        .unwrap();
        (icls, y)
    };
    let (i1, y1) = run(1);
    assert!(y1[8 * 29] != 0.0_f64);
    for mdintg in [0, 6, -3] {
        let (i, y) = run(mdintg);
        assert_eq!(i, i1, "mdintg={mdintg}");
        for (n, (a, b)) in y.iter().zip(&y1).enumerate() {
            assert_eq!(a.to_bits(), b.to_bits(), "mdintg={mdintg} y[{n}]");
        }
    }
    // mdintg = 2 takes `eiginh` instead (geninh.d.f:30, label 20).
    let (_, y2) = run(2);
    assert!(y2[8 * 29] != 0.0_f64);
}

/// The `call:` section of a solver's debug text: the `save`d solver state.
fn call_saved_text(solver: &AdiplsSolver) -> String {
    let text = format!("{solver:?}");
    let start = text.find("call: CallSaved").unwrap();
    let end = text.find("handler: HandlerSaved").unwrap();
    text[start..end].to_string()
}

#[test]
fn solver_save_state_outlives_a_call_and_belongs_to_the_solver() {
    // `order`, `sigsol`, `nrkint`, `signw_pg`, `xlmult` and the `setbcs`
    // commons are `save`d or in common blocks (`order.d.f:64`,
    // `sigsol.c.d.f:65`, `nrkint.c.d.f:68`, `sigscn.c.d.f:459`,
    // `xlmult.d.f:25-29`, `setbcs.n.d.f:80-84`), so a call starts from what
    // the previous one left on the same solver and from defaults on a new one.
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let solver = AdiplsSolver::new(input.clone()).with_io_dir(crate::io_dir());
    let fresh_text = call_saved_text(&solver);
    let mut controls = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut controls,
        1,
        0,
        1.0,
        1.0,
        1,
        80,
        4.0,
        60.0,
        0.0,
        2,
        0,
        0,
        0,
        0,
    );
    let model = (x.as_slice(), &aa, data);
    let mut noop = spyres_adipls::NoopSigoutHandler;
    call(&solver, &controls, model, &mut noop);
    let after_first = call_saved_text(&solver);
    assert_ne!(after_first, fresh_text);
    call(&solver, &controls, model, &mut noop);
    assert_ne!(call_saved_text(&solver), fresh_text);

    let other = AdiplsSolver::new(input.clone()).with_io_dir(crate::io_dir());
    assert_eq!(call_saved_text(&other), fresh_text);
}

/// Handler that runs the real post-processing and records the `save`d state
/// ([`HandlerSaved`]) it is given at the start of each call.
struct SavedProbe {
    inner: spyres_adipls::DefaultSigoutHandler,
    installed: Vec<(spyres_adipls::SetssmState, LirState)>,
}

impl SigoutHandler for SavedProbe {
    fn on_sigout(
        &mut self,
        args: &mut SigoutArgs<'_>,
    ) -> Result<(), AdiplsError> {
        self.inner.on_sigout(args)
    }

    fn install_delta2(&mut self, state: Delta2State) -> Option<Delta2State> {
        self.inner.install_delta2(state)
    }

    fn take_delta2(&mut self) -> Option<Delta2State> {
        self.inner.take_delta2()
    }

    fn install_saved(
        &mut self,
        saved: spyres_adipls::HandlerSaved,
    ) -> Option<spyres_adipls::HandlerSaved> {
        self.installed.push((saved.ssm_state, saved.lir_state));
        self.inner.install_saved(saved)
    }

    fn install_cofile(&mut self, cofile: &Cofile) {
        self.inner.install_cofile(cofile);
    }

    fn take_unit_writes(&mut self) -> Vec<UnitWrite> {
        self.inner.take_unit_writes()
    }

    fn take_saved(&mut self) -> Option<spyres_adipls::HandlerSaved> {
        self.inner.take_saved()
    }
}

#[test]
fn setssm_and_lir_state_carry_between_calls_through_a_fresh_handler() {
    // `csmodp` of `setssm` and the cursor `n` of `lir` are `save`d
    // (`setssm.n.d.f:23-24`, `lir.d.f:41`); the handler is built for each
    // call in the astero path, so the solver carries them.
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let solver = AdiplsSolver::new(input.clone()).with_io_dir(crate::io_dir());
    let mut controls = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut controls,
        1,
        0,
        1.0,
        1.0,
        1,
        80,
        4.0,
        60.0,
        0.0,
        2,
        0,
        0,
        0,
        0,
    );
    let model = (x.as_slice(), &aa, data);
    let mut records = Vec::new();
    for _ in 0..2 {
        let mut probe = SavedProbe {
            inner: spyres_adipls::DefaultSigoutHandler::new(
                &input, 0, 0, 0, 0, 0, 20_000,
            ),
            installed: Vec::new(),
        };
        let mut recorder = TapRecorder::new();
        solver
            .run_call_with_hooks(
                &controls,
                model.0,
                model.1,
                model.2,
                &mut recorder,
                &mut probe,
            )
            .unwrap();
        records.push((probe.installed, probe.inner.state.ssm_records));
    }
    let defaults = (spyres_adipls::SetssmState::default(), LirState::default());
    assert_eq!(records[0].0, vec![defaults]);
    assert_ne!(records[1].0[0].0, defaults.0);
    // The model record is written once: the second call sees `csmodp`.
    assert_eq!(records[0].1[0].irmod, 1);
    assert_eq!(records[1].1[0].irmod, 0);
}

#[test]
fn only_ivarf_of_varcon_is_installed_into_the_next_call() {
    // `kvarfc = kvarf` is set again for every model input
    // (`adipls.c.d.f:1598`); only `ivarf` persists in `common/varcon/`.
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let mut handler =
        spyres_adipls::DefaultSigoutHandler::new(&input, 0, 0, 0, 0, 0, 20_000);
    let fresh = handler.state.varcon;
    let saved = spyres_adipls::HandlerSaved {
        varcon: Some(spyres_adipls::Varcon {
            ivarf: 3,
            npvarf: fresh.npvarf + 7,
            kvarfc: fresh.kvarfc + 1,
        }),
        ..Default::default()
    };
    assert!(handler.install_saved(saved).is_none());
    assert_eq!(handler.state.varcon.ivarf, 3);
    assert_eq!(handler.state.varcon.kvarfc, fresh.kvarfc);
    assert_eq!(handler.state.varcon.npvarf, fresh.npvarf);
}

/// Split an unformatted sequential file into record payloads.
fn unformatted_records(bytes: &[u8]) -> Vec<Vec<u8>> {
    let marker = |k: usize| -> usize {
        let m = i32::from_le_bytes(bytes[k..k + 4].try_into().unwrap());
        usize::try_from(m).expect("non-negative record marker")
    };
    let mut out = Vec::new();
    let mut k = 0;
    while k < bytes.len() {
        let len = marker(k);
        out.push(bytes[k + 4..k + 4 + len].to_vec());
        assert_eq!(marker(k + 4 + len), len);
        k += 8 + len;
    }
    out
}

/// The files of two library calls (`adipls.c.d.f:1255-1262`, `:1506-1522`,
/// `:2020-2042`): the first call writes the grand summary `csummm` of every
/// mode to `agsm.mesa` (`sigout.c.d.f:355-359`). Label 90 closes the unit,
/// and since `openfc` does not reopen the same unit and file, the second
/// call's records go to the implicitly opened `fort.11`. The parameter
/// call left `istdpr = 9` in `common/cstdio/` (`adipls.c.d.f:1177`), and
/// with no caller resetting it, unit 9 is the implicitly opened `fort.9`
/// for `End parameter input` and `res_adipar` (`:1215-1227`), the entry
/// banner of the first call (`:474-478`) and `Change istdpr` (`:1256`),
/// until `openfc` connects it to `ttt.adipls.prt`. The status log, not
/// listed in `ofiles`, is `adipls-status.log`.
#[test]
fn library_calls_write_grand_summaries_then_fort_units() {
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    let dir = crate::io_dir();
    let solver = AdiplsSolver::new(input.clone()).with_io_dir(dir.clone());
    let mut controls = AdiplsControlState::from_input(&input);
    set_adipls_controls(
        &mut controls,
        1,
        0,
        1.0,
        1.0,
        1,
        80,
        4.0,
        60.0,
        0.0,
        2,
        0,
        0,
        0,
        0,
    );
    let first = solver.run_call(&controls, &x, &aa, data).unwrap();
    let n1 = first.modes.records.len();
    assert!(n1 > 0);
    let gsm =
        unformatted_records(&std::fs::read(dir.join("agsm.mesa")).unwrap());
    assert_eq!(gsm.len(), n1);
    assert!(gsm.iter().all(|r| r.len() == 400));
    // `csummm(20)` is the squared frequency of the mode (`sigout.c.d.f`).
    let sig_last =
        f64::from_le_bytes(gsm[n1 - 1][152..160].try_into().unwrap());
    assert_eq!(
        sig_last.to_bits(),
        f64::from_bits(first.csummm.words()[19]).to_bits()
    );
    assert_eq!(
        std::fs::read_to_string(dir.join("fort.9")).unwrap(),
        "\n\n End parameter input\n Enter res_adipar with i_param =           1\n\n\n --------------------------------------------------\n Entering adipls with parameter passing\n i_paramset = 1\n\n\n\n Change istdpr to  9\n"
    );
    assert!(std::fs::read_to_string(dir.join("ttt.adipls.prt"))
        .unwrap()
        .ends_with(" Exiting adipls\n --------------------------------------------------\n\n"));
    // The open writes `"   "` (`adipls.c.d.f:1519`); `setlog` may follow.
    let status =
        std::fs::read_to_string(dir.join("adipls-status.log")).unwrap();
    assert!(status.starts_with("   \n"), "{status:?}");
    assert!(!dir.join("fort.11").exists());

    let second = solver.run_call(&controls, &x, &aa, data).unwrap();
    let gsm2 =
        unformatted_records(&std::fs::read(dir.join("fort.11")).unwrap());
    assert_eq!(gsm2.len(), second.modes.records.len());
    // `agsm.mesa` keeps the first call's records.
    assert_eq!(
        unformatted_records(&std::fs::read(dir.join("agsm.mesa")).unwrap())
            .len(),
        n1
    );
    // The second call's `istdpr` output went to `fort.9`, rewritten. The
    // byte-for-byte content against MESA is checked in `text_outputs`.
    let fort9 = std::fs::read_to_string(dir.join("fort.9")).unwrap();
    assert!(fort9.ends_with(
        " Exiting adipls\n --------------------------------------------------\n\n"
    ));
    assert!(fort9.matches(" Exiting adipls").count() == 1, "{fort9:?}");
}

#[test]
fn test_653_modmod_hook_and_nn0_reset() {
    // 1. #653: `imdmod != 0` invokes `modmod` hook and resets `nn0 = nn` before
    // normal-model setup and `trnmod` truncation (`adipls.c.d.f:1615-1618`).
    let (data, x, aa) = build_polytrope_n3_amdl(401);
    let mut input = parse_adipls_pruned_in(ADIPLS_PRUNED_IN).unwrap();
    input.mod_ctrl.imdmod = 3;
    input.mod_ctrl.in_step = 1;
    // Truncating `nn` to 391 drops `x[390] = 0.975 < 0.99`, which would push
    // `nfit = 391 > nd = 390` in `shtint`; place `xfit` inside the truncated core.
    input.int_ctrl.xfit = 0.9;
    let mut ctl = AdiplsControlState::from_input(&input);
    let seen_imdmod = std::sync::Arc::new(std::sync::atomic::AtomicI32::new(0));
    let seen_ref = std::sync::Arc::clone(&seen_imdmod);
    let dir = crate::io_dir();
    let solver = AdiplsSolver::new(input.clone())
        .with_io_dir(dir.clone())
        .with_modmod(move |args| {
            assert_eq!(args.imdmod, 3);
            assert_eq!(*args.nn, 401);
            // Drop the last 10 points cleanly to verify `nn0 = nn`.
            *args.nn = 391;
            args.x.truncate(391);
            seen_ref.store(args.imdmod, std::sync::atomic::Ordering::SeqCst);
            Ok(())
        });
    set_adipls_controls(
        &mut ctl, 0, 0, 0.0, 1.0, 1, 5, 4.0, 20.0, 0.0, 2, 0, 0, 0, 0,
    );
    let res = solver.run_call(&ctl, &x, &aa, data).unwrap();
    drop(solver);
    assert_eq!(seen_imdmod.load(std::sync::atomic::Ordering::SeqCst), 3);
    assert_eq!(res.nn, 391);

    // Also verify `modmod` setting `nn = 0` hits `#1483` error cleanly without panicking.
    let err_zero = AdiplsSolver::new(input)
        .with_io_dir(dir)
        .with_modmod(|args| {
            *args.nn = 0;
            Ok(())
        })
        .run_call(&ctl, &x, &aa, data)
        .expect_err("nn=0 after modmod must fail explicitly");
    assert!(err_zero.to_string().contains("nn=0"), "{err_zero}");
}

#[test]
fn test_a19_rdfrqr_list_read_extensions() {
    // 2. A19: `rdfrqr` `list_read` supports `/`, `k*val`, `k*`, and `,,`
    // while flagging `#169` when null/`/` leaves an uninitialized item unset.
    let mut st = RdfrqrState::default();
    let mut cs = [0.0_f64; 50];
    let mut stream = FrqStream {
        records: vec![
            FrqRecord::Text("-1 / header".to_string()),
            FrqRecord::Text("10 / nobs".to_string()),
            FrqRecord::Text("2*1 350.0 / first".to_string()),
            FrqRecord::Text(", 2, 425.0".to_string()),
            FrqRecord::Text("2* 500.0".to_string()),
            FrqRecord::Text("1.0".to_string()),
            FrqRecord::Text(", 3, 550.0".to_string()),
            FrqRecord::Text("1.0".to_string()),
            FrqRecord::Text(",, 600.0".to_string()),
        ],
        pos: 0,
    };
    let r1 = rdfrqr(3, 61, &mut cs, &mut st, &mut stream).unwrap();
    assert_eq!(
        (r1.el.to_bits(), r1.nord, r1.frq.to_bits(), r1.ierr),
        (1.0_f64.to_bits(), 1, 350.0_f64.to_bits(), 0)
    );
    let r2 = rdfrqr_with_prev(
        3,
        61,
        &mut cs,
        &mut st,
        &mut stream,
        Some((r1.el, r1.nord, r1.frq)),
    )
    .unwrap();
    assert_eq!(
        (r2.el.to_bits(), r2.nord, r2.frq.to_bits(), r2.ierr),
        (1.0_f64.to_bits(), 2, 425.0_f64.to_bits(), 0)
    );
    let r3 = rdfrqr_with_prev(
        3,
        61,
        &mut cs,
        &mut st,
        &mut stream,
        Some((r2.el, r2.nord, r2.frq)),
    )
    .unwrap();
    assert_eq!(
        (r3.el.to_bits(), r3.nord, r3.frq.to_bits(), r3.ierr),
        (1.0_f64.to_bits(), 2, 500.0_f64.to_bits(), 0)
    );
    // Record boundary without trailing comma followed by leading comma acts as
    // a single separator in gfortran list-directed input (`1.0\n, 3, 550.0`).
    let r4 = rdfrqr_with_prev(
        3,
        61,
        &mut cs,
        &mut st,
        &mut stream,
        Some((r3.el, r3.nord, r3.frq)),
    )
    .unwrap();
    assert_eq!(
        (r4.el.to_bits(), r4.nord, r4.frq.to_bits(), r4.ierr),
        (1.0_f64.to_bits(), 3, 550.0_f64.to_bits(), 0)
    );
    // Double leading comma after un-comma'd line yields one null (`1.0\n,, 600.0`).
    let r5 = rdfrqr_with_prev(
        3,
        61,
        &mut cs,
        &mut st,
        &mut stream,
        Some((r4.el, r4.nord, r4.frq)),
    )
    .unwrap();
    assert_eq!(
        (r5.el.to_bits(), r5.nord, r5.frq.to_bits(), r5.ierr),
        (1.0_f64.to_bits(), 3, 600.0_f64.to_bits(), 0)
    );

    // Null on uninitialized `xlobsn` / `(el, nord, frq)` returns `#169` error.
    let mut st_bad = RdfrqrState::default();
    let mut stream_bad_hdr = FrqStream {
        records: vec![FrqRecord::Text("/".to_string())],
        pos: 0,
    };
    let err_hdr = rdfrqr(3, 62, &mut cs, &mut st_bad, &mut stream_bad_hdr)
        .expect_err("null xlobsn must fail loudly");
    assert!(err_hdr.to_string().contains("#169"), "{err_hdr}");

    let mut stream_bad_row = FrqStream {
        records: vec![FrqRecord::Text("1.0, , 300.0".to_string())],
        pos: 0,
    };
    let err_row = rdfrqr(3, 63, &mut cs, &mut st_bad, &mut stream_bad_row)
        .expect_err("null without previous mode must fail loudly");
    assert!(err_row.to_string().contains("#169"), "{err_row}");

    // Quoted numeric tokens must return Fortran list-directed read error (`ierr = 2`).
    let mut stream_quoted = FrqStream {
        records: vec![FrqRecord::Text("'1' 2 3000.0".to_string())],
        pos: 0,
    };
    let res_quoted =
        rdfrqr(3, 63, &mut cs, &mut st_bad, &mut stream_quoted).unwrap();
    assert_eq!(res_quoted.ierr, 2);
}
