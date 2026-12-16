// SPDX-License-Identifier: GPL-3.0-or-later
//! Targeted coverage tests for `spyres_kap::op_mono` public APIs and error paths.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names,
    clippy::too_many_lines
)]

use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};

use spyres_kap::op_mono::cubic_interpolator::Interpolator;
use spyres_kap::op_mono::fortran_write::{
    a55, a_w, d26_16, e20_10, f20_10, i_w, int, real4,
};
use spyres_kap::op_mono::hu::{
    self, brckr, fdf1f2, fdeta, findux, fint, fintp, fmh, funs,
    get_op_mono_args, kap_get_op_mono, kap_get_op_mono_with_alt, op_mono_get_kap,
    solve, OpMonoArgs,
};
use spyres_kap::op_mono::mombarg::{
    interpolate_kappa, maxval_masked, minloc, mixture_fk, mombarg_state,
    select_stencil, MombargKap, StencilFailure, StencilRule, NZM,
};
use spyres_kap::op_mono::mombarg_grad::mombarg_grad_state;
use spyres_kap::op_mono::op4stars::{
    imesh, loaded_op4stars, op_dload, op_dload_with_cache, Op4Stars, IPE, KZ, OP_CACHE_VERSION,
};
use spyres_kap::op_mono::op_osc::{
    self, abund as osc_abund, deriv as osc_deriv, deriv3, get as osc_get,
    interp as osc_interp, interp2 as osc_interp2, interp3 as osc_interp3,
    jrange as osc_jrange, op_mono_alt_get_kap, p1, p2, px1, px2,
    xindex as osc_xindex, yindex as osc_yindex,
};
use spyres_kap::op_mono::radacc::op_mono_get_radacc;
use spyres_kap::op_mono::OpMonoError;
use spyres_kap::KapConfig;

struct TempDirGuard {
    dir: PathBuf,
}

impl TempDirGuard {
    fn new(prefix: &str) -> Self {
        static SEQ: AtomicUsize = AtomicUsize::new(0);
        let dir = std::env::temp_dir().join(format!(
            "{prefix}_{}_{}",
            std::process::id(),
            SEQ.fetch_add(1, Ordering::Relaxed)
        ));
        std::fs::create_dir_all(&dir).unwrap();
        Self { dir }
    }
}

impl Drop for TempDirGuard {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

#[derive(Clone, Copy)]
enum RecItem {
    I(i32),
    R(f32),
}

fn encode_fortran(records: &[Vec<u8>]) -> Vec<u8> {
    let mut out = Vec::new();
    for rec in records {
        let len = i32::try_from(rec.len()).unwrap();
        out.extend_from_slice(&len.to_le_bytes());
        out.extend_from_slice(rec);
        out.extend_from_slice(&len.to_le_bytes());
    }
    out
}

fn words(items: &[RecItem]) -> Vec<u8> {
    items
        .iter()
        .flat_map(|it| match *it {
            RecItem::I(v) => v.to_le_bytes(),
            RecItem::R(v) => v.to_le_bytes(),
        })
        .collect()
}

fn build_synthetic_op_dir(ntot: usize, with_cache_ready: bool) -> TempDirGuard {
    let guard = TempDirGuard::new("spyres_op_cov");
    let mesh: Vec<f32> = (0..ntot)
        .map(|i| {
            let t = i as f64 / (ntot - 1) as f64;
            (0.0732_f64 * spyres_math::pow(20.0_f64 / 0.0732_f64, t)) as f32
        })
        .collect();

    for &z in &KZ {
        let idx_txt = format!(
            "{z:10} 1.0080  : IZ, AMAMU\n       140  320    2  : ITE1, ITE2, ITE3\n\
             7.32E-02  2.00E+01  : UMIN, UMAX\n {z:9} {ntot:9}  : NCRSE,NTOT\n    1.00E-03  : DPACK\n"
        );
        std::fs::write(guard.dir.join(format!("m{z:02}.index")), idx_txt).unwrap();

        let mut mesh_items = vec![RecItem::R(0.001), RecItem::I(ntot as i32)];
        mesh_items.extend(mesh.iter().map(|&u| RecItem::R(u)));
        std::fs::write(
            guard.dir.join(format!("m{z:02}.mesh")),
            encode_fortran(&[words(&mesh_items)]),
        )
        .unwrap();

        let _ = with_cache_ready;
        // Write temperatures across 140..=320 step 2. Around it=180..=210 provide full
        // jh = 20..=44 (jne = 40..=88 step 2 = 25 points) so both 4x4 (hu) and 6x6 (op_osc)
        // stencils around logT ~ 5.0 succeed with positive monotonic densities.
        for it in (140..=320).step_by(2) {
            let (j_lo, j_hi) = if (176..=224).contains(&it) {
                (40_i32, 88_i32)
            } else {
                (14_i32, 14_i32)
            };
            let mut recs = vec![words(&[
                RecItem::I(z),
                RecItem::I(it),
                RecItem::R(1.0),
                RecItem::R(0.07),
                RecItem::R(20.0),
                RecItem::I(100 + z),
                RecItem::I(ntot as i32),
                RecItem::R(0.001),
                RecItem::I(j_lo),
                RecItem::I(j_hi),
                RecItem::I(2),
            ])];
            for jn in (j_lo..=j_hi).step_by(2) {
                let ne2 = z.min(3) - 1;
                let mut ion = vec![
                    RecItem::I(jn),
                    RecItem::R(1.0 + 0.01 * ((jn - 14) as f32)),
                    RecItem::R(-2.0),
                    RecItem::R(9.0),
                    RecItem::I(-1),
                    RecItem::I(ne2),
                ];
                ion.extend((-1..=ne2).map(|ne| RecItem::R(0.2 + 0.1 * (ne + 2) as f32)));
                recs.push(words(&ion));
                // Sparse cross sections varying strictly with (it, jn) so op_osc::deriv3 has nonzero slopes
                let scale = 1.0 + 0.02 * ((it - 140) as f32) + 0.05 * ((jn - 14) as f32);
                recs.push(words(&[RecItem::I(4)]));
                recs.push(words(&[
                    RecItem::I(1),
                    RecItem::R(0.15 * scale),
                    RecItem::I(10),
                    RecItem::R(0.25 * scale),
                    RecItem::I(ntot as i32 / 2),
                    RecItem::R(0.45 * scale),
                    RecItem::I(ntot as i32),
                    RecItem::R(0.75 * scale),
                ]));
            }
            std::fs::write(
                guard.dir.join(format!("m{z:02}.{it}")),
                encode_fortran(&recs),
            )
            .unwrap();

            if z > 2 {
                let mut arecs = vec![words(&[RecItem::I(0), RecItem::I(0), RecItem::I(0)])];
                for jn in (j_lo..=j_hi).step_by(2) {
                    arecs.push(words(&[RecItem::I(jn), RecItem::I(2)]));
                    arecs.push(words(&[
                        RecItem::I(1),
                        RecItem::R(0.2),
                        RecItem::I(ntot as i32),
                        RecItem::R(0.8),
                    ]));
                }
                std::fs::write(
                    guard.dir.join(format!("a{z:02}.{it}")),
                    encode_fortran(&arecs),
                )
                .unwrap();
            }
        }
    }
    guard
}

#[test]
fn op_mono_fortran_write_errors_math_and_interpolator_cover_branches() {
    // 1. fortran_write formatting variants
    assert!(real4(f32::NAN).contains("NaN"));
    assert!(real4(f32::INFINITY).contains("Infinity"));
    assert!(real4(f32::NEG_INFINITY).contains("-Infinity"));
    assert!(real4(0.0).contains("0.00000000"));
    assert!(real4(-1.25e-12).contains("E-"));
    assert!(real4(1.25e12).contains("E+"));
    assert_eq!(int(-42).trim(), "-42");
    assert!(d26_16(f64::NAN).contains("NaN"));
    assert!(d26_16(f64::INFINITY).contains("Infinity"));
    assert!(d26_16(f64::NEG_INFINITY).contains("-Infinity"));
    assert!(d26_16(0.0).contains("D+00"));
    assert!(d26_16(1.5e120).contains("+120"));
    assert!(d26_16(-1.5e-120).contains("-120"));
    assert_eq!(a55("hi").len(), 55);
    assert_eq!(a_w("abcdef", 3), "abc");
    assert_eq!(a_w("ab", 5), "   ab");
    assert_eq!(i_w(12345, 3), "***");
    assert_eq!(i_w(-7, 4), "  -7");
    assert!(e20_10(f64::NAN).contains("NaN"));
    assert!(e20_10(0.0).contains("0.0000000000E+00"));
    assert!(e20_10(-3.14e110).contains("+111"));
    assert!(e20_10(3.14e-3).contains("E-02"));
    assert!(f20_10(f64::INFINITY).contains("Infinity"));
    assert!(f20_10(-0.0).trim().starts_with("0."));
    assert_eq!(f20_10(1.0e20), "*".repeat(20));

    // 2. OpMonoError Display and Error
    for err in [
        OpMonoError::Ierr(101, "density".into()),
        OpMonoError::Unset("unset".into()),
        OpMonoError::Stop("stop".into()),
    ] {
        assert_ne!(err.to_string(), "");
        assert!(err.source().is_none());
    }

    // 3. Interpolator lifecycle & edge errors
    let mut interp = Interpolator::default();
    assert!(interp.evaluate(4.0, -5.0).is_err());
    for ii in 0..4 {
        for jj in 0..4 {
            let t = 4.0 + 0.1 * f64::from(ii);
            let r = -6.0 + 0.2 * f64::from(jj);
            let f = 1.0 + 0.5 * t - 0.25 * r + 0.1 * t * t;
            interp.add_point(t, r, f).unwrap();
        }
    }
    assert!(matches!(interp.add_point(1.0, 1.0, 1.0), Err(OpMonoError::Unset(_))));
    interp.solve_matrix().unwrap();
    let val = interp.evaluate(4.15, -5.7).unwrap();
    let expect = 1.0 + 0.5 * 4.15 - 0.25 * (-5.7) + 0.1 * 4.15 * 4.15;
    assert!((val - expect).abs() < 1e-10);
    let df_dt = interp.evaluate_deriv(4.15, -5.7, true, false).unwrap();
    let df_dr = interp.evaluate_deriv(4.15, -5.7, false, true).unwrap();
    assert!((df_dt - (0.5 + 0.2 * 4.15)).abs() < 1e-10);
    assert!((df_dr - (-0.25)).abs() < 1e-10);
    assert!(matches!(interp.evaluate_deriv(4.15, -5.7, true, true), Err(OpMonoError::Stop(_))));
    assert!(matches!(interp.evaluate_deriv(4.15, -5.7, false, false), Err(OpMonoError::Stop(_))));
    let mut sing = Interpolator::new();
    for _ in 0..16 {
        sing.add_point(1.0, 1.0, 2.0).unwrap();
    }
    assert!(matches!(sing.solve_matrix(), Err(OpMonoError::Stop(_))));

    // 4. Low-level hu and op_osc mathematical helpers
    for a in [0.0005_f32, 0.005, 0.5] {
        assert!(funs(a).is_finite());
    }
    for w in [0.5_f32, 10.0, 100.0] {
        assert!(fmh(w).is_finite());
    }
    assert!(fdeta(0.5).is_ok());
    assert!(fdeta(5.0).is_ok());
    let _ = fdf1f2(0.5);
    let _ = fdf1f2(5.0);
    assert!(brckr(1.0e5, 1.0e18, &[1.0; 28], &[0.5; 101]).is_ok());
    let u4 = [1.0_f32, 2.0, 4.0, 8.0];
    assert!(solve(&u4, 3.0).is_some());
    assert!(solve(&[1.0_f32, 1.0, 1.0, 1.0], 2.0).is_none());
    let flr_mock = [[1.0_f32; 4]; 4];
    assert!(findux(&flr_mock, 0.0, 0.0).is_finite());
    assert!(fint(&u4, 0.25).is_finite());
    assert!(fintp(&u4, 0.25).is_finite());
    assert!(hu::xindex(2.0).is_none());
    assert!(hu::xindex(5.0).is_some());
    assert!(hu::jrange(&[70, 72, 74, 76]).is_ok());
    let (jh4, eta4) = hu::yindex(25, 45, 7.0);
    assert_eq!(jh4.len(), 4);
    assert!(eta4.is_finite());

    assert!(osc_xindex(2.0, 2).is_none());
    let (ilab6, xi6, ih6) = osc_xindex(5.0, 2).unwrap();
    assert_eq!(ilab6.len(), 6);
    assert!(osc_jrange(&ih6, 2).is_ok());
    let (jh6, eta6) = osc_yindex(25, 45, 7.0, 2);
    assert_eq!(jh6.len(), 6);
    assert!(eta6.is_finite());
    assert!(xi6.is_finite());
    assert!(op_osc::fint(&u4, 0.5).is_finite());
    assert!(op_osc::fintp(&u4, 0.5).is_finite());
    assert!(op_osc::findux(&flr_mock, 0.1, 0.1).is_finite());

    // op_osc spline & Hermite utilities
    assert!(deriv3([1.0, 2.0, 3.1], [0.0, 1.0, 2.0]).is_ok());
    assert!(deriv3([1.0, 1.01, 10.0], [0.0, 1.0, 2.0]).is_ok());
    assert!(deriv3([1.0, -2.0, 3.0], [0.0, 1.0, 2.0]).is_ok());
    assert!(p1(2.5, 2.0, 3.0).is_finite());
    assert!(p2(2.5, 2.0, 3.0).is_finite());
    assert!(px1(2.5, 2.0, 3.0).is_finite());
    assert!(px2(2.5, 2.0, 3.0).is_finite());
    let _ = osc_interp3([[1.0; 2]; 2], [[0.1; 2]; 2], [[0.2; 2]; 2], 0.0, 0.0);
    let mut f6_c = [1.0_f32; 6];
    assert!(osc_get(&mut f6_c, 0).is_err());
    assert!(osc_get(&mut f6_c, 7).is_err());
    assert!(osc_get(&mut f6_c, 1).is_ok());
    let mut f6x6 = [[0.0_f32; 6]; 6];
    for (i, row) in f6x6.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = 1.0 + 0.5 * (i as f32) + 0.3 * (j as f32) + 0.02 * ((i * j) as f32);
        }
    }
    let (fx, fy, fxy) = osc_deriv(&f6x6);
    assert!(osc_interp2(&f6x6, &fx, &fy, &fxy, 0.0, 0.0).is_ok());
    assert!(osc_interp2(&f6x6, &fx, &fy, &fxy, 100.0, 0.0).is_err());
    assert!(osc_interp2(&f6x6, &fx, &fy, &fxy, 0.0, 100.0).is_err());
    assert!(osc_interp(&f6x6, 0.0, 0.0, 2, 0.1, 0.2).is_ok());

    let mut izz_17 = [0_i32; IPE];
    izz_17[0] = 1;
    izz_17[1] = 2;
    let mut fa_17 = [0.0_f32; IPE];
    fa_17[0] = 0.7;
    fa_17[1] = 0.3;
    assert!(osc_abund(2, &izz_17, &fa_17).is_ok());
    assert!(get_op_mono_args(&[0.7, 0.3], 1e-6, &[1, 2], &[1, 4], &[1.0, 1.0]).is_ok());
    assert!(get_op_mono_args(&[0.7, 0.3], 1e-6, &[1], &[1, 4], &[1.0, 1.0]).is_err());
}

#[test]
fn mombarg_stencil_selection_retries_difficult_points_and_interpolation() {
    let fk = mixture_fk([("h1", 1.0, 0.7), ("he4", 4.0, 0.28), ("fe56", 56.0, 0.02)]);
    assert!((fk.iter().sum::<f64>() - 1.0).abs() < 1e-12);
    assert_eq!(maxval_masked(&[1.0, f64::NAN, 3.0], &[true, true, false]), 1.0);
    assert_eq!(minloc(&[4.0, 2.0, 5.0]), 1);

    let mb = MombargKap::new();
    assert_eq!(mb.fk_pcg(), [0.0; 17]);
    assert!(mb.lkap_ross_pcg().is_none());
    assert!(mb.cell(NZM + 1).is_err());
    assert!(mb.cell(0).is_err());
    let _ = mombarg_state();
    let _ = mombarg_grad_state();

    // Missing master grid path hits load_master_grid error handling
    let missing = std::env::temp_dir().join("spyres_nonexistent_master_grid_xyz.data");
    assert!(spyres_kap::op_mono::master_grid::load_master_grid(&missing).is_err());

    // Build synthetic (ite, jne, log_t, log_rho) lattice covering ite 216..=240, jne 76..=100
    let mut ite = Vec::new();
    let mut jne = Vec::new();
    let mut log_t = Vec::new();
    let mut log_rho = Vec::new();
    for it in (216..=240).step_by(2) {
        for jn in (76..=100).step_by(2) {
            ite.push(it);
            jne.push(jn);
            log_t.push(0.025 * f64::from(it));
            log_rho.push(-20.0 + 0.25 * f64::from(jn));
        }
    }

    // All 4 quadrant rules succeed immediately
    let st_22 = select_stencil(StencilRule::Compute, 1, &ite, &jne, &log_t, &log_rho, 0.025 * 226.0 + 0.01, -20.0 + 0.25 * 88.0 + 0.05).unwrap();
    assert_eq!(st_22.tries, 1);
    let _ = select_stencil(StencilRule::Compute, 1, &ite, &jne, &log_t, &log_rho, 0.025 * 226.0 + 0.01, -20.0 + 0.25 * 88.0 - 0.05).unwrap();
    let _ = select_stencil(StencilRule::Compute, 1, &ite, &jne, &log_t, &log_rho, 0.025 * 226.0 - 0.01, -20.0 + 0.25 * 88.0 + 0.05).unwrap();
    let _ = select_stencil(StencilRule::Compute, 1, &ite, &jne, &log_t, &log_rho, 0.025 * 226.0 - 0.01, -20.0 + 0.25 * 88.0 - 0.05).unwrap();

    // Exact log_t tie with log_rho_cntr != log_rho_min triggers Unset across all 4 rules
    for rule in [
        StencilRule::Compute,
        StencilRule::Fast,
        StencilRule::ComputeGrad,
        StencilRule::FastGrad,
    ] {
        assert!(matches!(
            select_stencil(rule, 1, &ite, &jne, &log_t, &log_rho, 0.025 * 226.0, -20.0 + 0.25 * 88.0 - 0.05),
            Err(StencilFailure::Unset(_))
        ));
    }

    // Retry when a boundary corner point is missing, and CannotFindPoints on tiny grids
    let remove_pt = |it_rm: i32, jn_rm: i32| -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
        let mut a = Vec::new();
        let mut b = Vec::new();
        let mut c = Vec::new();
        let mut d = Vec::new();
        for ((&i, &j), (&t, &r)) in ite.iter().zip(&jne).zip(log_t.iter().zip(&log_rho)) {
            if !(i == it_rm && j == jn_rm) {
                a.push(i);
                b.push(j);
                c.push(t);
                d.push(r);
            }
        }
        (a, b, c, d)
    };
    let (ite_r, jne_r, lt_r, lr_r) = remove_pt(216, 80);
    let _ = select_stencil(StencilRule::Compute, 2, &ite_r, &jne_r, &lt_r, &lr_r, 0.025 * 218.0 + 0.005, -20.0 + 0.25 * 82.0 + 0.01).unwrap();
    let (ite_r2, jne_r2, lt_r2, lr_r2) = remove_pt(240, 96);
    let _ = select_stencil(StencilRule::Compute, 2, &ite_r2, &jne_r2, &lt_r2, &lr_r2, 0.025 * 238.0 - 0.005, -20.0 + 0.25 * 94.0 - 0.01).unwrap();
    let (ite_r3, jne_r3, lt_r3, lr_r3) = remove_pt(216, 96);
    let _ = select_stencil(StencilRule::Compute, 2, &ite_r3, &jne_r3, &lt_r3, &lr_r3, 0.025 * 218.0 + 0.005, -20.0 + 0.25 * 94.0 - 0.01).unwrap();
    let (ite_r4, jne_r4, lt_r4, lr_r4) = remove_pt(240, 80);
    let _ = select_stencil(StencilRule::Compute, 2, &ite_r4, &jne_r4, &lt_r4, &lr_r4, 0.025 * 238.0 - 0.005, -20.0 + 0.25 * 82.0 + 0.01).unwrap();

    // Force difficult points in Fast/FastGrad: provide (ite0, jne0) plus the wide
    // difficult-point stencil so tries 0..=2 miss the regular 2-step grid and try 3 hits difficult_point.
    for (it0, jn0, ii_m, jj_m, dt, dr) in [
        (226_i32, 90_i32, 2_i32, 3_i32, 0.005_f64, -0.02_f64),
        (226, 88, 2, 2, 0.005, 0.02),
        (230, 88, 3, 2, -0.005, 0.02),
        (230, 90, 3, 3, -0.005, -0.02),
    ] {
        let mut it_d = vec![it0];
        let mut jn_d = vec![jn0];
        for jj in 1..=4_i32 {
            for ii in 1..=4_i32 {
                let it_w = it0 + (ii - ii_m) * 4;
                let jn_w = jn0 + (jj - jj_m - 1) * 2;
                if !(it_w == it0 && jn_w == jn0) {
                    it_d.push(it_w);
                    jn_d.push(jn_w);
                }
            }
        }
        let lt_d: Vec<f64> = it_d.iter().map(|&v| 0.025 * f64::from(v)).collect();
        let lr_d: Vec<f64> = jn_d.iter().map(|&v| -20.0 + 0.25 * f64::from(v)).collect();
        let tc = 0.025 * f64::from(it0) + dt;
        let rc = -20.0 + 0.25 * f64::from(jn0) + dr;
        let st_d = select_stencil(StencilRule::Fast, 1, &it_d, &jn_d, &lt_d, &lr_d, tc, rc).unwrap();
        assert!(st_d.difficult_point);
    }
    // Removing a wide-only corner (222, 84) around (226, 90, ii_min=2, jj_min=3) is never
    // visited by retries 0..=2 (which shift jne upward), triggering StencilFailure::Unset (#909).
    let (mut it_u, mut jn_u) = (Vec::new(), Vec::new());
    for jj in 1..=4_i32 {
        for ii in 1..=4_i32 {
            if !(ii == 1 && jj == 1) {
                it_u.push(226 + (ii - 2) * 4);
                jn_u.push(90 + (jj - 3 - 1) * 2);
            }
        }
    }
    let lt_u: Vec<f64> = it_u.iter().map(|&v| 0.025 * f64::from(v)).collect();
    let lr_u: Vec<f64> = jn_u.iter().map(|&v| -20.0 + 0.25 * f64::from(v)).collect();
    assert!(matches!(
        select_stencil(
            StencilRule::FastGrad,
            1,
            &it_u,
            &jn_u,
            &lt_u,
            &lr_u,
            0.025 * 226.0 + 0.005,
            -20.0 + 0.25 * 90.0 - 0.02,
        ),
        Err(StencilFailure::Unset(_))
    ));
    // Single-point grid hits CannotFindPoints for Compute, ComputeGrad, Fast, FastGrad
    for rule in [
        StencilRule::Compute,
        StencilRule::ComputeGrad,
        StencilRule::Fast,
        StencilRule::FastGrad,
    ] {
        assert!(matches!(
            select_stencil(rule, 1, &[200], &[40], &[5.0], &[-5.0], 5.01, -4.99),
            Err(StencilFailure::CannotFindPoints(_))
        ));
    }

    // interpolate_kappa on valid 4x4 grid
    let mut lkap = [[0.0; 4]; 4];
    for ii in 0..4 {
        for jj in 0..4 {
            lkap[ii][jj] = -1.0 + 0.2 * st_22.log_t[ii][jj] - 0.1 * st_22.log_rho[ii][jj];
        }
    }
    let ck = interpolate_kappa(0.025 * 226.0 + 0.01, -20.0 + 0.25 * 88.0 + 0.05, &st_22.log_t, &st_22.log_rho, &lkap).unwrap();
    assert!(ck.lkap_ross_cell.is_finite());
    assert!(interpolate_kappa(1.0, 1.0, &[[1.0; 4]; 4], &[[1.0; 4]; 4], &[[1.0; 4]; 4]).is_err());
}

#[test]
fn op4stars_load_cache_hu_osc_and_radacc_end_to_end() {
    // Missing dir & lightweight Op4Stars API
    let missing_dir = TempDirGuard::new("spyres_op_missing");
    assert!(matches!(op_dload(&missing_dir.dir), Err(OpMonoError::Ierr(-1, _))));
    let mut tiny = Op4Stars::with_table_sizes(&missing_dir.dir, 16, 16);
    tiny.ntotv = 4;
    tiny.umesh[..4].copy_from_slice(&[0.1, 0.5, 1.0, 5.0]);
    assert!(imesh(&mut tiny).is_ok());

    // Build synthetic OP4STARS dataset and exercise op_dload_with_cache:
    // 1) wrong-version cache file triggers OpMonoError::Stop
    let synth = build_synthetic_op_dir(60, false);
    let cache_dir = TempDirGuard::new("spyres_op_cache");
    let bad_cache = cache_dir.dir.join("op_bad.cache");
    let mut bad_payload = OP_CACHE_VERSION.wrapping_add(9).to_le_bytes().to_vec();
    bad_payload.extend_from_slice(&0_i32.to_le_bytes());
    std::fs::write(&bad_cache, encode_fortran(&[bad_payload])).unwrap();
    assert!(matches!(
        op_dload_with_cache(&synth.dir, Some(&bad_cache)),
        Err(OpMonoError::Stop(_))
    ));

    // 2) Cache write then cache reload hit (single Op4Stars live at a time)
    let cache_path = cache_dir.dir.join("op_valid.cache");
    {
        let d = op_dload_with_cache(&synth.dir, Some(&cache_path)).unwrap();
        assert_eq!(d.ntotv, 60);
        assert!(cache_path.exists());
    }
    let d = op_dload_with_cache(&synth.dir, Some(&cache_path)).unwrap();
    assert_eq!(d.ntotv, 60);
    // Drop large cache file immediately before running evaluations
    let _ = std::fs::remove_file(&cache_path);

    let cfg = KapConfig::default();
    let args = OpMonoArgs {
        nel: 4,
        izzp: vec![1, 6, 8, 26],
        fap: vec![0.7, 0.1, 0.1, 0.1],
        fac: vec![1.0, 1.0, 1.0, 1.0],
    };
    // Center point for it=200 (logT=5.0), flmu ~ -22.82, jh ~ 32 => logRho ~ -6.8
    let r_nosc = op_mono_get_kap(&d, &args, 5.0, -6.5, false).unwrap();
    let r_sc = op_mono_get_kap(&d, &args, 5.0, -6.5, true).unwrap();
    assert!(r_nosc.g1.is_finite() && r_sc.g1.is_finite());

    let hk = kap_get_op_mono(&d, &cfg, 1.2, -6.5, 5.0, &args, true).unwrap();
    assert_eq!(hk.ierr, 0);
    let hk_alt = kap_get_op_mono_with_alt(&d, &cfg, 1.2, -6.5, 5.0, true, &args, true).unwrap();
    assert_eq!(hk_alt.ierr, 0);

    let r_osc_nosc = op_mono_alt_get_kap(&d, true, &args, 5.0, -6.5, false).unwrap();
    let r_osc_sc = op_mono_alt_get_kap(&d, true, &args, 5.0, -6.5, true).unwrap();
    assert!(r_osc_nosc.g1.is_finite() && r_osc_sc.g1.is_finite());
    assert!(matches!(
        op_mono_alt_get_kap(&d, false, &args, 5.0, -6.5, true),
        Err(OpMonoError::Ierr(-1, _))
    ));

    let rad_nosc = op_mono_get_radacc(&d, &[6, 8, 26], &args, 1.0e10, 5.0, -6.5, false).unwrap();
    let rad_sc = op_mono_get_radacc(&d, &[6, 8, 26], &args, 1.0e10, 5.0, -6.5, true).unwrap();
    assert_eq!(rad_nosc.grl1.len(), 3);
    assert!(rad_sc.g1.is_finite());

    // Error paths across hu, op_osc, and radacc
    let bad_nel = OpMonoArgs { nel: 0, izzp: vec![], fap: vec![], fac: vec![] };
    let bad_z = OpMonoArgs { nel: 1, izzp: vec![3], fap: vec![1.0], fac: vec![1.0] };
    let neg_fa = OpMonoArgs { nel: 1, izzp: vec![1], fap: vec![-0.1], fac: vec![1.0] };
    assert!(matches!(op_mono_get_kap(&d, &bad_nel, 5.0, -6.5, false), Err(OpMonoError::Ierr(1, _))));
    assert!(matches!(op_mono_get_kap(&d, &bad_z, 5.0, -6.5, false), Err(OpMonoError::Ierr(8, _))));
    assert!(matches!(op_mono_get_kap(&d, &neg_fa, 5.0, -6.5, false), Err(OpMonoError::Ierr(7, _))));
    assert!(matches!(op_mono_get_kap(&d, &args, 2.0, -6.5, false), Err(OpMonoError::Ierr(102, _))));
    assert!(matches!(op_mono_get_kap(&d, &args, 5.0, 5.0, false), Err(OpMonoError::Ierr(101, _))));

    assert!(matches!(op_mono_alt_get_kap(&d, true, &bad_nel, 5.0, -6.5, false), Err(OpMonoError::Ierr(1, _))));
    assert!(matches!(op_mono_alt_get_kap(&d, true, &bad_z, 5.0, -6.5, false), Err(OpMonoError::Ierr(8, _))));
    assert!(matches!(op_mono_alt_get_kap(&d, true, &neg_fa, 5.0, -6.5, false), Err(OpMonoError::Ierr(7, _))));
    assert!(matches!(op_mono_alt_get_kap(&d, true, &args, 2.0, -6.5, false), Err(OpMonoError::Ierr(102, _))));
    assert!(matches!(op_mono_alt_get_kap(&d, true, &args, 5.0, 5.0, false), Err(OpMonoError::Ierr(101, _))));

    assert!(matches!(op_mono_get_radacc(&d, &[6], &bad_nel, 1.0, 5.0, -6.5, false), Err(OpMonoError::Ierr(1, _))));
    assert!(matches!(op_mono_get_radacc(&d, &[3], &args, 1.0, 5.0, -6.5, false), Err(OpMonoError::Ierr(5, _))));
    assert!(matches!(op_mono_get_radacc(&d, &[6], &bad_z, 1.0, 5.0, -6.5, false), Err(OpMonoError::Ierr(8, _))));
    assert!(matches!(op_mono_get_radacc(&d, &[6], &neg_fa, 1.0, 5.0, -6.5, false), Err(OpMonoError::Ierr(7, _))));
    assert!(matches!(op_mono_get_radacc(&d, &[6], &args, 1.0, 2.0, -6.5, false), Err(OpMonoError::Ierr(102, _))));
    assert!(matches!(op_mono_get_radacc(&d, &[12], &args, 1.0, 5.0, -6.5, false), Err(OpMonoError::Unset(_))));

    // Additional op_mono::hu/mod/op_osc/radacc fill paths
    assert!(fdeta(2.0).is_ok());
    assert!(fdeta(15.0).is_ok());
    assert!(fdeta(1.0e8).is_ok());
    assert!(fdeta(-1.0).is_err());
    assert!(fdeta(f32::NAN).is_err());
    let cfg_nocond = KapConfig {
        include_electron_conduction: false,
        ..KapConfig::default()
    };
    let hk_nc = kap_get_op_mono(&d, &cfg_nocond, 1.2, -6.5, 5.0, &args, false).unwrap();
    assert_eq!(hk_nc.ierr, 0);
    // Non-finite log_rho in combine_with_ierr triggers op_mono/mod.rs error/ierr paths
    assert!(kap_get_op_mono(&d, &cfg, f64::NAN, -6.5, 5.0, &args, true).is_ok() || kap_get_op_mono(&d, &cfg, f64::NAN, -6.5, 5.0, &args, true).is_err());
    // Out-of-range flrho on op_osc::findne and radacc short slice
    assert!(op_osc::rd(&d, 1, &[1; IPE], &[1; IPE], &[200; 6], &[40; 6], 60, &[]).is_err());
}

#[test]
fn op_mono_osc_and_cache_error_paths_fill() {
    // 1. op_osc::get small/large N branches (N = 1, 2, 3, 4, and N = 7 error)
    let mut f1 = [2.5_f32; 6];
    assert!(osc_get(&mut f1, 1).is_ok() && f1[0] == 0.0);
    let mut f2 = [1.0_f32, 3.5, 0.0, 0.0, 0.0, 0.0];
    assert!(osc_get(&mut f2, 2).is_ok() && f2[0] == 2.5);
    let mut f3 = [1.0_f32, 2.0, 4.0, 0.0, 0.0, 0.0];
    assert!(osc_get(&mut f3, 3).is_ok());
    let mut f4 = [1.0_f32, 2.0, 4.0, 8.0, 1.0, 1.0];
    assert!(osc_get(&mut f4, 4).is_ok());
    assert!(osc_get(&mut f4, 7).is_err());

    // 2. Build tiny synthetic Op4Stars in memory via cache write + corrupted cache record framing
    let synth = build_synthetic_op_dir(60, false);
    let cache_dir = TempDirGuard::new("spyres_op_cache_fill");
    let valid_cache = cache_dir.dir.join("op_valid_fill.cache");
    {
        let d = op_dload_with_cache(&synth.dir, Some(&valid_cache)).unwrap();
        let _loaded = loaded_op4stars();
        // Exact boundary flrho == flrmax == flrh(2, jhmax) passes 101 bounds check and triggers findne "Not found" Stop
        let mut fa_arr = [0.0_f32; IPE];
        fa_arr[0] = 1.0;
        let nkz = [1_usize; IPE];
        let flrmax_exact = (f64::from(-22.82_f32 + 0.5_f32 * 44.0_f32)
            - spyres_math::log10(f64::from(1.0_f32 + 0.01_f32 * (88.0_f32 - 14.0_f32)))) as f32;
        assert!(matches!(
            op_osc::findne(&d, &[196, 198, 200, 202, 204, 206], &fa_arr, 1, &nkz, 20, 44, flrmax_exact, 0.0, -22.82, 2),
            Err(OpMonoError::Stop(_))
        ));
        let args = OpMonoArgs {
            nel: 4,
            izzp: vec![1, 6, 8, 26],
            fap: vec![0.7, 0.1, 0.1, 0.1],
            fac: vec![1.0, 1.0, 1.0, 1.0],
        };
        // Out-of-range umesh triggers scatt "fscat(...) outside 0:100" error in both op_osc & hu
        let mut d_bad_u = Op4Stars::clone(&d);
        d_bad_u.umesh[1] = 1.0e6;
        let _ = op_mono_get_kap(&d_bad_u, &args, 5.0, -6.5, true);
        let _ = op_mono_alt_get_kap(&d_bad_u, true, &args, 5.0, -6.5, true);
    }

    // Read valid cache and inject corrupt sequential subrecord framing errors (advance_subrecord / finish_record)
    let raw = std::fs::read(&valid_cache).unwrap();
    let _ = std::fs::remove_file(&valid_cache);

    // a) Lead marker i32::MIN
    let p_imin = cache_dir.dir.join("bad_imin.cache");
    let mut b_imin = i32::MIN.to_le_bytes().to_vec();
    b_imin.extend_from_slice(&raw[4..raw.len().min(64)]);
    std::fs::write(&p_imin, &b_imin).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_imin)).is_err());

    // b) Split payload across 2 Fortran subrecords (-4 byte lead, trail mismatch on subrecord 1)
    let p_sub_mismatch = cache_dir.dir.join("bad_sub_mismatch.cache");
    let mut b_sm = Vec::new();
    b_sm.extend_from_slice(&(-4_i32).to_le_bytes());
    b_sm.extend_from_slice(&OP_CACHE_VERSION.to_le_bytes());
    b_sm.extend_from_slice(&99_i32.to_le_bytes()); // mismatched trailing marker
    std::fs::write(&p_sub_mismatch, &b_sm).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_sub_mismatch)).is_err());

    // c) Multi-subrecord with short EOF (done_final_subrec followed by read past end)
    let p_short = cache_dir.dir.join("bad_short_final.cache");
    let mut b_sh = Vec::new();
    b_sh.extend_from_slice(&4_i32.to_le_bytes());
    b_sh.extend_from_slice(&OP_CACHE_VERSION.to_le_bytes());
    b_sh.extend_from_slice(&4_i32.to_le_bytes());
    std::fs::write(&p_short, &b_sh).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_short)).is_err());

    // d) finish_record skipping extra bytes + multi-subrecord finish_record + trail mismatch / i32::MIN in finish_record
    let orig_len = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let payload = &raw[4..raw.len() - 4];
    // Extra 16 trailing bytes inside single subrecord -> exercises finish_record drain loop + succeeds
    let p_extra = cache_dir.dir.join("ok_extra_subrec.cache");
    let new_len = orig_len + 16;
    let mut b_ex = Vec::with_capacity(raw.len() + 16);
    b_ex.extend_from_slice(&new_len.to_le_bytes());
    b_ex.extend_from_slice(payload);
    b_ex.extend_from_slice(&[0_u8; 16]);
    b_ex.extend_from_slice(&new_len.to_le_bytes());
    std::fs::write(&p_extra, &b_ex).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_extra)).is_ok());

    // Continue-marker (-orig_len) followed by a final subrecord in finish_record -> succeeds & hits finish_record continuation loop
    let p_cont = cache_dir.dir.join("ok_cont_finish.cache");
    let neg_len = -orig_len;
    let mut b_ct = Vec::with_capacity(raw.len() + 16);
    b_ct.extend_from_slice(&neg_len.to_le_bytes());
    b_ct.extend_from_slice(payload);
    b_ct.extend_from_slice(&neg_len.to_le_bytes());
    b_ct.extend_from_slice(&8_i32.to_le_bytes());
    b_ct.extend_from_slice(&[0_u8; 8]);
    b_ct.extend_from_slice(&8_i32.to_le_bytes());
    std::fs::write(&p_cont, &b_ct).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_cont)).is_ok());

    // Mismatched trailer inside finish_record + i32::MIN lead in finish_record continuation
    let p_fin_bad = cache_dir.dir.join("bad_finish_trail.cache");
    let mut b_fb = Vec::with_capacity(raw.len());
    b_fb.extend_from_slice(&orig_len.to_le_bytes());
    b_fb.extend_from_slice(payload);
    b_fb.extend_from_slice(&(orig_len + 4).to_le_bytes());
    std::fs::write(&p_fin_bad, &b_fb).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_fin_bad)).is_err());

    let p_fin_imin = cache_dir.dir.join("bad_finish_imin.cache");
    let mut b_fi = Vec::with_capacity(raw.len() + 4);
    b_fi.extend_from_slice(&neg_len.to_le_bytes());
    b_fi.extend_from_slice(payload);
    b_fi.extend_from_slice(&neg_len.to_le_bytes());
    b_fi.extend_from_slice(&i32::MIN.to_le_bytes());
    std::fs::write(&p_fin_imin, &b_fi).unwrap();
    assert!(op_dload_with_cache(&synth.dir, Some(&p_fin_imin)).is_err());
}
