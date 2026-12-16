// SPDX-License-Identifier: GPL-3.0-or-later
//! Single-condition coverage tests for `spyres_kap::op_mono` public APIs and
//! error paths.

#![forbid(unsafe_code)]
#![allow(
    clippy::cast_precision_loss,
    clippy::cast_possible_truncation,
    clippy::cast_possible_wrap,
    clippy::cast_sign_loss,
    clippy::float_cmp,
    clippy::similar_names
)]

use std::error::Error;
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::OnceLock;

use spyres_kap::op_mono::cubic_interpolator::Interpolator;
use spyres_kap::op_mono::fortran_write::{
    a55, a_w, d26_16, e20_10, f20_10, i_w, int, real4,
};
use spyres_kap::op_mono::hu::{
    self, brckr, fdf1f2, fdeta, findux, fint, fintp, fmh, funs,
    get_op_mono_args, kap_get_op_mono, kap_get_op_mono_with_alt,
    op_mono_get_kap, solve, OpMonoArgs,
};
use spyres_kap::op_mono::mombarg::{
    interpolate_kappa, maxval_masked, minloc, mixture_fk, mombarg_state,
    select_stencil, MombargKap, StencilFailure, StencilRule, NZM,
};
use spyres_kap::op_mono::mombarg_grad::mombarg_grad_state;
use spyres_kap::op_mono::op4stars::{
    imesh, loaded_op4stars, op_dload, op_dload_with_cache, Op4Stars, IPE, KZ,
    OP_CACHE_VERSION,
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

fn build_synthetic_op_dir(ntot: usize) -> TempDirGuard {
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
        std::fs::write(guard.dir.join(format!("m{z:02}.index")), idx_txt)
            .unwrap();

        let mut mesh_items =
            vec![RecItem::R(0.001), RecItem::I(ntot as i32)];
        mesh_items.extend(mesh.iter().map(|&u| RecItem::R(u)));
        std::fs::write(
            guard.dir.join(format!("m{z:02}.mesh")),
            encode_fortran(&[words(&mesh_items)]),
        )
        .unwrap();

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
                ion.extend(
                    (-1..=ne2)
                        .map(|ne| RecItem::R(0.2 + 0.1 * (ne + 2) as f32)),
                );
                recs.push(words(&ion));
                let scale = 1.0
                    + 0.02 * ((it - 140) as f32)
                    + 0.05 * ((jn - 14) as f32);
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
                let mut arecs =
                    vec![words(&[RecItem::I(0), RecItem::I(0), RecItem::I(0)])];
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

fn shared_synthetic_op4stars() -> &'static Op4Stars {
    static OP4: OnceLock<Op4Stars> = OnceLock::new();
    OP4.get_or_init(|| {
        let synth = build_synthetic_op_dir(60);
        op_dload(&synth.dir).unwrap()
    })
}

fn shared_valid_op_cache_bytes() -> &'static [u8] {
    static CACHE_BYTES: OnceLock<Vec<u8>> = OnceLock::new();
    CACHE_BYTES
        .get_or_init(|| {
            let synth = build_synthetic_op_dir(60);
            let dir = TempDirGuard::new("spyres_op_cache_seed");
            let p = dir.dir.join("seed.cache");
            let _ = op_dload_with_cache(&synth.dir, Some(&p)).unwrap();
            std::fs::read(&p).unwrap()
        })
        .as_slice()
}

fn default_op_mono_args() -> OpMonoArgs {
    OpMonoArgs {
        nel: 4,
        izzp: vec![1, 6, 8, 26],
        fap: vec![0.7, 0.1, 0.1, 0.1],
        fac: vec![1.0, 1.0, 1.0, 1.0],
    }
}

fn build_solved_quadratic_interpolator() -> Interpolator {
    let mut interp = Interpolator::default();
    for ii in 0..4 {
        for jj in 0..4 {
            let t = 4.0 + 0.1 * f64::from(ii);
            let r = -6.0 + 0.2 * f64::from(jj);
            let f = 1.0 + 0.5 * t - 0.25 * r + 0.1 * t * t;
            interp.add_point(t, r, f).unwrap();
        }
    }
    interp.solve_matrix().unwrap();
    interp
}

fn build_6x6_osc_grid() -> [[f32; 6]; 6] {
    let mut f6x6 = [[0.0_f32; 6]; 6];
    for (i, row) in f6x6.iter_mut().enumerate() {
        for (j, cell) in row.iter_mut().enumerate() {
            *cell = 1.0
                + 0.5 * (i as f32)
                + 0.3 * (j as f32)
                + 0.02 * ((i * j) as f32);
        }
    }
    f6x6
}

fn build_mombarg_lattice() -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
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
    (ite, jne, log_t, log_rho)
}

fn remove_lattice_point(
    ite: &[i32],
    jne: &[i32],
    log_t: &[f64],
    log_rho: &[f64],
    it_rm: i32,
    jn_rm: i32,
) -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
    let mut a = Vec::new();
    let mut b = Vec::new();
    let mut c = Vec::new();
    let mut d = Vec::new();
    for ((&i, &j), (&t, &r)) in
        ite.iter().zip(jne).zip(log_t.iter().zip(log_rho))
    {
        if !(i == it_rm && j == jn_rm) {
            a.push(i);
            b.push(j);
            c.push(t);
            d.push(r);
        }
    }
    (a, b, c, d)
}

fn build_difficult_lattice(
    it0: i32,
    jn0: i32,
    ii_m: i32,
    jj_m: i32,
    skip_corner: bool,
) -> (Vec<i32>, Vec<i32>, Vec<f64>, Vec<f64>) {
    let mut it_d = if skip_corner { vec![] } else { vec![it0] };
    let mut jn_d = if skip_corner { vec![] } else { vec![jn0] };
    for jj in 1..=4_i32 {
        for ii in 1..=4_i32 {
            if skip_corner && ii == 1 && jj == 1 {
                continue;
            }
            let it_w = it0 + (ii - ii_m) * 4;
            let jn_w = jn0 + (jj - jj_m - 1) * 2;
            if skip_corner || !(it_w == it0 && jn_w == jn0) {
                it_d.push(it_w);
                jn_d.push(jn_w);
            }
        }
    }
    let lt_d = it_d.iter().map(|&v| 0.025 * f64::from(v)).collect();
    let lr_d = jn_d.iter().map(|&v| -20.0 + 0.25 * f64::from(v)).collect();
    (it_d, jn_d, lt_d, lr_d)
}

// ---------------------------------------------------------------------------
// fortran_write & OpMonoError
// ---------------------------------------------------------------------------

#[test]
fn real4_with_nan_formats_nan() {
    assert!(real4(f32::NAN).contains("NaN"));
}

#[test]
fn real4_with_pos_infinity_formats_infinity() {
    assert!(real4(f32::INFINITY).contains("Infinity"));
}

#[test]
fn real4_with_neg_infinity_formats_neg_infinity() {
    assert!(real4(f32::NEG_INFINITY).contains("-Infinity"));
}

#[test]
fn real4_with_zero_formats_fixed_zero() {
    assert!(real4(0.0).contains("0.00000000"));
}

#[test]
fn real4_with_small_negative_formats_negative_exponent() {
    assert!(real4(-1.25e-12).contains("E-"));
}

#[test]
fn real4_with_large_positive_formats_positive_exponent() {
    assert!(real4(1.25e12).contains("E+"));
}

#[test]
fn int_with_negative_integer_formats_right_aligned() {
    assert_eq!(int(-42).trim(), "-42");
}

#[test]
fn d26_16_with_nan_formats_nan() {
    assert!(d26_16(f64::NAN).contains("NaN"));
}

#[test]
fn d26_16_with_pos_infinity_formats_infinity() {
    assert!(d26_16(f64::INFINITY).contains("Infinity"));
}

#[test]
fn d26_16_with_neg_infinity_formats_neg_infinity() {
    assert!(d26_16(f64::NEG_INFINITY).contains("-Infinity"));
}

#[test]
fn d26_16_with_zero_formats_d_plus_zero() {
    assert!(d26_16(0.0).contains("D+00"));
}

#[test]
fn d26_16_with_large_three_digit_exponent_formats_plus_120() {
    assert!(d26_16(1.5e120).contains("+120"));
}

#[test]
fn d26_16_with_small_three_digit_exponent_formats_minus_120() {
    assert!(d26_16(-1.5e-120).contains("-120"));
}

#[test]
fn a55_pads_short_string_to_width_55() {
    assert_eq!(a55("hi").len(), 55);
}

#[test]
fn a_w_truncates_long_string_to_width() {
    assert_eq!(a_w("abcdef", 3), "abc");
}

#[test]
fn a_w_left_pads_short_string_to_width() {
    assert_eq!(a_w("ab", 5), "   ab");
}

#[test]
fn i_w_with_overflowing_value_returns_asterisks() {
    assert_eq!(i_w(12345, 3), "***");
}

#[test]
fn i_w_with_fitting_negative_formats_right_aligned() {
    assert_eq!(i_w(-7, 4), "  -7");
}

#[test]
fn e20_10_with_nan_formats_nan() {
    assert!(e20_10(f64::NAN).contains("NaN"));
}

#[test]
fn e20_10_with_zero_formats_e_plus_zero() {
    assert!(e20_10(0.0).contains("0.0000000000E+00"));
}

#[test]
fn e20_10_with_large_three_digit_exponent_formats_plus_111() {
    assert!(e20_10(-3.14e110).contains("+111"));
}

#[test]
fn e20_10_with_fractional_value_formats_e_minus_02() {
    assert!(e20_10(3.14e-3).contains("E-02"));
}

#[test]
fn f20_10_with_infinity_formats_infinity() {
    assert!(f20_10(f64::INFINITY).contains("Infinity"));
}

#[test]
fn f20_10_with_negative_zero_formats_zero_without_sign() {
    assert!(f20_10(-0.0).trim().starts_with("0."));
}

#[test]
fn f20_10_with_overflow_returns_asterisks() {
    assert_eq!(f20_10(1.0e20), "*".repeat(20));
}

#[test]
fn op_mono_error_ierr_display_and_source_return_nonempty_and_none() {
    let err = OpMonoError::Ierr(101, "density".into());
    assert_ne!(err.to_string(), "");
    assert!(err.source().is_none());
}

#[test]
fn op_mono_error_unset_display_and_source_return_nonempty_and_none() {
    let err = OpMonoError::Unset("unset".into());
    assert_ne!(err.to_string(), "");
    assert!(err.source().is_none());
}

#[test]
fn op_mono_error_stop_display_and_source_return_nonempty_and_none() {
    let err = OpMonoError::Stop("stop".into());
    assert_ne!(err.to_string(), "");
    assert!(err.source().is_none());
}

// ---------------------------------------------------------------------------
// cubic_interpolator::Interpolator
// ---------------------------------------------------------------------------

#[test]
fn interpolator_evaluate_before_solve_returns_error() {
    let mut interp = Interpolator::default();
    assert!(interp.evaluate(4.0, -5.0).is_err());
}

#[test]
fn interpolator_add_point_beyond_16_points_returns_unset_error() {
    let mut interp = build_solved_quadratic_interpolator();
    assert!(matches!(
        interp.add_point(1.0, 1.0, 1.0),
        Err(OpMonoError::Unset(_))
    ));
}

#[test]
fn interpolator_solve_and_evaluate_quadratic_reproduces_exact_value() {
    let mut interp = build_solved_quadratic_interpolator();
    let val = interp.evaluate(4.15, -5.7).unwrap();
    let expect = 1.0 + 0.5 * 4.15 - 0.25 * (-5.7) + 0.1 * 4.15 * 4.15;
    assert!((val - expect).abs() < 1e-10);
}

#[test]
fn interpolator_evaluate_deriv_respecting_t_matches_exact_closed_form() {
    let mut interp = build_solved_quadratic_interpolator();
    let df_dt = interp.evaluate_deriv(4.15, -5.7, true, false).unwrap();
    assert!((df_dt - (0.5 + 0.2 * 4.15)).abs() < 1e-10);
}

#[test]
fn interpolator_evaluate_deriv_respecting_r_matches_exact_closed_form() {
    let mut interp = build_solved_quadratic_interpolator();
    let df_dr = interp.evaluate_deriv(4.15, -5.7, false, true).unwrap();
    assert!((df_dr - (-0.25)).abs() < 1e-10);
}

#[test]
fn interpolator_evaluate_deriv_with_both_flags_true_returns_stop_error() {
    let mut interp = build_solved_quadratic_interpolator();
    assert!(matches!(
        interp.evaluate_deriv(4.15, -5.7, true, true),
        Err(OpMonoError::Stop(_))
    ));
}

#[test]
fn interpolator_evaluate_deriv_with_both_flags_false_returns_stop_error() {
    let mut interp = build_solved_quadratic_interpolator();
    assert!(matches!(
        interp.evaluate_deriv(4.15, -5.7, false, false),
        Err(OpMonoError::Stop(_))
    ));
}

#[test]
fn interpolator_solve_matrix_on_singular_points_returns_stop_error() {
    let mut sing = Interpolator::new();
    for _ in 0..16 {
        sing.add_point(1.0, 1.0, 2.0).unwrap();
    }
    assert!(matches!(sing.solve_matrix(), Err(OpMonoError::Stop(_))));
}

// ---------------------------------------------------------------------------
// hu & op_osc mathematical helpers
// ---------------------------------------------------------------------------

#[test]
fn hu_funs_with_very_small_arg_returns_finite() {
    assert!(funs(0.0005_f32).is_finite());
}

#[test]
fn hu_funs_with_small_arg_returns_finite() {
    assert!(funs(0.005_f32).is_finite());
}

#[test]
fn hu_funs_with_moderate_arg_returns_finite() {
    assert!(funs(0.5_f32).is_finite());
}

#[test]
fn hu_fmh_with_small_arg_returns_finite() {
    assert!(fmh(0.5_f32).is_finite());
}

#[test]
fn hu_fmh_with_intermediate_arg_returns_finite() {
    assert!(fmh(10.0_f32).is_finite());
}

#[test]
fn hu_fmh_with_large_arg_returns_finite() {
    assert!(fmh(100.0_f32).is_finite());
}

#[test]
fn hu_fdeta_with_eta_0_5_returns_ok() {
    assert!(fdeta(0.5_f32).is_ok());
}

#[test]
fn hu_fdeta_with_eta_2_0_returns_ok() {
    assert!(fdeta(2.0_f32).is_ok());
}

#[test]
fn hu_fdeta_with_eta_5_0_returns_ok() {
    assert!(fdeta(5.0_f32).is_ok());
}

#[test]
fn hu_fdeta_with_eta_15_0_returns_ok() {
    assert!(fdeta(15.0_f32).is_ok());
}

#[test]
fn hu_fdeta_with_asymptotic_large_eta_returns_ok() {
    assert!(fdeta(1.0e8_f32).is_ok());
}

#[test]
fn hu_fdeta_with_negative_arg_returns_error() {
    assert!(fdeta(-1.0).is_err());
}

#[test]
fn hu_fdeta_with_nan_arg_returns_error() {
    assert!(fdeta(f32::NAN).is_err());
}

#[test]
fn hu_fdf1f2_for_small_eta_returns_finite_pair() {
    let (a, b) = fdf1f2(0.5_f32);
    assert!(a.is_finite() && b.is_finite());
}

#[test]
fn hu_fdf1f2_for_large_eta_returns_finite_pair() {
    let (a, b) = fdf1f2(5.0_f32);
    assert!(a.is_finite() && b.is_finite());
}

#[test]
fn hu_brckr_with_valid_tables_returns_ok() {
    assert!(brckr(1.0e5, 1.0e18, &[1.0; 28], &[0.5; 101]).is_ok());
}

#[test]
fn hu_solve_with_monotonic_u4_returns_some() {
    let u4 = [1.0_f32, 2.0, 4.0, 8.0];
    assert!(solve(&u4, 3.0).is_some());
}

#[test]
fn hu_solve_with_constant_u4_returns_none() {
    assert!(solve(&[1.0_f32, 1.0, 1.0, 1.0], 2.0).is_none());
}

#[test]
fn hu_findux_returns_finite_value() {
    assert!(findux(&[[1.0_f32; 4]; 4], 0.0, 0.0).is_finite());
}

#[test]
fn hu_fint_returns_finite_value() {
    assert!(fint(&[1.0_f32, 2.0, 4.0, 8.0], 0.25).is_finite());
}

#[test]
fn hu_fintp_returns_finite_value() {
    assert!(fintp(&[1.0_f32, 2.0, 4.0, 8.0], 0.25).is_finite());
}

#[test]
fn hu_xindex_with_oob_log_t_returns_none() {
    assert!(hu::xindex(2.0).is_none());
}

#[test]
fn hu_xindex_with_in_range_log_t_returns_some() {
    assert!(hu::xindex(5.0).is_some());
}

#[test]
fn hu_jrange_with_valid_indices_returns_ok() {
    assert!(hu::jrange(&[70, 72, 74, 76]).is_ok());
}

#[test]
fn hu_yindex_returns_four_indices_and_finite_eta() {
    let (jh4, eta4) = hu::yindex(25, 45, 7.0);
    assert_eq!(jh4.len(), 4);
    assert!(eta4.is_finite());
}

#[test]
fn op_osc_xindex_with_oob_log_t_returns_none() {
    assert!(osc_xindex(2.0, 2).is_none());
}

#[test]
fn op_osc_xindex_with_in_range_log_t_returns_six_indices() {
    let (ilab6, xi6, _) = osc_xindex(5.0, 2).unwrap();
    assert_eq!(ilab6.len(), 6);
    assert!(xi6.is_finite());
}

#[test]
fn op_osc_jrange_with_valid_indices_returns_ok() {
    let (_, _, ih6) = osc_xindex(5.0, 2).unwrap();
    assert!(osc_jrange(&ih6, 2).is_ok());
}

#[test]
fn op_osc_yindex_returns_six_indices_and_finite_eta() {
    let (jh6, eta6) = osc_yindex(25, 45, 7.0, 2);
    assert_eq!(jh6.len(), 6);
    assert!(eta6.is_finite());
}

#[test]
fn op_osc_fint_returns_finite_value() {
    assert!(op_osc::fint(&[1.0_f32, 2.0, 4.0, 8.0], 0.5).is_finite());
}

#[test]
fn op_osc_fintp_returns_finite_value() {
    assert!(op_osc::fintp(&[1.0_f32, 2.0, 4.0, 8.0], 0.5).is_finite());
}

#[test]
fn op_osc_findux_returns_finite_value() {
    assert!(op_osc::findux(&[[1.0_f32; 4]; 4], 0.1, 0.1).is_finite());
}

#[test]
fn op_osc_deriv3_with_monotonic_triple_returns_ok() {
    assert!(deriv3([1.0, 2.0, 3.1], [0.0, 1.0, 2.0]).is_ok());
}

#[test]
fn op_osc_deriv3_with_steep_jump_clamps_slope_and_returns_ok() {
    assert!(deriv3([1.0, 1.01, 10.0], [0.0, 1.0, 2.0]).is_ok());
}

#[test]
fn op_osc_deriv3_with_nonmonotonic_triple_returns_ok() {
    assert!(deriv3([1.0, -2.0, 3.0], [0.0, 1.0, 2.0]).is_ok());
}

#[test]
fn op_osc_p1_returns_finite_value() {
    assert!(p1(2.5, 2.0, 3.0).is_finite());
}

#[test]
fn op_osc_p2_returns_finite_value() {
    assert!(p2(2.5, 2.0, 3.0).is_finite());
}

#[test]
fn op_osc_px1_returns_finite_value() {
    assert!(px1(2.5, 2.0, 3.0).is_finite());
}

#[test]
fn op_osc_px2_returns_finite_value() {
    assert!(px2(2.5, 2.0, 3.0).is_finite());
}

#[test]
fn op_osc_interp3_returns_finite_value() {
    let v = osc_interp3([[1.0; 2]; 2], [[0.1; 2]; 2], [[0.2; 2]; 2], 0.0, 0.0);
    assert!(v.is_finite());
}

#[test]
fn op_osc_get_with_n_1_zeroes_first_entry() {
    let mut f = [2.5_f32; 6];
    assert!(osc_get(&mut f, 1).is_ok());
    assert_eq!(f[0], 0.0);
}

#[test]
fn op_osc_get_with_n_2_computes_forward_difference() {
    let mut f = [1.0_f32, 3.5, 0.0, 0.0, 0.0, 0.0];
    assert!(osc_get(&mut f, 2).is_ok());
    assert_eq!(f[0], 2.5);
}

#[test]
fn op_osc_get_with_n_3_succeeds() {
    let mut f = [1.0_f32, 2.0, 4.0, 0.0, 0.0, 0.0];
    assert!(osc_get(&mut f, 3).is_ok());
}

#[test]
fn op_osc_get_with_n_4_succeeds() {
    let mut f = [1.0_f32, 2.0, 4.0, 8.0, 1.0, 1.0];
    assert!(osc_get(&mut f, 4).is_ok());
}

#[test]
fn op_osc_get_with_zero_n_returns_error() {
    let mut f = [1.0_f32; 6];
    assert!(osc_get(&mut f, 0).is_err());
}

#[test]
fn op_osc_get_with_n_above_6_returns_error() {
    let mut f = [1.0_f32; 6];
    assert!(osc_get(&mut f, 7).is_err());
}

#[test]
fn op_osc_deriv_and_interp2_at_center_return_ok() {
    let f6x6 = build_6x6_osc_grid();
    let (fx, fy, fxy) = osc_deriv(&f6x6);
    assert!(osc_interp2(&f6x6, &fx, &fy, &fxy, 0.0, 0.0).is_ok());
}

#[test]
fn op_osc_interp2_with_oob_x_returns_error() {
    let f6x6 = build_6x6_osc_grid();
    let (fx, fy, fxy) = osc_deriv(&f6x6);
    assert!(osc_interp2(&f6x6, &fx, &fy, &fxy, 100.0, 0.0).is_err());
}

#[test]
fn op_osc_interp2_with_oob_y_returns_error() {
    let f6x6 = build_6x6_osc_grid();
    let (fx, fy, fxy) = osc_deriv(&f6x6);
    assert!(osc_interp2(&f6x6, &fx, &fy, &fxy, 0.0, 100.0).is_err());
}

#[test]
fn op_osc_interp_on_6x6_grid_returns_ok() {
    let f6x6 = build_6x6_osc_grid();
    assert!(osc_interp(&f6x6, 0.0, 0.0, 2, 0.1, 0.2).is_ok());
}

#[test]
fn op_osc_abund_with_h_he_mixture_returns_ok() {
    let mut izz = [0_i32; IPE];
    izz[0] = 1;
    izz[1] = 2;
    let mut fa = [0.0_f32; IPE];
    fa[0] = 0.7;
    fa[1] = 0.3;
    assert!(osc_abund(2, &izz, &fa).is_ok());
}

#[test]
fn get_op_mono_args_with_matching_lengths_returns_ok() {
    assert!(
        get_op_mono_args(&[0.7, 0.3], 1e-6, &[1, 2], &[1, 4], &[1.0, 1.0])
            .is_ok()
    );
}

#[test]
fn get_op_mono_args_with_mismatched_z_length_returns_error() {
    assert!(
        get_op_mono_args(&[0.7, 0.3], 1e-6, &[1], &[1, 4], &[1.0, 1.0]).is_err()
    );
}

// ---------------------------------------------------------------------------
// mombarg
// ---------------------------------------------------------------------------

#[test]
fn mixture_fk_with_h_he_fe_normalizes_to_unit_sum() {
    let fk =
        mixture_fk([("h1", 1.0, 0.7), ("he4", 4.0, 0.28), ("fe56", 56.0, 0.02)]);
    assert!((fk.iter().sum::<f64>() - 1.0).abs() < 1e-12);
}

#[test]
fn maxval_masked_ignores_false_mask_and_nan() {
    assert_eq!(
        maxval_masked(&[1.0, f64::NAN, 3.0], &[true, true, false]),
        1.0
    );
}

#[test]
fn minloc_returns_zero_based_index_of_minimum() {
    assert_eq!(minloc(&[4.0, 2.0, 5.0]), 1);
}

#[test]
fn mombarg_kap_new_initializes_zero_fk_and_none_grid() {
    let mb = MombargKap::new();
    assert_eq!(mb.fk_pcg(), [0.0; 17]);
    assert!(mb.lkap_ross_pcg().is_none());
}

#[test]
fn mombarg_kap_cell_with_zero_index_returns_error() {
    assert!(MombargKap::new().cell(0).is_err());
}

#[test]
fn mombarg_kap_cell_with_oob_high_index_returns_error() {
    assert!(MombargKap::new().cell(NZM + 1).is_err());
}

#[test]
fn mombarg_state_and_grad_state_return_valid_locks() {
    let _ = mombarg_state();
    let _ = mombarg_grad_state();
}

#[test]
fn load_master_grid_with_missing_path_returns_error() {
    let missing =
        std::env::temp_dir().join("spyres_nonexistent_master_grid_xyz.data");
    assert!(spyres_kap::op_mono::master_grid::load_master_grid(&missing).is_err());
}

fn verify_select_stencil_quadrant(dt: f64, dr: f64) {
    let (ite, jne, log_t, log_rho) = build_mombarg_lattice();
    let st = select_stencil(
        StencilRule::Compute,
        1,
        &ite,
        &jne,
        &log_t,
        &log_rho,
        0.025 * 226.0 + dt,
        -20.0 + 0.25 * 88.0 + dr,
    )
    .unwrap();
    assert_eq!(st.tries, 1);
}

#[test]
fn select_stencil_upper_right_quadrant_succeeds_in_one_try() {
    verify_select_stencil_quadrant(0.01, 0.05);
}

#[test]
fn select_stencil_lower_right_quadrant_succeeds_in_one_try() {
    verify_select_stencil_quadrant(0.01, -0.05);
}

#[test]
fn select_stencil_upper_left_quadrant_succeeds_in_one_try() {
    verify_select_stencil_quadrant(-0.01, 0.05);
}

#[test]
fn select_stencil_lower_left_quadrant_succeeds_in_one_try() {
    verify_select_stencil_quadrant(-0.01, -0.05);
}

fn verify_select_stencil_exact_log_t_tie_unset(rule: StencilRule) {
    let (ite, jne, log_t, log_rho) = build_mombarg_lattice();
    assert!(matches!(
        select_stencil(
            rule,
            1,
            &ite,
            &jne,
            &log_t,
            &log_rho,
            0.025 * 226.0,
            -20.0 + 0.25 * 88.0 - 0.05,
        ),
        Err(StencilFailure::Unset(_))
    ));
}

#[test]
fn select_stencil_compute_with_exact_log_t_tie_returns_unset() {
    verify_select_stencil_exact_log_t_tie_unset(StencilRule::Compute);
}

#[test]
fn select_stencil_fast_with_exact_log_t_tie_returns_unset() {
    verify_select_stencil_exact_log_t_tie_unset(StencilRule::Fast);
}

#[test]
fn select_stencil_compute_grad_with_exact_log_t_tie_returns_unset() {
    verify_select_stencil_exact_log_t_tie_unset(StencilRule::ComputeGrad);
}

#[test]
fn select_stencil_fast_grad_with_exact_log_t_tie_returns_unset() {
    verify_select_stencil_exact_log_t_tie_unset(StencilRule::FastGrad);
}

fn verify_select_stencil_missing_corner(it_rm: i32, jn_rm: i32, tc: f64, rc: f64) {
    let (ite, jne, log_t, log_rho) = build_mombarg_lattice();
    let (ir, jr, tr, rr) =
        remove_lattice_point(&ite, &jne, &log_t, &log_rho, it_rm, jn_rm);
    let st =
        select_stencil(StencilRule::Compute, 2, &ir, &jr, &tr, &rr, tc, rc)
            .unwrap();
    assert!(st.tries >= 1);
}

#[test]
fn select_stencil_with_missing_lower_left_corner_retries_successfully() {
    verify_select_stencil_missing_corner(
        216,
        80,
        0.025 * 218.0 + 0.005,
        -20.0 + 0.25 * 82.0 + 0.01,
    );
}

#[test]
fn select_stencil_with_missing_upper_right_corner_retries_successfully() {
    verify_select_stencil_missing_corner(
        240,
        96,
        0.025 * 238.0 - 0.005,
        -20.0 + 0.25 * 94.0 - 0.01,
    );
}

#[test]
fn select_stencil_with_missing_upper_left_corner_retries_successfully() {
    verify_select_stencil_missing_corner(
        216,
        96,
        0.025 * 218.0 + 0.005,
        -20.0 + 0.25 * 94.0 - 0.01,
    );
}

#[test]
fn select_stencil_with_missing_lower_right_corner_retries_successfully() {
    verify_select_stencil_missing_corner(
        240,
        80,
        0.025 * 238.0 - 0.005,
        -20.0 + 0.25 * 82.0 + 0.01,
    );
}

fn verify_select_stencil_fast_difficult(
    it0: i32,
    jn0: i32,
    ii_m: i32,
    jj_m: i32,
    dt: f64,
    dr: f64,
) {
    let (it_d, jn_d, lt_d, lr_d) =
        build_difficult_lattice(it0, jn0, ii_m, jj_m, false);
    let st = select_stencil(
        StencilRule::Fast,
        1,
        &it_d,
        &jn_d,
        &lt_d,
        &lr_d,
        0.025 * f64::from(it0) + dt,
        -20.0 + 0.25 * f64::from(jn0) + dr,
    )
    .unwrap();
    assert!(st.difficult_point);
}

#[test]
fn select_stencil_fast_difficult_lower_right_flags_difficult_point() {
    verify_select_stencil_fast_difficult(226, 90, 2, 3, 0.005, -0.02);
}

#[test]
fn select_stencil_fast_difficult_upper_right_flags_difficult_point() {
    verify_select_stencil_fast_difficult(226, 88, 2, 2, 0.005, 0.02);
}

#[test]
fn select_stencil_fast_difficult_upper_left_flags_difficult_point() {
    verify_select_stencil_fast_difficult(230, 88, 3, 2, -0.005, 0.02);
}

#[test]
fn select_stencil_fast_difficult_lower_left_flags_difficult_point() {
    verify_select_stencil_fast_difficult(230, 90, 3, 3, -0.005, -0.02);
}

#[test]
fn select_stencil_fast_grad_with_missing_wide_corner_returns_unset() {
    let (it_u, jn_u, lt_u, lr_u) = build_difficult_lattice(226, 90, 2, 3, true);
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
}

fn verify_select_stencil_single_point_cannot_find(rule: StencilRule) {
    assert!(matches!(
        select_stencil(rule, 1, &[200], &[40], &[5.0], &[-5.0], 5.01, -4.99),
        Err(StencilFailure::CannotFindPoints(_))
    ));
}

#[test]
fn select_stencil_compute_on_single_point_grid_returns_cannot_find_points() {
    verify_select_stencil_single_point_cannot_find(StencilRule::Compute);
}

#[test]
fn select_stencil_compute_grad_on_single_point_grid_returns_cannot_find_points() {
    verify_select_stencil_single_point_cannot_find(StencilRule::ComputeGrad);
}

#[test]
fn select_stencil_fast_on_single_point_grid_returns_cannot_find_points() {
    verify_select_stencil_single_point_cannot_find(StencilRule::Fast);
}

#[test]
fn select_stencil_fast_grad_on_single_point_grid_returns_cannot_find_points() {
    verify_select_stencil_single_point_cannot_find(StencilRule::FastGrad);
}

#[test]
fn interpolate_kappa_on_linear_4x4_grid_returns_finite_value() {
    let (ite, jne, log_t, log_rho) = build_mombarg_lattice();
    let st = select_stencil(
        StencilRule::Compute,
        1,
        &ite,
        &jne,
        &log_t,
        &log_rho,
        0.025 * 226.0 + 0.01,
        -20.0 + 0.25 * 88.0 + 0.05,
    )
    .unwrap();
    let mut lkap = [[0.0; 4]; 4];
    for ii in 0..4 {
        for jj in 0..4 {
            lkap[ii][jj] =
                -1.0 + 0.2 * st.log_t[ii][jj] - 0.1 * st.log_rho[ii][jj];
        }
    }
    let ck = interpolate_kappa(
        0.025 * 226.0 + 0.01,
        -20.0 + 0.25 * 88.0 + 0.05,
        &st.log_t,
        &st.log_rho,
        &lkap,
    )
    .unwrap();
    assert!(ck.lkap_ross_cell.is_finite());
}

#[test]
fn interpolate_kappa_on_degenerate_constant_grid_returns_error() {
    assert!(interpolate_kappa(
        1.0,
        1.0,
        &[[1.0; 4]; 4],
        &[[1.0; 4]; 4],
        &[[1.0; 4]; 4]
    )
    .is_err());
}

// ---------------------------------------------------------------------------
// op4stars, hu, op_osc, radacc, and cache framing
// ---------------------------------------------------------------------------

#[test]
fn op_dload_with_missing_dir_returns_ierr_minus_one() {
    let missing_dir = TempDirGuard::new("spyres_op_missing");
    assert!(matches!(
        op_dload(&missing_dir.dir),
        Err(OpMonoError::Ierr(-1, _))
    ));
}

#[test]
fn imesh_with_four_point_umesh_succeeds() {
    let dir = TempDirGuard::new("spyres_op_imesh");
    let mut tiny = Op4Stars::with_table_sizes(&dir.dir, 16, 16);
    tiny.ntotv = 4;
    tiny.umesh[..4].copy_from_slice(&[0.1, 0.5, 1.0, 5.0]);
    assert!(imesh(&mut tiny).is_ok());
}

#[test]
fn op_dload_with_cache_wrong_version_returns_stop_error() {
    let dir = TempDirGuard::new("spyres_op_bad_ver");
    let bad_cache = dir.dir.join("op_bad.cache");
    let mut payload = OP_CACHE_VERSION.wrapping_add(9).to_le_bytes().to_vec();
    payload.extend_from_slice(&0_i32.to_le_bytes());
    std::fs::write(&bad_cache, encode_fortran(&[payload])).unwrap();
    assert!(matches!(
        op_dload_with_cache(&dir.dir, Some(&bad_cache)),
        Err(OpMonoError::Stop(_))
    ));
}

#[test]
fn op_dload_with_cache_writes_then_reloads_valid_cache() {
    let synth = build_synthetic_op_dir(60);
    let cache_dir = TempDirGuard::new("spyres_op_cache_rt");
    let cache_path = cache_dir.dir.join("op_valid.cache");
    let d1 = op_dload_with_cache(&synth.dir, Some(&cache_path)).unwrap();
    assert_eq!(d1.ntotv, 60);
    assert!(cache_path.exists());
    drop(d1);
    let d2 = op_dload_with_cache(&synth.dir, Some(&cache_path)).unwrap();
    assert_eq!(d2.ntotv, 60);
}

#[test]
fn loaded_op4stars_returns_global_state_lock() {
    let _ = loaded_op4stars();
}

#[test]
fn op_mono_get_kap_without_screening_returns_finite_opacity() {
    let d = shared_synthetic_op4stars();
    let r =
        op_mono_get_kap(d, &default_op_mono_args(), 5.0, -6.5, false).unwrap();
    assert!(r.g1.is_finite());
}

#[test]
fn op_mono_get_kap_with_screening_returns_finite_opacity() {
    let d = shared_synthetic_op4stars();
    let r =
        op_mono_get_kap(d, &default_op_mono_args(), 5.0, -6.5, true).unwrap();
    assert!(r.g1.is_finite());
}

#[test]
fn kap_get_op_mono_with_conduction_returns_ierr_zero() {
    let d = shared_synthetic_op4stars();
    let hk = kap_get_op_mono(
        d,
        &KapConfig::default(),
        1.2,
        -6.5,
        5.0,
        &default_op_mono_args(),
        true,
    )
    .unwrap();
    assert_eq!(hk.ierr, 0);
}

#[test]
fn kap_get_op_mono_without_conduction_returns_ierr_zero() {
    let d = shared_synthetic_op4stars();
    let cfg = KapConfig {
        include_electron_conduction: false,
        ..KapConfig::default()
    };
    let hk =
        kap_get_op_mono(d, &cfg, 1.2, -6.5, 5.0, &default_op_mono_args(), false)
            .unwrap();
    assert_eq!(hk.ierr, 0);
}

#[test]
fn kap_get_op_mono_with_alt_enabled_returns_ierr_zero() {
    let d = shared_synthetic_op4stars();
    let hk = kap_get_op_mono_with_alt(
        d,
        &KapConfig::default(),
        1.2,
        -6.5,
        5.0,
        true,
        &default_op_mono_args(),
        true,
    )
    .unwrap();
    assert_eq!(hk.ierr, 0);
}

#[test]
fn kap_get_op_mono_with_nan_zbar_clamps_zlog_and_returns_ierr_zero() {
    let d = shared_synthetic_op4stars();
    let hk = kap_get_op_mono(
        d,
        &KapConfig::default(),
        f64::NAN,
        -6.5,
        5.0,
        &default_op_mono_args(),
        true,
    )
    .unwrap();
    assert_eq!(hk.ierr, 0);
    assert!(hk.kap.is_finite());
}

#[test]
fn op_mono_alt_get_kap_without_screening_returns_finite_opacity() {
    let d = shared_synthetic_op4stars();
    let r =
        op_mono_alt_get_kap(d, true, &default_op_mono_args(), 5.0, -6.5, false)
            .unwrap();
    assert!(r.g1.is_finite());
}

#[test]
fn op_mono_alt_get_kap_with_screening_returns_finite_opacity() {
    let d = shared_synthetic_op4stars();
    let r =
        op_mono_alt_get_kap(d, true, &default_op_mono_args(), 5.0, -6.5, true)
            .unwrap();
    assert!(r.g1.is_finite());
}

#[test]
fn op_mono_alt_get_kap_when_disabled_returns_ierr_minus_one() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_alt_get_kap(d, false, &default_op_mono_args(), 5.0, -6.5, true),
        Err(OpMonoError::Ierr(-1, _))
    ));
}

#[test]
fn op_mono_get_radacc_without_screening_returns_three_elements() {
    let d = shared_synthetic_op4stars();
    let rad = op_mono_get_radacc(
        d,
        &[6, 8, 26],
        &default_op_mono_args(),
        1.0e10,
        5.0,
        -6.5,
        false,
    )
    .unwrap();
    assert_eq!(rad.grl1.len(), 3);
}

#[test]
fn op_mono_get_radacc_with_screening_returns_finite_g1() {
    let d = shared_synthetic_op4stars();
    let rad = op_mono_get_radacc(
        d,
        &[6, 8, 26],
        &default_op_mono_args(),
        1.0e10,
        5.0,
        -6.5,
        true,
    )
    .unwrap();
    assert!(rad.g1.is_finite());
}

#[test]
fn op_mono_get_kap_with_zero_nel_returns_ierr_1() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 0,
        izzp: vec![],
        fap: vec![],
        fac: vec![],
    };
    assert!(matches!(
        op_mono_get_kap(d, &bad, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(1, _))
    ));
}

#[test]
fn op_mono_get_kap_with_unsupported_z_returns_ierr_8() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 1,
        izzp: vec![3],
        fap: vec![1.0],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_get_kap(d, &bad, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(8, _))
    ));
}

#[test]
fn op_mono_get_kap_with_negative_fap_returns_ierr_7() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 1,
        izzp: vec![1],
        fap: vec![-0.1],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_get_kap(d, &bad, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(7, _))
    ));
}

#[test]
fn op_mono_get_kap_with_oob_log_t_returns_ierr_102() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_get_kap(d, &default_op_mono_args(), 2.0, -6.5, false),
        Err(OpMonoError::Ierr(102, _))
    ));
}

#[test]
fn op_mono_get_kap_with_oob_log_rho_returns_ierr_101() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_get_kap(d, &default_op_mono_args(), 5.0, 5.0, false),
        Err(OpMonoError::Ierr(101, _))
    ));
}

#[test]
fn op_mono_alt_get_kap_with_zero_nel_returns_ierr_1() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 0,
        izzp: vec![],
        fap: vec![],
        fac: vec![],
    };
    assert!(matches!(
        op_mono_alt_get_kap(d, true, &bad, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(1, _))
    ));
}

#[test]
fn op_mono_alt_get_kap_with_unsupported_z_returns_ierr_8() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 1,
        izzp: vec![3],
        fap: vec![1.0],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_alt_get_kap(d, true, &bad, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(8, _))
    ));
}

#[test]
fn op_mono_alt_get_kap_with_negative_fap_returns_ierr_7() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 1,
        izzp: vec![1],
        fap: vec![-0.1],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_alt_get_kap(d, true, &bad, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(7, _))
    ));
}

#[test]
fn op_mono_alt_get_kap_with_oob_log_t_returns_ierr_102() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_alt_get_kap(d, true, &default_op_mono_args(), 2.0, -6.5, false),
        Err(OpMonoError::Ierr(102, _))
    ));
}

#[test]
fn op_mono_alt_get_kap_with_oob_log_rho_returns_ierr_101() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_alt_get_kap(d, true, &default_op_mono_args(), 5.0, 5.0, false),
        Err(OpMonoError::Ierr(101, _))
    ));
}

#[test]
fn op_mono_get_radacc_with_zero_nel_returns_ierr_1() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 0,
        izzp: vec![],
        fap: vec![],
        fac: vec![],
    };
    assert!(matches!(
        op_mono_get_radacc(d, &[6], &bad, 1.0, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(1, _))
    ));
}

#[test]
fn op_mono_get_radacc_with_unsupported_target_z_returns_ierr_5() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_get_radacc(
            d,
            &[3],
            &default_op_mono_args(),
            1.0,
            5.0,
            -6.5,
            false
        ),
        Err(OpMonoError::Ierr(5, _))
    ));
}

#[test]
fn op_mono_get_radacc_with_unsupported_mix_z_returns_ierr_8() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 1,
        izzp: vec![3],
        fap: vec![1.0],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_get_radacc(d, &[6], &bad, 1.0, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(8, _))
    ));
}

#[test]
fn op_mono_get_radacc_with_negative_fap_returns_ierr_7() {
    let d = shared_synthetic_op4stars();
    let bad = OpMonoArgs {
        nel: 1,
        izzp: vec![1],
        fap: vec![-0.1],
        fac: vec![1.0],
    };
    assert!(matches!(
        op_mono_get_radacc(d, &[6], &bad, 1.0, 5.0, -6.5, false),
        Err(OpMonoError::Ierr(7, _))
    ));
}

#[test]
fn op_mono_get_radacc_with_oob_log_t_returns_ierr_102() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_get_radacc(
            d,
            &[6],
            &default_op_mono_args(),
            1.0,
            2.0,
            -6.5,
            false
        ),
        Err(OpMonoError::Ierr(102, _))
    ));
}

#[test]
fn op_mono_get_radacc_with_missing_a_table_returns_unset() {
    let d = shared_synthetic_op4stars();
    assert!(matches!(
        op_mono_get_radacc(
            d,
            &[12],
            &default_op_mono_args(),
            1.0,
            5.0,
            -6.5,
            false
        ),
        Err(OpMonoError::Unset(_))
    ));
}

#[test]
fn op_osc_rd_with_empty_output_slice_returns_error() {
    let d = shared_synthetic_op4stars();
    assert!(
        op_osc::rd(d, 1, &[1; IPE], &[1; IPE], &[200; 6], &[40; 6], 60, &[])
            .is_err()
    );
}

#[test]
fn op_osc_findne_at_exact_flrmax_boundary_returns_stop_error() {
    let d = shared_synthetic_op4stars();
    let mut fa_arr = [0.0_f32; IPE];
    fa_arr[0] = 1.0;
    let nkz = [1_usize; IPE];
    let flrmax_exact = (f64::from(-22.82_f32 + 0.5_f32 * 44.0_f32)
        - spyres_math::log10(f64::from(1.0_f32 + 0.01_f32 * (88.0_f32 - 14.0_f32))))
        as f32;
    assert!(matches!(
        op_osc::findne(
            d,
            &[196, 198, 200, 202, 204, 206],
            &fa_arr,
            1,
            &nkz,
            20,
            44,
            flrmax_exact,
            0.0,
            -22.82,
            2,
        ),
        Err(OpMonoError::Stop(_))
    ));
}

#[test]
fn op_mono_get_kap_with_oob_umesh_returns_unset_error() {
    let mut d_bad = Op4Stars::clone(shared_synthetic_op4stars());
    d_bad.umesh[1] = 1.0e6;
    assert!(matches!(
        op_mono_get_kap(&d_bad, &default_op_mono_args(), 5.0, -6.5, true),
        Err(OpMonoError::Unset(_))
    ));
}

#[test]
fn op_mono_alt_get_kap_with_oob_umesh_returns_unset_error() {
    let mut d_bad = Op4Stars::clone(shared_synthetic_op4stars());
    d_bad.umesh[1] = 1.0e6;
    assert!(matches!(
        op_mono_alt_get_kap(
            &d_bad,
            true,
            &default_op_mono_args(),
            5.0,
            -6.5,
            true
        ),
        Err(OpMonoError::Unset(_))
    ));
}

#[test]
fn op_dload_with_cache_i32_min_lead_marker_returns_error() {
    let raw = shared_valid_op_cache_bytes();
    let dir = TempDirGuard::new("spyres_op_imin");
    let p = dir.dir.join("bad_imin.cache");
    let mut bytes = i32::MIN.to_le_bytes().to_vec();
    bytes.extend_from_slice(&raw[4..raw.len().min(64)]);
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_err());
}

#[test]
fn op_dload_with_cache_subrecord_trailer_mismatch_returns_error() {
    let dir = TempDirGuard::new("spyres_op_sub_mismatch");
    let p = dir.dir.join("bad_sub_mismatch.cache");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&(-4_i32).to_le_bytes());
    bytes.extend_from_slice(&OP_CACHE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&99_i32.to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_err());
}

#[test]
fn op_dload_with_cache_truncated_after_version_returns_error() {
    let dir = TempDirGuard::new("spyres_op_short");
    let p = dir.dir.join("bad_short_final.cache");
    let mut bytes = Vec::new();
    bytes.extend_from_slice(&4_i32.to_le_bytes());
    bytes.extend_from_slice(&OP_CACHE_VERSION.to_le_bytes());
    bytes.extend_from_slice(&4_i32.to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_err());
}

#[test]
fn op_dload_with_cache_trailing_padding_in_subrecord_succeeds() {
    let raw = shared_valid_op_cache_bytes();
    let orig_len = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let payload = &raw[4..raw.len() - 4];
    let dir = TempDirGuard::new("spyres_op_extra");
    let p = dir.dir.join("ok_extra_subrec.cache");
    let new_len = orig_len + 16;
    let mut bytes = Vec::with_capacity(raw.len() + 16);
    bytes.extend_from_slice(&new_len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(&[0_u8; 16]);
    bytes.extend_from_slice(&new_len.to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_ok());
}

#[test]
fn op_dload_with_cache_continued_subrecords_succeeds() {
    let raw = shared_valid_op_cache_bytes();
    let orig_len = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let neg_len = -orig_len;
    let payload = &raw[4..raw.len() - 4];
    let dir = TempDirGuard::new("spyres_op_cont");
    let p = dir.dir.join("ok_cont_finish.cache");
    let mut bytes = Vec::with_capacity(raw.len() + 16);
    bytes.extend_from_slice(&neg_len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(&neg_len.to_le_bytes());
    bytes.extend_from_slice(&8_i32.to_le_bytes());
    bytes.extend_from_slice(&[0_u8; 8]);
    bytes.extend_from_slice(&8_i32.to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_ok());
}

#[test]
fn op_dload_with_cache_finish_record_trailer_mismatch_returns_error() {
    let raw = shared_valid_op_cache_bytes();
    let orig_len = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let payload = &raw[4..raw.len() - 4];
    let dir = TempDirGuard::new("spyres_op_fin_bad");
    let p = dir.dir.join("bad_finish_trail.cache");
    let mut bytes = Vec::with_capacity(raw.len());
    bytes.extend_from_slice(&orig_len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(&(orig_len + 4).to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_err());
}

#[test]
fn op_dload_with_cache_finish_record_i32_min_continuation_returns_error() {
    let raw = shared_valid_op_cache_bytes();
    let orig_len = i32::from_le_bytes(raw[0..4].try_into().unwrap());
    let neg_len = -orig_len;
    let payload = &raw[4..raw.len() - 4];
    let dir = TempDirGuard::new("spyres_op_fin_imin");
    let p = dir.dir.join("bad_finish_imin.cache");
    let mut bytes = Vec::with_capacity(raw.len() + 4);
    bytes.extend_from_slice(&neg_len.to_le_bytes());
    bytes.extend_from_slice(payload);
    bytes.extend_from_slice(&neg_len.to_le_bytes());
    bytes.extend_from_slice(&i32::MIN.to_le_bytes());
    std::fs::write(&p, &bytes).unwrap();
    assert!(op_dload_with_cache(&dir.dir, Some(&p)).is_err());
}
