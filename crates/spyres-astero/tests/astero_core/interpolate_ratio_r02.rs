// SPDX-License-Identifier: GPL-3.0-or-later
//! `interpolate_ratio_r02` follows upstream `astero_support.f90:520-550`
//! line by line, including the indexing recorded as deferred upstream bug
//! #870 (#868).

use spyres_astero::{
    eval_r02_model_with_indices, interpolate_ratio_r02, FrequencyRatiosR02Obs,
};

const FREQS: [f64; 5] = [100.0, 200.0, 300.0, 400.0, 500.0];
const RATIOS: [f64; 4] = [1.0, 2.0, 3.0, 10.0];

#[test]
fn interpolation_spans_from_first_unskipped_entry_not_neighbours() {
    // freq = 350: i_lo stays at entry 1, i_hi reaches entry 4 (400), so
    // alfa = (350 - 100)/(400 - 100) and the result is
    // alfa*10 + (1 - alfa)*1 = 8.5, not the neighbour value 6.5.
    let sig = [1.0, 1.0, 1.0, 1.0];
    let r = interpolate_ratio_r02(350.0, &FREQS, &RATIOS, &sig, 5);
    assert!((r - 8.5).abs() <= 1.0e-12, "got {r}");
}

#[test]
fn entries_with_zero_sigma_are_skipped_for_both_ends() {
    // Entry 1 skipped: i_lo = 2 (200), i_hi = 3 (300) at freq = 250, so
    // 0.5*3 + 0.5*2 = 2.5.
    let sig = [0.0, 1.0, 1.0, 1.0];
    let r = interpolate_ratio_r02(250.0, &FREQS, &RATIOS, &sig, 5);
    assert!((r - 2.5).abs() <= 1.0e-12, "got {r}");
}

#[test]
fn clamps_below_first_and_above_last_unskipped_entry() {
    let sig = [1.0, 1.0, 1.0, 1.0];
    assert_eq!(interpolate_ratio_r02(50.0, &FREQS, &RATIOS, &sig, 5), 1.0);
    // Entry 5 has no sigma (past ratios_n), so the last unskipped entry is 4.
    assert_eq!(interpolate_ratio_r02(450.0, &FREQS, &RATIOS, &sig, 5), 10.0);
}

#[test]
fn returns_zero_when_every_sigma_is_zero() {
    let sig = [0.0; 4];
    assert_eq!(interpolate_ratio_r02(250.0, &FREQS, &RATIOS, &sig, 5), 0.0);
}

#[test]
fn r02_model_index_past_the_model_modes_is_an_explicit_error() {
    // Ratio 1 with l0_first = 2 reads l0 index 3 of a 3-mode model:
    // upstream has no defined value there (#169, #644).
    let obs = FrequencyRatiosR02Obs {
        ratios_r02: vec![0.1],
        sigmas_r02: vec![0.01],
        r02_freqs: vec![300.0],
        i2_for_r02: vec![Some(0)],
    };
    let l0 = [100.0, 200.0, 300.0];
    let l1 = [150.0, 250.0, 350.0, 450.0];
    let l2 = [290.0];
    let err = eval_r02_model_with_indices(&l0, &l1, &l2, 2, 0, &obs)
        .expect_err("index 3 lies past the three l0 modes");
    assert!(err.to_string().contains("#644"), "got {err}");
}

#[test]
fn r02_model_skips_zero_sigma_and_fills_nan() {
    // Zero sigma entries are skipped and stay NaN (fill_with_NaNs,
    // astero_support.f90:435): only ratio 2 is evaluated,
    // (l0[2] - l2[1]) / (l1[2] - l1[1]) = (300 - 290)/(350 - 250) = 0.1.
    let obs = FrequencyRatiosR02Obs {
        ratios_r02: vec![0.1, 0.1],
        sigmas_r02: vec![0.0, 0.01],
        r02_freqs: vec![200.0, 300.0],
        i2_for_r02: vec![Some(0), Some(1)],
    };
    let l0 = [100.0, 200.0, 300.0];
    let l1 = [150.0, 250.0, 350.0];
    let l2 = [190.0, 290.0];
    let (r02, _) = eval_r02_model_with_indices(&l0, &l1, &l2, 0, 0, &obs)
        .expect("all indices inside the model modes");
    assert_eq!(r02[0].to_bits(), f64::NAN.to_bits(), "got {}", r02[0]);
    assert!((r02[1] - 0.1).abs() <= 1.0e-12, "got {}", r02[1]);
}
