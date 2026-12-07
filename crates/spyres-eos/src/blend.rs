// SPDX-License-Identifier: GPL-3.0-or-later
//! Polygonal winding-number containment, minimum-distance metrics, and
//! $C^2$-continuous quintic EOS blending.
//!
//! Ports upstream MESA `eos/private/eos_blend.f90` (Moscato et al. 2019
//! winding-number algorithm and differentiable line-segment distance) and
//! `Do_Blend` from `eos/private/eosdt_support.f90`.

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_const::LN10;

use crate::types::{
    EosEvalOutput, NUM_EOS_BASIC_RESULTS, NUM_EOS_D_DXA_RESULTS,
};

/// Regularization floor (`1e-10_f32 as f64`, matching the single-precision
/// literal `real(dp), parameter :: eps = 1e-10` in `eos_blend.f90` line 136)
/// added in quadrature on interior line-segment projections to prevent
/// derivative singularities near polygon boundaries.
const LINE_SEGMENT_EPS: f64 = 1.0e-10_f32 as f64;

/// Determines which quadrant (`1..=4`) a 2D point `(x, y)` lies in.
///
/// Matches `quadrant` in `eos_blend.f90`:
/// - Quadrant 1: $x \ge 0$ and $y \ge 0$
/// - Quadrant 2: $x < 0$ and $y \ge 0$
/// - Quadrant 3: $x < 0$ and $y < 0$
/// - Quadrant 4: $x \ge 0$ and $y < 0$
#[must_use]
#[inline]
pub fn quadrant(p: [f64; 2]) -> i32 {
    if p[0] >= 0.0 && p[1] >= 0.0 {
        1
    } else if p[0] < 0.0 && p[1] >= 0.0 {
        2
    } else if p[0] < 0.0 && p[1] < 0.0 {
        3
    } else {
        4
    }
}

/// Zero-allocation winding number around `origin`.
#[must_use]
fn winding_number_around(coords: &[[f64; 2]], origin: [f64; 2]) -> i32 {
    let n = coords.len();
    if n == 0 {
        return 0;
    }
    let mut w = 0_i32;
    for i in 0..n {
        let c_start = coords[i];
        let c_end = if i + 1 == n { coords[0] } else { coords[i + 1] };
        let x_start = [c_start[0] - origin[0], c_start[1] - origin[1]];
        let x_end = [c_end[0] - origin[0], c_end[1] - origin[1]];
        let dist = [x_end[0] - x_start[0], x_end[1] - x_start[1]];
        let determinant = x_start[1] * dist[0] - x_start[0] * dist[1];
        let q_start = quadrant(x_start);
        let q_end = quadrant(x_end);
        let increment = if q_start == q_end {
            0
        } else if q_end == (q_start % 4) + 1 {
            1
        } else if q_start == (q_end % 4) + 1 {
            -1
        } else if determinant < 0.0 {
            2
        } else {
            -2
        };
        w += increment;
    }
    w
}

/// Computes the topological winding number of a closed polygon around the
/// origin `(0, 0)` using the quadrant-transition algorithm of Moscato, Titolo,
/// Feliu, and Munoz (2019), matching `winding_number` in
/// `eos/private/eos_blend.f90:59-97`.
#[must_use]
pub fn winding_number(coords: &[[f64; 2]]) -> i32 {
    winding_number_around(coords, [0.0, 0.0])
}

/// Returns `true` if the point `p` (evaluated at its primal values) is
/// contained inside the closed polygon `coords`, matching `is_contained` in
/// `eos_blend.f90`.
#[must_use]
#[inline]
pub fn is_contained(
    coords: &[[f64; 2]],
    p: [AutoDiffReal2VarOrder1; 2],
) -> bool {
    is_contained_scalar(coords, [p[0].val, p[1].val])
}

/// Convenience scalar wrapper for [`is_contained`] taking a plain `[f64; 2]`.
#[must_use]
#[inline]
pub fn is_contained_scalar(coords: &[[f64; 2]], p: [f64; 2]) -> bool {
    winding_number_around(coords, p) != 0
}

/// Computes the differentiable minimum distance from point `p` to the line
/// segment connecting `line_start` and `line_end`, propagating first-order
/// partial derivatives via [`AutoDiffReal2VarOrder1`].
///
/// Matches `min_distance_from_point_to_line_segment` in `eos_blend.f90`. Note
/// that the regularization `eps = 1e-10` is added in quadrature only when the
/// projection parameter $\lambda \in [0, 1]$ lies in the segment interior.
#[must_use]
pub fn min_distance_from_point_to_line_segment(
    line_start: [f64; 2],
    line_end: [f64; 2],
    p: [AutoDiffReal2VarOrder1; 2],
) -> AutoDiffReal2VarOrder1 {
    let diff_start = [p[0] - line_start[0], p[1] - line_start[1]];
    let diff_end = [p[0] - line_end[0], p[1] - line_end[1]];
    let diff_line = [
        AutoDiffReal2VarOrder1::constant(line_end[0] - line_start[0]),
        AutoDiffReal2VarOrder1::constant(line_end[1] - line_start[1]),
    ];
    let length_squared = diff_line[0].pow2() + diff_line[1].pow2();
    let lambda = (diff_start[0] * diff_line[0] + diff_start[1] * diff_line[1])
        / length_squared;

    if lambda.val < 0.0 {
        (diff_start[0].pow2() + diff_start[1].pow2()).sqrt()
    } else if lambda.val > 1.0 {
        (diff_end[0].pow2() + diff_end[1].pow2()).sqrt()
    } else {
        let near0 = line_start[0] + lambda * diff_line[0] - p[0];
        let near1 = line_start[1] + lambda * diff_line[1] - p[1];
        let eps_sq = LINE_SEGMENT_EPS * LINE_SEGMENT_EPS;
        (near0.pow2() + near1.pow2() + eps_sq).sqrt()
    }
}

/// Computes the minimum distance from point `p` to any edge of the closed
/// polygon `coords`, propagating first-order partial derivatives.
///
/// Matches `min_distance_to_polygon` in `eos_blend.f90`.
#[must_use]
pub fn min_distance_to_polygon(
    coords: &[[f64; 2]],
    p: [AutoDiffReal2VarOrder1; 2],
) -> AutoDiffReal2VarOrder1 {
    let n = coords.len();
    let mut d = AutoDiffReal2VarOrder1::constant(1.0e99);
    for i in 0..n {
        let line_start = coords[i];
        let line_end = if i + 1 == n { coords[0] } else { coords[i + 1] };
        let line_dist =
            min_distance_from_point_to_line_segment(line_start, line_end, p);
        d = d.min(line_dist);
    }
    d
}

/// Evaluates the $C^2$-continuous quintic smoothing polynomial and its
/// derivative factor on $\alpha_0 \in [0, 1]$:
/// $$S(\alpha_0) = -\alpha_0^3 (-10 + \alpha_0 (15 - 6 \alpha_0))
///   = 10 \alpha_0^3 - 15 \alpha_0^4 + 6 \alpha_0^5,$$
/// $$S'(\alpha_0) = 30 (\alpha_0 - 1)^2 \alpha_0^2.$$
///
/// Returns `(s, ds_dalpha0)` with clamping outside `[0, 1]`.
#[must_use]
#[inline]
pub fn quintic_blend(alpha0: f64) -> (f64, f64) {
    if alpha0 <= 0.0 {
        (0.0, 0.0)
    } else if alpha0 >= 1.0 {
        (1.0, 0.0)
    } else {
        let a2 = alpha0 * alpha0;
        let a3 = a2 * alpha0;
        let s = -a3 * (-10.0 + alpha0 * (15.0 - 6.0 * alpha0));
        let ds = 30.0 * (alpha0 - 1.0) * (alpha0 - 1.0) * a2;
        (s, ds)
    }
}

fn blend_scalars_and_coeffs(
    alpha_in: f64,
    d_alpha_dlog_t_in: f64,
    d_alpha_dlog_rho_in: f64,
    linear_blend: bool,
    res_1: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd_1: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t_1: &[f64; NUM_EOS_BASIC_RESULTS],
    res_2: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd_2: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t_2: &[f64; NUM_EOS_BASIC_RESULTS],
) -> (
    f64,
    f64,
    [f64; NUM_EOS_BASIC_RESULTS],
    [f64; NUM_EOS_BASIC_RESULTS],
    [f64; NUM_EOS_BASIC_RESULTS],
) {
    let d_alpha0_dlnt = d_alpha_dlog_t_in / LN10;
    let d_alpha0_dlnd = d_alpha_dlog_rho_in / LN10;
    let (alpha, d_alpha_dlnd, d_alpha_dlnt) = if linear_blend {
        (alpha_in, d_alpha0_dlnd, d_alpha0_dlnt)
    } else {
        let alpha0 = alpha_in;
        let alfa3 = -alpha0 * alpha0 * alpha0;
        let a = alfa3 * (-10.0 + alpha0 * (15.0 - 6.0 * alpha0));
        // Left-to-right `* alpha0 * alpha0` matches `eosdt_support.f90:206`.
        let big_a = 30.0 * (alpha0 - 1.0) * (alpha0 - 1.0) * alpha0 * alpha0;
        (a, big_a * d_alpha0_dlnd, big_a * d_alpha0_dlnt)
    };

    let beta = 1.0 - alpha;
    let d_beta_dlnd = -d_alpha_dlnd;
    let d_beta_dlnt = -d_alpha_dlnt;

    let mut res = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dlnd = [0.0_f64; NUM_EOS_BASIC_RESULTS];
    let mut d_dln_t = [0.0_f64; NUM_EOS_BASIC_RESULTS];

    for j in 0..NUM_EOS_BASIC_RESULTS {
        res[j] = alpha * res_1[j] + beta * res_2[j];
        d_dlnd[j] = alpha * d_dlnd_1[j]
            + beta * d_dlnd_2[j]
            + d_alpha_dlnd * res_1[j]
            + d_beta_dlnd * res_2[j];
        d_dln_t[j] = alpha * d_dln_t_1[j]
            + beta * d_dln_t_2[j]
            + d_alpha_dlnt * res_1[j]
            + d_beta_dlnt * res_2[j];
    }

    (alpha, beta, res, d_dlnd, d_dln_t)
}

fn blend_d_dxa_channels<const D: usize>(
    alpha: f64,
    beta: f64,
    d_dxa_1: &[[f64; D]],
    d_dxa_2: &[[f64; D]],
) -> Vec<[f64; D]> {
    assert_eq!(
        d_dxa_1.len(),
        d_dxa_2.len(),
        "Do_Blend requires matching d_dxa species counts ({} != {})",
        d_dxa_1.len(),
        d_dxa_2.len(),
    );
    d_dxa_1
        .iter()
        .zip(d_dxa_2.iter())
        .map(|(r1, r2)| std::array::from_fn(|k| alpha * r1[k] + beta * r2[k]))
        .collect()
}

fn blend_d_dxa_or_empty_zero(
    alpha: f64,
    beta: f64,
    d_dxa_1: &[[f64; NUM_EOS_D_DXA_RESULTS]],
    d_dxa_2: &[[f64; NUM_EOS_D_DXA_RESULTS]],
) -> Vec<[f64; NUM_EOS_D_DXA_RESULTS]> {
    match (d_dxa_1.is_empty(), d_dxa_2.is_empty()) {
        (true, true) => Vec::new(),
        (true, false) => d_dxa_2
            .iter()
            .map(|r2| std::array::from_fn(|k| alpha * 0.0 + beta * r2[k]))
            .collect(),
        (false, true) => d_dxa_1
            .iter()
            .map(|r1| std::array::from_fn(|k| alpha * r1[k] + beta * 0.0))
            .collect(),
        (false, false) => blend_d_dxa_channels::<NUM_EOS_D_DXA_RESULTS>(
            alpha, beta, d_dxa_1, d_dxa_2,
        ),
    }
}

pub(crate) fn blend_eos_results_zero_dxa(
    alpha_in: f64,
    d_alpha_dlog_t_in: f64,
    d_alpha_dlog_rho_in: f64,
    linear_blend: bool,
    res_1: &EosEvalOutput,
    res_2: &EosEvalOutput,
) -> EosEvalOutput {
    let (alpha, beta, res, d_dlnd, d_dln_t) = blend_scalars_and_coeffs(
        alpha_in,
        d_alpha_dlog_t_in,
        d_alpha_dlog_rho_in,
        linear_blend,
        &res_1.res,
        &res_1.d_dlnd,
        &res_1.d_dln_t,
        &res_2.res,
        &res_2.d_dlnd,
        &res_2.d_dln_t,
    );
    let d_dxa =
        blend_d_dxa_or_empty_zero(alpha, beta, &res_1.d_dxa, &res_2.d_dxa);
    EosEvalOutput {
        res,
        d_dlnd,
        d_dln_t,
        d_dxa,
    }
}

/// Blends two [`EosEvalOutput`] evaluations (`res_1` with weight $\alpha$ and
/// `res_2` with weight $\beta = 1 - \alpha$) including the chain-rule terms
/// from $\partial\alpha/\partial\log_{10}T$ and
/// $\partial\alpha/\partial\log_{10}\rho$.
///
/// Matches `Do_Blend` in `eos/private/eosdt_support.f90:175-240` for public
/// `d_dxa` (`NUM_EOS_D_DXA_RESULTS = 2`) outputs; see [`do_blend_full_dxa`]
/// for full `NUM_EOS_BASIC_RESULTS = 26` internal `d_dxa` blending.
#[must_use]
pub fn blend_eos_results(
    alpha_in: f64,
    d_alpha_dlog_t_in: f64,
    d_alpha_dlog_rho_in: f64,
    linear_blend: bool,
    res_1: &EosEvalOutput,
    res_2: &EosEvalOutput,
) -> EosEvalOutput {
    let (alpha, beta, res, d_dlnd, d_dln_t) = blend_scalars_and_coeffs(
        alpha_in,
        d_alpha_dlog_t_in,
        d_alpha_dlog_rho_in,
        linear_blend,
        &res_1.res,
        &res_1.d_dlnd,
        &res_1.d_dln_t,
        &res_2.res,
        &res_2.d_dlnd,
        &res_2.d_dln_t,
    );
    let d_dxa = blend_d_dxa_channels::<NUM_EOS_D_DXA_RESULTS>(
        alpha,
        beta,
        &res_1.d_dxa,
        &res_2.d_dxa,
    );

    EosEvalOutput {
        res,
        d_dlnd,
        d_dln_t,
        d_dxa,
    }
}

/// Verbatim `Do_Blend` (`eos/private/eosdt_support.f90:175-240`) including
/// full 26-channel composition derivatives `(NUM_EOS_BASIC_RESULTS, species)`.
#[must_use]
#[allow(clippy::too_many_arguments)]
pub fn do_blend_full_dxa(
    alpha_in: f64,
    d_alpha_dlog_t_in: f64,
    d_alpha_dlog_rho_in: f64,
    linear_blend: bool,
    res_1: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd_1: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t_1: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dxa_1: &[[f64; NUM_EOS_BASIC_RESULTS]],
    res_2: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dlnd_2: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dln_t_2: &[f64; NUM_EOS_BASIC_RESULTS],
    d_dxa_2: &[[f64; NUM_EOS_BASIC_RESULTS]],
) -> (
    [f64; NUM_EOS_BASIC_RESULTS],
    [f64; NUM_EOS_BASIC_RESULTS],
    [f64; NUM_EOS_BASIC_RESULTS],
    Vec<[f64; NUM_EOS_BASIC_RESULTS]>,
) {
    let (alpha, beta, res, d_dlnd, d_dln_t) = blend_scalars_and_coeffs(
        alpha_in,
        d_alpha_dlog_t_in,
        d_alpha_dlog_rho_in,
        linear_blend,
        res_1,
        d_dlnd_1,
        d_dln_t_1,
        res_2,
        d_dlnd_2,
        d_dln_t_2,
    );
    let d_dxa = blend_d_dxa_channels(alpha, beta, d_dxa_1, d_dxa_2);
    (res, d_dlnd, d_dln_t, d_dxa)
}

#[cfg(test)]
mod tests {
    use super::{
        blend_eos_results, blend_eos_results_zero_dxa, do_blend_full_dxa,
    };
    use crate::types::{EosEvalOutput, NUM_EOS_BASIC_RESULTS};

    #[test]
    fn test_blend_eos_results_zero_dxa_matches_explicit_zeros() {
        let mut r1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        r1[0] = 3.25;
        r1[1] = -1.5;
        let mut r2 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        r2[0] = 2.75;
        r2[1] = 0.75;
        let out_with_dxa = EosEvalOutput {
            res: r1,
            d_dlnd: r1,
            d_dln_t: r1,
            d_dxa: vec![[1.2, -0.4], [0.3, 0.8]],
        };
        let out_explicit_zero = EosEvalOutput {
            res: r2,
            d_dlnd: r2,
            d_dln_t: r2,
            d_dxa: vec![[0.0, 0.0]; 2],
        };
        let out_empty_zero = EosEvalOutput {
            res: r2,
            d_dlnd: r2,
            d_dln_t: r2,
            d_dxa: Vec::new(),
        };

        let ref1 = blend_eos_results(
            0.35,
            0.1,
            -0.2,
            false,
            &out_with_dxa,
            &out_explicit_zero,
        );
        let got1 = blend_eos_results_zero_dxa(
            0.35,
            0.1,
            -0.2,
            false,
            &out_with_dxa,
            &out_empty_zero,
        );
        assert_eq!(ref1.d_dxa.len(), got1.d_dxa.len());
        for (a, b) in ref1.d_dxa.iter().zip(got1.d_dxa.iter()) {
            assert_eq!(a[0].to_bits(), b[0].to_bits());
            assert_eq!(a[1].to_bits(), b[1].to_bits());
        }

        let ref2 = blend_eos_results(
            0.35,
            0.1,
            -0.2,
            false,
            &out_explicit_zero,
            &out_with_dxa,
        );
        let got2 = blend_eos_results_zero_dxa(
            0.35,
            0.1,
            -0.2,
            false,
            &out_empty_zero,
            &out_with_dxa,
        );
        for (a, b) in ref2.d_dxa.iter().zip(got2.d_dxa.iter()) {
            assert_eq!(a[0].to_bits(), b[0].to_bits());
            assert_eq!(a[1].to_bits(), b[1].to_bits());
        }
    }

    /// Regression snapshot verifying internal consistency between
    /// `do_blend_full_dxa`, `blend_eos_results`, and the blend formula.
    #[test]
    fn test_regression_snapshot_do_blend_full_dxa_matches_blend_eos_results() {
        let mut r1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut d1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut t1 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut r2 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut d2 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut t2 = [0.0_f64; NUM_EOS_BASIC_RESULTS];
        let mut dxa1_full = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; 2];
        let mut dxa2_full = vec![[0.0_f64; NUM_EOS_BASIC_RESULTS]; 2];
        for j in 0..NUM_EOS_BASIC_RESULTS {
            r1[j] = 1.5 + 0.1 * (j as f64);
            d1[j] = 0.2 + 0.01 * (j as f64);
            t1[j] = -0.3 + 0.02 * (j as f64);
            r2[j] = -2.0 + 0.05 * (j as f64);
            d2[j] = 0.4 - 0.01 * (j as f64);
            t2[j] = 0.7 + 0.015 * (j as f64);
            dxa1_full[0][j] = 0.5 + (j as f64);
            dxa1_full[1][j] = -0.25 + 0.5 * (j as f64);
            dxa2_full[0][j] = -1.25 + 0.3 * (j as f64);
            dxa2_full[1][j] = 2.0 - 0.1 * (j as f64);
        }
        let out1 = EosEvalOutput {
            res: r1,
            d_dlnd: d1,
            d_dln_t: t1,
            d_dxa: vec![
                [dxa1_full[0][0], dxa1_full[0][1]],
                [dxa1_full[1][0], dxa1_full[1][1]],
            ],
        };
        let out2 = EosEvalOutput {
            res: r2,
            d_dlnd: d2,
            d_dln_t: t2,
            d_dxa: vec![
                [dxa2_full[0][0], dxa2_full[0][1]],
                [dxa2_full[1][0], dxa2_full[1][1]],
            ],
        };

        for linear in [false, true] {
            let alpha_in = 0.35_f64;
            let s = if linear {
                alpha_in
            } else {
                -alpha_in
                    * alpha_in
                    * alpha_in
                    * (-10.0 + alpha_in * (15.0 - 6.0 * alpha_in))
            };
            let beta = 1.0 - s;
            let pub_blend =
                blend_eos_results(alpha_in, 0.25, -0.4, linear, &out1, &out2);
            let (full_r, full_d, full_t, full_dxa) = do_blend_full_dxa(
                alpha_in, 0.25, -0.4, linear, &r1, &d1, &t1, &dxa1_full, &r2,
                &d2, &t2, &dxa2_full,
            );
            assert_eq!(full_r, pub_blend.res);
            assert_eq!(full_d, pub_blend.d_dlnd);
            assert_eq!(full_t, pub_blend.d_dln_t);
            for sp in 0..2 {
                assert_eq!(&full_dxa[sp][0..2], &pub_blend.d_dxa[sp][..]);
                for j in 0..NUM_EOS_BASIC_RESULTS {
                    let expected =
                        s * dxa1_full[sp][j] + beta * dxa2_full[sp][j];
                    assert_eq!(full_dxa[sp][j].to_bits(), expected.to_bits());
                }
            }
        }
    }

    #[test]
    #[should_panic(expected = "matching d_dxa species counts")]
    fn test_blend_eos_results_rejects_mismatched_d_dxa_species_count() {
        let out1 = EosEvalOutput::zeros(2);
        let out2 = EosEvalOutput::zeros(1);
        let _ = blend_eos_results(0.5, 0.0, 0.0, false, &out1, &out2);
    }
}
