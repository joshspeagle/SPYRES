// SPDX-License-Identifier: GPL-3.0-or-later
//! Fixed coefficients: three Gauss points along a piece, two Radau stages
//! along a step.

use crate::dense::Elim;

/// Gauss points per piece.
pub const NG: usize = 3;
/// Stages per step.
pub const NS: usize = 2;
/// Stage places in the step, the last at its end.
pub const STAGE: [f64; NS] = [1.0 / 3.0, 1.0];
/// Inverse of the Radau IIA matrix: rows give `h dv/dt` at each stage from
/// the changes since the step's start.
pub const RATE: [[f64; NS]; NS] = [[1.5, 0.5], [-4.5, 2.5]];

/// Coefficients of the three-point Gauss rule on `[0, 1]`.
#[derive(Debug, Clone)]
pub struct Rules {
    /// Places of the points.
    pub c: [f64; NG],
    /// Weights.
    pub b: [f64; NG],
    /// Inverse of the collocation matrix.
    pub ainv: [[f64; NG]; NG],
    /// `b ainv`: the right end from the left end and the points.
    pub beta: [f64; NG],
    /// Derivative at the points from the values there.
    pub dm: [[f64; NG]; NG],
    /// Value at the left end from the points.
    pub e0: [f64; NG],
    /// Value at the right end from the points.
    pub e1: [f64; NG],
}

impl Default for Rules {
    fn default() -> Self {
        let r = 0.6_f64.sqrt();
        let c = [0.5 * (1.0 - r), 0.5, f64::midpoint(1.0, r)];
        let b = [5.0 / 18.0, 4.0 / 9.0, 5.0 / 18.0];
        // coefficients (constant, linear, square) of the polynomial that is
        // one at point j and zero at the others
        let mut poly = [[0.0; NG]; NG];
        for (j, p) in poly.iter_mut().enumerate() {
            let (k, m) = (c[(j + 1) % NG], c[(j + 2) % NG]);
            let f = 1.0 / ((c[j] - k) * (c[j] - m));
            *p = [k * m * f, -(k + m) * f, f];
        }
        let at = |p: &[f64; NG], x: f64| p[0] + x * (p[1] + x * p[2]);
        let mut a = Vec::with_capacity(NG * NG);
        for ci in c {
            for p in &poly {
                a.push(ci * (p[0] + ci * (p[1] / 2.0 + ci * p[2] / 3.0)));
            }
        }
        let mut one = vec![0.0; NG * NG];
        for i in 0..NG {
            one[i * NG + i] = 1.0;
        }
        if let Some(e) = Elim::new(a, NG, NG) {
            e.solve(&mut one, NG);
        }
        let mut s = Self {
            c,
            b,
            ainv: [[0.0; NG]; NG],
            beta: [0.0; NG],
            dm: [[0.0; NG]; NG],
            e0: [0.0; NG],
            e1: [0.0; NG],
        };
        for i in 0..NG {
            for (j, p) in poly.iter().enumerate() {
                s.ainv[i][j] = one[i * NG + j];
                s.beta[j] += b[i] * one[i * NG + j];
                s.dm[i][j] = p[1] + 2.0 * p[2] * c[i];
            }
            s.e0[i] = at(&poly[i], 0.0);
            s.e1[i] = at(&poly[i], 1.0);
        }
        s
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// `x^2` on `[0, 1]`: the rule must give its slope, its ends and, from
    /// the slope `2x` alone, its right end.
    #[test]
    fn a_square_is_reproduced_to_rounding() {
        let r = Rules::default();
        let v = r.c.map(|x| x * x);
        let dot =
            |a: &[f64; NG]| a.iter().zip(v).map(|(p, q)| p * q).sum::<f64>();
        assert!(dot(&r.e0).abs() < 1e-14 && (dot(&r.e1) - 1.0).abs() < 1e-14);
        for i in 0..NG {
            assert!((dot(&r.dm[i]) - 2.0 * r.c[i]).abs() < 1e-13);
            assert!((dot(&r.ainv[i]) - 2.0 * r.c[i]).abs() < 1e-13);
        }
        assert!((dot(&r.beta) - 1.0).abs() < 1e-14);
    }

    #[test]
    fn the_stage_rates_of_a_square_in_time_are_exact() {
        for (row, c) in RATE.iter().zip(STAGE) {
            let d: f64 = row.iter().zip(STAGE).map(|(d, t)| d * t * t).sum();
            assert!((d - 2.0 * c).abs() < 1e-14);
        }
    }
}
