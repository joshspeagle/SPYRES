// SPDX-License-Identifier: GPL-3.0-or-later
//! Small dense elimination that keeps its factors, so that a later right
//! side costs only a pass through them. Matrices are row-major.

/// Partial elimination of the first `q` columns of a `rows x cols` matrix,
/// with row pivoting over all rows.
#[derive(Debug, Clone, Default)]
pub struct Elim {
    /// Rows of the matrix.
    pub rows: usize,
    /// Columns of the matrix.
    pub cols: usize,
    /// Columns eliminated.
    pub q: usize,
    /// Multipliers below, the upper part on and above the diagonal, and in
    /// rows `q..` what is left for the columns `q..`.
    pub a: Vec<f64>,
    piv: Vec<usize>,
}

impl Elim {
    /// Eliminates; `None` when a pivot vanishes or is not finite.
    #[must_use]
    pub fn new(a: Vec<f64>, cols: usize, q: usize) -> Option<Self> {
        let rows = a.len().checked_div(cols)?;
        if rows < q {
            return None;
        }
        let mut s = Self {
            rows,
            cols,
            q,
            a,
            piv: Vec::with_capacity(q),
        };
        for k in 0..q {
            let mut p = k;
            for i in k + 1..rows {
                if s.a[i * cols + k].abs() > s.a[p * cols + k].abs() {
                    p = i;
                }
            }
            let v = s.a[p * cols + k];
            if v == 0.0 || !v.is_finite() {
                return None;
            }
            if p != k {
                let (x, y) = s.a.split_at_mut(p * cols);
                x[k * cols..(k + 1) * cols].swap_with_slice(&mut y[..cols]);
            }
            s.piv.push(p);
            let inv = 1.0 / v;
            let (head, tail) = s.a.split_at_mut((k + 1) * cols);
            let top = &head[k * cols + k + 1..];
            for row in tail.chunks_exact_mut(cols) {
                if row[k] == 0.0 {
                    continue;
                }
                let f = row[k] * inv;
                row[k] = f;
                for (x, y) in row[k + 1..].iter_mut().zip(top) {
                    *x -= f * y;
                }
            }
        }
        Some(s)
    }

    /// Applies the row operations to `b` (`rows x m`).
    pub fn forward(&self, b: &mut [f64], m: usize) {
        for (k, &p) in self.piv.iter().enumerate() {
            if p != k {
                let (x, y) = b.split_at_mut(p * m);
                x[k * m..(k + 1) * m].swap_with_slice(&mut y[..m]);
            }
        }
        for k in 0..self.q {
            let (head, tail) = b.split_at_mut((k + 1) * m);
            let top = &head[k * m..];
            for (i, row) in tail.chunks_exact_mut(m).enumerate() {
                let f = self.a[(k + 1 + i) * self.cols + k];
                if f != 0.0 {
                    for (x, y) in row.iter_mut().zip(top) {
                        *x -= f * y;
                    }
                }
            }
        }
    }

    /// Solves the upper triangle for the first `q` rows of `b` in place.
    pub fn back(&self, b: &mut [f64], m: usize) {
        for k in (0..self.q).rev() {
            let (head, tail) = b.split_at_mut((k + 1) * m);
            let row = &mut head[k * m..];
            for (j, lower) in
                tail.chunks_exact(m).take(self.q - k - 1).enumerate()
            {
                let f = self.a[k * self.cols + k + 1 + j];
                if f != 0.0 {
                    for (x, y) in row.iter_mut().zip(lower) {
                        *x -= f * y;
                    }
                }
            }
            let inv = 1.0 / self.a[k * self.cols + k];
            for x in row.iter_mut() {
                *x *= inv;
            }
        }
    }

    /// Solves a square system in place, `m` right sides.
    pub fn solve(&self, b: &mut [f64], m: usize) {
        self.forward(b, m);
        self.back(b, m);
    }
}

#[cfg(test)]
mod tests {
    use super::Elim;

    #[test]
    fn a_system_that_needs_a_row_exchange_gives_its_exact_solution() {
        // [0 2; 4 1] x = [2; 9] -> x = [2; 1]
        let e = Elim::new(vec![0.0, 2.0, 4.0, 1.0], 2, 2).unwrap();
        let mut b = [2.0, 9.0];
        e.solve(&mut b, 1);
        assert_eq!(b, [2.0, 1.0]);
    }

    #[test]
    fn several_row_exchanges_are_applied_to_the_right_side_in_order() {
        // every column's largest entry sits in the last row at its turn
        let a = [
            [1.0, 2.0, 0.0, 1.0],
            [2.0, 1.0, 5.0, 0.0],
            [4.0, 3.0, 1.0, 7.0],
            [8.0, -9.0, 2.0, 3.0],
        ];
        let x = [1.0, -2.0, 3.0, 0.5];
        let mut b: Vec<f64> = a
            .iter()
            .map(|r| r.iter().zip(x).map(|(p, q)| p * q).sum())
            .collect();
        let e = Elim::new(a.concat(), 4, 4).unwrap();
        e.solve(&mut b, 1);
        for (p, q) in b.iter().zip(x) {
            assert!((p - q).abs() < 1e-14);
        }
    }

    #[test]
    fn a_singular_matrix_is_refused() {
        assert!(Elim::new(vec![1.0, 2.0, 2.0, 4.0], 2, 2).is_none());
    }

    #[test]
    fn a_partial_elimination_leaves_the_schur_complement() {
        // [2 4; 1 5]: eliminating column 0 leaves 5 - 0.5 * 4 = 3
        let e = Elim::new(vec![2.0, 4.0, 1.0, 5.0], 2, 1).unwrap();
        assert_eq!(e.a[3], 3.0);
    }
}
