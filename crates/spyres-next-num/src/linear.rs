// SPDX-License-Identifier: GPL-3.0-or-later
//! Block-tridiagonal systems of one Newton iteration (prototype `P-LIN`).
//!
//! The global Newton system of a stellar step couples each zone only to its
//! two neighbours, so the Jacobian is block tridiagonal with one
//! `n_vars x n_vars` block per zone and neighbour. The block size is set by
//! the recipe's layout (structure only, structure plus mesh, or structure
//! plus composition), so one solver interface serves all three designs.

use std::fmt;

use crate::counters::CostCounters;

/// A block-tridiagonal matrix in zone-major, column-major-block storage.
///
/// Zone `k = 0` is the surface and `k = n_zones - 1` the centre. For zone
/// `k`, `diag` holds `dF(k)/dx(k)`, `lower` holds `dF(k)/dx(k-1)` and
/// `upper` holds `dF(k)/dx(k+1)`. Each array has length
/// `n_zones * n_vars * n_vars`, and element `(i, j)` (row `i`, column `j`)
/// of zone `k`'s block sits at `k * n_vars * n_vars + j * n_vars + i`.
/// `lower` of zone `0` and `upper` of zone `n_zones - 1` are not part of the
/// matrix and must be zero. Entries are in the units of the scaled residual
/// rows divided by the units of the unknowns, as the layout defines them.
#[derive(Debug, Clone, PartialEq)]
pub struct BlockTridiagonal {
    n_zones: usize,
    n_vars: usize,
    /// Blocks coupling zone `k` to zone `k - 1`.
    pub lower: Vec<f64>,
    /// Diagonal blocks.
    pub diag: Vec<f64>,
    /// Blocks coupling zone `k` to zone `k + 1`.
    pub upper: Vec<f64>,
}

impl BlockTridiagonal {
    /// A zero matrix of `n_zones` blocks of size `n_vars x n_vars`.
    #[must_use]
    pub fn zeros(n_zones: usize, n_vars: usize) -> Self {
        let len = n_zones * n_vars * n_vars;
        Self {
            n_zones,
            n_vars,
            lower: vec![0.0; len],
            diag: vec![0.0; len],
            upper: vec![0.0; len],
        }
    }

    /// Number of zones (block rows).
    #[must_use]
    pub const fn n_zones(&self) -> usize {
        self.n_zones
    }

    /// Block size (unknowns per zone, including padding).
    #[must_use]
    pub const fn n_vars(&self) -> usize {
        self.n_vars
    }

    /// Length of a right-hand side or solution vector, `n_zones * n_vars`.
    #[must_use]
    pub const fn system_len(&self) -> usize {
        self.n_zones * self.n_vars
    }

    /// Index into a block array of element `(i, j)` of zone `k`'s block.
    #[must_use]
    pub const fn index(&self, k: usize, i: usize, j: usize) -> usize {
        (k * self.n_vars + j) * self.n_vars + i
    }

    /// Sets every entry to zero, keeping the allocation.
    pub fn clear(&mut self) {
        self.lower.fill(0.0);
        self.diag.fill(0.0);
        self.upper.fill(0.0);
    }

    /// Gives the matrix `n_zones` blocks of size `n_vars x n_vars`, all
    /// zero, reusing the allocation.
    pub fn reshape(&mut self, n_zones: usize, n_vars: usize) {
        let len = n_zones * n_vars * n_vars;
        self.n_zones = n_zones;
        self.n_vars = n_vars;
        for v in [&mut self.lower, &mut self.diag, &mut self.upper] {
            v.clear();
            v.resize(len, 0.0);
        }
    }

    /// Sets the three blocks of every zone in `zones` to zero (the rows of
    /// those zones), leaving the other zones' rows untouched.
    ///
    /// # Panics
    ///
    /// Panics when `zones.end > self.n_zones()`.
    pub fn clear_zones(&mut self, zones: std::ops::Range<usize>) {
        let bs = self.n_vars * self.n_vars;
        let r = zones.start * bs..zones.end * bs;
        self.lower[r.clone()].fill(0.0);
        self.diag[r.clone()].fill(0.0);
        self.upper[r].fill(0.0);
    }

    /// Checks that a vector has the system length.
    ///
    /// # Errors
    ///
    /// Returns [`LinearError::Shape`] when `len != self.system_len()`.
    pub fn check_len(&self, len: usize) -> Result<(), LinearError> {
        if len == self.system_len() {
            Ok(())
        } else {
            Err(LinearError::Shape {
                expected: self.system_len(),
                got: len,
            })
        }
    }
}

/// Failure of a linear factorization or solve. Never recovered silently:
/// the Newton solver reports it to the step controller.
#[derive(Debug, Clone, PartialEq)]
pub enum LinearError {
    /// A pivot block was singular (or its pivot below the solver's
    /// threshold) at zone `zone`.
    Singular {
        /// Zone index of the failing block.
        zone: usize,
    },
    /// A vector or matrix had the wrong length.
    Shape {
        /// Required length.
        expected: usize,
        /// Length received.
        got: usize,
    },
    /// The factorization produced a non-finite entry at zone `zone`.
    NonFinite {
        /// Zone index of the first non-finite entry.
        zone: usize,
    },
    /// The solver does not support this block size.
    UnsupportedBlockSize {
        /// Block size requested.
        n_vars: usize,
    },
}

impl fmt::Display for LinearError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Singular { zone } => {
                write!(f, "singular block at zone {zone}")
            }
            Self::Shape { expected, got } => {
                write!(f, "length {got} where {expected} was required")
            }
            Self::NonFinite { zone } => {
                write!(f, "non-finite factor entry at zone {zone}")
            }
            Self::UnsupportedBlockSize { n_vars } => {
                write!(f, "block size {n_vars} is not supported")
            }
        }
    }
}

impl std::error::Error for LinearError {}

/// A solver for block-tridiagonal systems (prototype `P-LIN`; `P-GPU` arm
/// (e) implements it with batched `f32` factors used as chord matrices).
///
/// Contract:
/// - [`factor`](Self::factor) reads the matrix and returns a factorization
///   the caller owns, so the Newton solver decides when to reuse it (chord
///   iterations, reuse across stages and steps);
///   [`factor_into`](Self::factor_into) does the same into a factorization
///   the caller already holds, reusing its storage, with a bit-identical
///   result;
/// - [`solve`](Self::solve) overwrites `rhs` (length
///   `n_zones * n_vars`, zone-major) with the solution;
/// - under the `exact` math policy both are bit-identical for every thread
///   count: any parallel variant partitions by zone count, never by thread
///   count;
/// - each call counts its own work ([`CostCounters::factorizations`],
///   [`CostCounters::solves`]).
pub trait BlockTridiagonalSolver {
    /// A factorization, owned by the caller.
    type Factor;

    /// Preferred block size for `n_vars` unknowns per zone (padding for
    /// vector width). The layout pads to this size with identity rows.
    fn block_size(&self, n_vars: usize) -> usize {
        n_vars
    }

    /// Factors `matrix`.
    ///
    /// # Errors
    ///
    /// Returns [`LinearError`] for a singular or non-finite factorization or
    /// an unsupported block size.
    fn factor(
        &mut self,
        matrix: &BlockTridiagonal,
        work: &mut CostCounters,
    ) -> Result<Self::Factor, LinearError>;

    /// Factors `matrix` into `factor`, reusing its storage when the shape
    /// allows. The result equals [`factor`](Self::factor)'s bit for bit; on
    /// error `factor` is unspecified. The default allocates a new
    /// factorization.
    ///
    /// # Errors
    ///
    /// As for [`factor`](Self::factor).
    fn factor_into(
        &mut self,
        matrix: &BlockTridiagonal,
        factor: &mut Self::Factor,
        work: &mut CostCounters,
    ) -> Result<(), LinearError> {
        *factor = self.factor(matrix, work)?;
        Ok(())
    }

    /// Solves with an existing factorization, overwriting `rhs`.
    ///
    /// # Errors
    ///
    /// Returns [`LinearError::Shape`] when `rhs` has the wrong length, or
    /// [`LinearError::NonFinite`] when the solution is not finite.
    fn solve(
        &mut self,
        factor: &Self::Factor,
        rhs: &mut [f64],
        work: &mut CostCounters,
    ) -> Result<(), LinearError>;
}

#[cfg(test)]
mod tests {
    use super::BlockTridiagonal;

    #[test]
    fn block_index_is_zone_major_and_column_major_within_a_block() {
        let m = BlockTridiagonal::zeros(3, 2);
        assert_eq!(m.index(0, 1, 0), 1);
        assert_eq!(m.index(0, 0, 1), 2);
        assert_eq!(m.index(1, 0, 0), 4);
        assert_eq!(m.system_len(), 6);
        assert!(m.check_len(5).is_err());
    }

    #[test]
    fn clearing_a_zone_range_leaves_the_other_rows() {
        let mut m = BlockTridiagonal::zeros(3, 2);
        m.diag.fill(1.0);
        m.clear_zones(1..2);
        assert_eq!(
            m.diag,
            [1.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0]
        );
        m.reshape(2, 3);
        assert_eq!((m.n_zones(), m.n_vars(), m.diag.len()), (2, 3, 18));
        assert!(m.diag.iter().all(|v| *v == 0.0));
    }
}
