// SPDX-License-Identifier: GPL-3.0-only
//! GYRE `contour_path_m` (`gyre/gyre/src/search/contour_path_m.fypp`): a
//! contour path, the ordered points of one zero contour of the real or
//! imaginary part of the discriminant, with the edge tags at its two ends.
//!
//! Upstream stores the points in an array of capacity `D = 128` that doubles
//! when full; only the first `n` points are ever read, so the port keeps
//! them in a `Vec` of length `n`.

use crate::cheb_fit_m::H5Write;
use crate::fcomplex::Cplx;
use crate::hdf5io::GroupRef;
use crate::GyreError;

/// `type(contour_path_t)` (`gyre/gyre/src/search/contour_path_m.fypp:34-45`).
#[derive(Debug, Clone, PartialEq)]
pub struct ContourPath {
    /// `z(1:n)`.
    pub z: Vec<Cplx>,
    /// `head_tag`.
    pub head_tag: i32,
    /// `tail_tag`.
    pub tail_tag: i32,
}

impl ContourPath {
    /// `contour_path_t_point_(z, tag)`
    /// (`gyre/gyre/src/search/contour_path_m.fypp:74-97`).
    #[must_use]
    pub fn from_point(z: Cplx, tag: i32) -> Self {
        Self {
            z: vec![z],
            head_tag: tag,
            tail_tag: tag,
        }
    }

    /// `contour_path_t_merge_(cp_a, cp_b, tail_a, head_b)`
    /// (`gyre/gyre/src/search/contour_path_m.fypp:101-192`).
    #[must_use]
    pub fn merge(cp_a: &Self, cp_b: &Self, tail_a: bool, head_b: bool) -> Self {
        let rev_b: Vec<Cplx> = cp_b.z.iter().rev().copied().collect();
        let (z, head_tag, tail_tag) = if tail_a {
            if head_b {
                // Connect the head of cp_b to the tail of cp_a (:136-145)
                (
                    [&cp_b.z[..], &cp_a.z[..]].concat(),
                    cp_a.head_tag,
                    cp_b.tail_tag,
                )
            } else {
                // Connect the tail of cp_b to the tail of cp_a, reversing
                // cp_b (:146-156)
                (
                    [&rev_b[..], &cp_a.z[..]].concat(),
                    cp_a.head_tag,
                    cp_b.head_tag,
                )
            }
        } else if head_b {
            // Connect the head of cp_b to the head of cp_a, reversing cp_b
            // (:160-169)
            (
                [&cp_a.z[..], &rev_b[..]].concat(),
                cp_b.tail_tag,
                cp_a.tail_tag,
            )
        } else {
            // Connect the tail of cp_b to the head of cp_a (:170-178)
            (
                [&cp_a.z[..], &cp_b.z[..]].concat(),
                cp_b.head_tag,
                cp_a.tail_tag,
            )
        };
        Self {
            z,
            head_tag,
            tail_tag,
        }
    }

    /// `n`.
    #[must_use]
    pub fn n(&self) -> usize {
        self.z.len()
    }

    /// `add_point(z, tag, tail)`
    /// (`gyre/gyre/src/search/contour_path_m.fypp:196-243`).
    pub fn add_point(&mut self, z: Cplx, tag: i32, tail: bool) {
        if tail {
            self.z.insert(0, z);
            self.tail_tag = tag;
        } else {
            self.z.push(z);
            self.head_tag = tag;
        }
    }

    /// `get_point(tail)` (`gyre/gyre/src/search/contour_path_m.fypp:247-273`).
    #[must_use]
    pub fn get_point(&self, tail: bool) -> Cplx {
        if tail {
            self.z[0]
        } else {
            self.z[self.z.len() - 1]
        }
    }

    /// `check_tag(tag, tail)`
    /// (`gyre/gyre/src/search/contour_path_m.fypp:277-304`).
    #[must_use]
    pub fn check_tag(&self, tag: i32, tail: bool) -> bool {
        if tail {
            tag == self.tail_tag
        } else {
            tag == self.head_tag
        }
    }

    /// `write_(hi, cp)` (`gyre/gyre/src/search/contour_path_m.fypp:308-325`).
    ///
    /// # Errors
    ///
    /// HDF5 write errors.
    pub fn write(&self, hi: &mut GroupRef<'_>) -> Result<(), GyreError> {
        hi.write_attr_int("head_tag", self.head_tag)?;
        hi.write_attr_int("tail_tag", self.tail_tag)?;
        let n = i32::try_from(self.n())
            .map_err(|_| GyreError::Abort("contour path too long"))?;
        hi.write_attr_int("n", n)?;
        let re_im: Vec<f64> =
            self.z.iter().flat_map(|w| [w.re, w.im]).collect();
        hi.write_dset_c("z", &[self.n()], &re_im)
    }
}
