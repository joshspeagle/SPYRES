// SPDX-License-Identifier: GPL-3.0-only
//! The `dump` procedure of GYRE's system matrices (`dump_${S}$_`,
//! `gyre/gyre/src/matrix/block_sysmtx_m.fypp:711-739` and
//! `gyre/gyre/src/matrix/band_sysmtx_m.fypp:618-681`): the matrix written
//! to an HDF5 group through [`crate::hdf5io`], as ForUM's `hdf5io_t`
//! writes it (real datasets as `H5T_IEEE_F64LE`, complex ones as the
//! (`re`, `im`) compound type, integers as `H5T_STD_I32LE`).

use crate::band_sysmtx::BandSysmtx;
use crate::cheb_fit_m::H5Write;
use crate::ext_complex::ExtC;
use crate::ext_real::ExtR;
use crate::fcomplex::Cplx;
use crate::hdf5io::GroupRef;
use crate::scalar::Scalar;
use crate::sysmtx::BlockSysmtx;
use crate::sysmtx_factory::Sysmtx;
use crate::GyreError;

/// An element type `hi%write_dset` accepts: `real(RD)` or `complex(RD)`,
/// with the `FRACTION` of its extended type.
pub trait DumpScalar: Scalar {
    /// `hi%write_dset(name, data)` for `data` of Fortran shape `shape`.
    ///
    /// # Errors
    ///
    /// Read-only file; `data` not matching `shape`.
    fn write_dset_n(
        hi: &mut GroupRef<'_>,
        name: &str,
        shape: &[usize],
        data: &[Self],
    ) -> Result<(), GyreError>;
    /// `FRACTION(scl)` and `EXPONENT(scl)` of the extended scales.
    fn frac_exp(scl: &[Self::Ext]) -> (Vec<Self>, Vec<i32>);
}

impl DumpScalar for f64 {
    fn write_dset_n(
        hi: &mut GroupRef<'_>,
        name: &str,
        shape: &[usize],
        data: &[Self],
    ) -> Result<(), GyreError> {
        hi.write_dset_r(name, shape, data)
    }
    fn frac_exp(scl: &[ExtR]) -> (Vec<Self>, Vec<i32>) {
        (
            scl.iter().map(|x| x.fraction()).collect(),
            scl.iter().map(|x| x.exponent()).collect(),
        )
    }
}

impl DumpScalar for Cplx {
    fn write_dset_n(
        hi: &mut GroupRef<'_>,
        name: &str,
        shape: &[usize],
        data: &[Self],
    ) -> Result<(), GyreError> {
        let re_im: Vec<f64> = data.iter().flat_map(|z| [z.re, z.im]).collect();
        hi.write_dset_c(name, shape, &re_im)
    }
    fn frac_exp(scl: &[ExtC]) -> (Vec<Self>, Vec<i32>) {
        (
            scl.iter().map(|x| x.fraction()).collect(),
            scl.iter().map(|x| x.exponent()).collect(),
        )
    }
}

/// The common body of both `dump_` routines once `B_i(n_i, n_e)`,
/// `B_o(n_o, n_e)`, `E_l(n_e, n_e, n)` and `E_r(n_e, n_e, n)` are in
/// Fortran order.
#[allow(clippy::too_many_arguments)]
fn write_all<T: DumpScalar>(
    hi: &mut GroupRef<'_>,
    (n, n_e, n_i, n_o): (usize, usize, usize, usize),
    b_i: &[T],
    scl_i: &[T],
    b_o: &[T],
    scl_o: &[T],
    e_l: &[T],
    e_r: &[T],
    scl: &[T::Ext],
) -> Result<(), GyreError> {
    let int = |v: usize| {
        i32::try_from(v)
            .map_err(|_| GyreError::Assert("dimension exceeds HUGE(0)"))
    };
    hi.write_attr_int("n", int(n)?)?;
    hi.write_attr_int("n_e", int(n_e)?)?;
    hi.write_attr_int("n_i", int(n_i)?)?;
    hi.write_attr_int("n_o", int(n_o)?)?;
    T::write_dset_n(hi, "B_i", &[n_i, n_e], b_i)?;
    T::write_dset_n(hi, "scl_i", &[n_i], scl_i)?;
    T::write_dset_n(hi, "B_o", &[n_o, n_e], b_o)?;
    T::write_dset_n(hi, "scl_o", &[n_o], scl_o)?;
    T::write_dset_n(hi, "E_l", &[n_e, n_e, n], e_l)?;
    T::write_dset_n(hi, "E_r", &[n_e, n_e, n], e_r)?;
    let (scl_f, scl_e) = T::frac_exp(scl);
    T::write_dset_n(hi, "scl_f", &[n], &scl_f)?;
    hi.write_dset_int("scl_e", &[n], &scl_e)
}

impl<T: DumpScalar> BlockSysmtx<T> {
    /// `dump(hi)` (`gyre/gyre/src/matrix/block_sysmtx_m.fypp:711-739`).
    ///
    /// # Errors
    ///
    /// Read-only file.
    pub fn dump(&self, hi: &mut GroupRef<'_>) -> Result<(), GyreError> {
        let e_l: Vec<T> = self.e_l.concat();
        let e_r: Vec<T> = self.e_r.concat();
        write_all(
            hi,
            (self.n, self.n_e, self.n_i, self.n_o),
            &self.b_i,
            &self.scl_i,
            &self.b_o,
            &self.scl_o,
            &e_l,
            &e_r,
            &self.scl,
        )
    }
}

impl<T: DumpScalar> BandSysmtx<T> {
    /// `dump(hi)` (`gyre/gyre/src/matrix/band_sysmtx_m.fypp:618-681`): the
    /// blocks read back from the band storage with `get_row_`.
    ///
    /// # Errors
    ///
    /// Read-only file.
    pub fn dump(&self, hi: &mut GroupRef<'_>) -> Result<(), GyreError> {
        let (n, n_e, n_i, n_o) = (self.n, self.n_e, self.n_i, self.n_o);
        // Fortran-order element (i, c) of an (r x n_e) matrix, 1-based.
        let mut b_i = vec![T::zero(); n_i * n_e];
        // :649-651
        for i in 1..=n_i {
            for (c, v) in self.get_row(i, 1, n_e).into_iter().enumerate() {
                b_i[(i - 1) + c * n_i] = v;
            }
        }
        // :653-658
        let mut e_l = vec![T::zero(); n_e * n_e * n];
        let mut e_r = vec![T::zero(); n_e * n_e * n];
        for k in 1..=n {
            for i in 1..=n_e {
                let row = (k - 1) * n_e + i + n_i;
                let l = self.get_row(row, (k - 1) * n_e + 1, n_e);
                let r = self.get_row(row, k * n_e + 1, n_e);
                for c in 0..n_e {
                    let at = (i - 1) + c * n_e + (k - 1) * n_e * n_e;
                    e_l[at] = l[c];
                    e_r[at] = r[c];
                }
            }
        }
        // :660-662
        let mut b_o = vec![T::zero(); n_o * n_e];
        for i in 1..=n_o {
            let row = self.get_row(n * n_e + i + n_i, n * n_e + 1, n_e);
            for (c, v) in row.into_iter().enumerate() {
                b_o[(i - 1) + c * n_o] = v;
            }
        }
        write_all(
            hi,
            (n, n_e, n_i, n_o),
            &b_i,
            &self.scl_i,
            &b_o,
            &self.scl_o,
            &e_l,
            &e_r,
            &self.scl,
        )
    }
}

impl<T: DumpScalar> Sysmtx<T> {
    /// `dump(hi)`, the deferred procedure of `sysmtx_${S}$`
    /// (`gyre/gyre/src/matrix/sysmtx_m.fypp:130-136`).
    ///
    /// # Errors
    ///
    /// Read-only file.
    pub fn dump(&self, hi: &mut GroupRef<'_>) -> Result<(), GyreError> {
        match self {
            Self::Block(sm) => sm.dump(hi),
            Self::Band(sm) => sm.dump(hi),
        }
    }
}
