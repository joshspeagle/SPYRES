// SPDX-License-Identifier: GPL-3.0-only
//! GYRE rotation models: the abstract `rot_${S}$` interface (`rot/rot_m.fypp`),
//! `null_rot_${S}$` (`rot/null_rot_m.fypp`) and the factory
//! `rot_${S}$_` (`rot/rot_factory_m.fypp`), in the `rt`/`ct` instantiations
//! through [`Scalar`]. `tar_rot_m` needs `tar_fit_m` (HDF5 fit tables) and is
//! not ported yet, so the `TAR` branch of the factory returns
//! [`GyreError::Unported`].

use crate::par::{ModePar, RotPar};
use crate::scalar::Scalar;
use crate::GyreError;

/// The abstract `rot_${S}$` type (`rot_m.fypp`).
pub trait Rot<T: Scalar> {
    /// `l_e(Omega_rot, omega)`: the effective harmonic degree.
    fn l_e(&self, omega_rot: f64, omega: T) -> T;
    /// `lambda(Omega_rot, omega)`: the angular eigenvalue.
    fn lambda(&self, omega_rot: f64, omega: T) -> T;
}

/// `null_rot_${S}$` (`null_rot_m.fypp:34-100`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct NullRot {
    l: i32,
}

impl NullRot {
    /// `null_rot_${S}$_(md_p)` (`null_rot_m.fypp:68-81`).
    #[must_use]
    pub fn new(md_p: &ModePar) -> Self {
        Self { l: md_p.l }
    }
}

impl<T: Scalar> Rot<T> for NullRot {
    /// `l_e_${S}$_` (`null_rot_m.fypp:85-100`): `l_e = this%l`.
    fn l_e(&self, _omega_rot: f64, _omega: T) -> T {
        T::from_r(f64::from(self.l))
    }

    /// `lambda_${S}$_` (`null_rot_m.fypp:104-121`): the integer product
    /// `this%l*(this%l+1)`.
    fn lambda(&self, _omega_rot: f64, _omega: T) -> T {
        T::from_r(f64::from(self.l * (self.l + 1)))
    }
}

/// The `class(rot_${S}$)` a [`crate::context::Context`] holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum RotModel {
    /// `null_rot_${S}$`.
    Null(NullRot),
}

impl RotModel {
    /// `rot_${S}$_(md_p, rt_p)` (`rot_factory_m.fypp:60-81`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Unported`] for `TAR` (needs `tar_fit_m`);
    /// [`GyreError::Abort`] for an invalid `coriolis_method`.
    pub fn new(md_p: &ModePar, rt_p: &RotPar) -> Result<Self, GyreError> {
        match rt_p.coriolis_method.as_str() {
            "NULL" => Ok(Self::Null(NullRot::new(md_p))),
            "TAR" => Err(GyreError::Unported {
                what: "coriolis_method = 'TAR' (tar_rot_m, tar_fit_m)",
                at: "rot/rot_factory_m.fypp:71-72",
            }),
            _ => Err(GyreError::Abort("invalid coriolis_method")),
        }
    }

    /// Dispatch of `l_e`.
    #[must_use]
    pub fn l_e<T: Scalar>(&self, omega_rot: f64, omega: T) -> T {
        match self {
            Self::Null(r) => Rot::<T>::l_e(r, omega_rot, omega),
        }
    }

    /// Dispatch of `lambda`.
    #[must_use]
    pub fn lambda<T: Scalar>(&self, omega_rot: f64, omega: T) -> T {
        match self {
            Self::Null(r) => Rot::<T>::lambda(r, omega_rot, omega),
        }
    }
}
