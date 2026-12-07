// SPDX-License-Identifier: GPL-3.0-only
//! GYRE rotation models: the abstract `rot_${S}$` interface (`rot/rot_m.fypp`),
//! `null_rot_${S}$` (`rot/null_rot_m.fypp`) and the factory
//! `rot_${S}$_` (`rot/rot_factory_m.fypp`), in the `rt`/`ct` instantiations
//! through [`Scalar`]. `tar_rot_m` needs `tar_fit_m` (HDF5 fit tables) and is
//! not ported yet, so the `TAR` branch of the factory returns
//! [`GyreError::Unported`].

use crate::cheb_fit_m::H5Read;
use crate::crmath::sqrt_c;
use crate::fcomplex::Cplx;
use crate::par::{ModePar, RotPar};
use crate::scalar::Scalar;
use crate::tar_fit_m::TarFit;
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

/// `tar_rot_${S}$` (`rot/tar_rot_m.fypp:34-159`): the rotation model of the
/// traditional approximation, built from a `tar_fit_t` read from a fit table.
/// It is not a [`RotModel`] variant: the fit tables are HDF5 files and the
/// reader backend is not decided, so the factory still returns
/// [`GyreError::Unported`] for `TAR`.
#[derive(Debug, Clone)]
pub struct TarRot {
    tf: TarFit,
    #[allow(dead_code)]
    l: i32,
    m: i32,
    #[allow(dead_code)]
    rossby: bool,
}

impl TarRot {
    /// The fit-table order `k` of `tar_rot_${S}$_` (`tar_rot_m.fypp:87-91`).
    #[must_use]
    pub fn fit_k(md_p: &ModePar, rt_p: &RotPar) -> i32 {
        if rt_p.rossby {
            -(md_p.l - md_p.m.abs() + 1)
        } else {
            md_p.l - md_p.m.abs()
        }
    }

    /// The fit-table path of `tar_rot_${S}$_` (`tar_rot_m.fypp:93-98`):
    /// `format(SP,'tar_fit.m',I0,'.k',I0,'.h5')` under
    /// `GYRE_DIR/data/tar/`.
    #[must_use]
    pub fn fit_path(gyre_dir: &str, md_p: &ModePar, rt_p: &RotPar) -> String {
        let k = Self::fit_k(md_p, rt_p);
        format!("{gyre_dir}/data/tar/tar_fit.m{:+}.k{:+}.h5", md_p.m, k)
    }

    /// `tar_rot_${S}$_(md_p, rt_p)` (`tar_rot_m.fypp:75-113`): reads the fit
    /// from the already opened table `hi` (see [`Self::fit_path`]).
    ///
    /// # Errors
    ///
    /// Errors of [`TarFit::read`].
    pub fn new(
        md_p: &ModePar,
        rt_p: &RotPar,
        hi: &mut dyn H5Read,
    ) -> Result<Self, GyreError> {
        let tf = TarFit::read(hi)?;
        Ok(Self {
            tf,
            l: md_p.l,
            m: md_p.m,
            rossby: rt_p.rossby,
        })
    }

    /// `lambda_r_` (`tar_rot_m.fypp:136-155`):
    /// `nu = 2*Omega_rot/(omega - m*Omega_rot)`, `tf%lambda(nu)`.
    ///
    /// # Errors
    ///
    /// Errors of [`TarFit::lambda_r`].
    pub fn lambda_r(
        &self,
        omega_rot: f64,
        omega: f64,
    ) -> Result<f64, GyreError> {
        let nu = 2.0 * omega_rot / (omega - f64::from(self.m) * omega_rot);
        self.tf.lambda_r(nu)
    }

    /// `l_e_r_` (`tar_rot_m.fypp:117-132`).
    ///
    /// # Errors
    ///
    /// Errors of [`Self::lambda_r`].
    pub fn l_e_r(&self, omega_rot: f64, omega: f64) -> Result<f64, GyreError> {
        Ok(
            0.5 * (-1.0
                + (1.0 + 4.0 * self.lambda_r(omega_rot, omega)?).sqrt()),
        )
    }

    /// `lambda_c_` (`tar_rot_m.fypp:136-155`).
    ///
    /// # Errors
    ///
    /// [`GyreError::Unported`]: `tf%lambda` for complex `nu` needs complex
    /// `atan`, which is not ported.
    pub fn lambda_c(
        &self,
        omega_rot: f64,
        omega: Cplx,
    ) -> Result<Cplx, GyreError> {
        let _nu = Cplx::real_div(
            2.0 * omega_rot,
            omega - Cplx::from_real(f64::from(self.m) * omega_rot),
        );
        self.tf.lambda_c()?;
        Err(GyreError::Unported {
            what: "complex tar_fit lambda",
            at: "tar/tar_fit_m.fypp:313-353",
        })
    }

    /// `l_e_c_` (`tar_rot_m.fypp:117-132`).
    ///
    /// # Errors
    ///
    /// As [`Self::lambda_c`].
    pub fn l_e_c(
        &self,
        omega_rot: f64,
        omega: Cplx,
    ) -> Result<Cplx, GyreError> {
        let lambda = self.lambda_c(omega_rot, omega)?;
        Ok(Cplx::real_mul(
            0.5,
            Cplx::from_real(-1.0)
                + sqrt_c(Cplx::from_real(1.0) + Cplx::real_mul(4.0, lambda)),
        ))
    }
}
