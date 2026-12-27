// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotational coefficients that follow `omega` within the transport of a
//! step (`#2394`).
//!
//! MESA forms the rotational coefficients once, from the `omega` at the
//! start of the try, and the transport of angular momentum then diffuses
//! `omega` with them over the whole step. With steps far longer than the
//! time the Spruit-Tayler dynamo needs to adjust, a face whose shear the
//! transport flattens keeps its full coefficient for the step, and a face
//! that had none keeps none, so the coefficients switch on and off from
//! cell to cell and step to step. Here the inputs of the coefficients that
//! the transport leaves unchanged (structure, microphysics, composition)
//! are held, and the coefficients are formed again from the current
//! `omega` before each substep of the transport. Each substep's `D_ST` and
//! `nu_ST` are limited against the previous substep's by MESA's time
//! smoothing (`rotation_mix_info.f90:191-220`), which then acts only as a
//! damping over the substep.

use std::collections::HashMap;
use std::sync::Mutex;

use spyres_const::MixingType;

use crate::rotation_coeffs::{
    rotation_mixing, RotMix, RotMixControls, RotMixInput, StPrevious,
};

macro_rules! owned_input {
    ($($f:ident),* $(,)?) => {
        /// The held inputs of the coefficients (MESA's units, per face or
        /// cell as [`RotMixInput`]), formed with the try's mixing
        /// information.
        #[derive(Debug)]
        pub struct FollowKit {
            $($f: Vec<f64>,)*
            mixing_type: Vec<MixingType>,
            r_center: f64,
            mstar_old: f64,
            /// `i_rot` (cm^2) on the try's radii, giving `j_rot = i_rot
            /// omega` for the coefficients.
            i_rot: Vec<f64>,
            controls: RotMixControls,
            kap: spyres_next_micro::KapConfig,
            /// The conduction opacity per `(zbar, log rho, log T)` bits;
            /// the held inputs ask for the same values at every substep.
            kap_cache: Mutex<HashMap<[u64; 3], f64>>,
            /// `(age, dt)` bits of the try.
            pub key: (u64, u64),
        }

        impl FollowKit {
            /// The kit of the try's inputs `x`, with `i_rot` (cm^2) on its
            /// radii.
            #[must_use]
            pub fn new(
                x: &RotMixInput,
                i_rot: &[f64],
                controls: &RotMixControls,
                kap: &spyres_next_micro::KapConfig,
                key: (u64, u64),
            ) -> Self {
                Self {
                    $($f: x.$f.to_vec(),)*
                    mixing_type: x.mixing_type.to_vec(),
                    r_center: x.r_center,
                    mstar_old: x.mstar_old,
                    i_rot: i_rot.to_vec(),
                    controls: controls.clone(),
                    kap: kap.clone(),
                    kap_cache: Mutex::new(HashMap::new()),
                    key,
                }
            }

            fn input<'a>(
                &'a self,
                omega: &'a [f64],
                j_rot: &'a [f64],
                dt: f64,
            ) -> RotMixInput<'a> {
                RotMixInput {
                    $($f: &self.$f,)*
                    mixing_type: &self.mixing_type,
                    omega,
                    j_rot,
                    r_center: self.r_center,
                    dt,
                    mstar_old: self.mstar_old,
                }
            }
        }
    };
}

owned_input!(
    r,
    m,
    q,
    lum,
    grad_t,
    grada_face,
    grav,
    cgrav,
    grad_density,
    grad_temperature,
    smoothed_brunt_b,
    tau,
    ln_t,
    rho,
    t,
    peos,
    csound,
    cp,
    cv,
    chi_rho,
    chi_t,
    abar,
    zbar,
    opacity,
    gamma1,
    eps_nuc,
    eps_nuc_neu_total,
    non_nuc_neu,
    dm,
    dq,
    d_mix_non_rotation,
);

impl FollowKit {
    /// The coefficients from `omega` (rad s^-1, per face), with `D_ST` and
    /// `nu_ST` limited against `prev` (the previous substep's, on the same
    /// faces) over the substep `dt` (s).
    ///
    /// # Errors
    /// `omega` of another length, or the coefficients' errors.
    pub fn coeffs(
        &self,
        omega: &[f64],
        dt: f64,
        prev: (&[f64], &[f64]),
    ) -> Result<RotMix, String> {
        if omega.len() != self.i_rot.len() {
            return Err(format!(
                "rotation follow: {} omega for {} faces",
                omega.len(),
                self.i_rot.len()
            ));
        }
        let j_rot: Vec<f64> =
            omega.iter().zip(&self.i_rot).map(|(w, i)| w * i).collect();
        let x = self.input(omega, &j_rot, dt);
        let st = StPrevious {
            dq: &self.dq,
            d_st_start: prev.0,
            nu_st_start: prev.1,
            active: true,
        };
        let kap_cond = |zbar: f64, lg_rho: f64, lg_t: f64| {
            let key = [zbar.to_bits(), lg_rho.to_bits(), lg_t.to_bits()];
            if let Some(v) = self
                .kap_cache
                .lock()
                .ok()
                .and_then(|c| c.get(&key).copied())
            {
                return Ok(v);
            }
            let v = spyres_kap::conduction::do_electron_conduction(
                &self.kap, zbar, lg_rho, lg_t,
            )
            .map(|v| v.0)
            .map_err(|e| e.to_string())?;
            if let Ok(mut c) = self.kap_cache.lock() {
                c.insert(key, v);
            }
            Ok(v)
        };
        rotation_mixing(&x, &self.controls, &st, &kap_cond)
    }
}
