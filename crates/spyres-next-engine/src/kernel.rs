// SPDX-License-Identifier: GPL-3.0-or-later
//! The shape of a physics kernel: a pure per-zone or per-face function
//! generic over the scalar type.
//!
//! A kernel takes its inputs by value and returns its outputs; it never
//! holds a reference to the state, so the driver can gather zones into
//! chunks, run them in parallel or in SIMD lanes, and evaluate the same
//! kernel with plain values (residual only) or with a derivative carrier
//! (residual and Jacobian blocks). Kernels branch only through
//! [`spyres_next_num::Real::select`] or on a per-zone regime tag computed
//! once per step outside the kernel.
//!
//! Prototype: `P-KERN` (the convection face kernel with implicit-function
//! partials, stencil row assembly, structure-of-arrays EOS).

use spyres_next_num::Real;

/// The primary unknowns of one zone as scalars of type `R`.
///
/// Units as in [`crate::state::State`].
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct ZoneSample<R> {
    /// Zone index (`0` at the surface).
    pub k: usize,
    /// Cell mass (g); never differentiated.
    pub dm: f64,
    /// ln(rho / g cm^-3).
    pub ln_rho: R,
    /// ln(T / K).
    pub ln_t: R,
    /// ln(r / cm) at the outer face.
    pub ln_r: R,
    /// Luminosity at the outer face (erg s^-1).
    pub lum: R,
}

/// A pure kernel evaluated per zone (or per face, with face inputs).
///
/// Contract: `eval` is a pure function of `input` and of the kernel's own
/// read-only parameters; it allocates nothing and does not branch on
/// [`Real::val`]. The same definition serves the `exact` and `fast`
/// policies (through `R::Policy`) and every derivative carrier.
pub trait ZoneKernel: Send + Sync {
    /// Inputs for one zone or face.
    type Input<R: Real>: Copy;
    /// Outputs for one zone or face.
    type Output<R: Real>;

    /// Evaluates the kernel.
    fn eval<R: Real>(&self, input: Self::Input<R>) -> Self::Output<R>;
}

#[cfg(test)]
mod tests {
    use super::{ZoneKernel, ZoneSample};
    use spyres_next_num::{Exact, Plain, Real};

    /// Radiation pressure `a T^4 / 3` in dyn cm^-2 from `ln T`.
    struct RadiationPressure;

    impl ZoneKernel for RadiationPressure {
        type Input<R: Real> = ZoneSample<R>;
        type Output<R: Real> = R;

        fn eval<R: Real>(&self, z: ZoneSample<R>) -> R {
            const A_RAD: f64 = 7.565_733_250_331_63e-15; // erg cm^-3 K^-4
            R::cst(A_RAD / 3.0) * (R::cst(4.0) * z.ln_t).exp()
        }
    }

    #[test]
    fn kernel_evaluates_on_plain_values_under_a_policy() {
        let z = ZoneSample {
            k: 0,
            dm: 1.0,
            ln_rho: Plain::<Exact>::new(0.0),
            ln_t: Plain::new(0.0),
            ln_r: Plain::new(0.0),
            lum: Plain::new(0.0),
        };
        assert_eq!(
            RadiationPressure.eval(z).val(),
            7.565_733_250_331_63e-15 / 3.0
        );
    }
}
