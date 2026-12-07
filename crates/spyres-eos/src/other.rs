// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim port of `eos/other/other_eos.f90` (`null_other_eos_frac`,
//! `null_other_eos_component`, `null_other_eos_results`) and pluggable trait
//! interface for custom equation-of-state hooks.

use crate::types::{
    EosError, EosEvalOutput, NUM_EOS_BASIC_RESULTS, NUM_EOS_D_DXA_RESULTS,
};

/// Pluggable hooks mirroring upstream `other_eos` procedure pointers
/// (`eos/other/other_eos.f90:20-48`, `eos/public/eos_def.f90:30-84`).
pub trait OtherEosHooks {
    /// Returns `(frac, dfrac_dlogRho, dfrac_dlogT, ierr)` defining the blend
    /// fraction in `[0, 1]` of the custom EOS component.
    fn other_eos_frac(
        &mut self,
        chem_id: &[usize],
        xa: &[f64],
        rho: f64,
        log10_rho: f64,
        t: f64,
        log10_t: f64,
    ) -> Result<(f64, f64, f64), EosError>;

    /// Evaluates the full replacement custom EOS component into `out`.
    ///
    /// # Errors
    /// Returns [`EosError`] when the component hook signals a failure.
    fn other_eos_component(
        &mut self,
        chem_id: &[usize],
        xa: &[f64],
        rho: f64,
        log10_rho: f64,
        t: f64,
        log10_t: f64,
        out: &mut EosEvalOutput,
    ) -> Result<(), EosError>;

    /// Post-processes evaluated EOS outputs right before return.
    ///
    /// # Errors
    /// Returns [`EosError`] when post-processing signals a failure.
    fn other_eos_results(
        &mut self,
        chem_id: &[usize],
        xa: &[f64],
        rho: f64,
        log10_rho: f64,
        t: f64,
        log10_t: f64,
        out: &mut EosEvalOutput,
    ) -> Result<(), EosError>;
}

/// Default no-op hook implementation backing [`OtherEosHooks`].
#[derive(Debug, Default, Clone, Copy)]
pub struct DefaultOtherEos;

impl OtherEosHooks for DefaultOtherEos {
    fn other_eos_frac(
        &mut self,
        chem_id: &[usize],
        xa: &[f64],
        rho: f64,
        log10_rho: f64,
        t: f64,
        log10_t: f64,
    ) -> Result<(f64, f64, f64), EosError> {
        let mut ierr = None;
        let (frac, d_rho, d_t) = null_other_eos_frac(
            chem_id, xa, rho, log10_rho, t, log10_t, &mut ierr,
        );
        Ok((frac, d_rho, d_t))
    }

    fn other_eos_component(
        &mut self,
        chem_id: &[usize],
        xa: &[f64],
        rho: f64,
        log10_rho: f64,
        t: f64,
        log10_t: f64,
        out: &mut EosEvalOutput,
    ) -> Result<(), EosError> {
        let mut ierr = None;
        let msg = null_other_eos_component(
            chem_id, xa, rho, log10_rho, t, log10_t, out, &mut ierr,
        );
        Err(EosError::InvalidState {
            context: "null_other_eos_component",
            detail: msg,
        })
    }

    fn other_eos_results(
        &mut self,
        chem_id: &[usize],
        xa: &[f64],
        rho: f64,
        log10_rho: f64,
        t: f64,
        log10_t: f64,
        out: &mut EosEvalOutput,
    ) -> Result<(), EosError> {
        let mut ierr = None;
        null_other_eos_results(
            chem_id, xa, rho, log10_rho, t, log10_t, out, &mut ierr,
        );
        Ok(())
    }
}

/// Default `other_eos_frac` stub (`eos/other/other_eos.f90:50-88`).
///
/// Sets `frac = 1.0`, `dfrac_dlogRho = 0.0`, `dfrac_dlogT = 0.0`, and leaves
/// `ierr` unmodified verbatim matching upstream (`#169`).
#[must_use]
pub fn null_other_eos_frac(
    _chem_id: &[usize],
    _xa: &[f64],
    _rho: f64,
    _log10_rho: f64,
    _t: f64,
    _log10_t: f64,
    _ierr: &mut Option<i32>,
) -> (f64, f64, f64) {
    (1.0, 0.0, 0.0)
}

/// Default `other_eos_component` stub (`eos/other/other_eos.f90:91-136`).
///
/// Zeroes `out.res`, `out.d_dlnd`, `out.d_dln_t`, and `out.d_dxa`, sets
/// `*ierr = Some(-1)`, and returns `'no implementation for other_eos'`.
pub fn null_other_eos_component(
    _chem_id: &[usize],
    _xa: &[f64],
    _rho: f64,
    _log10_rho: f64,
    _t: f64,
    _log10_t: f64,
    out: &mut EosEvalOutput,
    ierr: &mut Option<i32>,
) -> String {
    out.res = [0.0; NUM_EOS_BASIC_RESULTS];
    out.d_dlnd = [0.0; NUM_EOS_BASIC_RESULTS];
    out.d_dln_t = [0.0; NUM_EOS_BASIC_RESULTS];
    out.d_dxa.fill([0.0; NUM_EOS_D_DXA_RESULTS]);
    *ierr = Some(-1);
    String::from("no implementation for other_eos")
}

/// Default `other_eos_results` stub (`eos/other/other_eos.f90:139-178`).
///
/// Leaves `out` and `ierr` unmodified verbatim matching upstream (`#169`).
pub fn null_other_eos_results(
    _chem_id: &[usize],
    _xa: &[f64],
    _rho: f64,
    _log10_rho: f64,
    _t: f64,
    _log10_t: f64,
    _out: &mut EosEvalOutput,
    _ierr: &mut Option<i32>,
) {
}

#[cfg(test)]
mod tests {
    use super::{
        null_other_eos_component, null_other_eos_frac, null_other_eos_results,
        DefaultOtherEos, OtherEosHooks,
    };
    use crate::types::EosEvalOutput;

    #[test]
    fn smoke_other_eos_null_stubs() {
        let mut ierr = None;
        let (frac, d_rho, d_t) =
            null_other_eos_frac(&[1], &[1.0], 1.0, 0.0, 1e6, 6.0, &mut ierr);
        assert_eq!((frac, d_rho, d_t), (1.0, 0.0, 0.0));
        assert_eq!(ierr, None);

        let mut out = EosEvalOutput::zeros(2);
        out.res[0] = 42.0;
        out.d_dxa[0] = [1.0, 2.0];
        null_other_eos_results(
            &[1, 2],
            &[0.7, 0.3],
            1.0,
            0.0,
            1e6,
            6.0,
            &mut out,
            &mut ierr,
        );
        assert_eq!(out.res[0], 42.0);
        assert_eq!(ierr, None);

        let msg = null_other_eos_component(
            &[1, 2],
            &[0.7, 0.3],
            1.0,
            0.0,
            1e6,
            6.0,
            &mut out,
            &mut ierr,
        );
        assert_eq!(msg, "no implementation for other_eos");
        assert_eq!(ierr, Some(-1));
        assert_eq!(out.res[0], 0.0);
        assert_eq!(out.d_dxa[0], [0.0, 0.0]);

        let mut hooks = DefaultOtherEos;
        assert!(hooks
            .other_eos_component(&[1], &[1.0], 1.0, 0.0, 1e6, 6.0, &mut out)
            .is_err());
    }
}
