// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of the custom `other_eos` component level-0 blending
//! routines from `eos/private/eosdt_eval.f90` (`get_other_for_eosdt` `:273-313`
//! and `get_level0_for_eosdt` `:316-379`).

use crate::blend_dt::{combine_two_eos_components, EosConfig};
use crate::other::OtherEosHooks;
use crate::types::{
    EosError, EosEvalOutput, I_FRAC_HELM, NUM_EOS_FRAC_RESULTS,
};

/// Evaluates `rq% other_eos_component` and zeroes all `i_frac` channels
/// (`eos/private/eosdt_eval.f90:273-313`).
///
/// Returns `(output, skip = false)` on success.
///
/// # Errors
/// Propagates any [`EosError`] returned by `other.other_eos_component`.
#[allow(clippy::too_many_arguments)]
pub fn get_other_for_eosdt(
    other: &mut dyn OtherEosHooks,
    chem_id: &[usize],
    xa: &[f64],
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    species: usize,
) -> Result<(EosEvalOutput, bool), EosError> {
    let mut out = EosEvalOutput::zeros(species);
    other.other_eos_component(chem_id, xa, rho, log_rho, t, log_t, &mut out)?;
    let frac_end = I_FRAC_HELM + NUM_EOS_FRAC_RESULTS;
    out.res[I_FRAC_HELM..frac_end].fill(0.0);
    out.d_dlnd[I_FRAC_HELM..frac_end].fill(0.0);
    out.d_dln_t[I_FRAC_HELM..frac_end].fill(0.0);
    Ok((out, false))
}

/// Evaluates level 0 (`other_eos_component` blended into level 1 `fallback`)
/// (`eos/private/eosdt_eval.f90:316-379`).
///
/// When `use_other_eos_component` is false, delegates directly to `fallback`
/// (`alfa = 1.0`). When `other.other_eos_component` fails and
/// `cfg.okay_to_convert_ierr_to_skip` is true, returns `fallback()` cleanly;
/// otherwise propagates the error (`#169`, matching `:374-377`).
///
/// # Errors
/// Propagates errors from `other.other_eos_frac`, non-skipped
/// `other.other_eos_component`, or `fallback`.
#[allow(clippy::too_many_arguments)]
pub fn get_level0_for_eosdt<F>(
    cfg: &EosConfig,
    use_other_eos_component: bool,
    other: Option<&mut dyn OtherEosHooks>,
    chem_id: &[usize],
    xa: &[f64],
    rho: f64,
    log_rho: f64,
    t: f64,
    log_t: f64,
    species: usize,
    fallback: F,
) -> Result<EosEvalOutput, EosError>
where
    F: FnOnce() -> Result<EosEvalOutput, EosError>,
{
    let (alfa, d_alfa_dlog_t, d_alfa_dlog_rho, other_hook) =
        if use_other_eos_component {
            let hook = other.ok_or_else(|| EosError::InvalidState {
                context: "get_level0_for_eosdt",
                detail: String::from(
                    "use_other_eos_component is true without OtherEosHooks",
                ),
            })?;
            let (frac, d_frac_dlog_rho, d_frac_dlog_t) =
                hook.other_eos_frac(chem_id, xa, rho, log_rho, t, log_t)?;
            (1.0 - frac, -d_frac_dlog_t, -d_frac_dlog_rho, Some(hook))
        } else {
            (1.0, 0.0, 0.0, None)
        };

    if alfa >= 1.0 {
        return fallback();
    }

    let hook = other_hook.ok_or_else(|| EosError::InvalidState {
        context: "get_level0_for_eosdt",
        detail: String::from("missing OtherEosHooks for alfa < 1"),
    })?;
    let first_res =
        get_other_for_eosdt(hook, chem_id, xa, rho, log_rho, t, log_t, species);
    let out_1st = match first_res {
        Ok((out, skip)) => {
            if skip {
                return fallback();
            }
            out
        }
        Err(_) if cfg.okay_to_convert_ierr_to_skip => return fallback(),
        Err(err) => return Err(err),
    };

    if alfa <= 0.0 {
        return Ok(out_1st);
    }

    let out_2nd = fallback()?;
    Ok(combine_two_eos_components(
        alfa,
        d_alfa_dlog_t,
        d_alfa_dlog_rho,
        cfg.linear_blend,
        &out_1st,
        &out_2nd,
    ))
}

#[cfg(test)]
mod tests {
    use super::{get_level0_for_eosdt, get_other_for_eosdt};
    use crate::blend_dt::EosConfig;
    use crate::other::OtherEosHooks;
    use crate::types::{EosError, EosEvalOutput, I_FRAC_HELM, I_LN_PGAS};

    struct ConstOtherHook {
        frac: f64,
        val: f64,
    }

    impl OtherEosHooks for ConstOtherHook {
        fn other_eos_frac(
            &mut self,
            _chem_id: &[usize],
            _xa: &[f64],
            _rho: f64,
            _log10_rho: f64,
            _t: f64,
            _log10_t: f64,
        ) -> Result<(f64, f64, f64), EosError> {
            Ok((self.frac, 0.0, 0.0))
        }

        fn other_eos_component(
            &mut self,
            _chem_id: &[usize],
            _xa: &[f64],
            _rho: f64,
            _log10_rho: f64,
            _t: f64,
            _log10_t: f64,
            out: &mut EosEvalOutput,
        ) -> Result<(), EosError> {
            out.res[I_LN_PGAS] = self.val;
            out.res[I_FRAC_HELM] = 0.99;
            out.d_dlnd[I_FRAC_HELM] = 0.5;
            out.d_dln_t[I_FRAC_HELM] = 0.25;
            Ok(())
        }

        fn other_eos_results(
            &mut self,
            _chem_id: &[usize],
            _xa: &[f64],
            _rho: f64,
            _log10_rho: f64,
            _t: f64,
            _log10_t: f64,
            _out: &mut EosEvalOutput,
        ) -> Result<(), EosError> {
            Ok(())
        }
    }

    #[test]
    fn smoke_get_other_and_level0_for_eosdt() {
        let mut hook = ConstOtherHook {
            frac: 0.5,
            val: 10.0,
        };
        let (out, skip) =
            get_other_for_eosdt(&mut hook, &[1], &[1.0], 1.0, 0.0, 1e6, 6.0, 1)
                .unwrap();
        assert!(!skip);
        assert_eq!(out.res[I_LN_PGAS], 10.0);
        assert_eq!(out.res[I_FRAC_HELM], 0.0);
        assert_eq!(out.d_dlnd[I_FRAC_HELM], 0.0);
        assert_eq!(out.d_dln_t[I_FRAC_HELM], 0.0);

        let cfg = EosConfig::default();
        let blended = get_level0_for_eosdt(
            &cfg,
            true,
            Some(&mut hook),
            &[1],
            &[1.0],
            1.0,
            0.0,
            1e6,
            6.0,
            1,
            || {
                let mut fb = EosEvalOutput::zeros(1);
                fb.res[I_LN_PGAS] = 20.0;
                Ok(fb)
            },
        )
        .unwrap();
        assert!((blended.res[I_LN_PGAS] - 15.0).abs() < 1.0e-12);
    }
}
