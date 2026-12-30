// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hooks for `radiative_levitation`
//! (`star/test_suite/radiative_levitation/src/run_star_extras.f90`):
//! `set_op_mono_factors` scales `fe56`'s monochromatic opacity by `x_ctrl(1)`
//! and `extras_after_evolve` checks the levitated iron-peak envelope.

use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    StarHooks,
};
use spyres_next_star::mlt::MixClass;
use spyres_next_star::species::Species;

use crate::CaseValues;

/// Declaration for `radiative_levitation` (`src/run_star_extras.f90`).
pub const RADIATIVE_LEVITATION_DECL: Declaration = Declaration {
    extras_sha256:
        "c731444e44de2fc618655f91ecd163acf2b51478411aaa092acf397830c4cde1",
    controls: &[ControlDecl {
        name: "x_ctrl(1)",
        usage: ControlUse::Hook("set_op_mono_factors"),
        reads: "src/run_star_extras.f90:56,57,58,72,129",
    }],
    not_written: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
};

/// Hook implementing `set_op_mono_factors` and the end-of-run envelope check
/// for `radiative_levitation`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RadiativeLevitation {
    /// `x_ctrl(1)`: multiplicative factor applied to `fe56` OP mono opacity
    /// (0 when unset, leaving `op_mono_factors` at default 1.0).
    pub fe56_factor: f64,
}

impl RadiativeLevitation {
    /// Parses `x_ctrl(1)` from `values` (`0.0` when unset).
    ///
    /// # Errors
    /// When `x_ctrl(1)` cannot be parsed as a finite non-negative real.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let fe56_factor = match values.value("x_ctrl(1)") {
            None => 0.0,
            Some(raw) => {
                let norm = raw.trim().replace(['d', 'D'], "e");
                let v = norm.parse::<f64>().map_err(|e| {
                    format!(
                        "radiative_levitation: cannot parse x_ctrl(1) = \
                         {raw:?}: {e}"
                    )
                })?;
                if !v.is_finite() || v < 0.0 {
                    return Err(format!(
                        "radiative_levitation: x_ctrl(1) = {v} must be finite \
                         and non-negative"
                    ));
                }
                v
            }
        };
        Ok(Self { fe56_factor })
    }
}

impl StarHooks for RadiativeLevitation {
    fn declaration(&self) -> &Declaration {
        &RADIATIVE_LEVITATION_DECL
    }

    fn op_mono_factors(
        &self,
        species: &Species,
    ) -> Result<Option<Vec<f64>>, String> {
        if self.fe56_factor <= 0.0 {
            return Ok(None);
        }
        let j = species.index("fe56").ok_or_else(|| {
            "radiative_levitation: failed to find fe56 in current net"
                .to_owned()
        })?;
        let mut factors = vec![1.0_f64; species.n()];
        factors[j] = self.fe56_factor;
        Ok(Some(factors))
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.fe56_factor <= 0.0 {
            return Ok(None);
        }
        let state = view.state;
        let nz = state.n_zones();
        let total: f64 = state.dm.iter().sum();
        if !(total > 0.0) || nz == 0 {
            return Ok(Some(Ending {
                values: Vec::new(),
                lines: vec!["radiative_levitation: empty model".to_owned()],
                verdict: CheckVerdict::Failed,
            }));
        }
        let mut sum_dq = 0.0_f64;
        let mut k_check = nz - 1;
        for k in 0..nz {
            if sum_dq > 1.0e-10 {
                k_check = k;
                break;
            }
            sum_dq += state.dm[k] / total;
        }
        let sp = view.species;
        let Some(fe56) = sp.index("fe56") else {
            return Ok(Some(Ending {
                values: Vec::new(),
                lines: vec![format!("missing fe56 at zone {}", k_check + 1)],
                verdict: CheckVerdict::Failed,
            }));
        };
        let Some(ni58) = sp.index("ni58") else {
            return Ok(Some(Ending {
                values: Vec::new(),
                lines: vec![format!("missing ni58 at zone {}", k_check + 1)],
                verdict: CheckVerdict::Failed,
            }));
        };
        let fe_k = state.x.get(fe56, k_check);
        let ni_k = state.x.get(ni58, k_check);
        let mut values = vec![("fe56_check", fe_k), ("ni58_check", ni_k)];
        let mix_ok = view
            .end_diags
            .and_then(|d| d.mixing_type.as_deref())
            .and_then(|m| m.get(k_check))
            .is_none_or(|&mt| mt == MixClass::Convective);
        if !mix_ok {
            let mt = view
                .end_diags
                .and_then(|d| d.mixing_type.as_deref())
                .and_then(|m| m.get(k_check))
                .copied();
            return Ok(Some(Ending {
                values,
                lines: vec![format!(
                    "bad mixing type at zone {}: {mt:?}",
                    k_check + 1
                )],
                verdict: CheckVerdict::Failed,
            }));
        }
        if fe_k < 2.0e-2 || ni_k < 7.0e-3 {
            return Ok(Some(Ending {
                values,
                lines: vec![format!(
                    "too little fe56 or ni58 at zone {}: fe56={fe_k:e}, \
                     ni58={ni_k:e}",
                    k_check + 1
                )],
                verdict: CheckVerdict::Failed,
            }));
        }
        let mut max_fe_ni = 0.0_f64;
        for k in 0..nz {
            let s = state.x.get(fe56, k) + state.x.get(ni58, k);
            if s > max_fe_ni {
                max_fe_ni = s;
            }
            if s > 0.8 {
                values.push(("max_fe56_plus_ni58", max_fe_ni));
                return Ok(Some(Ending {
                    values,
                    lines: vec![format!(
                        "a region dominated by fe56/ni58 has formed at zone \
                         {}: fe56={:e}, ni58={:e}",
                        k + 1,
                        state.x.get(fe56, k),
                        state.x.get(ni58, k)
                    )],
                    verdict: CheckVerdict::Failed,
                }));
            }
        }
        values.push(("max_fe56_plus_ni58", max_fe_ni));
        Ok(Some(Ending {
            values,
            lines: vec![
                "found expected effects of radiative levitation".to_owned()
            ],
            verdict: CheckVerdict::Passed,
        }))
    }
}

#[cfg(test)]
mod tests {
    use super::RadiativeLevitation;
    use crate::CaseValues;
    use spyres_next_star::hooks::StarHooks;
    use spyres_next_star::species::Species;

    struct OneVal(&'static str, &'static str);
    impl CaseValues for OneVal {
        fn value(&self, name: &str) -> Option<String> {
            (name == self.0).then(|| self.1.to_owned())
        }
    }

    #[test]
    fn from_values_parses_fortran_exponent_and_rejects_negative() {
        let h =
            RadiativeLevitation::from_values(&OneVal("x_ctrl(1)", "1.75d0"))
                .expect("parse");
        assert!((h.fe56_factor - 1.75).abs() < 1.0e-15);
        assert!(
            RadiativeLevitation::from_values(&OneVal("x_ctrl(1)", "-1.0"))
                .is_err()
        );
    }

    #[test]
    fn op_mono_factors_scales_only_fe56_and_requires_fe56_in_net() {
        let sp = Species::of_net_name("basic_plus_fe56_ni58.net")
            .expect("basic_plus_fe56_ni58.net");
        let h = RadiativeLevitation { fe56_factor: 1.75 };
        let f = h.op_mono_factors(&sp).expect("ok").expect("some");
        assert_eq!(f.len(), sp.n());
        let fe = sp.index("fe56").expect("fe56");
        for (i, &v) in f.iter().enumerate() {
            if i == fe {
                assert!((v - 1.75).abs() < 1.0e-15);
            } else {
                assert!((v - 1.0).abs() < 1.0e-15);
            }
        }
        let basic = Species::of_net_name("basic.net").expect("basic.net");
        assert!(h.op_mono_factors(&basic).is_err());
    }
}
