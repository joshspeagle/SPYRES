// SPDX-License-Identifier: GPL-3.0-or-later
//! End-of-run range checks for `semiconvection`
//! (`star/test_suite/semiconvection/src/run_star_extras.f90:86-107`).

use spyres_next_star::consts::{LN10, M_SUN};
use spyres_next_star::hooks::{
    CheckVerdict, Declaration, EndView, Ending, StarHooks,
};
use spyres_next_star::mlt::MixClass;

use crate::own_check::{
    enclosed_masses, evaluate_checks, mass_avg, mass_window, parse_fortran_f64,
    RangeCheck,
};
use crate::CaseValues;

/// Declaration for `semiconvection` (`src/run_star_extras.f90`).
pub const SEMICONVECTION_DECL: Declaration = Declaration {
    extras_sha256:
        "7d9f33814788dd6bdf45b8ef90d6df895e614f25ac4aafc0b8a759d9865aa468",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

fn mix_class_code(c: MixClass) -> f64 {
    match c {
        MixClass::None => 0.0,
        MixClass::Convective => 1.0,
        MixClass::Overshoot => 2.0,
        MixClass::Semiconvective => 3.0,
        MixClass::Thermohaline => 4.0,
        MixClass::Rotation => 5.0,
        MixClass::Minimum => 7.0,
        MixClass::Crystallized => -1.0,
        MixClass::PhaseSeparation => 10.0,
    }
}

/// Hook implementing `semiconvection`'s `extras_after_evolve` range checks.
///
/// MESA's check requires semiconvective mixing at `0.135 Msun`, which only
/// exists when `&controls` enables both `use_Ledoux_criterion = .true.` and
/// `alpha_semiconvection > 0`. When semiconvection is disabled (e.g.
/// `inlist_to_ZAMS`), MESA's check lines are still printed but the verdict is
/// [`CheckVerdict::None`].
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct SemiconvectionCheck {
    /// Whether `use_Ledoux_criterion = .true.` and
    /// `alpha_semiconvection > 0` in the part's `&controls`.
    pub semiconvection_enabled: bool,
}

impl SemiconvectionCheck {
    /// Creates a new hook with explicit active/inactive guard state.
    #[must_use]
    pub const fn new(semiconvection_enabled: bool) -> Self {
        Self {
            semiconvection_enabled,
        }
    }

    /// Builds [`SemiconvectionCheck`] from `&controls`: active only when
    /// `use_Ledoux_criterion = .true.` and `alpha_semiconvection > 0`.
    #[must_use]
    pub fn from_values(values: &dyn CaseValues) -> Self {
        let ledoux = values
            .value("use_ledoux_criterion")
            .or_else(|| values.value("use_Ledoux_criterion"))
            .is_some_and(|raw| {
                let t = raw.trim();
                t.eq_ignore_ascii_case(".true.")
                    || t.eq_ignore_ascii_case("true")
                    || t.eq_ignore_ascii_case(".t.")
                    || t.eq_ignore_ascii_case("t")
            });
        let alpha_sc = values
            .value("alpha_semiconvection")
            .and_then(|raw| parse_fortran_f64(&raw))
            .unwrap_or(0.0);
        Self {
            semiconvection_enabled: ledoux
                && alpha_sc.is_finite()
                && alpha_sc > 0.0,
        }
    }
}

impl StarHooks for SemiconvectionCheck {
    fn declaration(&self) -> &Declaration {
        &SEMICONVECTION_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let s = view.state;
        let m_g = enclosed_masses(s);
        let mut checks = Vec::new();
        let mut missing = Vec::new();
        let mut k1 = None;
        let mut k2 = None;
        let mut k3 = None;
        for (k, &m) in m_g.iter().enumerate().rev() {
            if m > 0.125 * M_SUN && k1.is_none() {
                k1 = Some(k);
            }
            if m > 0.135 * M_SUN && k2.is_none() {
                k2 = Some(k);
            }
            if m > 0.145 * M_SUN && k3.is_none() {
                k3 = Some(k);
            }
        }
        let mt = view.end_diags.and_then(|d| d.mixing_type.as_deref());
        for (label, idx, want) in [
            ("mixing_type_0.125", k1, MixClass::Convective),
            ("mixing_type_0.135", k2, MixClass::Semiconvective),
            ("mixing_type_0.145", k3, MixClass::None),
        ] {
            match (mt, idx) {
                (Some(types), Some(k)) if k < types.len() => {
                    let w = mix_class_code(want);
                    checks.push(RangeCheck {
                        name: label,
                        value: mix_class_code(types[k]),
                        low: w,
                        high: w,
                    });
                }
                _ => missing.push(label),
            }
        }
        if let Some((ks, kc)) = mass_window(&m_g, 0.135, 0.145) {
            checks.push(RangeCheck {
                name: "avg_logT_0.135_0.145",
                value: mass_avg(&s.ln_t, &s.dm, ks, kc) / LN10,
                low: 7.15,
                high: 7.31,
            });
            checks.push(RangeCheck {
                name: "avg_logRho_0.135_0.145",
                value: mass_avg(&s.ln_rho, &s.dm, ks, kc) / LN10,
                low: 1.75,
                high: 1.80,
            });
        } else {
            missing.push("avg_window_0.135_0.145");
        }
        let mut ending = evaluate_checks("semiconvection", &checks, &missing)?;
        if !self.semiconvection_enabled {
            let note = "semiconvection: use_Ledoux_criterion = .false. or \
                        alpha_semiconvection <= 0; end check not judged";
            eprintln!("{note}");
            ending.lines.push(note.to_owned());
            ending.verdict = CheckVerdict::None;
        }
        Ok(Some(ending))
    }
}
