// SPDX-License-Identifier: GPL-3.0-or-later
//! Case hook for `adjust_net` (`src/run_star_extras.f90:79-88`): checks the
//! final species count (`62`) on part 2 and reports `num_isos`.

use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    StarHooks,
};

use crate::CaseValues;

/// Expected species count at the end of `inlist_adjust_net` (part 2).
pub const EXPECTED_SPECIES: usize = 62;

/// Declaration for `adjust_net`.
pub const ADJUST_NET_DECL: Declaration = Declaration {
    extras_sha256:
        "dc2f5da57abb3bdac33cfdb13978cface3eaa7686a929e3eb7171eb5bd55bd83",
    controls: &[ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("after_evolve"),
        reads: "src/run_star_extras.f90:79",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

/// Hook state for `adjust_net`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct AdjustNet {
    part: i64,
}

impl AdjustNet {
    /// Builds the hook from the case's `x_integer_ctrl(1)`.
    #[must_use]
    pub fn from_values(values: &dyn CaseValues) -> Self {
        let part = values
            .value("x_integer_ctrl(1)")
            .and_then(|s| s.trim().parse::<i64>().ok())
            .unwrap_or(0);
        Self { part }
    }

    /// Evaluates the part-2 end-of-run check (`src/run_star_extras.f90:79-88`).
    #[must_use]
    pub fn check_species(&self, species: usize) -> Option<Ending> {
        if self.part != 2 {
            return None;
        }
        let (line, verdict) = if species == EXPECTED_SPECIES {
            (
                format!("finished with expected number of species{species:3}"),
                CheckVerdict::Passed,
            )
        } else {
            (
                format!(
                    "finished with unexpected number of species{species:3}"
                ),
                CheckVerdict::Failed,
            )
        };
        #[allow(clippy::cast_precision_loss)]
        Some(Ending {
            values: vec![("num_isos", species as f64)],
            lines: vec![line],
            verdict,
        })
    }
}

impl StarHooks for AdjustNet {
    fn declaration(&self) -> &Declaration {
        &ADJUST_NET_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        Ok(self.check_species(view.species.n()))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn adjust_net_check_reports_expected_and_unexpected_species() {
        let h = AdjustNet { part: 2 };
        let ok = h.check_species(62).expect("part 2");
        assert_eq!(ok.values, vec![("num_isos", 62.0)]);
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        assert!(ok.lines[0].contains("expected number of species 62"));
        let bad = h.check_species(21).expect("part 2");
        assert_eq!(bad.values, vec![("num_isos", 21.0)]);
        assert_eq!(bad.verdict, CheckVerdict::Failed);
        assert!(bad.lines[0].contains("unexpected number of species 21"));
        assert!(AdjustNet { part: 1 }.check_species(62).is_none());
    }
}
