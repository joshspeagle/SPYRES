// SPDX-License-Identifier: GPL-3.0-or-later
//! End-of-run check for `1.4M_ms_op_mono`
//! (`star/test_suite/1.4M_ms_op_mono/src/run_star_extras.f90:91-103`).

use spyres_next_star::hooks::{Declaration, EndView, Ending, StarHooks};

use crate::own_check::{evaluate_checks, RangeCheck};

/// Declaration for `1.4M_ms_op_mono` (`src/run_star_extras.f90`).
pub const MS_OP_MONO_1_4M_DECL: Declaration = Declaration {
    extras_sha256:
        "0294d6e42e5f7173c7411e35ecb724ad8b7b057763a3426ebb24a6cc2c38b439",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &["profile columns dlnkap_dlnd and dlnkap_dlnT \
         (src/run_star_extras.f90:167-189)"],
};

/// Hook confirming `1.4M_ms_op_mono` evolved at least one step.
#[derive(Debug, Clone, Copy, Default)]
pub struct OpMonoCheck;

impl StarHooks for OpMonoCheck {
    fn declaration(&self) -> &Declaration {
        &MS_OP_MONO_1_4M_DECL
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let m = view.state.model_number;
        if m == 0 {
            return Ok(Some(evaluate_checks("1.4M_ms_op_mono", &[], &[])?));
        }
        Ok(Some(evaluate_checks(
            "1.4M_ms_op_mono",
            &[RangeCheck {
                name: "model_number",
                value: m as f64,
                low: 1.0,
                high: f64::MAX,
            }],
            &[],
        )?))
    }
}
