// SPDX-License-Identifier: GPL-3.0-or-later
//! Population of the `&controls` keys wired by the controls-reader sweep
//! (`#1616`) for [`InlistBundle::populate_typed_structs`]: the
//! [`crate::controls::misc::MiscControls`] fields and the existing fields
//! the sweep started to read.

use crate::controls::StarError;
use crate::inlist::parser::InlistBundle;
use crate::inlist::populate::{map_bools, map_f64s, map_strs};

impl InlistBundle {
    /// Stores the sweep's `&controls` keys (`store_controls`,
    /// `star/private/ctrls_io.f90:767-2486`).
    pub(crate) fn populate_controls_misc(&mut self) -> Result<(), StarError> {
        let Some(ctrl) = self.sections.get("controls") else {
            return Ok(());
        };
        let m = &mut self.controls.misc;
        map_f64s!(
            "controls",
            ctrl,
            m,
            [
                v_drag_factor,
                v_drag,
                q_for_v_drag_full_off,
                q_for_v_drag_full_on,
                lgt_lo_for_set_new_abundances,
                lgt_hi_for_set_new_abundances,
                rsp2_min_lt_div_l_for_overshooting_mixing_type,
                rsp2_min_lc_div_l_for_convective_mixing_type,
            ]
        );
        map_bools!(
            "controls",
            ctrl,
            m,
            [
                fix_d_eos_dxa_partials,
                use_other_gradr_factor,
                use_other_energy_implicit,
            ]
        );
        map_strs!("controls", ctrl, m, [default_net_name]);
        let c = &mut self.controls;
        map_bools!(
            "controls",
            ctrl,
            c,
            [do_normalize_dqs_as_part_of_set_qs]
        );
        let o = &mut self.controls.output;
        map_bools!(
            "controls",
            ctrl,
            o,
            [report_dt_hard_limit_retries, report_min_dr_div_cs]
        );
        Ok(())
    }
}
