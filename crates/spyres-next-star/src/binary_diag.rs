// SPDX-License-Identifier: GPL-3.0-or-later
//! Stellar diagnostics read by coupled binary evolution (`#2205`, P13 Step 2).
//!
//! - [`conv_core_and_env_q`]: convective core and envelope mass fractions
//!   (`qconv_core`, `qconv_env`) matching MESA's `check_jdot_mb_conditions`
//!   (`binary/private/binary_jdot.f90:201-245`).

use spyres_next_engine::state::{Derived, State};
use spyres_next_num::Exact;

use crate::conv_speed::MLT_VC;
use crate::mixinfo::MixTable;
use crate::mixing::face_profile_with;
use crate::mlt::{Convection, MixClass, MltOption};
use crate::physics::face_masses;

/// Computes `(qconv_core, qconv_env)` (dimensionless mass fractions of
/// `xmstar`) for magnetic-braking eligibility, transcribing MESA's
/// `check_jdot_mb_conditions` (`binary/private/binary_jdot.f90:201-245`).
///
/// Convective classification priority:
/// 1. `mix_table` when supplied with length matching `state.n_zones()`
///    (`MixClass::Convective`);
/// 2. the solved convective speeds (`MLT_VC`) under [`MltOption::Tdc`] when
///    present with matching length (`vc[k] > 0.0`);
/// 3. [`face_profile_with`] evaluated on `(state, derived, conv)`.
///
/// Callers implementing MESA `26.4.1` timing should snapshot this from the
/// start-of-step accepted `(state, derived)` before `try_step`
/// (`recalc_mix_info_after_evolve = .false.`).
#[must_use]
pub fn conv_core_and_env_q(
    state: &State,
    derived: &Derived,
    conv: Convection,
    mix_table: Option<&MixTable>,
    qlim_rad_core: f64,
    qlim_conv_env: f64,
) -> (f64, f64) {
    let nz = state.n_zones();
    if nz == 0 {
        return (0.0, 0.0);
    }

    let (q, dq, is_conv): (Vec<f64>, Vec<f64>, Vec<bool>) = if let Some(t) =
        mix_table.filter(|t| {
            t.class.len() == nz && t.q.len() == nz && t.dq.len() == nz
        }) {
        (
            t.q.clone(),
            t.dq.clone(),
            t.class.iter().map(|c| *c == MixClass::Convective).collect(),
        )
    } else {
        let m_face = face_masses(&state.dm);
        let xmstar = m_face[0];
        if !(xmstar.is_finite() && xmstar > 0.0) {
            return (0.0, 0.0);
        }
        let q: Vec<f64> = m_face.iter().map(|m| m / xmstar).collect();
        let dq: Vec<f64> = state.dm.iter().map(|dm| dm / xmstar).collect();
        let is_conv: Vec<bool> = match conv.option {
            MltOption::Tdc(_) => {
                if let Some(f) =
                    state.field(MLT_VC).filter(|f| f.values.len() == nz)
                {
                    f.values.iter().map(|v| *v > 0.0).collect()
                } else {
                    face_profile_with::<Exact>(state, derived, conv, &[])
                        .into_iter()
                        .map(|(_, _, class)| class == MixClass::Convective)
                        .collect()
                }
            }
            MltOption::Henyey | MltOption::Cox => {
                face_profile_with::<Exact>(state, derived, conv, &[])
                    .into_iter()
                    .map(|(_, _, class)| class == MixClass::Convective)
                    .collect()
            }
        };
        (q, dq, is_conv)
    };

    // Inner (core) convective fraction, walking from centre (nz - 1) outward.
    let mut qconv_core = 0.0;
    for k in (0..nz).rev() {
        if q[k] > qlim_rad_core && (qconv_core == 0.0 || !is_conv[k]) {
            break;
        }
        if is_conv[k] {
            qconv_core += dq[k];
        }
    }

    // Outer (envelope) convective fraction, walking from surface (0) inward.
    let mut qconv_env = 0.0;
    for k in 0..nz {
        if q[k] < qlim_conv_env && (qconv_env == 0.0 || !is_conv[k]) {
            break;
        }
        if is_conv[k] {
            qconv_env += dq[k];
        }
    }

    (qconv_core, qconv_env)
}
