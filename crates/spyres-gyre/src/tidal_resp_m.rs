// SPDX-License-Identifier: GPL-3.0-only
//! GYRE tidal response (`tide/tidal_resp_m.fypp`): the tide classification.
//!
//! `eval_resp` and `setup_tides_` need `tide_par_t`, `resp_t`, the
//! single-segment `sad_bvp_t` and `tnad_bvp_t`, inhomogeneous `wave_t` and
//! multi-spec grid refinement, none of which the crate has; they are not
//! ported.

use crate::context::Context;
use crate::grid::Grid;
use crate::GyreError;

/// `NO_TIDE` (`tidal_resp_m.fypp:57`).
pub const NO_TIDE: i32 = 0;
/// `DYNAMIC_TIDE` (`:58`).
pub const DYNAMIC_TIDE: i32 = 1;
/// `STATIC_TIDE` (`:59`).
pub const STATIC_TIDE: i32 = 2;
/// `MIXED_TIDE` (`:60`).
pub const MIXED_TIDE: i32 = 3;

/// `classify_tide_(cx, gr, td_p, omega)` (`:382-417`); `omega_c_thresh` is
/// `td_p%omega_c_thresh`.
///
/// # Errors
///
/// Model-evaluation errors from [`Context::omega_rot`].
pub fn classify_tide_(
    cx: &Context<'_>,
    gr: &Grid,
    omega_c_thresh: f64,
    omega: f64,
) -> Result<i32, GyreError> {
    let mut omega_c = Vec::with_capacity(gr.pt.len());
    for pt in &gr.pt {
        let omega_rot = cx.omega_rot(*pt)?;
        omega_c.push(cx.omega_c_r(omega_rot, omega));
    }
    if omega_c.iter().all(|w| w.abs() > omega_c_thresh) {
        Ok(DYNAMIC_TIDE)
    } else if omega_c.iter().all(|w| w.abs() <= omega_c_thresh) {
        Ok(STATIC_TIDE)
    } else {
        Ok(MIXED_TIDE)
    }
}
