// SPDX-License-Identifier: GPL-3.0-only
//! GYRE tidal `context_t` constructor (`tide/tidal_context_m.fypp`).

use crate::constants::GyreConstants;
use crate::context::Context;
use crate::grid::Grid;
use crate::model::EvolModel;
use crate::orbit_par_m::OrbitPar;
use crate::par::{ModePar, OscPar, RotPar};
use crate::powi::powi_const;
use crate::GyreError;

/// `context_t_(ml, gr, md_p, or_p, os_p, rt_p)` (`:56-100`): when the
/// rotation rate follows the orbit, convert it to a uniform rate in the
/// orbital frequency units, then construct the context.
///
/// # Errors
///
/// `invalid Omega_rot_units` (`@:ABORT`, `:87`) and the errors of
/// [`Context::new`].
pub fn context_t_<'a>(
    ml: &'a EvolModel,
    k: &'a GyreConstants,
    gr: &Grid,
    md_p: &ModePar,
    or_p: &OrbitPar,
    os_p: &OscPar,
    rt_p: &RotPar,
) -> Result<Context<'a>, GyreError> {
    let mut rt_p_ = rt_p.clone();
    if rt_p.omega_rot_source == "ORBIT" {
        let scale = match rt_p.omega_rot_units.as_str() {
            "SYNC" => or_p.omega_orb,
            "PSEUDO-SYNC" => {
                let e = or_p.e;
                or_p.omega_orb
                    * (1.0
                        + 15.0 * powi_const(e, 2)? / 2.0
                        + 45.0 * powi_const(e, 4)? / 8.0
                        + 5.0 * powi_const(e, 6)? / 16.0)
                    / ((1.0
                        + 3.0 * powi_const(e, 2)?
                        + 3.0 * powi_const(e, 4)? / 8.0)
                        * powi_const((1.0 - powi_const(e, 2)?).sqrt(), 3)?)
            }
            _ => return Err(GyreError::Abort("invalid Omega_rot_units")),
        };
        rt_p_.omega_rot_source = "UNIFORM".into();
        rt_p_.omega_rot = rt_p.omega_rot * scale;
        rt_p_.omega_rot_units.clone_from(&or_p.omega_orb_units);
    }
    Context::new(ml, k, gr, md_p, os_p, &rt_p_)
}
