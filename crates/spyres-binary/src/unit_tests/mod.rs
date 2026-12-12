// SPDX-License-Identifier: GPL-3.0-or-later
//! Crate-internal unit tests (`#[cfg(test)]`).

mod lib_oracles;
mod p9_completion;
mod physics_edd_wind;
mod physics_mdot_implicit;
mod step_driver;
mod step_irradiation;
mod step_retry_timestep;
mod step_timestep;
mod system_jdot;
mod system_rlof;
mod system_star_attempt;
mod system_system;
mod system_wind;


/// Sets the start-of-step values `set_start_of_step_info` latches before
/// `do_set_mdot` reads them (`star/private/evolve.f90:1784-1787`), for tests
/// that call the wind routines on a freshly loaded model.
pub(crate) fn seed_start_of_step_winds(m: &mut spyres_star::StarModel) {
    m.aux.step_hist.prev_ledd =
        Some(spyres_star::io::report::eval_ledd_erg_s(m));
    if m.nz > 0 {
        m.aux.step_hist.starting_t_center = Some(m.t[m.nz - 1]);
    }
}
