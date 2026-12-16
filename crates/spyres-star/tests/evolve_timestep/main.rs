// SPDX-License-Identifier: GPL-3.0-or-later
//! Integration test suite `evolve_timestep` for `spyres-star`.

#![forbid(unsafe_code)]

mod cov4a1_termination_and_dt_limits;
mod energy_accounting_151;
mod evolve_driver_618;
mod evolve_fidelity2;
mod newton_retry_semantics_152;
mod primary_state_and_micro_cache;
mod r2_star_step;
mod stage_handoff_reload;
mod stage_stepper_counters;
mod timestep_slots_616;
mod timestep_term_152;
