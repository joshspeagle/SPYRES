// SPDX-License-Identifier: GPL-3.0-or-later
//! Extracted unit tests from `mix/mixing_state.rs`.

use crate::mix::mixing_state::{MixingAuxState, MixingPrimarySnapshot};

#[test]
fn test_restore_pre_hydro_keeps_the_steps_gradt_excess_alpha_old_777() {
    let mut live = MixingAuxState::new(4);
    live.gradt_excess_alpha = 0.5;
    live.gradt_excess_alpha_old = 0.25;
    live.crystal_core_boundary_mass_old = 1.5;
    let mut snap = MixingPrimarySnapshot::default();
    snap.capture_from(&live);
    // This step's `new_generation` copy runs after the snapshot.
    live.gradt_excess_alpha_old = 0.75;
    live.crystal_core_boundary_mass_old = 2.5;
    live.gradt_excess_alpha = 0.9;
    snap.restore_pre_hydro(&mut live);
    assert_eq!(live.gradt_excess_alpha.to_bits(), 0.5_f64.to_bits());
    assert_eq!(live.gradt_excess_alpha_old.to_bits(), 0.75_f64.to_bits());
    assert_eq!(
        live.crystal_core_boundary_mass_old.to_bits(),
        2.5_f64.to_bits()
    );
}

#[test]
fn test_862_retry_snapshot_keeps_cz_top_and_bot_mass_across_restores() {
    let mut live = MixingAuxState::new(4);
    live.cz_top_mass = vec![1.1, 2.2];
    live.cz_bot_mass = vec![0.3, 0.4];
    let mut snap = MixingPrimarySnapshot::default();
    snap.capture_from(&live);

    // Retry path that updated `cz_top_mass`/`cz_bot_mass` via `set_cz_bdy_mass`
    // and then skips rebuilding them must retain the updated masses across
    // `restore_pre_hydro` and `restore_post_hydro` (#862).
    live.cz_top_mass = vec![3.3, 4.4, 5.5];
    live.cz_bot_mass = vec![0.7, 0.8, 0.9];
    snap.restore_pre_hydro(&mut live);
    assert_eq!(live.cz_top_mass, vec![3.3, 4.4, 5.5]);
    assert_eq!(live.cz_bot_mass, vec![0.7, 0.8, 0.9]);
    snap.restore_post_hydro(&mut live);
    assert_eq!(live.cz_top_mass, vec![3.3, 4.4, 5.5]);
    assert_eq!(live.cz_bot_mass, vec![0.7, 0.8, 0.9]);
}
