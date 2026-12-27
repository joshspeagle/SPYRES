// SPDX-License-Identifier: GPL-3.0-or-later
//! `Skye`'s ion offsets (`Skye_use_ion_offsets`, `skye.f90:372-374`) on the
//! engine's fast paths: MESA's phase separation turns them off
//! (`phase_separation.f90:110-111`), and the fast paths read the control
//! ([`FastEos::with_ion_offsets`]). With either value the fast paths give
//! the frozen cascade's values wherever they take the frozen `Skye` form
//! ([`SkyePhaseMode::Standard`]), within the existing `1e-12` of the
//! channels the engine reads, and the offsets change the energy and
//! nothing that the pressure or the phase carry. States on the combined
//! `FreeEOS` table route hold no `Skye` and are not compared.

#![allow(clippy::float_cmp, clippy::many_single_char_names)]

use spyres_chem::NuclideCatalog;
use spyres_eos::{EosConfig, I_LN_E, I_LN_PGAS, I_PHASE};
use spyres_next_eos::{FastEos, Route, SkyePhaseMode};

fn ids(names: &[&str]) -> Vec<usize> {
    let cat = NuclideCatalog::builtin_ref();
    names
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect()
}

#[test]
fn with_the_ion_offsets_off_the_fast_paths_give_the_frozen_cascades_values() {
    let ids = ids(&["c12", "o16", "ne22"]);
    let xa = [0.30, 0.68, 0.02];
    let on = FastEos::new(ids.clone())
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let off = on.with_ion_offsets(false).expect("EOS");
    assert!(!off.cfg().skye.skye_use_ion_offsets);
    assert!(on.cfg().skye.skye_use_ion_offsets);
    assert!(!off.smooth_blur_bypassed());
    // Any other non-default control sends every zone to the frozen
    // cascade.
    let mut cfg = *off.cfg();
    cfg.skye.mass_fraction_limit_for_skye *= 1.0 + 1e-12;
    let frozen = FastEos::with_config(ids.clone(), cfg)
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let mut d = EosConfig::default();
    d.skye.mass_fraction_limit_for_skye = cfg.skye.mass_fraction_limit_for_skye;
    let frozen_on = FastEos::with_config(ids, d)
        .expect("EOS")
        .with_phase_mode(SkyePhaseMode::Standard);
    let (mut n, mut energy_moved, mut solid, mut blend) = (0, 0, 0, 0);
    for i in 0..=28 {
        for j in 0..=20 {
            let ln_rho = (2.0 + 0.25 * f64::from(i)) * std::f64::consts::LN_10;
            let ln_t = (5.5 + 0.125 * f64::from(j)) * std::f64::consts::LN_10;
            let a = off.eval_zone(ln_rho, ln_t, &xa, 0).expect("off");
            if a.route == Route::Table {
                // The combined table fills only the channels the engine
                // reads, and holds no `Skye`.
                continue;
            }
            let b = frozen.eval_zone(ln_rho, ln_t, &xa, 0).expect("frozen");
            let c = on.eval_zone(ln_rho, ln_t, &xa, 0).expect("on");
            let e = frozen_on.eval_zone(ln_rho, ln_t, &xa, 0).expect("frozen");
            // The channels the engine reads, within
            // `new_eos_matches_frozen_within_1e_12_on_a_state_grid`'s bound
            // (`against_frozen.rs`; the compiled `Skye` derivatives and the
            // blend with the table round differently).
            for ch in [0, 1, 2, 4, 5, 6, 7, 8, 9] {
                for (x, y, which) in [
                    (a.res[ch], b.res[ch], "off"),
                    (c.res[ch], e.res[ch], "on"),
                ] {
                    assert!(
                        (x - y).abs() <= 1e-12 * y.abs().max(1.0),
                        "{i} {j} {which} channel {ch}: {x} {y}"
                    );
                }
            }
            blend += usize::from(a.route == Route::SkyeBlend);
            assert_eq!(c.res[I_LN_PGAS], a.res[I_LN_PGAS], "{i} {j}");
            assert_eq!(c.res[I_PHASE], a.res[I_PHASE], "{i} {j}");
            energy_moved += usize::from(c.res[I_LN_E] != a.res[I_LN_E]);
            solid += usize::from(a.res[I_PHASE] > 0.5);
            n += 1;
        }
    }
    eprintln!(
        "{n} Skye states ({blend} blended), energy moved in {energy_moved}, \
         {solid} solid"
    );
    assert!(
        energy_moved > n / 4,
        "the offsets act: {energy_moved} of {n}"
    );
    assert!(solid > 20, "solid states: {solid}");
}
