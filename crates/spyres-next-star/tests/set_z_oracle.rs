// SPDX-License-Identifier: GPL-3.0-or-later
//! `change_Z` / `change_initial_Z` ([`spyres_next_star::init_mod::set_z`],
//! MESA's `set_z`, `star/private/adjust_xyz.f90:1223-1353`) against the
//! frozen engine's `set_z` (`spyres_star::init::relax_comp::set_z`), the
//! bit-identical port of MESA `26.4.1`, on the start of
//! `star/20M_z2m2_high_rotation`: `20M.mod` (Z = 0.01) moved to
//! `approx21_cr60_plus_co56.net` and scaled to Z = 0.02, as the case asks.
//! `MESA_DIR` names the test-inputs bundle.

use std::path::PathBuf;

use spyres_chem::NuclideCatalog;
use spyres_next_star::init_mod::{load_mod_file, set_z, StartOverrides};
use spyres_next_star::species::Species;
use spyres_star::{StarControls, StarJobControls, StarModel};

const NET: &str = "approx21_cr60_plus_co56.net";

fn require_zero_skips() -> bool {
    !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0")
}

fn model_path() -> Option<PathBuf> {
    let p = std::env::var_os("MESA_DIR").map(|d| {
        PathBuf::from(d).join("star/test_suite/20M_z2m2_high_rotation/20M.mod")
    });
    let p = p.filter(|p| p.is_file());
    if p.is_none() {
        assert!(
            !require_zero_skips(),
            "MESA_DIR unset: set it to the test-inputs bundle, or \
             SPYRES_REQUIRE_ZERO_SKIPS=0 to skip"
        );
        eprintln!("SKIPPED: MESA_DIR unset");
    }
    p
}

#[test]
fn change_initial_z_scales_the_20m_start_as_the_frozen_engine_bit_for_bit() {
    let Some(path) = model_path() else { return };
    let sp = Species::of_net_name(NET).expect("species");
    let ov = StartOverrides {
        net_change: true,
        ..StartOverrides::default()
    };
    let loaded = load_mod_file(&path, &sp, &ov).expect("load");
    let nz = loaded.state.n_zones();
    let ns = sp.names().len();
    // The frozen engine's model with the same cells and fractions.
    let cat = NuclideCatalog::builtin_ref();
    let chem_id = sp
        .names()
        .iter()
        .map(|n| cat.get_nuclide_index(n).expect("nuclide"))
        .collect();
    let mut fm = StarModel::new(
        nz,
        chem_id,
        StarJobControls::default(),
        StarControls::default(),
    );
    fm.dm.clone_from(&loaded.state.dm);
    for k in 0..nz {
        for j in 0..ns {
            fm.xa[k * ns + j] = loaded.state.x.get(j, k);
        }
    }
    spyres_star::init::relax_comp::set_z(&mut fm, 0.02, 0, nz - 1)
        .expect("frozen set_z");
    let mut ours = loaded.state.clone();
    set_z(&mut ours, &sp, 0.02).expect("set_z");
    let mut changed = 0;
    for k in 0..nz {
        for j in 0..ns {
            let (a, b) = (ours.x.get(j, k), fm.xa[k * ns + j]);
            assert!(
                a.to_bits() == b.to_bits(),
                "cell {k} species {}: {a:e} against the frozen {b:e}",
                sp.names()[j]
            );
            changed += usize::from(a != loaded.state.x.get(j, k));
        }
    }
    // The start is Z = 0.01, so the metals change in every cell.
    assert!(changed >= nz, "only {changed} fractions changed");
}
