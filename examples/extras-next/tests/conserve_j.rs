// SPDX-License-Identifier: GPL-3.0-or-later
//! `conserve_angular_momentum`'s angular-momentum test
//! (`src/run_star_extras.f90:101-111`), on values whose verdict follows
//! from upstream's lines by hand.

use spyres_extras_next::{conserve_j_check, hooks_for, CaseValues};

#[test]
fn the_first_nonzero_value_becomes_the_reference() {
    let mut j0 = 0.0;
    conserve_j_check(&mut j0, 0.0).unwrap();
    assert_eq!(j0.to_bits(), 0.0_f64.to_bits());
    conserve_j_check(&mut j0, 2e49).unwrap();
    assert_eq!(j0.to_bits(), 2e49_f64.to_bits());
}

#[test]
fn a_drift_below_1e_9_passes_and_above_it_fails_the_run() {
    let mut j0 = 1e50;
    // A drift of 5e-10 of the reference passes, 2e-9 fails.
    conserve_j_check(&mut j0, 1e50 - 5e40).unwrap();
    conserve_j_check(&mut j0, 1e50 + 5e40).unwrap();
    let e = conserve_j_check(&mut j0, 1e50 - 2e41).unwrap_err();
    assert!(e.contains("failed to keep constant total angular momentum"));
    let e = conserve_j_check(&mut j0, 1e50 + 2e41).unwrap_err();
    assert!(e.contains("J_init = 1e50"), "{e}");
    assert_eq!(j0.to_bits(), 1e50_f64.to_bits(), "the reference moved");
}

#[test]
fn a_rotationless_part_keeps_the_reference_zero_and_never_fails() {
    let mut j0 = 0.0;
    for _ in 0..3 {
        conserve_j_check(&mut j0, 0.0).unwrap();
    }
    assert_eq!(j0.to_bits(), 0.0_f64.to_bits());
}

struct Unset;

impl CaseValues for Unset {
    fn value(&self, _name: &str) -> Option<String> {
        None
    }
}

#[test]
fn the_case_has_its_hook_set() {
    let h = hooks_for("conserve_angular_momentum", &Unset)
        .unwrap()
        .expect("hooks");
    assert_eq!(
        h.declaration().extras_sha256,
        "4af7ec9cf19c731d11f9ea83e0535fabea6c196ca86857db7bde8215fe769484"
    );
}
