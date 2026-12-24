// SPDX-License-Identifier: GPL-3.0-or-later
//! The engine's constants round to the standard library's bits.

use spyres_next_num::consts::{LN_10, LN_2, PI};

#[test]
fn engine_constants_equal_the_standard_library_bit_for_bit() {
    assert_eq!(PI.to_bits(), std::f64::consts::PI.to_bits());
    assert_eq!(LN_2.to_bits(), std::f64::consts::LN_2.to_bits());
    assert_eq!(LN_10.to_bits(), std::f64::consts::LN_10.to_bits());
}
