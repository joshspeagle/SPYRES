// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of the MESA `26.4.1` GYRE special-function oracle
//! (`benchmarks/fortran_mesa/gyre_special_oracles/`): `special_m`
//! `factorial` from `libgyre.a` and gfortran's `GAMMA` intrinsic, both
//! glibc 2.39 `tgamma` on the reference host.

use spyres_gyre::special_m::factorial;
use spyres_math::glibc::tgamma;

const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_special_oracles/mesa_26_4_1_gyre_special.hex"
));

fn r(t: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(t, 16).expect("hex"))
}

#[test]
fn factorial_and_tgamma_match_libgyre_and_glibc_bit_for_bit() {
    let mut fails = Vec::new();
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for (n, line) in ORACLE.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let (what, got, want) = match t[0] {
            "F" => {
                let k: i32 = t[1].parse().expect("n");
                ("factorial", factorial(k).expect("factorial"), r(t[2]))
            }
            "G" => ("tgamma", tgamma(r(t[1])), r(t[2])),
            k => panic!("unknown row kind {k}"),
        };
        if got.to_bits() != want.to_bits() {
            fails.push(format!(
                "line {} {what}({}): got {:016X} want {:016X}",
                n + 1,
                t[1],
                got.to_bits(),
                want.to_bits()
            ));
        }
        *counts.entry(t[0]).or_default() += 1;
    }
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
    assert_eq!(counts.len(), 2, "row kinds {counts:?}");
}
