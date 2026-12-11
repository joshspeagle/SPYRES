// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of the MESA `26.4.1` GYRE TAR oracle
//! (`benchmarks/fortran_mesa/gyre_tar_oracles/`): `tar_eigen_m::lambda`
//! (`LA_STEVR` and the quad bisection), `tar_fit_m` `lambda_r_`/`lambda_c_`
//! on `gyre/gyre/data/tar/tar_fit.m+1.k+0.h5`, and CRMATH's complex `atan`.

use spyres_gyre::crmath::atan_c;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::hdf5io::Hdf5Io;
use spyres_gyre::tar_eigen_m::lambda;
use spyres_gyre::tar_fit_m::TarFit;

const ORACLE: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_tar_oracles/mesa_26_4_1_gyre_tar.hex"
));

fn r(t: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(t, 16).expect("hex"))
}

#[test]
fn tar_eigen_fit_and_complex_atan_match_libgyre_bit_for_bit() {
    let mut hi = Hdf5Io::open_ro(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/tests/data/tar_fit.m+1.k+0.h5"
    ))
    .expect("fit table");
    let tf = TarFit::read(&mut hi.root_read()).expect("read_");
    let mut fails = Vec::new();
    let mut counts = std::collections::BTreeMap::<&str, usize>::new();
    for (n, line) in ORACLE.lines().enumerate() {
        if line.starts_with('#') || line.trim().is_empty() {
            continue;
        }
        let t: Vec<&str> = line.split_whitespace().collect();
        let mut check = |what: &str, got: f64, want: f64| {
            if got.to_bits() != want.to_bits() {
                fails.push(format!(
                    "line {} {what}: got {:016X} want {:016X}",
                    n + 1,
                    got.to_bits(),
                    want.to_bits()
                ));
            }
        };
        match t[0] {
            "E" => {
                let q = r(t[1]);
                let m: i32 = t[2].parse().unwrap();
                let k: i32 = t[3].parse().unwrap();
                let got = lambda(q, m, k).expect("lambda");
                check("lambda", got, r(t[4]));
            }
            "R" => check("lambda_r", tf.lambda_r(r(t[1])).unwrap(), r(t[2])),
            "C" => {
                let w = tf.lambda_c(Cplx::new(r(t[1]), r(t[2]))).unwrap();
                check("lambda_c re", w.re, r(t[3]));
                check("lambda_c im", w.im, r(t[4]));
            }
            "A" => {
                let w = atan_c(Cplx::new(r(t[1]), r(t[2]))).unwrap();
                check("atan re", w.re, r(t[3]));
                check("atan im", w.im, r(t[4]));
            }
            k => panic!("unknown row kind {k}"),
        }
        *counts.entry(t[0]).or_default() += 1;
    }
    assert!(
        fails.is_empty(),
        "{} mismatches:\n{}",
        fails.len(),
        fails.join("\n")
    );
    assert_eq!(counts.len(), 4, "row kinds {counts:?}");
}
