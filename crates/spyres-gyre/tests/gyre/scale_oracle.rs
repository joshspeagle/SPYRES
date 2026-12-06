// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit replay of MESA `26.4.1` GYRE `scale_` oracle runs
//! (`benchmarks/fortran_mesa/gyre_scale_oracles/`, driver linked against
//! MESA's compiled `libgyre.a`; `#1175`).

use std::hint::black_box;

use spyres_gyre::ext_complex::ExtC;
use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;

const ORACLE_HEX: &str = include_str!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/../../benchmarks/fortran_mesa/gyre_scale_oracles/mesa_26_4_1_gyre_scale.hex"
));

fn parse_hex(word: &str) -> u64 {
    u64::from_str_radix(word, 16).expect("hex word")
}

#[test]
fn scale_matches_libgyre_bit_for_bit() {
    let mut real_count = 0_usize;
    let mut complex_count = 0_usize;

    for (line_no, raw) in ORACLE_HEX.lines().enumerate() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let cols: Vec<&str> = line.split_whitespace().collect();
        match cols[0] {
            "XR" => {
                assert_eq!(
                    cols.len(),
                    7,
                    "malformed XR row at line {}: {line}",
                    line_no + 1
                );
                let label = cols[1];
                let f_in = f64::from_bits(parse_hex(cols[2]));
                let e_in: i32 = cols[3].parse().expect("e_in");
                let de: i32 = cols[4].parse().expect("de");
                let want_f_bits = parse_hex(cols[5]);
                let want_e: i32 = cols[6].parse().expect("e_out");

                let got = black_box(ExtR::raw(f_in, e_in)).scale(black_box(de));
                assert_eq!(
                    got.f.to_bits(),
                    want_f_bits,
                    "XR {label} fraction mismatch: got {:016X}, want {want_f_bits:016X}",
                    got.f.to_bits()
                );
                assert_eq!(got.e, want_e, "XR {label} exponent mismatch");
                real_count += 1;
            }
            "XC" => {
                assert_eq!(
                    cols.len(),
                    9,
                    "malformed XC row at line {}: {line}",
                    line_no + 1
                );
                let label = cols[1];
                let fre_in = f64::from_bits(parse_hex(cols[2]));
                let fim_in = f64::from_bits(parse_hex(cols[3]));
                let e_in: i32 = cols[4].parse().expect("e_in");
                let de: i32 = cols[5].parse().expect("de");
                let want_fre_bits = parse_hex(cols[6]);
                let want_fim_bits = parse_hex(cols[7]);
                let want_e: i32 = cols[8].parse().expect("e_out");

                let got = black_box(ExtC::raw(Cplx::new(fre_in, fim_in), e_in))
                    .scale(black_box(de));
                assert_eq!(
                    got.f.re.to_bits(),
                    want_fre_bits,
                    "XC {label} real fraction mismatch: got {:016X}, want {want_fre_bits:016X}",
                    got.f.re.to_bits()
                );
                assert_eq!(
                    got.f.im.to_bits(),
                    want_fim_bits,
                    "XC {label} imag fraction mismatch: got {:016X}, want {want_fim_bits:016X}",
                    got.f.im.to_bits()
                );
                assert_eq!(got.e, want_e, "XC {label} exponent mismatch");
                complex_count += 1;
            }
            other => {
                panic!("unexpected record tag {other} at line {}", line_no + 1)
            }
        }
    }

    assert_eq!(real_count, 62, "expected 62 XR oracle records");
    assert_eq!(complex_count, 88, "expected 88 XC oracle records");
}
