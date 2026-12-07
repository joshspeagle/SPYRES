// SPDX-License-Identifier: GPL-3.0-only
//! Bit-for-bit check of the Fortran `MAX`/`MIN` operand order and NaN,
//! signed-zero and infinity behaviour of `grid_t(gr_base, x_i, x_o)`,
//! `ext_rt` `max`/`min` and `deriv(..., 'MONO')` against the MESA 26.4.1
//! GYRE build (`tests/data/mesa_26_4_1_gyre_minmax_rows.tsv`, produced by
//! `benchmarks/fortran_mesa/gyre_minmax_oracle/gen_gyre_minmax_oracle.f90`).
//! Every row the driver wrote is compared; unknown sections fail.

#![allow(clippy::float_cmp, clippy::too_many_lines)]

use std::path::PathBuf;

use spyres_gyre::ext_real::ExtR;
use spyres_gyre::grid::Grid;
use spyres_gyre::interp::deriv_mono_r_;

/// Recipe that produced the rows file.
const DRIVER_DIR: &str = "benchmarks/fortran_mesa/gyre_minmax_oracle/";

fn hexf(s: &str) -> f64 {
    f64::from_bits(u64::from_str_radix(s, 16).unwrap())
}

fn bits(x: f64) -> u64 {
    x.to_bits()
}

#[test]
fn minmax_rows_match_reference_bits() {
    let path = PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("tests/data/mesa_26_4_1_gyre_minmax_rows.tsv");
    let text = std::fs::read_to_string(&path).expect(
        "rows file (regenerate with the recipe in the driver directory)",
    );
    let base = Grid::from_x(&[0.0, 0.5, 1.0]).unwrap();
    let mut counts = std::collections::BTreeMap::<String, usize>::new();
    for line in text
        .lines()
        .filter(|l| !l.starts_with('#') && !l.is_empty())
    {
        let c: Vec<&str> = line.split('\t').collect();
        let (sec, id) = (c[0], c[1]);
        // GRID_NEST rows carry the point count and the end points in two
        // tab-separated fields; the other sections carry one outputs field.
        let want = if sec == "GRID_NEST" { 5 } else { 4 };
        assert_eq!(c.len(), want, "row {line}");
        let inp: Vec<&str> = c[2].split(' ').collect();
        let out: Vec<&str> = c[3..].iter().flat_map(|f| f.split(' ')).collect();
        match sec {
            "GRID_NEST" => {
                let g = Grid::nest(&base, hexf(inp[0]), hexf(inp[1]));
                let n: usize = out[0].parse().unwrap();
                assert_eq!(g.pt.len(), n, "{sec} {id}");
                assert_eq!(bits(g.pt[0].x), bits(hexf(out[1])), "{sec} {id}");
                assert_eq!(g.pt[0].s, out[2].parse::<i32>().unwrap());
                assert_eq!(
                    bits(g.pt[n - 1].x),
                    bits(hexf(out[3])),
                    "{sec} {id}"
                );
                assert_eq!(g.pt[n - 1].s, out[4].parse::<i32>().unwrap());
            }
            "EXT_MAX" | "EXT_MIN" => {
                let a = ExtR::from_real(hexf(inp[0]));
                let b = ExtR::from_real(hexf(inp[1]));
                let r = if sec == "EXT_MAX" {
                    ExtR::max(a, b)
                } else {
                    ExtR::min(a, b)
                };
                assert_eq!(bits(r.f), bits(hexf(out[0])), "{sec} {id}");
                assert_eq!(r.e, out[1].parse::<i32>().unwrap(), "{sec} {id}");
            }
            "DERIV_MONO" => {
                let f: Vec<f64> = inp.iter().map(|s| hexf(s)).collect();
                let x = [0.0, 1.0, 2.0, 3.0, 4.0];
                let df = deriv_mono_r_(&x, &f, None, None);
                for (k, o) in out.iter().enumerate() {
                    assert_eq!(bits(df[k]), bits(hexf(o)), "{sec} {id} [{k}]");
                }
            }
            other => panic!("unknown section {other}"),
        }
        *counts.entry(sec.to_string()).or_default() += 1;
    }
    assert_eq!(counts["GRID_NEST"], 100, "{DRIVER_DIR}");
    assert_eq!(counts["EXT_MAX"], 64);
    assert_eq!(counts["EXT_MIN"], 64);
    assert_eq!(counts["DERIV_MONO"], 200);
}
