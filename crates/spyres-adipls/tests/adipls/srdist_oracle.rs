// SPDX-License-Identifier: GPL-3.0-or-later
//! Exact oracle of `srdist` on stored models
//! (`adipls/adipack.c/adiajobs/sr/srdist.c.d.f`, `#171`).
//!
//! The references in `benchmarks/fortran_mesa/srdist_redist/` come from
//! MESA 26.4.1's own `lib/libadipls.a`, driven by
//! `benchmarks/fortran_mesa/adipls_oracles/srdist_oracle_driver.f90` the
//! way `astero/private/adipls_support.f90` would with
//! `do_redistribute_mesh = .true.` (recipe
//! `benchmarks/fortran_mesa/recipes/adipls_srdist_redist.toml`): the
//! parameter call with `astero_adipls`'s `redistrb.c.pruned.in`, then one
//! call per stored model of the `astero_adipls` capture bundle
//! (`call_NNNNNN.amdl.bin`) with `istdou = istdpr = 29` on
//! `adipls.stdout`. No MESA test case makes these calls (its
//! `run_star_extras.f90` passes `do_restribute_mesh = .false.`), so this is
//! a kernel oracle on real models, not a test-case comparison.
//!
//! `summary.tsv` holds, per call, `data(8)` as hex and 64-bit FNV-1a hashes
//! of the little-endian bytes of `xn(1:nn)` and of every row `an(i, 1:nn)`
//! (the driver and this test fill the new arrays with the same quiet NaN
//! before the call, so the cells `srdist` leaves unset, `an(6:7, 1)`, row
//! 7 inside a discontinuity region and rows 8-10, compare equal), and of each text file the call left in the working
//! directory. `call_001/` keeps the first call's files byte for byte.

use std::fs::File;
use std::io::Read;
use std::path::{Path, PathBuf};

use spyres_adipls::adipls_ofiles::{FortranUnits, UnitForm, UnitStatus};
use spyres_adipls::{
    parse_redistrb_pruned_in, srdist_with_units, SrdistArrays, SrdistState,
    COMGRP_NNMAX,
};

const IAA: usize = 10;
const IVAR: usize = 6;
const ROWS: usize = 10;
/// `alloc_iounit`'s unit for `adipls.stdout` in the MESA runs.
const UNIT: i32 = 29;
/// The files a call leaves in the working directory, in `summary.tsv` order.
const FILES: [&str; 5] = [
    "adipls.stdout",
    "ttt.redistrb.out",
    "ttt.adimesh",
    "ttt.xsi1",
    "ttt.xsi2",
];
/// `astero/test_suite/astero_adipls/redistrb.c.pruned.in` at MESA 26.4.1.
const REDISTRB: &str = "\
2001,,,
24,,,,,,,,,,,,,,,,,
,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,,
30,,,,,,,,,
,,,,,,,,,,,
";

fn refs_dir() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR"))
        .join("../../benchmarks/fortran_mesa/srdist_redist")
}

pub(crate) fn fnv1a64(bytes: &[u8]) -> u64 {
    let mut h: u64 = 0xCBF2_9CE4_8422_2325;
    for &b in bytes {
        h ^= u64::from(b);
        h = h.wrapping_mul(0x0000_0100_0000_01B3);
    }
    h
}

fn hash_f64<I: IntoIterator<Item = f64>>(vals: I) -> String {
    let bytes: Vec<u8> = vals.into_iter().flat_map(f64::to_le_bytes).collect();
    format!("{:016X}", fnv1a64(&bytes))
}

/// `int32 nn, iaa`, then `data(8), x(nn), aa(iaa, nn)` as `float64`.
fn read_amdl(path: &Path) -> ([f64; 8], Vec<f64>, Vec<f64>) {
    let mut raw = Vec::new();
    File::open(path)
        .and_then(|mut f| f.read_to_end(&mut raw))
        .expect("read amdl.bin");
    let i32_at = |o: usize| {
        i32::from_le_bytes(raw[o..o + 4].try_into().expect("4 bytes"))
    };
    let nn = usize::try_from(i32_at(0)).expect("nn");
    assert_eq!(i32_at(4), 10, "iaa");
    let vals: Vec<f64> = raw[8..]
        .as_chunks::<8>()
        .0
        .iter()
        .map(|c| f64::from_le_bytes(*c))
        .collect();
    assert_eq!(vals.len(), 8 + nn + IAA * nn);
    let mut data = [0.0_f64; 8];
    data.copy_from_slice(&vals[..8]);
    (data, vals[8..8 + nn].to_vec(), vals[8 + nn..].to_vec())
}

struct RefRow {
    call: usize,
    nn: usize,
    data_hex: String,
    hashes: Vec<String>,
    /// `(length, FNV-1a)` of each of [`FILES`].
    files: Vec<(usize, String)>,
}

fn read_summary() -> Vec<RefRow> {
    let text = std::fs::read_to_string(refs_dir().join("summary.tsv"))
        .expect("read srdist_redist/summary.tsv");
    let mut lines = text.lines();
    let header: Vec<&str> = lines.next().expect("header").split('\t').collect();
    assert_eq!(&header[..4], ["call", "nn", "data_hex", "xn_fnv"]);
    lines
        .map(|l| {
            let f: Vec<&str> = l.split('\t').collect();
            RefRow {
                call: f[0].parse().expect("call"),
                nn: f[1].parse().expect("nn"),
                data_hex: f[2].to_string(),
                hashes: f[3..4 + ROWS]
                    .iter()
                    .map(|s| (*s).to_string())
                    .collect(),
                files: f[4 + ROWS..]
                    .as_chunks::<2>()
                    .0
                    .iter()
                    .map(|c| (c[0].parse().expect("len"), c[1].to_string()))
                    .collect(),
            }
        })
        .collect()
}

#[test]
fn test_srdist_models_and_printed_files_match_mesa_libadipls_bit_for_bit() {
    let Some(root) = crate::modes_parity::captures_root_or_not_run() else {
        return;
    };
    let cap = root.join("astero_adipls/a0tap");
    let refs = read_summary();
    assert_eq!(refs.len(), 10);
    let mut st =
        SrdistState::new(parse_redistrb_pruned_in(REDISTRB).expect("parse"));
    let mut omgrtp = vec![0.0_f64; COMGRP_NNMAX];
    let dir = crate::io_dir();
    let mut units = FortranUnits::new(dir.clone());
    for r in &refs {
        // `close(iounit_dev_null)`, `open(..., file='adipls.stdout')`
        // (`adipls_support.f90:365-379`).
        units.close(UNIT).expect("close");
        units
            .open(
                UNIT,
                "adipls.stdout",
                UnitStatus::Unknown,
                UnitForm::Formatted,
            )
            .expect("open adipls.stdout");
        let (mut data, mut x, mut aa) =
            read_amdl(&cap.join(format!("call_{:06}.amdl.bin", r.call)));
        let mut nh = x.len();
        let mut nn = 2001_usize;
        let mut xn = vec![f64::NAN; nn];
        let mut an = vec![f64::NAN; IAA * nn];
        let ierr = {
            let mut a = SrdistArrays {
                x: &mut x,
                aa: &mut aa,
                data: &mut data,
                xn: &mut xn,
                an: &mut an,
                nh: &mut nh,
                nn: &mut nn,
                ivar: IVAR,
                iaa: IAA,
                ian: IAA,
                isprtp: 0,
                omgrtp: &mut omgrtp,
                istdpr: UNIT,
            };
            srdist_with_units(&mut st, &mut a, &mut units, UNIT, UNIT)
                .expect("srdist")
        };
        assert_eq!(ierr, 0, "call {}", r.call);
        assert_eq!(nn, r.nn, "call {}", r.call);
        let data_hex: Vec<String> = data
            .iter()
            .map(|v| format!("{:016X}", v.to_bits()))
            .collect();
        assert_eq!(data_hex.join(","), r.data_hex, "data, call {}", r.call);
        assert_eq!(
            hash_f64(xn[..nn].iter().copied()),
            r.hashes[0],
            "xn, call {}",
            r.call
        );
        for i in 0..ROWS {
            assert_eq!(
                hash_f64((0..nn).map(|n| an[n * IAA + i])),
                r.hashes[1 + i],
                "an({}, .), call {}",
                i + 1,
                r.call
            );
        }
        units.sync().expect("sync");
        for (name, (len, fnv)) in FILES.iter().zip(&r.files) {
            let got = std::fs::read(dir.join(name)).expect("read output");
            if r.call == 1 {
                let want =
                    std::fs::read(refs_dir().join("call_001").join(name))
                        .expect("read reference");
                assert!(
                    got == want,
                    "{name}, call 1: first differing line {:?}",
                    first_diff(&got, &want)
                );
            }
            assert_eq!(
                (got.len(), format!("{:016X}", fnv1a64(&got))),
                (*len, fnv.clone()),
                "{name}, call {}",
                r.call
            );
        }
    }
}

/// The first line where `got` and `want` differ, both sides.
fn first_diff(got: &[u8], want: &[u8]) -> Option<(usize, String, String)> {
    let g = String::from_utf8_lossy(got);
    let w = String::from_utf8_lossy(want);
    let (mut gl, mut wl) = (g.lines(), w.lines());
    for i in 1.. {
        match (gl.next(), wl.next()) {
            (None, None) => return None,
            (a, b) if a != b => {
                return Some((
                    i,
                    a.unwrap_or("<end>").to_string(),
                    b.unwrap_or("<end>").to_string(),
                ));
            }
            _ => {}
        }
    }
    None
}
