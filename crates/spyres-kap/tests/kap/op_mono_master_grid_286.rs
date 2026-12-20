// SPDX-License-Identifier: GPL-3.0-or-later
//! Bit-for-bit check of the Mombarg master-grid loader against MESA 26.4.1's
//! own `load_op_master` (`kap/private/op_load_master.f90:33-78`, `#286`).
//!
//! The reference `benchmarks/fortran_mesa/op_mono_master_grid/
//! mesa_26_4_1_master_grid_reference.tsv` was written by
//! `gen_master_grid_oracle.f90`, which calls MESA's compiled loader. It holds
//! `iz`, `ite`, `jne` and `amamu` in full, `epatom`, `sig` and `eumesh` at 303
//! points, and digests of `epatom`, `sig` and `eumesh` over every value, whole
//! and per element.
//!
//! The grid is the on-demand `op_mono_master_grid` bundle (7.6 GB of text), so
//! the test is `#[ignore]` and declared in
//! `benchmarks/history_harness/known_gaps.toml`. Run it with
//! `cargo test --release -p spyres-kap --test op_mono_master_grid_286_test
//! -- --ignored` and `MESA_OP_MONO_MASTER_GRID` naming the file (the variable
//! upstream and the harness use). Run that way, an unset variable, a missing
//! file or any mismatch fails. It holds about 4.5 GB while it runs.

use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_kap::op_mono::{load_master_grid, MasterGrid, NEL, NP, NPTOT};

const POLY_BASE: u64 = 65_599;
const POLY_MOD: u64 = 2_147_483_647;
const GRID_BYTES: u64 = 7_565_468_656;

/// `(sum_lo, sum_hi, poly)`, as `digest_update` in the Fortran driver.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
struct Digest {
    sum_lo: u64,
    sum_hi: u64,
    poly: u64,
}

impl Digest {
    fn update(&mut self, x: f64) {
        let bits = x.to_bits();
        for j in 0..4 {
            self.poly = (self.poly * POLY_BASE + ((bits >> (16 * j)) & 0xFFFF))
                % POLY_MOD;
        }
        self.sum_lo += bits & 0xFFFF_FFFF;
        self.sum_hi += bits >> 32;
    }
}

/// Whole-array digest (index 0) and per-element digests (1..=NEL) of a flat
/// Fortran-ordered array whose first dimension is the element.
fn digests(flat: &[f64]) -> Vec<Digest> {
    let mut out = vec![Digest::default(); NEL + 1];
    for (i, &x) in flat.iter().enumerate() {
        out[0].update(x);
        out[1 + i % NEL].update(x);
    }
    out
}

struct Reference {
    rows: Vec<Vec<String>>,
}

impl Reference {
    fn load() -> Self {
        let path = Path::new(env!("CARGO_MANIFEST_DIR")).join(
            "../../benchmarks/fortran_mesa/op_mono_master_grid/\
             mesa_26_4_1_master_grid_reference.tsv",
        );
        let text = std::fs::read_to_string(&path)
            .unwrap_or_else(|e| panic!("cannot read {}: {e}", path.display()));
        let rows = text
            .lines()
            .filter(|l| !l.starts_with('#') && !l.starts_with("kind\t"))
            .map(|l| l.split('\t').map(str::to_string).collect())
            .collect();
        Self { rows }
    }

    fn of_kind<'a>(
        &'a self,
        kind: &'a str,
    ) -> impl Iterator<Item = &'a Vec<String>> + 'a {
        self.rows.iter().filter(move |r| r[0] == kind)
    }
}

fn idx(s: &str) -> usize {
    s.parse().unwrap()
}

fn hex(s: &str) -> u64 {
    u64::from_str_radix(s, 16).unwrap()
}

fn master_grid_path() -> PathBuf {
    let raw = std::env::var_os("MESA_OP_MONO_MASTER_GRID")
        .filter(|v| !v.is_empty())
        .expect(
            "MESA_OP_MONO_MASTER_GRID must name OP_mono_master_grid_MESA_emesh.txt \
             (spyres data fetch --bundle op_mono_master_grid)",
        );
    let path = PathBuf::from(raw);
    let len = std::fs::metadata(&path)
        .unwrap_or_else(|e| {
            panic!("MESA_OP_MONO_MASTER_GRID={}: {e}", path.display())
        })
        .len();
    assert_eq!(
        len,
        GRID_BYTES,
        "{} is not the 26.4.1-era master grid",
        path.display()
    );
    path
}

/// Compare a digest family; returns the number of digests compared.
fn check_digests(reference: &Reference, name: &str, flat: &[f64]) -> usize {
    let got = digests(flat);
    let mut n = 0;
    for row in reference.of_kind(&format!("digest_{name}")) {
        let ke = idx(&row[1]);
        let want = Digest {
            sum_lo: row[2].parse().unwrap(),
            sum_hi: row[3].parse().unwrap(),
            poly: row[4].parse().unwrap(),
        };
        assert_eq!(
            got[ke], want,
            "digest of {name}, element {ke} (0 = whole array)"
        );
        n += 1;
    }
    assert_eq!(n, NEL + 1, "{name} digests in the reference");
    n
}

/// Check everything except `eumesh`; returns (values, digests) compared.
fn check_without_eumesh(
    reference: &Reference,
    g: &MasterGrid,
) -> (usize, usize) {
    assert_eq!(g.dims(), (NEL, NP, NPTOT));
    let mut values = 0;
    for row in reference.of_kind("iz") {
        assert_eq!(
            g.iz()[idx(&row[1]) - 1],
            row[4].parse::<i32>().unwrap(),
            "iz {row:?}"
        );
        values += 1;
    }
    for row in reference.of_kind("ite") {
        assert_eq!(
            g.ite()[idx(&row[1]) - 1],
            row[4].parse::<i32>().unwrap(),
            "ite {row:?}"
        );
        values += 1;
    }
    for row in reference.of_kind("jne") {
        assert_eq!(
            g.jne()[idx(&row[1]) - 1],
            row[4].parse::<i32>().unwrap(),
            "jne {row:?}"
        );
        values += 1;
    }
    for row in reference.of_kind("amamu") {
        assert_eq!(
            g.amamu()[idx(&row[1]) - 1].to_bits(),
            hex(&row[4]),
            "amamu {row:?}"
        );
        values += 1;
    }
    for row in reference.of_kind("epatom") {
        assert_eq!(
            g.epatom(idx(&row[1]), idx(&row[2])).to_bits(),
            hex(&row[4]),
            "epatom {row:?}"
        );
        values += 1;
    }
    for row in reference.of_kind("sig") {
        let (ke, n, m) = (idx(&row[1]), idx(&row[2]), idx(&row[3]));
        assert_eq!(g.sig(ke, n, m).to_bits(), hex(&row[4]), "sig {row:?}");
        values += 1;
    }
    let digests = check_digests(reference, "epatom", g.epatom_flat())
        + check_digests(reference, "sig", g.sig_flat());
    (values, digests)
}

#[test]
#[ignore = "#1999: needs the on-demand op_mono_master_grid bundle (set MESA_OP_MONO_MASTER_GRID)"]
fn master_grid_matches_mesa_load_op_master_bit_for_bit() {
    let path = master_grid_path();
    let reference = Reference::load();

    let t0 = Instant::now();
    let g = load_master_grid(&path).unwrap();
    eprintln!("load: {:.1} s", t0.elapsed().as_secs_f64());
    let (mut values, mut n_digests) = check_without_eumesh(&reference, &g);
    for row in reference.of_kind("eumesh") {
        let (ke, n, m) = (idx(&row[1]), idx(&row[2]), idx(&row[3]));
        assert_eq!(
            g.eumesh(ke, n, m).to_bits(),
            hex(&row[4]),
            "eumesh {row:?}"
        );
        values += 1;
    }
    n_digests += check_digests(&reference, "eumesh", g.eumesh_flat());
    eprintln!("{values} values and {n_digests} digests bit-identical");
}
