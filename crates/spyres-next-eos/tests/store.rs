// SPDX-License-Identifier: GPL-3.0-or-later
//! The tiled `FreeEOS` store against the frozen loader (#2225, setup time).
#![allow(clippy::pedantic, clippy::float_cmp)]

use std::fs::{self, OpenOptions};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};

use spyres_eos::{eosdt_table_stem, EosDtTableKind, EosDtTableSet};
use spyres_next_eos::store::{pick, SliceStore, SourceCheck, StoreOptions};
use spyres_next_eos::table::{CombinedTable, TableOut};

const STEM: &str = "mesa-FreeEOS_02z70x";

fn fresh_dir(name: &str) -> PathBuf {
    let d = PathBuf::from(env!("CARGO_TARGET_TMPDIR"))
        .join(format!("{name}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&d);
    fs::create_dir_all(&d).unwrap();
    d
}

fn raw_dir() -> PathBuf {
    StoreOptions::from_env().raw_dir
}

fn opts(dir: &Path) -> StoreOptions {
    StoreOptions {
        dir: Some(dir.to_path_buf()),
        raw_dir: raw_dir(),
        full_hash: false,
    }
}

/// `(iz, ix)` of a `FreeEOS` stem in the frozen set.
fn indices(stem: &str) -> (usize, usize) {
    let set = EosDtTableSet::builtin();
    for (iz, xs) in set.free_xz.xs_for_z.iter().enumerate() {
        for ix in 0..xs.len() {
            if eosdt_table_stem(
                EosDtTableKind::FreeEos,
                &set.free_xz,
                ix + 1,
                iz + 1,
            ) == stem
            {
                return (iz + 1, ix + 1);
            }
        }
    }
    panic!("{stem} not in the frozen set");
}

/// Points spread over hydrogen, metals, temperature and density, each one
/// inside the table grid.
fn points() -> Vec<(f64, f64, f64, f64)> {
    let mut p = Vec::new();
    for &x in &[0.2, 0.5, 0.7] {
        for &z in &[0.012, 0.02] {
            for k in 0..12 {
                let log_t = 3.9 + 0.35 * k as f64;
                for m in 0..6 {
                    let log_q = -6.5 + 1.3 * m as f64;
                    p.push((x, z, log_q + 2.0 * log_t - 12.0, log_t));
                }
            }
        }
    }
    p
}

fn eval_all(
    t: &CombinedTable,
    pts: &[(f64, f64, f64, f64)],
) -> Vec<Option<TableOut>> {
    pts.iter()
        .map(|&(x, z, r, lt)| t.eval(x, z, r, lt).ok())
        .collect()
}

fn same(a: &[Option<TableOut>], b: &[Option<TableOut>]) -> bool {
    let bits = |o: &Option<TableOut>| {
        o.map(|o| {
            o.val
                .iter()
                .chain(&o.d_lnd)
                .chain(&o.d_lnt)
                .map(|v| v.to_bits())
                .collect::<Vec<_>>()
        })
    };
    a.len() == b.len() && a.iter().zip(b).all(|(x, y)| bits(x) == bits(y))
}

#[test]
fn store_vertices_equal_the_frozen_slice_bit_for_bit() {
    let dir = fresh_dir("bitwise");
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, false).unwrap();
    let (iz, ix) = indices(STEM);
    let t = EosDtTableSet::builtin()
        .get_table(EosDtTableKind::FreeEos, ix, iz)
        .unwrap();
    let dense = t.dense.as_deref().unwrap();
    let m = s.meta();
    assert_eq!((m.nq, m.nt), (t.num_log_qs, t.num_log_ts));
    assert_eq!(m.q_min.to_bits(), t.log_q_min.to_bits());
    assert_eq!(m.dq.to_bits(), t.del_log_q.to_bits());
    assert_eq!(m.t_min.to_bits(), t.log_t_min.to_bits());
    assert_eq!(m.dt.to_bits(), t.del_log_t.to_bits());
    for iq in 1..=m.nq {
        for jt in 1..=m.nt {
            let a = s.vertex(iq, jt).unwrap();
            let b = pick(&dense[(iq - 1) * m.nt + jt - 1].coeffs);
            assert!(
                a.iter().zip(&b).all(|(p, q)| p.to_bits() == q.to_bits()),
                "vertex ({iq}, {jt}) differs"
            );
        }
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn reopening_checks_metadata_unless_full_hashing_is_forced() {
    let dir = fresh_dir("reopen");
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, false).unwrap();
    assert_eq!(s.check(), &SourceCheck::Built("missing"));
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, false).unwrap();
    assert_eq!(s.check(), &SourceCheck::Metadata);
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, true).unwrap();
    assert_eq!(s.check(), &SourceCheck::FullHash);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_rewritten_source_is_rehashed_and_a_changed_one_rebuilds() {
    let dir = fresh_dir("source");
    let raws = dir.join("raw");
    fs::create_dir_all(&raws).unwrap();
    let raw = raws.join(format!("{STEM}.raw"));
    fs::copy(raw_dir().join(format!("{STEM}.raw")), &raw).unwrap();
    let store = dir.join("store");
    let s = SliceStore::open_or_build(&store, &raws, STEM, false).unwrap();
    let v0 = *s.vertex(300, 200).unwrap();
    drop(s);

    // Same bytes in a new file: new inode and change time, same hash.
    let bytes = fs::read(&raw).unwrap();
    fs::remove_file(&raw).unwrap();
    fs::write(&raw, &bytes).unwrap();
    let s = SliceStore::open_or_build(&store, &raws, STEM, false).unwrap();
    assert_eq!(s.check(), &SourceCheck::FullHash);
    drop(s);

    // Different content: the lowest byte of the last value.
    let mut changed = bytes.clone();
    let n = changed.len();
    changed[n - 8] ^= 1;
    fs::write(&raw, &changed).unwrap();
    let s = SliceStore::open_or_build(&store, &raws, STEM, false).unwrap();
    assert_eq!(s.check(), &SourceCheck::Built("source changed"));
    // Untouched far from the changed value.
    assert_eq!(*s.vertex(300, 200).unwrap(), v0);
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_corrupt_header_rebuilds() {
    let dir = fresh_dir("header");
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, false).unwrap();
    let path = s.path().to_path_buf();
    drop(s);
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0xAB], 100).unwrap();
    drop(f);
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, false).unwrap();
    assert_eq!(
        s.check(),
        &SourceCheck::Built("unreadable or corrupt header")
    );
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tile_failures_mid_run_give_errors_naming_the_file() {
    let dir = fresh_dir("midrun");
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, false).unwrap();
    let path = s.path().to_path_buf();
    let name = path.display().to_string();
    let good = *s.vertex(1, 1).unwrap();
    let ranges = s.tile_byte_ranges();
    // Damage the tile of vertex (40, 40) (tile row 2, column 2) in place.
    let nbt = s.meta().nt.div_ceil(16);
    let k = 2 * nbt + 2;
    let f = OpenOptions::new().write(true).open(&path).unwrap();
    f.write_all_at(&[0x5A; 8], ranges[k].0 + 16).unwrap();
    let e = s.vertex(40, 40).unwrap_err();
    assert!(
        e.to_string().contains(&name) && e.detail.contains("hash"),
        "{e}"
    );
    // The failure is sticky: no later read of that tile returns values.
    assert!(s.vertex(41, 41).is_err());
    // Truncation: a tile beyond the end cannot be read.
    f.set_len(ranges[k + 5].0).unwrap();
    drop(f);
    let e = s.vertex(40, 40 + 5 * 16).unwrap_err();
    assert!(e.to_string().contains(&name), "{e}");
    // Removal: the open file stays readable and correct.
    fs::remove_file(&path).unwrap();
    assert_eq!(*s.vertex(1, 1).unwrap(), good);
    assert_eq!(*s.vertex(2, 3).unwrap(), {
        let (iz, ix) = indices(STEM);
        let t = EosDtTableSet::builtin()
            .get_table(EosDtTableKind::FreeEos, ix, iz)
            .unwrap();
        pick(&t.dense.as_deref().unwrap()[t.num_log_ts + 2].coeffs)
    });
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn combined_table_falls_back_to_the_frozen_loader_on_bad_tiles() {
    let pts = points();
    let frozen = eval_all(
        &CombinedTable::free_eos_with_store(false, 1e-20, StoreOptions::off()),
        &pts,
    );
    assert!(frozen.iter().filter(|o| o.is_some()).count() > pts.len() / 2);
    let dir = fresh_dir("fallback");
    let t = CombinedTable::free_eos_with_store(false, 1e-20, opts(&dir));
    assert!(
        same(&eval_all(&t, &pts), &frozen),
        "store differs from frozen"
    );
    let stems: Vec<String> = t.sources().into_iter().map(|s| s.stem).collect();
    assert!(t
        .sources()
        .iter()
        .all(|s| s.source.starts_with("store (built")));
    drop(t);
    // Damage every tile of every store, in copies under another directory:
    // the process shares one store per file (`open_shared`), so the stores
    // above stay open, with their tiles read, for the rest of the process.
    let damaged = fresh_dir("fallback_damaged");
    for e in fs::read_dir(&dir).unwrap() {
        let p = e.unwrap().path();
        fs::copy(&p, damaged.join(p.file_name().unwrap())).unwrap();
    }
    for stem in &stems {
        let s = SliceStore::open_or_build(&damaged, &raw_dir(), stem, false)
            .unwrap();
        let f = OpenOptions::new().write(true).open(s.path()).unwrap();
        for (a, _) in s.tile_byte_ranges() {
            f.write_all_at(&[0xFF; 8], a).unwrap();
        }
    }
    let t = CombinedTable::free_eos_with_store(false, 1e-20, opts(&damaged));
    assert!(
        same(&eval_all(&t, &pts), &frozen),
        "fallback differs from frozen"
    );
    let src = t.sources();
    assert!(
        src.iter()
            .all(|s| s.source == "store failed, frozen loader"),
        "{src:?}"
    );
    let _ = fs::remove_dir_all(&dir);
    let _ = fs::remove_dir_all(&damaged);
}

#[test]
fn concurrent_builders_leave_one_valid_store() {
    let dir = fresh_dir("builders");
    let checks: Vec<SourceCheck> = std::thread::scope(|sc| {
        let hs: Vec<_> = (0..4)
            .map(|_| {
                sc.spawn(|| {
                    SliceStore::open_or_build(&dir, &raw_dir(), STEM, false)
                        .unwrap()
                        .check()
                        .clone()
                })
            })
            .collect();
        hs.into_iter().map(|h| h.join().unwrap()).collect()
    });
    assert!(checks.iter().any(|c| matches!(c, SourceCheck::Built(_))));
    let s = SliceStore::open_or_build(&dir, &raw_dir(), STEM, true).unwrap();
    assert_eq!(s.check(), &SourceCheck::FullHash);
    let names: Vec<_> = fs::read_dir(&dir)
        .unwrap()
        .map(|e| e.unwrap().file_name())
        .collect();
    assert_eq!(names.len(), 1, "temporary files left: {names:?}");
    let (iz, ix) = indices(STEM);
    let t = EosDtTableSet::builtin()
        .get_table(EosDtTableKind::FreeEos, ix, iz)
        .unwrap();
    let dense = t.dense.as_deref().unwrap();
    for (iq, jt) in [(1, 1), (100, 50), (527, 306), (300, 200)] {
        assert_eq!(
            *s.vertex(iq, jt).unwrap(),
            pick(&dense[(iq - 1) * 306 + jt - 1].coeffs)
        );
    }
    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn a_cold_store_shared_by_threads_gives_the_frozen_values() {
    let pts = points();
    let frozen = eval_all(
        &CombinedTable::free_eos_with_store(false, 1e-20, StoreOptions::off()),
        &pts,
    );
    for threads in [1, 2, 4, 8] {
        let dir = fresh_dir(&format!("threads{threads}"));
        let t = CombinedTable::free_eos_with_store(false, 1e-20, opts(&dir));
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        // Every thread walks all points from a different start, so threads
        // ask for the same tiles and slices at the same time.
        let outs: Vec<Vec<Option<TableOut>>> = pool.install(|| {
            use rayon::prelude::*;
            (0..threads)
                .into_par_iter()
                .map(|k| {
                    let n = pts.len();
                    let mut o = vec![None; n];
                    for i in 0..n {
                        let j = (i + k * n / threads) % n;
                        let (x, z, r, lt) = pts[j];
                        o[j] = t.eval(x, z, r, lt).ok();
                    }
                    o
                })
                .collect()
        });
        for o in &outs {
            assert!(same(o, &frozen), "{threads} threads differ from frozen");
        }
        let _ = fs::remove_dir_all(&dir);
    }
}
