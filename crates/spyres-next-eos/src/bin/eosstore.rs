#![allow(
    clippy::cast_precision_loss,
    clippy::many_single_char_names,
    clippy::map_unwrap_or
)]
//! Tile store checks (#2225, setup time).
//!
//! `eosstore verify`: builds or opens the store of every `FreeEOS` slice,
//! compares every kept coefficient of every vertex with the frozen slice
//! bit for bit, and reports the disk use beside the frozen cache.
//!
//! `eosstore outputs <capture>...`: EOS outputs of every captured zone with
//! the store against the frozen loader, bit for bit.
//!
//! `eosstore build <stem>`: builds or opens one store and prints how its
//! source was checked (for two-process tests).
use std::path::{Path, PathBuf};
use std::time::Instant;

use spyres_eos::{eosdt_table_stem, EosDtTableKind, EosDtTableSet};
use spyres_next_eos::oracle::batch;
use spyres_next_eos::store::{pick, SliceStore, StoreOptions};
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;

fn size(p: &Path) -> u64 {
    std::fs::metadata(p).map(|m| m.len()).unwrap_or(0)
}

fn frozen_cache_size(stem: &str) -> u64 {
    let Some(root) = spyres_utils::resolve_spyres_cache_dir() else {
        return 0;
    };
    let dir = root.join("eos_4d_slices");
    std::fs::read_dir(&dir)
        .map(|rd| {
            rd.filter_map(Result::ok)
                .filter(|e| {
                    e.file_name()
                        .to_str()
                        .is_some_and(|n| n.starts_with(&format!("{stem}.")))
                })
                .map(|e| size(&e.path()))
                .sum()
        })
        .unwrap_or(0)
}

fn verify() {
    let opts = StoreOptions::from_env();
    let dir = opts.dir.clone().expect("store directory");
    let set = EosDtTableSet::builtin();
    let (mut n_ok, mut n_bad) = (0, 0);
    let (mut s_store, mut s_frozen, mut s_raw) = (0u64, 0u64, 0u64);
    let t0 = Instant::now();
    for (iz, xs) in set.free_xz.xs_for_z.iter().enumerate() {
        for ix in 0..xs.len() {
            let stem = eosdt_table_stem(
                EosDtTableKind::FreeEos,
                &set.free_xz,
                ix + 1,
                iz + 1,
            );
            let raw = opts.raw_dir.join(format!("{stem}.raw"));
            if !raw.is_file() {
                println!("{stem}: no raw slice, frozen loader only");
                continue;
            }
            let s =
                SliceStore::open_or_build(&dir, &opts.raw_dir, &stem, false)
                    .unwrap();
            let t = set
                .get_table(EosDtTableKind::FreeEos, ix + 1, iz + 1)
                .unwrap();
            let dense = t.dense.as_deref().unwrap();
            let m = *s.meta();
            let mut diff = 0usize;
            if (m.nq, m.nt) != (t.num_log_qs, t.num_log_ts)
                || m.q_min.to_bits() != t.log_q_min.to_bits()
                || m.dq.to_bits() != t.del_log_q.to_bits()
                || m.t_min.to_bits() != t.log_t_min.to_bits()
                || m.dt.to_bits() != t.del_log_t.to_bits()
            {
                diff += 1;
            } else {
                for iq in 1..=m.nq {
                    for jt in 1..=m.nt {
                        let a = s.vertex(iq, jt).unwrap();
                        let b = pick(&dense[(iq - 1) * m.nt + jt - 1].coeffs);
                        if !a
                            .iter()
                            .zip(&b)
                            .all(|(p, q)| p.to_bits() == q.to_bits())
                        {
                            diff += 1;
                        }
                    }
                }
            }
            if diff == 0 {
                n_ok += 1;
            } else {
                n_bad += 1;
                println!("{stem}: {diff} vertices differ");
            }
            s_store += size(s.path());
            s_frozen += frozen_cache_size(&stem);
            s_raw += size(&raw);
        }
    }
    let gb = |b: u64| b as f64 / 1e9;
    println!(
        "slices bit-identical {n_ok}, differing {n_bad} ({:.0} s)",
        t0.elapsed().as_secs_f64()
    );
    println!(
        "disk: stores {:.2} GB, frozen slice caches {:.2} GB, raw {:.2} GB (FreeEOS)",
        gb(s_store),
        gb(s_frozen),
        gb(s_raw)
    );
}

fn outputs(dirs: &[String]) {
    let mut all_same = true;
    for d in dirs {
        let (chem_id, zones) = load(&PathBuf::from(d), 1);
        let b = batch(&zones);
        let on = FastEos::new(chem_id.clone()).unwrap();
        let off = FastEos::new(chem_id)
            .unwrap()
            .with_store(StoreOptions::off());
        let zo = on.eval_zones(&b).unwrap();
        let zf = off.eval_zones(&b).unwrap();
        let same = zo
            .iter()
            .zip(&zf)
            .filter(|(a, b)| format!("{a:?}") == format!("{b:?}"))
            .count();
        let src = on.table_sources();
        let n_store = src
            .iter()
            .filter(|s| s.source.starts_with("store ("))
            .count();
        let tiles: usize = src.iter().map(|s| s.tiles_read).sum();
        println!(
            "{d}: zones {}, bit-identical {same}; tables {} ({} from the store, {tiles} tiles read)",
            zo.len(),
            src.len(),
            n_store
        );
        all_same &= same == zo.len() && zo.len() == zf.len();
    }
    println!("all outputs bit-identical: {all_same}");
}

fn main() {
    let a: Vec<String> = std::env::args().collect();
    match a[1].as_str() {
        "verify" => verify(),
        "outputs" => outputs(&a[2..]),
        "build" => {
            let opts = StoreOptions::from_env();
            let s = SliceStore::open_or_build(
                opts.dir.as_deref().unwrap(),
                &opts.raw_dir,
                &a[2],
                opts.full_hash,
            )
            .unwrap();
            println!("{}: {}", s.path().display(), s.check());
        }
        m => panic!("unknown mode {m}"),
    }
}
