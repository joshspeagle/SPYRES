#![allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss,
    clippy::chunks_exact_to_as_chunks,
    clippy::explicit_iter_loop,
    clippy::redundant_closure_for_method_calls,
    clippy::too_many_lines
)]
//! Setup cost of the EOS tables (#2225, probe): which 4D slices a capture
//! needs, how much of each slice its zones touch, and where one slice's load
//! time goes. Usage: `eosload <capture dir> <every> [stem]`
use spyres_eos::{EosDtTableKind, EosDtTableSet};
use spyres_next_eos::table::CombinedTable;
use spyres_next_eos::zones::load;
use spyres_next_eos::FastEos;
use std::collections::{BTreeMap, BTreeSet};
use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

fn main() {
    let a: Vec<String> = std::env::args().collect();
    let (chem_id, zones) = load(&PathBuf::from(&a[1]), a[2].parse().unwrap());
    let ih1 = chem_id.iter().position(|&c| {
        c == spyres_chem::NuclideCatalog::builtin_ref()
            .get_nuclide_index("h1")
            .unwrap()
    });
    let ihe: Vec<usize> = ["he3", "he4"]
        .iter()
        .filter_map(|n| {
            let id = spyres_chem::NuclideCatalog::builtin_ref()
                .get_nuclide_index(n)?;
            chem_id.iter().position(|&c| c == id)
        })
        .collect();
    let first = &zones[0];
    let n_first = zones
        .iter()
        .take_while(|z| {
            z.model == first.model && (z.k > 0 || std::ptr::eq(*z, first))
        })
        .count();
    println!(
        "{} zones in {} snapshots; first model {} has {n_first} zones",
        zones.len(),
        zones.iter().map(|z| z.model).collect::<BTreeSet<_>>().len(),
        first.model
    );

    let t0 = Instant::now();
    let eos = FastEos::new(chem_id.clone()).unwrap();
    println!("FastEos::new {:.3} s", t0.elapsed().as_secs_f64());
    let t0 = Instant::now();
    let mut routes: BTreeMap<String, (usize, f64, f64, f64, f64)> =
        BTreeMap::new();
    for (i, z) in zones[..n_first].iter().enumerate() {
        let before = spyres_eos::tables_4d::table_set::num_eos_files_loaded().1;
        let t1 = Instant::now();
        if let Ok(r) = eos.eval_zone(z.ln_rho, z.ln_t, &z.x, i) {
            let e = routes.entry(format!("{:?}", r.route)).or_insert((
                0,
                0.0,
                f64::MAX,
                f64::MIN,
                0.0,
            ));
            e.0 += 1;
            let lt = z.ln_t / spyres_const::LN10;
            e.2 = e.2.min(lt);
            e.3 = e.3.max(lt);
            let after =
                spyres_eos::tables_4d::table_set::num_eos_files_loaded().1;
            if after > before {
                println!("  zone {i} (route {:?}, logT {lt:.3}) read {} new slice(s) in {:.3} s", r.route, after - before, t1.elapsed().as_secs_f64());
            }
        }
    }
    for (k, v) in &routes {
        println!("  route {k}: {} zones, logT {:.2}..{:.2}", v.0, v.2, v.3);
    }
    let first_pass = t0.elapsed().as_secs_f64();
    let (n_dt, n_free) =
        spyres_eos::tables_4d::table_set::num_eos_files_loaded();
    println!("first pass over the first model: {first_pass:.3} s; slices read: {n_dt} OPAL/SCVH + {n_free} FreeEOS");

    // FreeEOS slices and grid cells the zones' table weights use.
    let ct = CombinedTable::free_eos(false, 1e-20);
    let set = EosDtTableSet::builtin();
    let tbl = set.get_table(EosDtTableKind::FreeEos, 1, 1).unwrap();
    let (qmin, dq, nq, tmin, dt, nt) = (
        tbl.log_q_min,
        tbl.del_log_q,
        tbl.num_log_qs,
        tbl.log_t_min,
        tbl.del_log_t,
        tbl.num_log_ts,
    );
    println!("FreeEOS grid: {nq} logQ x {nt} logT, {} bytes per vertex, {:.1} MB per slice", 16 * 4 * 8, (nq * nt * 512) as f64 / 1e6);
    for (label, zs) in [
        ("first model", &zones[..n_first]),
        ("all snapshots", &zones[..]),
    ] {
        let mut slices: BTreeMap<(usize, usize), usize> = BTreeMap::new();
        let mut rows = BTreeSet::new();
        let mut cells = BTreeSet::new();
        for z in zs.iter() {
            let x = ih1.map_or(0.0, |i| z.x[i]);
            let y: f64 = ihe.iter().map(|&i| z.x[i]).sum();
            let zz = (1.0 - x - y).max(0.0);
            if let Ok(w) = ct.weights(x, zz) {
                for &(iz, ix, _) in w.as_slice() {
                    *slices.entry((iz, ix)).or_default() += 1;
                }
            }
            let lr = z.ln_rho / spyres_const::LN10;
            let lt = z.ln_t / spyres_const::LN10;
            let lq = lr - 2.0 * lt + 12.0;
            let iq = ((lq - qmin) / dq).floor() as i64;
            let jt = ((lt - tmin) / dt).floor() as i64;
            if iq >= 0
                && (iq as usize) + 1 < nq
                && jt >= 0
                && (jt as usize) + 1 < nt
            {
                for (di, dj) in [(0, 0), (1, 0), (0, 1), (1, 1)] {
                    cells.insert((iq as usize + di, jt as usize + dj));
                }
                rows.insert(iq as usize);
                rows.insert(iq as usize + 1);
            }
        }
        let (rlo, rhi) = (
            rows.iter().next().copied().unwrap_or(0),
            rows.iter().last().copied().unwrap_or(0),
        );
        println!(
            "{label}: {} FreeEOS slices by table weights {:?}; vertices touched {} of {} ({:.2}%); logQ rows {rlo}..={rhi} of {nq} ({:.1}% of the slice as whole rows)",
            slices.len(), slices.keys().collect::<Vec<_>>(), cells.len(), nq * nt, 100.0 * cells.len() as f64 / (nq * nt) as f64,
            100.0 * (rhi - rlo + 1) as f64 / nq as f64
        );
    }

    // One slice's load cost, stage by stage (files as they are in the page cache now).
    let stem = a
        .get(3)
        .cloned()
        .unwrap_or_else(|| "mesa-FreeEOS_02z70x".to_string());
    let data = spyres_utils::resolve_spyres_data_dir();
    let raw = data.join("eos_4d_raw").join(format!("{stem}.raw"));
    let cache_root = spyres_utils::resolve_spyres_cache_dir().unwrap();
    let cache = std::fs::read_dir(cache_root.join("eos_4d_slices"))
        .unwrap()
        .filter_map(|e| e.ok())
        .map(|e| e.path())
        .find(|p| {
            p.file_name()
                .unwrap()
                .to_string_lossy()
                .starts_with(&format!("{stem}."))
                && p.to_string_lossy().ends_with(".strict.bin")
        })
        .unwrap();
    let time = |f: &mut dyn FnMut()| {
        let t = Instant::now();
        f();
        t.elapsed().as_secs_f64()
    };
    let mut buf = Vec::new();
    let read_raw = time(&mut || {
        buf.clear();
        std::fs::File::open(&raw)
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
    });
    let raw_len = buf.len();
    let read_cache = time(&mut || {
        buf.clear();
        std::fs::File::open(&cache)
            .unwrap()
            .read_to_end(&mut buf)
            .unwrap();
    });
    let cache_len = buf.len();
    let sha_raw = time(&mut || {
        std::hint::black_box(
            spyres_utils::sha256::compute_sha256_file(&raw).unwrap(),
        );
    });
    let sha_mem = time(&mut || {
        std::hint::black_box(
            spyres_utils::sha256::compute_sha256_reader(&mut &buf[..]).unwrap(),
        );
    });
    let decode = time(&mut || {
        let mut v: Vec<[f64; 64]> = Vec::with_capacity(buf.len() / 512);
        let body = &buf[buf.len() % 512..];
        for ch in body.chunks_exact(512) {
            v.push(std::array::from_fn(|k| {
                f64::from_le_bytes(ch[k * 8..k * 8 + 8].try_into().unwrap())
            }));
        }
        std::hint::black_box(&v);
    });
    let full = time(&mut || {
        std::hint::black_box(
            spyres_eos::tables_4d::slice_cache::load_or_build_dt_slice_in(
                &data,
                None,
                Some(&cache_root),
                EosDtTableKind::FreeEos,
                &stem,
            )
            .unwrap(),
        );
    });
    let from_raw = time(&mut || {
        std::hint::black_box(
            spyres_eos::EosDtXzTable::from_raw_bin(&raw).unwrap(),
        );
    });
    println!("  EosDtXzTable::from_raw_bin (spline fit from the raw file) {from_raw:.3} s");
    println!(
        "{stem}: raw {:.1} MB, cache {:.1} MB",
        raw_len as f64 / 1e6,
        cache_len as f64 / 1e6
    );
    println!("  read raw {read_raw:.3} s; read cache {read_cache:.3} s; SHA-256 of raw (file) {sha_raw:.3} s; SHA-256 of cache bytes (memory) {sha_mem:.3} s ({:.0} MB/s); decode bytes to vertices {decode:.3} s", cache_len as f64 / 1e6 / sha_mem);
    println!("  frozen load_or_build_dt_slice_in (hash raw, open + hash cache, read, decode, validate) {full:.3} s");
}
