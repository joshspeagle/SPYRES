use super::*;
use crate::unit_tests::op_mono_helpers::{encode, words, Item};
use std::sync::atomic::{AtomicUsize, Ordering};

/// Synthetic data: mesh of `NTOT` log-spaced points, one density per
/// temperature (`jne` 14..14), and per element either a sparse
/// cross section (`np > 0`) or a full one (`np = 0`).
const NTOT: usize = 300;

struct Synth {
    dir: PathBuf,
}

impl Drop for Synth {
    fn drop(&mut self) {
        let _ = std::fs::remove_dir_all(&self.dir);
    }
}

fn mesh() -> Vec<f32> {
    (0..NTOT)
        .map(|i| {
            let t = i as f64 / (NTOT - 1) as f64;
            (0.0732_f64 * spyres_math::pow(20.0_f64 / 0.0732, t)) as f32
        })
        .collect()
}

fn index_text(z: i32, nf: usize) -> String {
    format!(
        "{z:10} 1.0080  : IZ, AMAMU\n       140  320    2  : ITE1, ITE2, ITE3\n  \
         7.32E-02  2.00E+01  : UMIN, UMAX\n {z:9} {nf:9}  : NCRSE,NTOT\n    1.00E-03  : DPACK\n"
    )
}

/// Header record of a per-temperature m-file.
fn heading(z: i32, it: i32, nc: i32, jne: (i32, i32, i32)) -> Vec<u8> {
    words(&[
        Item::I(z),
        Item::I(it),
        Item::R(1.0),
        Item::R(0.07),
        Item::R(20.0),
        Item::I(nc),
        Item::I(NTOT as i32),
        Item::R(0.001),
        Item::I(jne.0),
        Item::I(jne.1),
        Item::I(jne.2),
    ])
}

/// The sparse cross section of element `n`: points 1, 7, 100, NTOT with
/// a first value of -0.0, so the endpoint reassignments are exercised.
fn sparse(n: usize) -> Vec<(i32, f32)> {
    let s = n as f32;
    vec![
        (1, -0.0),
        (7, 0.3 * s),
        (100, 1.0e-3 / s),
        (NTOT as i32, 2.5 + s),
    ]
}

fn write_synth(tweak: impl Fn(&Path)) -> Synth {
    static SEQ: AtomicUsize = AtomicUsize::new(0);
    let dir = std::env::temp_dir().join(format!(
        "spyres_op4stars_{}_{}",
        std::process::id(),
        SEQ.fetch_add(1, Ordering::Relaxed)
    ));
    std::fs::create_dir_all(&dir).unwrap();
    let w = |name: &str, bytes: &[u8]| {
        std::fs::write(dir.join(name), bytes).unwrap();
    };
    let um = mesh();
    for (i, &z) in KZ.iter().enumerate() {
        let n = i + 1;
        w(&format!("m{z:02}.index"), index_text(z, NTOT).as_bytes());
        let mut items = vec![Item::R(0.001), Item::I(NTOT as i32)];
        items.extend(um.iter().map(|&u| Item::R(u)));
        w(&format!("m{z:02}.mesh"), &encode(&[words(&items)], 1 << 20));
        for it in (140..=320).step_by(2) {
            // Element 1 spans 12..16 so that jne1 = max(...) = 14 and
            // its first record is read for jn = 14, as upstream does.
            let jne = if n == 1 { (12, 16, 2) } else { (14, 14, 2) };
            let mut recs = vec![heading(z, it, 100 + z, jne)];
            let ndens = if n == 1 { 3 } else { 1 };
            for j in 0..ndens {
                let ne2 = z.min(3) - 1;
                let mut ion = vec![
                    Item::I(jne.0 + 2 * j),
                    Item::R(it as f32 + 0.5 * j as f32),
                    Item::R(-(n as f32)),
                    Item::R(9.0),
                    Item::I(-1),
                    Item::I(ne2),
                ];
                ion.extend((-1..=ne2).map(|ne| Item::R(ne as f32 + 0.25)));
                recs.push(words(&ion));
                if n % 2 == 1 {
                    let pts = sparse(n);
                    recs.push(words(&[Item::I(pts.len() as i32)]));
                    let pairs: Vec<Item> = pts
                        .iter()
                        .flat_map(|&(k, y)| [Item::I(k), Item::R(y)])
                        .collect();
                    recs.push(words(&pairs));
                } else {
                    recs.push(words(&[Item::I(0)]));
                    let full: Vec<Item> = (1..=NTOT)
                        .map(|k| Item::R(k as f32 * 1.0e-2))
                        .collect();
                    recs.push(words(&full));
                }
            }
            w(&format!("m{z:02}.{it}"), &encode(&recs, 1 << 20));
            if n > 2 {
                let mut arecs =
                    vec![words(&[Item::I(0), Item::I(0), Item::I(0)])];
                // npp = 2 at even temperatures index, 0 otherwise.
                let npp = if (it / 2) % 2 == 0 { 2 } else { 0 };
                arecs.push(words(&[Item::I(7), Item::I(npp)]));
                if npp > 0 {
                    arecs.push(words(&[
                        Item::I(3),
                        Item::R(n as f32),
                        Item::I(9),
                        Item::R(-(it as f32)),
                    ]));
                }
                w(&format!("a{z:02}.{it}"), &encode(&arecs, 1 << 20));
            }
        }
    }
    tweak(&dir);
    Synth { dir }
}

#[test]
fn synthetic_data_load_as_op_dload_lays_them_out() {
    let s = write_synth(|_| {});
    let d = op_dload(&s.dir).unwrap();
    let um = mesh();
    assert_eq!((d.ntotv, d.ntotp), (NTOT as i32, NTOT as i32));
    assert_eq!(d.dv.to_bits(), 0.001_f32.to_bits());
    assert_eq!((d.ite1, d.ite2, d.ite3, d.jne3), (140, 320, 2, 2));
    // nc and nf: the last element's last heading (op_load.f:271).
    assert_eq!((d.nc, d.nf), (100 + 28, NTOT as i32));
    assert_eq!(d.int, vec![1; IPE]);
    assert_eq!((d.umin, d.umax), (um[0], um[NTOT - 1]));
    assert!(d.jn1.iter().all(|&j| j == 14) && d.jn2.iter().all(|&j| j == 14));
    // Element 1 is read from its first record (jne 12), as upstream
    // does without checking JNE.
    let k = idx3(1, 1, 1);
    assert_eq!(d.epatom[k].to_bits(), 140.0_f32.to_bits());
    assert_eq!(d.oplnck[idx3(5, 91, 1)], -5.0);
    assert_eq!(d.epatom[idx3(1, 1, 2)], 0.0);
    // fionp(-1:ne2p): carbon (n = 3) has ne2p = 2.
    assert_eq!((d.ne1p[idx3(3, 4, 1)], d.ne2p[idx3(3, 4, 1)]), (-1, 2));
    assert_eq!(d.fionp[idx4(-1, 3, 4, 1)], -0.75);
    assert_eq!(d.fionp[idx4(2, 3, 4, 1)], 2.25);
    assert_eq!(d.fionp[idx4(3, 3, 4, 1)], 0.0);
    // yy2 blocks: one per (it, n, jn), ntotp long, in read order.
    for itt in [1, 50, 91] {
        for n in 1..=IPE {
            let base = ((itt - 1) * IPE + (n - 1)) * NTOT;
            assert_eq!(d.kp2[idx3(n, itt, 1)], base as i32);
            let y = &d.yy2[base..base + NTOT];
            if n % 2 == 1 {
                let pts = sparse(n);
                // Endpoints restored exactly, -0.0 included.
                assert_eq!(y[0].to_bits(), 0x8000_0000);
                assert_eq!(y[6].to_bits(), pts[1].1.to_bits());
                assert_eq!(y[99].to_bits(), pts[2].1.to_bits());
                assert_eq!(y[NTOT - 1].to_bits(), pts[3].1.to_bits());
                // Interior: left + (k-left)*slope in f32.
                let slope = (pts[2].1 - pts[1].1) / (100 - 7) as f32;
                let want = pts[1].1 + (50 - 7) as f32 * slope;
                assert_eq!(y[49].to_bits(), want.to_bits());
            } else {
                assert_eq!(y[41], 42.0 * 1.0e-2);
            }
        }
    }
    assert!(d.yy2[91 * IPE * NTOT..].iter().all(|&v| v == 0.0));
    // nx/yx: npp = 2 for elements 3..17 where it/2 is even.
    let it_even = (140..=320).step_by(2).filter(|it| (it / 2) % 2 == 0);
    let blocks = it_even.count() * (IPE - 2);
    assert_eq!(d.nx[..2], [3, 9]);
    assert_eq!(d.yx[..2], [3.0, -140.0]);
    assert_eq!(d.nx[2 * blocks - 1], 9);
    assert_eq!(d.nx[2 * blocks], 0);
    assert_eq!(d.kp3[idx3(4, 1, 1)], 2);
    assert_eq!(d.npp[idx3(4, 2, 1)], 0);
    assert!(d.kp1.iter().all(|&v| v == 0));
    // semesh = 1 - exp(-u) in double, rounded to f32 once.
    let se = (1.0 - spyres_math::exp(-f64::from(um[10]))) as f32;
    assert_eq!(d.semesh[10].to_bits(), se.to_bits());
    assert_eq!(d.semesh[NTOT], 0.0);
    // IMESH: the coarse tail of the mesh takes one U point each.
    assert!(d.cnn > 1 && (d.cnn as usize) < NTOT);
    assert_eq!(d.cin[NTOT - 1], d.itot);
    assert_eq!(d.cu[d.itot as usize - 1], um[NTOT - 1]);
    assert!(d.itot as usize <= NU);
    let m = d.msh().unwrap();
    assert_eq!(m.uf.len(), 101);
    assert_eq!(m.dscat, (um[NTOT - 1] - um[0]) * 0.01_f32);
    assert_eq!(m.uf[100], um[0] + 100.0 * m.dscat);
}

fn err_of(tweak: impl Fn(&Path)) -> OpMonoError {
    let s = write_synth(tweak);
    op_dload(&s.dir).unwrap_err()
}

#[test]
fn missing_files_give_upstream_ierr_or_stop() {
    let e = err_of(|d| std::fs::remove_file(d.join("m01.index")).unwrap());
    assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
    // Later index files are opened without iostat (op_load.f:187).
    let e = err_of(|d| std::fs::remove_file(d.join("m26.index")).unwrap());
    assert!(matches!(e, OpMonoError::Stop(_)), "{e}");
    let e = err_of(|d| std::fs::remove_file(d.join("m26.mesh")).unwrap());
    assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
    let e = err_of(|d| std::fs::remove_file(d.join("m28.320")).unwrap());
    assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
    let e = err_of(|d| std::fs::remove_file(d.join("a06.200")).unwrap());
    assert!(matches!(e, OpMonoError::Ierr(-1, _)), "{e}");
}

#[test]
fn inconsistent_files_give_upstream_ierr() {
    let e = err_of(|d| {
        std::fs::write(d.join("m01.index"), index_text(2, NTOT)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Ierr(1, _)), "{e}");
    let e = err_of(|d| {
        std::fs::write(d.join("m01.index"), index_text(1, NPTOT + 1)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Ierr(2, _)), "{e}");
    let e = err_of(|d| {
        std::fs::write(d.join("m07.index"), index_text(8, NTOT)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Ierr(5, _)), "{e}");
    let e = err_of(|d| {
        std::fs::write(d.join("m07.index"), index_text(7, NTOT / 7)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Ierr(7, _)), "{e}");
    let e = err_of(|d| {
        let rec = words(&[Item::R(0.002), Item::I(1), Item::R(0.1)]);
        std::fs::write(d.join("m08.mesh"), encode(&[rec], 1 << 20)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Ierr(8, _)), "{e}");
    let e = err_of(|d| {
        let mut recs = vec![heading(8, 200, 0, (14, 14, 4))];
        recs.push(Vec::new());
        std::fs::write(d.join("m08.200"), encode(&recs, 1 << 20)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Ierr(9, _)), "{e}");
}

#[test]
fn malformed_files_stop() {
    // A short record: the heading holds 10 items, not 11.
    let e = err_of(|d| {
        let mut h = heading(1, 140, 0, (12, 16, 2));
        h.truncate(40);
        std::fs::write(d.join("m01.140"), encode(&[h], 1 << 20)).unwrap();
    });
    assert!(
        matches!(e, OpMonoError::Stop(ref m) if m.contains("short record")),
        "{e}"
    );
    // A truncated file.
    let e = err_of(|d| {
        let f = d.join("m02.150");
        let b = std::fs::read(&f).unwrap();
        std::fs::write(&f, &b[..b.len() - 10]).unwrap();
    });
    assert!(matches!(e, OpMonoError::Stop(_)), "{e}");
    // An unparsable index value.
    let e = err_of(|d| {
        let t = index_text(2, NTOT).replace("7.32E-02", "7.32X-02");
        std::fs::write(d.join("m02.index"), t).unwrap();
    });
    assert!(matches!(e, OpMonoError::Stop(_)), "{e}");
    // A cross section pointing past yy2's block is still written
    // (upstream does not check), but a negative one leaves yy2.
    let e = err_of(|d| {
        let mut recs = vec![heading(1, 140, 0, (12, 16, 2))];
        recs.push(words(&[
            Item::I(12),
            Item::R(0.0),
            Item::R(0.0),
            Item::R(0.0),
            Item::I(0),
            Item::I(-1),
        ]));
        recs.push(words(&[Item::I(2)]));
        recs.push(words(&[
            Item::I(-5),
            Item::R(1.0),
            Item::I(3),
            Item::R(2.0),
        ]));
        std::fs::write(d.join("m01.140"), encode(&recs, 1 << 20)).unwrap();
    });
    assert!(matches!(e, OpMonoError::Unset(_)), "{e}");
}

#[test]
fn the_first_load_is_kept_whatever_path_a_later_call_names() {
    let a = write_synth(|_| {});
    let b = write_synth(|d| {
        std::fs::write(d.join("m01.index"), index_text(2, NTOT)).unwrap();
    });
    let slot: Mutex<Option<Arc<Op4Stars>>> = Mutex::new(None);
    // A failed load caches nothing.
    assert!(load_once(&slot, &b.dir, op_dload).is_err());
    assert!(slot.lock().unwrap().is_none());
    let d1 = load_once(&slot, &a.dir, op_dload).unwrap();
    let d2 = load_once(&slot, &b.dir, op_dload).unwrap();
    let d3 = load_once(&slot, Path::new("/nonexistent"), op_dload).unwrap();
    assert!(Arc::ptr_eq(&d1, &d2) && Arc::ptr_eq(&d1, &d3));
    assert_eq!(d3.path, a.dir);
}

#[test]
fn cache_write_read_roundtrip_and_no_fallback_on_errors() {
    let s = write_synth(|_| {});
    let cache = s.dir.join("op_cache.bin");

    // 1. Cold load writes exact single-record binary cache.
    let from_text = op_dload_with_cache(&s.dir, Some(&cache)).unwrap();
    let meta = std::fs::metadata(&cache).unwrap();
    assert_eq!(meta.len(), u64::from(OP_CACHE_PAYLOAD_BYTES) + 8);

    // 2. Break text files; warm load reads cache and stays bit-identical.
    std::fs::write(s.dir.join("m01.index"), b"broken").unwrap();
    let from_cache = op_dload_with_cache(&s.dir, Some(&cache)).unwrap();
    assert_eq!(from_text, from_cache);

    // 3. Wrong cache version stops without falling back to text.
    let s_bad_ver = write_synth(|_| {});
    let bad_ver_cache = s_bad_ver.dir.join("bad_ver.bin");
    std::fs::copy(&cache, &bad_ver_cache).unwrap();
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&bad_ver_cache)
            .unwrap();
        f.seek(SeekFrom::Start(4)).unwrap();
        f.write_all(&(OP_CACHE_VERSION + 1).to_le_bytes()).unwrap();
    }
    let err =
        op_dload_with_cache(&s_bad_ver.dir, Some(&bad_ver_cache)).unwrap_err();
    assert!(
        matches!(err, OpMonoError::Stop(ref m) if m.contains("wrong version of OP cache")),
        "{err}"
    );

    // 4. Truncated cache and disagreeing markers stop cleanly.
    let trunc_cache = s_bad_ver.dir.join("trunc.bin");
    std::fs::write(&trunc_cache, &std::fs::read(&cache).unwrap()[..128])
        .unwrap();
    let err =
        op_dload_with_cache(&s_bad_ver.dir, Some(&trunc_cache)).unwrap_err();
    assert!(
        matches!(err, OpMonoError::Stop(ref m) if m.contains("failed in reading cache file")),
        "{err}"
    );

    let bad_trail = s_bad_ver.dir.join("bad_trail.bin");
    std::fs::copy(&cache, &bad_trail).unwrap();
    {
        use std::io::{Seek, SeekFrom, Write};
        let mut f = std::fs::OpenOptions::new()
            .write(true)
            .open(&bad_trail)
            .unwrap();
        f.seek(SeekFrom::End(-4)).unwrap();
        f.write_all(&0_i32.to_le_bytes()).unwrap();
    }
    let err =
        op_dload_with_cache(&s_bad_ver.dir, Some(&bad_trail)).unwrap_err();
    assert!(
        matches!(err, OpMonoError::Stop(ref m) if m.contains("failed in reading cache file")),
        "{err}"
    );

    // 5. Unwritable cache directory on cold load is ignored (op_load.f:354-361).
    let unwritable = s_bad_ver.dir.join("no_such_dir").join("op_cache.bin");
    let ok = op_dload_with_cache(&s_bad_ver.dir, Some(&unwritable)).unwrap();
    assert_eq!(ok.ntotv, from_text.ntotv);
}

#[test]
fn stream_seq_record_joins_split_subrecords() {
    let payload: Vec<u8> = (0..100_i32).flat_map(i32::to_le_bytes).collect();
    let encoded = encode(&[payload], 64);
    let mut rec = StreamSeqRecord::new(std::io::Cursor::new(encoded));
    let mut scratch = vec![0_u8; CACHE_IO_CHUNK_WORDS * 4];
    let buf: &mut [u8; CACHE_IO_CHUNK_WORDS * 4] =
        (&mut scratch[..]).try_into().unwrap();
    let mut got = vec![0_i32; 100];
    rec.read_i32_slice(&mut got, buf).unwrap();
    rec.finish_record(buf).unwrap();
    assert_eq!(got, (0..100).collect::<Vec<_>>());
}
