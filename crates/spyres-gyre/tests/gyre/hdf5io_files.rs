// SPDX-License-Identifier: GPL-3.0-or-later
//! The HDF5 reader and writer of `spyres_gyre::hdf5io` on a TAR fit file
//! shipped with MESA 26.4.1's GYRE (`gyre/gyre/data/tar/tar_fit.m+1.k+0.h5`,
//! written by libhdf5) and on files it writes itself.
//!
//! Expected values are what libhdf5's `h5dump` prints for the file
//! (attributes `k = 0`, `m = 1`, `q_0 = 0`, `cf/x_a = -1`, `cf/x_b = 1`;
//! dataset `cf/f` of 181 reals, CONTIGUOUS at byte offset 2784).

use spyres_gyre::cheb_fit_m::{H5Read, H5Write};
use spyres_gyre::hdf5io::Hdf5Io;

const TAR_FIT: &[u8] = include_bytes!(concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/tests/data/tar_fit.m+1.k+0.h5"
));

fn tar_fit_path() -> String {
    concat!(env!("CARGO_MANIFEST_DIR"), "/tests/data/tar_fit.m+1.k+0.h5")
        .to_string()
}

#[test]
fn libhdf5_tar_fit_file_reads_as_h5dump_reports() {
    let mut hi = Hdf5Io::open_ro(&tar_fit_path()).expect("open");
    let mut root = hi.root_read();
    assert_eq!(root.read_attr_int("k").unwrap(), 0);
    assert_eq!(root.read_attr_int("m").unwrap(), 1);
    assert_eq!(root.read_attr_real("q_0").unwrap().to_bits(), 0);
    let mut cf = H5Read::group(&mut root, "cf").expect("cf");
    assert_eq!(cf.read_attr_real("x_a").unwrap(), -1.0);
    assert_eq!(cf.read_attr_real("x_b").unwrap(), 1.0);
    let f = cf.alloc_read_dset("f").expect("f");
    assert_eq!(f.len(), 181);
    for (k, v) in f.iter().enumerate() {
        let at = 2784 + 8 * k;
        let raw = u64::from_le_bytes(TAR_FIT[at..at + 8].try_into().unwrap());
        assert_eq!(v.to_bits(), raw, "f({})", k + 1);
    }
    drop(cf);
    assert!(H5Read::group(&mut root, "missing").is_err());
    // tar_fit_m read_ and write_ through the same backend.
    let tf = spyres_gyre::tar_fit_m::TarFit::read(&mut root).expect("read_");
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let out = dir
        .join("p4_tar_fit_copy.h5")
        .to_string_lossy()
        .into_owned();
    let mut ho = Hdf5Io::create(&out);
    tf.write(&mut ho.root_write()).expect("write_");
    ho.final_().expect("final");
    let mut hb = Hdf5Io::open_ro(&out).expect("reopen");
    let mut rb = hb.root_read();
    assert_eq!(rb.read_attr_int("m").unwrap(), 1);
    let mut cb = H5Read::group(&mut rb, "cf").unwrap();
    assert_eq!(cb.alloc_read_dset("f").unwrap(), f);
}

#[test]
fn written_files_read_back_with_the_same_content() {
    let dir = std::path::Path::new(env!("CARGO_TARGET_TMPDIR"));
    let path = dir.join("p4_hdf5io_roundtrip.h5");
    let path = path.to_string_lossy().into_owned();
    let mut hi = Hdf5Io::create(&path);
    {
        let mut root = hi.root_write();
        root.write_attr_int("m", -3).unwrap();
        root.write_attr_real("q_0", 1.5e-300).unwrap();
        let mut g = H5Write::group(&mut root, "cf").unwrap();
        g.write_attr_real("x_a", -0.0).unwrap();
        g.write_dset("f", &[1.0, f64::MAX, -2.5]).unwrap();
        drop(g);
        for k in 0..12 {
            H5Write::group(&mut root, &format!("g{k:02}")).unwrap();
        }
    }
    hi.final_().expect("write");
    let mut back = Hdf5Io::open_ro(&path).expect("reopen");
    let mut root = back.root_read();
    assert_eq!(root.read_attr_int("m").unwrap(), -3);
    assert_eq!(root.read_attr_real("q_0").unwrap(), 1.5e-300);
    let mut g = H5Read::group(&mut root, "cf").unwrap();
    assert_eq!(
        g.read_attr_real("x_a").unwrap().to_bits(),
        (-0.0_f64).to_bits()
    );
    assert_eq!(g.alloc_read_dset("f").unwrap(), vec![1.0, f64::MAX, -2.5]);
    drop(g);
    for k in 0..12 {
        assert!(H5Read::group(&mut root, &format!("g{k:02}")).is_ok());
    }
    let mut ro = Hdf5Io::open_ro(&tar_fit_path()).unwrap();
    assert!(ro.root_write().write_attr_int("k", 1).is_err());
}
