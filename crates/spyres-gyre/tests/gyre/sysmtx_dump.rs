// SPDX-License-Identifier: GPL-3.0-or-later
//! The system-matrix `dump` (`block_sysmtx_m.fypp:711-739`,
//! `band_sysmtx_m.fypp:618-681`): files written for the block and banded
//! matrices, real and complex, before and after `factor`. The real files
//! are read back with the crate's HDF5 reader (attributes and the rank-1
//! datasets); the reader does not read the complex compound type, so the
//! complex files are only written here. The matrices are those of the
//! driver used to compare all eight files with `libgyre.a`'s dump through
//! libhdf5; setting `SPYRES_GYRE_DUMP_DIR` writes them there.

use spyres_gyre::cheb_fit_m::H5Read;
use spyres_gyre::ext_complex::ExtC;
use spyres_gyre::ext_real::ExtR;
use spyres_gyre::fcomplex::Cplx;
use spyres_gyre::hdf5io::Hdf5Io;
use spyres_gyre::sysmtx_dump::DumpScalar;
use spyres_gyre::sysmtx_factory::{sysmtx, Sysmtx};

const N: usize = 3;
const N_E: usize = 4;
const N_I: usize = 2;
const N_O: usize = 2;

#[allow(clippy::cast_precision_loss, clippy::cast_possible_wrap)]
fn val(a: usize, b: usize, c: usize, s: i64) -> f64 {
    let (a, b, c) = (a as i64, b as i64, c as i64);
    ((37 * a + 11 * b + 7 * c + s).rem_euclid(19) - 9) as f64 / 8.0
        + (a + b) as f64 / 16.0
}

trait Elem: DumpScalar {
    fn e(a: usize, b: usize, c: usize) -> Self;
    fn scl_i(i: usize) -> Self;
    fn scl_o(i: usize) -> Self;
    fn scl(k: usize) -> Self::Ext;
    /// The `scl_i` field of a real matrix, `None` for complex ones.
    fn real_scl_i(sm: &Sysmtx<Self>) -> Option<Vec<f64>>;
}

#[allow(clippy::cast_precision_loss)]
impl Elem for f64 {
    fn e(a: usize, b: usize, c: usize) -> Self {
        val(a, b, c, 1)
    }
    fn scl_i(i: usize) -> Self {
        1.0 + i as f64 / 4.0
    }
    fn scl_o(i: usize) -> Self {
        2.0 - i as f64 / 8.0
    }
    fn scl(k: usize) -> ExtR {
        ExtR::from_real(0.75 * k as f64)
    }
    fn real_scl_i(sm: &Sysmtx<Self>) -> Option<Vec<f64>> {
        Some(match sm {
            Sysmtx::Block(b) => b.scl_i.clone(),
            Sysmtx::Band(b) => b.scl_i.clone(),
        })
    }
}

#[allow(clippy::cast_precision_loss)]
impl Elem for Cplx {
    fn e(a: usize, b: usize, c: usize) -> Self {
        Cplx::new(val(a, b, c, 2), val(a, b, c, 7))
    }
    fn scl_i(i: usize) -> Self {
        Cplx::new(1.0 + i as f64 / 4.0, 0.5)
    }
    fn scl_o(i: usize) -> Self {
        Cplx::new(2.0 - i as f64 / 8.0, -0.25)
    }
    fn scl(k: usize) -> ExtC {
        ExtC::from_cplx(Cplx::new(0.75 * k as f64, 0.125))
    }
    fn real_scl_i(_sm: &Sysmtx<Self>) -> Option<Vec<f64>> {
        None
    }
}

/// The driver's matrix (1-based `i`, `j`, `k` as in Fortran).
fn build<T: Elem>(kind: &str, fac: bool) -> Sysmtx<T> {
    let mut sm: Sysmtx<T> =
        sysmtx(N, N_E, N_I, N_O, kind).expect("matrix_type");
    let mut b_i = vec![T::zero(); N_I * N_E];
    let mut b_o = vec![T::zero(); N_O * N_E];
    for j in 1..=N_E {
        for i in 1..=N_I {
            b_i[(i - 1) + (j - 1) * N_I] = T::e(i, j, 0);
        }
        for i in 1..=N_O {
            b_o[(i - 1) + (j - 1) * N_O] = T::e(i, j, 99);
        }
    }
    let scl_i: Vec<T> = (1..=N_I).map(T::scl_i).collect();
    let scl_o: Vec<T> = (1..=N_O).map(T::scl_o).collect();
    sm.set_b_i(&b_i, &scl_i);
    for k in 1..=N {
        let mut e_l = vec![T::zero(); N_E * N_E];
        let mut e_r = vec![T::zero(); N_E * N_E];
        for j in 1..=N_E {
            for i in 1..=N_E {
                e_l[(i - 1) + (j - 1) * N_E] = T::e(i, j, k);
                e_r[(i - 1) + (j - 1) * N_E] = T::e(i, j, k + 40);
            }
        }
        sm.set_e(k - 1, &e_l, &e_r, T::scl(k));
    }
    sm.set_b_o(&b_o, &scl_o);
    if fac {
        sm.factor().expect("factor");
    }
    sm
}

fn dump_and_check<T: Elem>(tag: &str, kind: &str, fac: bool) {
    let dir = std::env::var_os("SPYRES_GYRE_DUMP_DIR").map_or_else(
        || {
            std::env::temp_dir()
                .join(format!("spyres_gyre_dump_{}", std::process::id()))
        },
        std::path::PathBuf::from,
    );
    std::fs::create_dir_all(&dir).expect("dump dir");
    let name = format!(
        "{tag}_{}_{}.h5",
        kind.to_ascii_lowercase(),
        if fac { "f" } else { "u" }
    );
    let path = dir.join(&name);
    let file = path.to_string_lossy().into_owned();
    let sm = build::<T>(kind, fac);
    let mut hi = Hdf5Io::create(&file);
    sm.dump(&mut hi.root_write()).expect("dump");
    hi.final_().expect("write");

    if let Some(scl_i) = T::real_scl_i(&sm) {
        let mut hr = Hdf5Io::open_ro(&file).expect("read back");
        let mut root = hr.root_read();
        for (attr, want) in [("n", N), ("n_e", N_E), ("n_i", N_I), ("n_o", N_O)]
        {
            let got = root.read_attr_int(attr).expect("attribute");
            assert_eq!(usize::try_from(got).ok(), Some(want), "{name} {attr}");
        }
        let got = root.alloc_read_dset("scl_i").expect("scl_i");
        let same = got.len() == scl_i.len()
            && got
                .iter()
                .zip(&scl_i)
                .all(|(a, b)| a.to_bits() == b.to_bits());
        assert!(same, "{name} scl_i {got:?} vs {scl_i:?}");
    }
    if std::env::var_os("SPYRES_GYRE_DUMP_DIR").is_none() {
        std::fs::remove_file(&path).expect("remove");
        let _ = std::fs::remove_dir(&dir);
    }
}

#[test]
fn block_and_band_dumps_write_readable_files_with_the_matrix_attributes() {
    for kind in ["BLOCK", "BAND"] {
        for fac in [false, true] {
            dump_and_check::<f64>("r", kind, fac);
            dump_and_check::<Cplx>("c", kind, fac);
        }
    }
}
