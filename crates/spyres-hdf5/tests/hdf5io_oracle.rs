// SPDX-License-Identifier: GPL-3.0-or-later
//! Every row of the MESA 26.4.1 `hdf5io_t` oracle
//! (`benchmarks/fortran_mesa/hdf5io_oracles`, MESA's `libforum.a` with the
//! MESA SDK's libhdf5 1.14.6) against `spyres-hdf5` on the same h5py
//! fixtures: names in hdf5io's order, Fortran shapes, and values bit for
//! bit after conversion to the memory type MESA asked for.

use std::path::PathBuf;

use spyres_hdf5::{Attribute, File, Group, Native, Values};

fn repo() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

fn group(f: &File, path: &str) -> Group {
    let root = f.root().expect("root");
    let p = path.trim_matches('/');
    if p.is_empty() {
        root
    } else {
        root.group(p).expect("group")
    }
}

fn split(path: &str) -> (&str, &str) {
    match path.rfind('/') {
        Some(i) => (&path[..i], &path[i + 1..]),
        None => ("/", path),
    }
}

fn fortran_shape(c_shape: &[u64]) -> String {
    if c_shape.is_empty() {
        return "-".into();
    }
    c_shape.iter().rev().map(u64::to_string).collect::<Vec<_>>().join(",")
}

fn hex_bytes(b: &[u8]) -> String {
    use std::fmt::Write;
    b.iter().fold(String::new(), |mut out, x| {
        let _ = write!(out, "{x:02X}");
        out
    })
}

fn render(v: &Values) -> String {
    match v {
        Values::F64(x) => x.iter().map(|y| format!("{:016X}", y.to_bits())).collect::<Vec<_>>().join(","),
        Values::F32(x) => x.iter().map(|y| format!("{:08X}", y.to_bits())).collect::<Vec<_>>().join(","),
        Values::I32(x) => x.iter().map(i32::to_string).collect::<Vec<_>>().join(","),
        Values::I64(x) => x.iter().map(i64::to_string).collect::<Vec<_>>().join(","),
    }
}

fn native(kind: &str) -> Option<Native> {
    match kind {
        "rd" => Some(Native::F64),
        "rs" => Some(Native::F32),
        "is" => Some(Native::I32),
        "id" => Some(Native::I64),
        _ => None,
    }
}

fn attr_value(a: &Attribute, kind: &str) -> String {
    if let Some(n) = native(kind) {
        return render(&a.read(n).expect("attribute read"));
    }
    let len: usize = kind[1..].parse().expect("string length");
    a.read_fixed_strings(len)
        .expect("attribute strings")
        .iter()
        .map(|s| hex_bytes(s))
        .collect::<Vec<_>>()
        .join(",")
}

#[test]
fn every_hdf5io_oracle_row_matches_mesa_26_4_1() {
    let root = repo();
    let tsv = std::fs::read_to_string(
        root.join("benchmarks/fortran_mesa/hdf5io_oracles/mesa_26_4_1_hdf5io_oracles.tsv"),
    )
    .expect("oracle TSV");
    let data = root.join("crates/spyres-hdf5/tests/data");
    let mut rows = 0;
    for line in tsv.lines().filter(|l| !l.starts_with('#') && !l.is_empty()) {
        let cols: Vec<&str> = line.split('\t').collect();
        let (file, kind, path, shape, want) = (cols[0], cols[1], cols[2], cols[3], cols[4]);
        let ctx = format!("{file} {kind} {path}");
        let fh = File::open(data.join(file)).expect("open fixture");
        let (got_shape, got) = if kind == "names" {
            let g = group(&fh, path);
            (
                "-".to_string(),
                format!(
                    "groups={};dsets={};attrs={}",
                    g.group_names().expect("groups").join(","),
                    g.dataset_names().expect("dsets").join(","),
                    g.attr_names().expect("attrs").join(",")
                ),
            )
        } else if let Some(k) = kind.strip_prefix("attr_") {
            let (g, a) = path.split_once(':').expect("group:attr");
            let at = group(&fh, g).attr(a).expect("attribute");
            (fortran_shape(&at.shape()), attr_value(&at, k))
        } else {
            let (gpath, dname) = split(path);
            let ds = group(&fh, gpath).dataset(dname).expect("dataset");
            let vals = if let Some(n) = native(kind) {
                render(&ds.read(n).expect("read"))
            } else if kind == "cd" {
                let parts = ds.read_compound_f64(&["re", "im"]).expect("complex");
                (0..parts[0].len())
                    .flat_map(|i| [parts[0][i], parts[1][i]])
                    .map(|y| format!("{:016X}", y.to_bits()))
                    .collect::<Vec<_>>()
                    .join(",")
            } else {
                let len: usize = kind[1..].parse().expect("string length");
                ds.read_fixed_strings(len)
                    .expect("strings")
                    .iter()
                    .map(|s| hex_bytes(s))
                    .collect::<Vec<_>>()
                    .join(",")
            };
            (fortran_shape(&ds.shape()), vals)
        };
        assert_eq!(got_shape, shape, "shape {ctx}");
        assert_eq!(got, want, "values {ctx}");
        rows += 1;
    }
    assert_eq!(rows, 64, "every oracle row read");
}
