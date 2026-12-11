// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for `crate::h5`.

use super::*;
use std::path::PathBuf;

/// Parses a Python `float.hex()` string (`[-]0x<h>.<hhh>p<+|->e`).
fn parse_hex_float(s: &str) -> f64 {
    let (neg, body) =
        s.strip_prefix('-').map_or((false, s), |rest| (true, rest));
    let body = body.strip_prefix("0x").expect("0x prefix");
    let (mant, exp) = body.split_once('p').expect("exponent");
    let (int_part, frac) = mant.split_once('.').unwrap_or((mant, ""));
    let lead = u64::from_str_radix(int_part, 16).expect("leading digit");
    let exp: i32 = exp.parse().expect("exponent value");
    let v = if lead == 0 && frac.chars().all(|c| c == '0') {
        0.0
    } else {
        // Normal binary64: leading digit 1 and 13 hex fraction digits.
        assert_eq!(lead, 1, "{s}");
        let mut digits = frac.to_string();
        while digits.len() < 13 {
            digits.push('0');
        }
        let frac_bits = u64::from_str_radix(&digits, 16).expect("fraction");
        let biased = u64::try_from(exp + 1023).expect("normal exponent");
        f64::from_bits((biased << 52) | frac_bits)
    };
    if neg {
        -v
    } else {
        v
    }
}

/// SHA-256 (FIPS 180-4, section 6.2) of `msg`, for comparing dataset
/// digests with Python's `hashlib.sha256` in the fixtures without a new
/// dependency. Test-only; checked against the NIST vectors below.
pub(crate) fn sha256(msg: &[u8]) -> [u8; 32] {
    // Section 4.2.2: first 32 bits of the fractional parts of the cube
    // roots of the first 64 primes.
    const K: [u32; 64] = [
        0x428a2f98, 0x71374491, 0xb5c0fbcf, 0xe9b5dba5, 0x3956c25b, 0x59f111f1,
        0x923f82a4, 0xab1c5ed5, 0xd807aa98, 0x12835b01, 0x243185be, 0x550c7dc3,
        0x72be5d74, 0x80deb1fe, 0x9bdc06a7, 0xc19bf174, 0xe49b69c1, 0xefbe4786,
        0x0fc19dc6, 0x240ca1cc, 0x2de92c6f, 0x4a7484aa, 0x5cb0a9dc, 0x76f988da,
        0x983e5152, 0xa831c66d, 0xb00327c8, 0xbf597fc7, 0xc6e00bf3, 0xd5a79147,
        0x06ca6351, 0x14292967, 0x27b70a85, 0x2e1b2138, 0x4d2c6dfc, 0x53380d13,
        0x650a7354, 0x766a0abb, 0x81c2c92e, 0x92722c85, 0xa2bfe8a1, 0xa81a664b,
        0xc24b8b70, 0xc76c51a3, 0xd192e819, 0xd6990624, 0xf40e3585, 0x106aa070,
        0x19a4c116, 0x1e376c08, 0x2748774c, 0x34b0bcb5, 0x391c0cb3, 0x4ed8aa4a,
        0x5b9cca4f, 0x682e6ff3, 0x748f82ee, 0x78a5636f, 0x84c87814, 0x8cc70208,
        0x90befffa, 0xa4506ceb, 0xbef9a3f7, 0xc67178f2,
    ];
    // Section 5.3.3: initial hash value.
    let mut h: [u32; 8] = [
        0x6a09e667, 0xbb67ae85, 0x3c6ef372, 0xa54ff53a, 0x510e527f, 0x9b05688c,
        0x1f83d9ab, 0x5be0cd19,
    ];
    // Section 5.1.1: append 0x80, zero-pad to 56 mod 64, then the
    // message length in bits as a big-endian u64.
    let mut data = msg.to_vec();
    data.push(0x80);
    while data.len() % 64 != 56 {
        data.push(0);
    }
    data.extend_from_slice(&((msg.len() as u64) * 8).to_be_bytes());
    // Section 6.2.2: process each 512-bit block.
    for block in data.as_chunks::<64>().0 {
        let mut w = [0_u32; 64];
        for (t, word) in block.as_chunks::<4>().0.iter().enumerate() {
            w[t] = u32::from_be_bytes(*word);
        }
        for t in 16..64 {
            let s0 = w[t - 15].rotate_right(7)
                ^ w[t - 15].rotate_right(18)
                ^ (w[t - 15] >> 3);
            let s1 = w[t - 2].rotate_right(17)
                ^ w[t - 2].rotate_right(19)
                ^ (w[t - 2] >> 10);
            w[t] = w[t - 16]
                .wrapping_add(s0)
                .wrapping_add(w[t - 7])
                .wrapping_add(s1);
        }
        let [mut a, mut b, mut c, mut d, mut e, mut f, mut g, mut hh] = h;
        for t in 0..64 {
            let big_s1 =
                e.rotate_right(6) ^ e.rotate_right(11) ^ e.rotate_right(25);
            let ch = (e & f) ^ (!e & g);
            let t1 = hh
                .wrapping_add(big_s1)
                .wrapping_add(ch)
                .wrapping_add(K[t])
                .wrapping_add(w[t]);
            let big_s0 =
                a.rotate_right(2) ^ a.rotate_right(13) ^ a.rotate_right(22);
            let maj = (a & b) ^ (a & c) ^ (b & c);
            let t2 = big_s0.wrapping_add(maj);
            hh = g;
            g = f;
            f = e;
            e = d.wrapping_add(t1);
            d = c;
            c = b;
            b = a;
            a = t1.wrapping_add(t2);
        }
        for (hi, v) in h.iter_mut().zip([a, b, c, d, e, f, g, hh]) {
            *hi = hi.wrapping_add(v);
        }
    }
    let mut out = [0_u8; 32];
    for (chunk, v) in out.as_chunks_mut::<4>().0.iter_mut().zip(h) {
        *chunk = v.to_be_bytes();
    }
    out
}

/// Lowercase hex SHA-256 of `values` as little-endian `float64` bytes,
/// as `hashlib.sha256(np.asarray(v, '<f8').tobytes())` gives.
pub(crate) fn sha256_f64_le(values: &[f64]) -> String {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    to_hex(&sha256(&bytes))
}

/// Lowercase hex of `bytes`, as `hashlib`'s `hexdigest()` prints it.
pub(crate) fn to_hex(bytes: &[u8]) -> String {
    use std::fmt::Write as _;
    bytes
        .iter()
        .fold(String::with_capacity(2 * bytes.len()), |mut s, b| {
            let _ = write!(s, "{b:02x}");
            s
        })
}

/// One dataset of an h5py digest fixture: stored dims, the SHA-256 of
/// its `float64` values in stored (C) order, and `(flat index, value)`
/// spot checks.
pub(crate) struct DatasetDigest {
    pub(crate) name: String,
    pub(crate) dims: Vec<usize>,
    pub(crate) sha256: String,
    pub(crate) spots: Vec<(usize, f64)>,
}

/// Reads an h5py digest fixture (`*.digest.txt`; recipe in its header).
pub(crate) fn read_digest_fixture(file: &str) -> Vec<DatasetDigest> {
    let path = fixture_dir().join(file);
    let text = std::fs::read_to_string(&path).expect("digest fixture");
    let mut out: Vec<DatasetDigest> = Vec::new();
    for line in text.lines().filter(|l| !l.starts_with('#')) {
        let mut it = line.split_whitespace();
        match it.next() {
            Some("dataset") => out.push(DatasetDigest {
                name: it.next().expect("name").to_string(),
                dims: it.map(|d| d.parse().expect("dim")).collect(),
                sha256: String::new(),
                spots: Vec::new(),
            }),
            Some("sha256") => {
                out.last_mut().expect("dataset").sha256 =
                    it.next().expect("digest").to_string();
            }
            Some("spot") => {
                let k = it.next().expect("index").parse().expect("index");
                let v = parse_hex_float(it.next().expect("value"));
                out.last_mut().expect("dataset").spots.push((k, v));
            }
            None => {}
            Some(other) => panic!("{file}: unexpected line '{other}'"),
        }
    }
    out
}

/// Asserts that `values` (stored C order, shape `dims`) match the
/// fixture's digest of dataset `name` bit for bit.
pub(crate) fn assert_matches_digest(
    fixture: &str,
    d: &DatasetDigest,
    dims: &[usize],
    values: &[f64],
) {
    let name = &d.name;
    assert_eq!(dims, d.dims.as_slice(), "{fixture}: shape of '{name}'");
    assert_eq!(
        values.len(),
        d.dims.iter().product::<usize>(),
        "{fixture}: size of '{name}'"
    );
    for &(k, v) in &d.spots {
        assert_eq!(
            values[k].to_bits(),
            v.to_bits(),
            "{fixture}: '{name}'[{k}] = {:e}, h5py gives {v:e}",
            values[k]
        );
    }
    assert_eq!(
        sha256_f64_le(values),
        d.sha256,
        "{fixture}: sha256 of '{name}'"
    );
}

pub(crate) fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/data/hdf5_min")
}

/// `star/test_suite/custom_rates/tables_hashimoto/<file>` in the MESA
/// `26.4.1` test-inputs bundle; `None` (skip) only when the bundle is
/// absent and `SPYRES_REQUIRE_ZERO_SKIPS` is opted out, otherwise a
/// missing file panics ([`spyres_utils::require_mesa_test_input_path`]).
pub(crate) fn case_table_path(file: &str) -> Option<PathBuf> {
    spyres_utils::require_mesa_test_input_path(&format!(
        "star/test_suite/custom_rates/tables_hashimoto/{file}"
    ))
}

fn assert_matches_h5py_digest(h5: &std::path::Path, fixture: &str) {
    let f = H5File::open(h5).expect("open upstream HDF5 file");
    let digests = read_digest_fixture(fixture);
    assert_eq!(digests.len(), 5, "{fixture}: five datasets expected");
    for d in &digests {
        let (dims, values) = f.read_f64_dataset(&d.name).expect(&d.name);
        assert_matches_digest(fixture, d, &dims, &values);
    }
}

/// NIST FIPS 180-4 example vectors (`""` and `"abc"`), plus a two-block
/// message.
#[test]
fn test_sha256_matches_nist_vectors() {
    let hex = |m: &[u8]| to_hex(&sha256(m));
    assert_eq!(
        hex(b""),
        "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855"
    );
    assert_eq!(
        hex(b"abc"),
        "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad"
    );
    assert_eq!(
        hex(b"abcdbcdecdefdefgefghfghighijhijkijkljklmklmnlmnomnopnopq"),
        "248d6a61d20638b8e5c026930c3e6039a33ce45964ff2167f6ecedd419db06c1"
    );
}

#[test]
fn test_hex_float_parser_round_trips_known_values() {
    assert_eq!(parse_hex_float("0x1.0000000000000p+0"), 1.0);
    assert_eq!(parse_hex_float("-0x1.8p+1"), -3.0);
    assert_eq!(parse_hex_float("0x0.0p+0"), 0.0);
    assert_eq!(parse_hex_float("0x1.47ae147ae147bp-7"), 0.01);
}

#[test]
fn test_reads_custom_rates_n14_table_bit_identical_to_h5py() {
    let Some(h5) = case_table_path("GMP_r_n14_wk_c14.h5") else {
        return;
    };
    assert_matches_h5py_digest(&h5, "GMP_r_n14_wk_c14.digest.txt");
}

#[test]
fn test_reads_custom_rates_c14_table_bit_identical_to_h5py() {
    let Some(h5) = case_table_path("GMP_r_c14_wk-minus_n14.h5") else {
        return;
    };
    assert_matches_h5py_digest(&h5, "GMP_r_c14_wk-minus_n14.digest.txt");
}

#[test]
fn test_rejects_missing_dataset_and_non_hdf5_input() {
    let Some(h5) = case_table_path("GMP_r_n14_wk_c14.h5") else {
        return;
    };
    let f = H5File::open(&h5).expect("open");
    let e = f.read_f64_dataset("nope").expect_err("missing dataset");
    assert!(e.to_string().contains("HDF5 object not found"), "{e}");
    let e = H5File::open(&fixture_dir().join("S13_r_be7_wk_li7.digest.txt"))
        .err()
        .expect("text file is not HDF5");
    assert!(
        e.to_string().contains("no HDF5 superblock signature"),
        "{e}"
    );
}
