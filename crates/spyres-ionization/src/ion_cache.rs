//! Embedded `FMION001` binary decoding, manifest verification, and `FMCENV01`
//! runtime cache helpers for ionization tables.
//!
//! Infrastructure, no upstream counterpart (directory layout checks mirror
//! `ionization/private/ion_tables_load.f90:54-175`).

use std::fs;
use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use spyres_utils::is_bad;
use spyres_utils::resolve_spyres_data_dir;

use crate::ion_ascii::{ion_table_filename, IonAsciiHeader};
use crate::ion_table_load::{IonTableGrid, ION_MIN_VERSION};
use crate::{
    IonError, ION_XS, ION_ZS, NUM_ION_VALS, NUM_ION_XS, NUM_ION_XS_FOR_Z,
    NUM_ION_ZS,
};
use std::io::Write;

pub(crate) const ION_TABLES_FULL_BIN: &[u8] =
    include_bytes!("../data/ion_tables_full.bin");
pub(crate) const ION_TABLES_FULL_MANIFEST: &str =
    include_str!("../data/ion_tables_full.toml");
pub(crate) const ION_TABLES_FULL_NAME: &str = "ion_tables_full.bin";
pub(crate) const ION_TABLES_MANIFEST_NAME: &str = "ion_tables_full.toml";
pub(crate) const FMION_MAGIC: &[u8; 8] = b"FMION001";
pub(crate) const FMION_HEADER_BYTES: usize = 24;
pub(crate) const ION_CACHE_MAGIC: &[u8; 8] = b"FMIONCA1";
pub(crate) const ION_CACHE_BUILDER_VERSION: u32 = 2;

impl IonTableGrid {
    pub(crate) fn decode_cache_payload(bytes: &[u8]) -> Result<Self, IonError> {
        let (lq_min, dq, nq, lt_min, dt, nt) = read_ion_cache_header(bytes)?;
        let cell_len = nq
            .checked_mul(nt)
            .and_then(|v| v.checked_mul(4))
            .ok_or_else(|| {
                IonError::Io("ion cache cell_len overflow".to_string())
            })?;
        let expected_body = NUM_ION_ZS
            .checked_mul(NUM_ION_XS)
            .and_then(|v| v.checked_mul(NUM_ION_VALS))
            .and_then(|v| v.checked_mul(cell_len))
            .and_then(|v| v.checked_mul(8))
            .ok_or_else(|| {
                IonError::Io("ion cache size overflow".to_string())
            })?;
        let expected_bytes =
            56usize.checked_add(expected_body).ok_or_else(|| {
                IonError::Io("ion cache byte size overflow".to_string())
            })?;
        if bytes.len() != expected_bytes {
            return Err(IonError::Io("ion cache size mismatch".to_string()));
        }
        let mut pos = 56usize;
        let mut coeffs = vec![vec![Vec::new(); NUM_ION_XS]; NUM_ION_ZS];
        for (iz, z_slots) in coeffs.iter_mut().enumerate().take(NUM_ION_ZS) {
            for (ix, slot) in z_slots.iter_mut().enumerate().take(NUM_ION_XS) {
                let mut vars = Vec::with_capacity(NUM_ION_VALS);
                for v in 0..NUM_ION_VALS {
                    let mut ch = Vec::with_capacity(cell_len);
                    for idx in 0..cell_len {
                        let s: [u8; 8] = bytes
                            .get(pos..pos + 8)
                            .and_then(|sl| sl.try_into().ok())
                            .ok_or_else(|| {
                                IonError::Io(
                                    "unexpected EOF in ion cache payload"
                                        .to_string(),
                                )
                            })?;
                        let val = f64::from_le_bytes(s);
                        if is_bad(val) {
                            return Err(IonError::Io(format!(
                                "non-finite ion cache coefficient ({val}) at (iz={iz}, ix={ix}, var={v}, idx={idx})"
                            )));
                        }
                        ch.push(val);
                        pos += 8;
                    }
                    vars.push(ch);
                }
                *slot = vars;
            }
        }
        Ok(Self {
            log_q_min: lq_min,
            del_log_q: dq,
            num_log_qs: nq,
            log_t_min: lt_min,
            del_log_t: dt,
            num_log_ts: nt,
            coeffs,
        })
    }

    #[doc(hidden)]
    pub fn encode_cache_payload(&self) -> Result<Vec<u8>, IonError> {
        let cell_len = self.num_log_qs * self.num_log_ts * 4;
        let mut out = Vec::with_capacity(
            56 + NUM_ION_ZS * NUM_ION_XS * NUM_ION_VALS * cell_len * 8,
        );
        out.extend_from_slice(ION_CACHE_MAGIC);
        out.extend_from_slice(&self.log_q_min.to_le_bytes());
        out.extend_from_slice(&self.del_log_q.to_le_bytes());
        out.extend_from_slice(&(self.num_log_qs as u64).to_le_bytes());
        out.extend_from_slice(&self.log_t_min.to_le_bytes());
        out.extend_from_slice(&self.del_log_t.to_le_bytes());
        out.extend_from_slice(&(self.num_log_ts as u64).to_le_bytes());
        for z_plane in self.coeffs.iter().take(NUM_ION_ZS) {
            for x_row in z_plane.iter().take(NUM_ION_XS) {
                for vals in x_row.iter().take(NUM_ION_VALS) {
                    if vals.len() != cell_len {
                        return Err(IonError::Io(
                            "inconsistent ion grid cell_len during cache encode"
                                .to_string(),
                        ));
                    }
                    for &val in vals {
                        out.extend_from_slice(&val.to_le_bytes());
                    }
                }
            }
        }
        Ok(out)
    }
}

fn read_ion_cache_header(
    bytes: &[u8],
) -> Result<(f64, f64, usize, f64, f64, usize), IonError> {
    if bytes.len() < 56 || &bytes[0..8] != ION_CACHE_MAGIC {
        return Err(IonError::Io("invalid ion cache header".to_string()));
    }
    let read_f64 = |off: usize| -> Result<f64, IonError> {
        let s: [u8; 8] = bytes
            .get(off..off + 8)
            .and_then(|v| v.try_into().ok())
            .ok_or_else(|| {
                IonError::Io("truncated ion cache header".to_string())
            })?;
        let val = f64::from_le_bytes(s);
        if is_bad(val) {
            return Err(IonError::Io(format!(
                "non-finite ion cache header f64 at offset {off}"
            )));
        }
        Ok(val)
    };
    let read_u64 = |off: usize| -> Result<usize, IonError> {
        let s: [u8; 8] = bytes
            .get(off..off + 8)
            .and_then(|v| v.try_into().ok())
            .ok_or_else(|| {
                IonError::Io("truncated ion cache header".to_string())
            })?;
        usize::try_from(u64::from_le_bytes(s)).map_err(|_| {
            IonError::Io("ion cache dimension overflow".to_string())
        })
    };
    let lq_min = read_f64(8)?;
    let dq = read_f64(16)?;
    let nq = read_u64(24)?;
    let lt_min = read_f64(32)?;
    let dt = read_f64(40)?;
    let nt = read_u64(48)?;
    if nq < 2 || nt < 2 || dq <= 0.0 || dt <= 0.0 {
        return Err(IonError::Io("invalid ion cache grid bounds".to_string()));
    }
    Ok((lq_min, dq, nq, lt_min, dt, nt))
}

pub(crate) fn validate_ion_data_dir(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
) -> Result<(), IonError> {
    if !data_dir.is_dir() {
        return Err(IonError::Io(format!(
            "ionization data path {} is not a directory",
            data_dir.display()
        )));
    }
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let expected =
                ion_table_filename(data_dir, file_prefix, z1_suffix, z, x);
            if !expected.is_file() {
                return Err(IonError::Io(format!(
                    "incomplete ionization data directory {}: missing expected table file {}",
                    data_dir.display(),
                    expected.display()
                )));
            }
        }
    }
    Ok(())
}

fn has_any_ion_table_entry(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
) -> bool {
    for (&z, &n_xs) in ION_ZS.iter().zip(NUM_ION_XS_FOR_Z.iter()) {
        for &x in ION_XS.iter().take(n_xs) {
            let p = ion_table_filename(data_dir, file_prefix, z1_suffix, z, x);
            if fs::symlink_metadata(&p).is_ok() {
                return true;
            }
        }
    }
    false
}

/// Resolve an external `ionization_data` directory from `flex_data_dir` or
/// `mesa_dir`, returning a loud error (`IonError::Io`) naming the directory
/// and missing table file whenever an `ionization_data` directory exists on
/// disk in an incomplete state (`ionization/private/ion_tables_load.f90:54-65`,
/// `89-104`, `146-175`).
pub(crate) fn resolve_ion_data_dir_from(
    flex_data_dir: &Path,
    mesa_dir: Option<&Path>,
) -> Result<Option<PathBuf>, IonError> {
    let sub = flex_data_dir.join("ionization_data");
    if fs::symlink_metadata(&sub).is_ok() {
        validate_ion_data_dir(&sub, "ion", "")?;
        return Ok(Some(sub));
    }
    let named_ion_dir = flex_data_dir.file_name().and_then(|s| s.to_str())
        == Some("ionization_data")
        && fs::symlink_metadata(flex_data_dir).is_ok();
    if named_ion_dir || has_any_ion_table_entry(flex_data_dir, "ion", "") {
        validate_ion_data_dir(flex_data_dir, "ion", "")?;
        return Ok(Some(flex_data_dir.to_path_buf()));
    }
    if let Some(m) = mesa_dir.filter(|p| !p.as_os_str().is_empty()) {
        let p = m.join("data").join("ionization_data");
        if fs::symlink_metadata(&p).is_ok() {
            validate_ion_data_dir(&p, "ion", "")?;
            return Ok(Some(p));
        }
    }
    Ok(None)
}

pub(crate) fn resolve_ion_data_dir() -> Result<Option<PathBuf>, IonError> {
    let d = resolve_spyres_data_dir();
    let mesa = std::env::var_os("MESA_DIR")
        .filter(|v| !v.is_empty())
        .map(PathBuf::from);
    resolve_ion_data_dir_from(&d, mesa.as_deref())
}

pub(crate) fn ion_cache_path(cache_root: &Path, source_sha: &str) -> PathBuf {
    cache_root.join("ionization").join(format!(
        "ionization_full.{}.v{ION_CACHE_BUILDER_VERSION}.bin",
        &source_sha[..16]
    ))
}

pub(crate) fn fmion_err(detail: String) -> IonError {
    IonError::TableParse {
        path: ION_TABLES_FULL_NAME.to_string(),
        detail,
    }
}

/// Parse the 24-byte `FMION001` header `(num_tables, num_vals, num_logQs,
/// num_logTs)`.
pub(crate) fn parse_fmion001_header(
    bytes: &[u8],
) -> Result<(usize, usize, usize, usize), IonError> {
    if bytes.len() < FMION_HEADER_BYTES
        || bytes.get(..8) != Some(FMION_MAGIC.as_slice())
    {
        return Err(fmion_err("invalid FMION001 header".to_string()));
    }
    let u32_hdr = |off: usize| -> usize {
        let b: [u8; 4] =
            [bytes[off], bytes[off + 1], bytes[off + 2], bytes[off + 3]];
        u32::from_le_bytes(b) as usize
    };
    Ok((u32_hdr(8), u32_hdr(12), u32_hdr(16), u32_hdr(20)))
}

/// Decode one `(28, nq, nt)` table of signed integer thousandths.
///
/// Each `logT` column starts with a flag byte and the `i32` value at
/// `iQ = 0`: flag `0` repeats it for every `logQ`, flag `1` is followed by
/// `nq - 1` `i16` successive differences, and flag `2` by a single `i16`
/// constant difference. Values are `f64::from(n) / scale`, which for the
/// MESA `%.3f` tables (`scale = 1000`) equals the correctly rounded decimal
/// parse of the ASCII token.
pub(crate) fn decode_fmion001_table(
    bytes: &[u8],
    pos: &mut usize,
    n_vals: usize,
    nq: usize,
    nt: usize,
    scale: f64,
) -> Result<Vec<Vec<f64>>, IonError> {
    fn take<const N: usize>(
        bytes: &[u8],
        p: &mut usize,
    ) -> Result<[u8; N], IonError> {
        let b: [u8; N] = bytes
            .get(*p..*p + N)
            .and_then(|s| s.try_into().ok())
            .ok_or_else(|| {
                fmion_err(format!("unexpected EOF at byte offset {p}"))
            })?;
        *p += N;
        Ok(b)
    }
    let step = |cur: i32, d: i16| -> Result<i32, IonError> {
        cur.checked_add(i32::from(d)).ok_or_else(|| {
            fmion_err("i32 overflow while summing differences".to_string())
        })
    };

    let mut raw = vec![vec![0.0_f64; nq * nt]; n_vals];
    for ch in &mut raw {
        for jt in 0..nt {
            let [flag] = take::<1>(bytes, pos)?;
            let mut cur = i32::from_le_bytes(take::<4>(bytes, pos)?);
            ch[jt] = f64::from(cur) / scale;
            match flag {
                0 => {
                    let val = ch[jt];
                    for iq in 1..nq {
                        ch[iq * nt + jt] = val;
                    }
                }
                1 => {
                    for iq in 1..nq {
                        let d = i16::from_le_bytes(take::<2>(bytes, pos)?);
                        cur = step(cur, d)?;
                        ch[iq * nt + jt] = f64::from(cur) / scale;
                    }
                }
                2 => {
                    let d0 = i16::from_le_bytes(take::<2>(bytes, pos)?);
                    for iq in 1..nq {
                        cur = step(cur, d0)?;
                        ch[iq * nt + jt] = f64::from(cur) / scale;
                    }
                }
                other => {
                    return Err(fmion_err(format!(
                        "unknown column flag {other} at byte offset {}",
                        *pos - 5
                    )));
                }
            }
        }
    }
    Ok(raw)
}

/// Flat top-level fields of the `ion_tables_full.toml` provenance manifest
/// written by `scripts/data/build_ion_tables.py`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct EmbeddedIonManifest {
    /// SHA-256 of `ion_tables_full.bin`.
    pub(crate) sha256: String,
    /// Byte length of `ion_tables_full.bin`.
    pub(crate) size_bytes: usize,
    /// `Z = 1` table suffix used for the build (`""`, `_CO_0`, `_CO_1`).
    pub(crate) z1_suffix: String,
    /// Upstream `ion_version` of the source tables.
    pub(crate) ion_version: i64,
    pub(crate) num_tables: usize,
    pub(crate) num_vals: usize,
    pub(crate) num_log_qs: usize,
    pub(crate) log_q_min: f64,
    pub(crate) log_q_max: f64,
    pub(crate) del_log_q: f64,
    pub(crate) num_log_ts: usize,
    pub(crate) log_t_min: f64,
    pub(crate) log_t_max: f64,
    pub(crate) del_log_t: f64,
    /// Integer scale of the stored values (`1000` for `%.3f` tables).
    pub(crate) value_scale: u32,
}

impl EmbeddedIonManifest {
    /// Parse the flat `key = value` lines ahead of the first `[table]`.
    fn parse(text: &str) -> Result<Self, IonError> {
        let err = |detail: String| IonError::TableParse {
            path: ION_TABLES_MANIFEST_NAME.to_string(),
            detail,
        };
        let mut kv: Vec<(&str, &str)> = Vec::new();
        for line in text.lines().map(str::trim) {
            if line.starts_with('[') {
                break;
            }
            if line.is_empty() || line.starts_with('#') {
                continue;
            }
            let (k, v) = line
                .split_once('=')
                .ok_or_else(|| err(format!("malformed line '{line}'")))?;
            kv.push((k.trim(), v.trim()));
        }
        let get = |key: &str| -> Result<&str, IonError> {
            kv.iter()
                .find(|(k, _)| *k == key)
                .map(|(_, v)| *v)
                .ok_or_else(|| err(format!("missing key '{key}'")))
        };
        let get_str = |key: &str| -> Result<String, IonError> {
            let v = get(key)?;
            v.strip_prefix('"')
                .and_then(|s| s.strip_suffix('"'))
                .map(str::to_string)
                .ok_or_else(|| err(format!("key '{key}' is not a string")))
        };
        let get_num = |key: &str| -> Result<f64, IonError> {
            let v = get(key)?;
            let val = v.parse::<f64>().map_err(|e| {
                err(format!("invalid number for '{key}' ({v}): {e}"))
            })?;
            if is_bad(val) {
                return Err(err(format!("non-finite '{key}' ({v})")));
            }
            Ok(val)
        };
        let get_int = |key: &str| -> Result<i64, IonError> {
            let v = get(key)?;
            v.parse::<i64>().map_err(|e| {
                err(format!("invalid integer for '{key}' ({v}): {e}"))
            })
        };
        let get_usize = |key: &str| -> Result<usize, IonError> {
            usize::try_from(get_int(key)?)
                .map_err(|_| err(format!("negative '{key}'")))
        };
        let format = get_str("format")?;
        if format != "FMION001" {
            return Err(err(format!("unsupported format '{format}'")));
        }
        let value_scale = u32::try_from(get_int("value_scale")?)
            .ok()
            .filter(|&s| s > 0)
            .ok_or_else(|| err("value_scale must be positive".to_string()))?;
        Ok(Self {
            sha256: get_str("sha256")?,
            size_bytes: get_usize("size_bytes")?,
            z1_suffix: get_str("z1_suffix")?,
            ion_version: get_int("ion_version")?,
            num_tables: get_usize("num_tables")?,
            num_vals: get_usize("num_vals")?,
            num_log_qs: get_usize("num_log_qs")?,
            log_q_min: get_num("log_q_min")?,
            log_q_max: get_num("log_q_max")?,
            del_log_q: get_num("del_log_q")?,
            num_log_ts: get_usize("num_log_ts")?,
            log_t_min: get_num("log_t_min")?,
            log_t_max: get_num("log_t_max")?,
            del_log_t: get_num("del_log_t")?,
            value_scale,
        })
    }

    /// Cross-check an `FMION001` payload against this manifest.
    pub(crate) fn check_fmion001(
        &self,
        len: usize,
        n_tables: usize,
        n_vals: usize,
        nq: usize,
        nt: usize,
    ) -> Result<(), IonError> {
        let expected_tables: usize = NUM_ION_XS_FOR_Z.iter().sum();
        let checks = [
            ("size_bytes", self.size_bytes, len),
            ("num_tables", self.num_tables, n_tables),
            ("num_tables (ion_Zs x ion_Xs)", expected_tables, n_tables),
            ("num_vals", self.num_vals, n_vals),
            ("num_vals (NUM_ION_VALS)", NUM_ION_VALS, n_vals),
            ("num_log_qs", self.num_log_qs, nq),
            ("num_log_ts", self.num_log_ts, nt),
        ];
        for (field, want, got) in checks {
            if want != got {
                return Err(fmion_err(format!(
                    "{field} = {got} differs from {want} in \
                     {ION_TABLES_MANIFEST_NAME}"
                )));
            }
        }
        if nq < 2 || nt < 2 || self.del_log_q <= 0.0 || self.del_log_t <= 0.0 {
            return Err(fmion_err(format!(
                "invalid grid ({nq} x {nt}, del_log_q={}, del_log_t={})",
                self.del_log_q, self.del_log_t
            )));
        }
        if self.ion_version < ION_MIN_VERSION {
            return Err(fmion_err(format!(
                "ion_version = {} is below min_version = {ION_MIN_VERSION}",
                self.ion_version
            )));
        }
        Ok(())
    }
}

/// Return the parsed embedded `ion_tables_full.toml` manifest.
pub(crate) fn embedded_ion_manifest(
) -> Result<&'static EmbeddedIonManifest, IonError> {
    static MANIFEST: OnceLock<Result<EmbeddedIonManifest, IonError>> =
        OnceLock::new();
    MANIFEST
        .get_or_init(|| EmbeddedIonManifest::parse(ION_TABLES_FULL_MANIFEST))
        .as_ref()
        .map_err(Clone::clone)
}

/// Byte length of the gfortran sequential unformatted header record in
/// `Read_ion_Cache` (`ion_tables_load.f90:492-494`:
/// `2*f64 + i32 + 3*f64 + i32 + 3*f64 + i32 = 76`).
const FORTRAN_ION_HDR_BYTES: usize = 76;
const FORTRAN_ION_HDR_REC_LEN: u32 = 76;

fn read_le_u32(bytes: &[u8], pos: &mut usize) -> Result<u32, IonError> {
    let b: [u8; 4] = bytes
        .get(*pos..*pos + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            IonError::Io("unexpected EOF reading Fortran cache marker".into())
        })?;
    *pos += 4;
    Ok(u32::from_le_bytes(b))
}

fn read_le_i32(bytes: &[u8], pos: &mut usize) -> Result<i32, IonError> {
    let b: [u8; 4] = bytes
        .get(*pos..*pos + 4)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            IonError::Io("unexpected EOF reading Fortran cache integer".into())
        })?;
    *pos += 4;
    Ok(i32::from_le_bytes(b))
}

fn read_le_f64(bytes: &[u8], pos: &mut usize) -> Result<f64, IonError> {
    let b: [u8; 8] = bytes
        .get(*pos..*pos + 8)
        .and_then(|s| s.try_into().ok())
        .ok_or_else(|| {
            IonError::Io("unexpected EOF reading Fortran cache float".into())
        })?;
    *pos += 8;
    Ok(f64::from_le_bytes(b))
}

// Upstream `Read_ion_Cache` (`ionization/private/ion_tables_load.f90:485`)
// declares `real(dp), parameter :: tiny = 1d-6` in double precision, unlike
// `Load1_ion_Table` (`ionization/private/ion_tables_load.f90:236`), which uses
// single-precision `real, parameter :: tiny = 1e-6`.
const READ_CACHE_TINY: f64 = 1.0e-6;

/// Reads an upstream MESA gfortran sequential unformatted per-table cache
/// (`.bin`, `Read_ion_Cache` in `ionization/private/ion_tables_load.f90:474-554`).
///
/// Validates header record metadata (`version`, `num_logQs`, `num_logTs`, `X`,
/// `Z`, and grid bounds within `READ_CACHE_TINY` = `1.0e-6`) before decoding the
/// Fortran column-major `tbl(1:4, 1:28, 1:num_logQs, 1:num_logTs)` spline
/// array into per-variable `[v][(iQ * num_log_ts + jT) * 4 + c]` layout.
///
/// # Errors
/// Returns [`IonError::Io`] if the file cannot be read, record framing is
/// invalid, or any cached header field mismatches `reference` or `(x, z)`.
#[allow(clippy::cast_possible_truncation, clippy::cast_sign_loss)]
pub fn read_ion_cache(
    x: f64,
    z: f64,
    reference: &IonAsciiHeader,
    cache_path: &Path,
) -> Result<Vec<Vec<f64>>, IonError> {
    let bytes = fs::read(cache_path).map_err(|e| {
        IonError::Io(format!("failed to read {}: {e}", cache_path.display()))
    })?;
    let mut pos = 0usize;
    let rec1_len = read_le_u32(&bytes, &mut pos)? as usize;
    if rec1_len != FORTRAN_ION_HDR_BYTES {
        return Err(IonError::Io(format!(
            "{}: invalid Fortran cache header record length {rec1_len}",
            cache_path.display()
        )));
    }
    let x_in = read_le_f64(&bytes, &mut pos)?;
    let z_in = read_le_f64(&bytes, &mut pos)?;
    let nt_in = i64::from(read_le_i32(&bytes, &mut pos)?);
    let lt_min_in = read_le_f64(&bytes, &mut pos)?;
    let lt_max_in = read_le_f64(&bytes, &mut pos)?;
    let dt_in = read_le_f64(&bytes, &mut pos)?;
    let nq_in = i64::from(read_le_i32(&bytes, &mut pos)?);
    let lq_min_in = read_le_f64(&bytes, &mut pos)?;
    let lq_max_in = read_le_f64(&bytes, &mut pos)?;
    let dq_in = read_le_f64(&bytes, &mut pos)?;
    let ver_in = i64::from(read_le_i32(&bytes, &mut pos)?);
    let rec1_end = read_le_u32(&bytes, &mut pos)? as usize;
    if rec1_end != rec1_len {
        return Err(IonError::Io(format!(
            "{}: corrupted Fortran header end marker",
            cache_path.display()
        )));
    }

    let ref_nq = i64::try_from(reference.num_log_qs).map_err(|_| {
        IonError::Io("reference num_log_qs overflows i64".to_string())
    })?;
    let ref_nt = i64::try_from(reference.num_log_ts).map_err(|_| {
        IonError::Io("reference num_log_ts overflows i64".to_string())
    })?;
    if reference.version != ver_in
        || ref_nq != nq_in
        || ref_nt != nt_in
        || (x - x_in).abs() > READ_CACHE_TINY
        || (z - z_in).abs() > READ_CACHE_TINY
        || (reference.log_t_min - lt_min_in).abs() > READ_CACHE_TINY
        || (reference.log_t_max - lt_max_in).abs() > READ_CACHE_TINY
        || (reference.del_log_t - dt_in).abs() > READ_CACHE_TINY
        || (reference.log_q_min - lq_min_in).abs() > READ_CACHE_TINY
        || (reference.log_q_max - lq_max_in).abs() > READ_CACHE_TINY
        || (reference.del_log_q - dq_in).abs() > READ_CACHE_TINY
    {
        return Err(IonError::Io(format!(
            "{}: Fortran cache header mismatch",
            cache_path.display()
        )));
    }

    let nq = reference.num_log_qs;
    let nt = reference.num_log_ts;
    let expected_data_bytes = 4usize
        .checked_mul(NUM_ION_VALS)
        .and_then(|v| v.checked_mul(nq))
        .and_then(|v| v.checked_mul(nt))
        .and_then(|v| v.checked_mul(8))
        .ok_or_else(|| {
            IonError::Io("Fortran ion cache size overflow".to_string())
        })?;
    let rec2_len = read_le_u32(&bytes, &mut pos)? as usize;
    if rec2_len != expected_data_bytes {
        return Err(IonError::Io(format!(
            "{}: Fortran cache data record length {rec2_len} != {expected_data_bytes}",
            cache_path.display()
        )));
    }
    if bytes.len() < pos + rec2_len + 4 {
        return Err(IonError::Io(format!(
            "{}: truncated Fortran cache data record",
            cache_path.display()
        )));
    }

    let mut tbl = vec![vec![0.0_f64; nq * nt * 4]; NUM_ION_VALS];
    for jt in 0..nt {
        for iq in 0..nq {
            for var_slice in tbl.iter_mut().take(NUM_ION_VALS) {
                let dst = (iq * nt + jt) * 4;
                for c in 0..4 {
                    var_slice[dst + c] = read_le_f64(&bytes, &mut pos)?;
                }
            }
        }
    }
    let rec2_end = read_le_u32(&bytes, &mut pos)? as usize;
    if rec2_end != rec2_len {
        return Err(IonError::Io(format!(
            "{}: corrupted Fortran data end marker",
            cache_path.display()
        )));
    }
    Ok(tbl)
}

/// Writes an upstream-compatible gfortran sequential unformatted per-table
/// cache file (`Load1_ion_Table` in `ionization/private/ion_tables_load.f90:346-358`).
pub(crate) fn write_ion_cache(
    x: f64,
    z: f64,
    reference: &IonAsciiHeader,
    cache_path: &Path,
    tbl: &[Vec<f64>],
) -> Result<(), IonError> {
    if let Some(parent) = cache_path.parent() {
        if !parent.as_os_str().is_empty() {
            fs::create_dir_all(parent).map_err(|e| {
                IonError::Io(format!(
                    "failed to create cache dir {}: {e}",
                    parent.display()
                ))
            })?;
        }
    }
    let nq = reference.num_log_qs;
    let nt = reference.num_log_ts;
    let data_bytes = 4 * NUM_ION_VALS * nq * nt * 8;
    let rec1_len = FORTRAN_ION_HDR_REC_LEN;
    let rec2_len = u32::try_from(data_bytes).map_err(|_| {
        IonError::Io("Fortran ion cache exceeds 32-bit record limit".into())
    })?;
    let nt_i32 = i32::try_from(nt).map_err(|_| {
        IonError::Io("num_log_ts exceeds 32-bit signed integer".into())
    })?;
    let nq_i32 = i32::try_from(nq).map_err(|_| {
        IonError::Io("num_log_qs exceeds 32-bit signed integer".into())
    })?;
    let ver_i32 = i32::try_from(reference.version).map_err(|_| {
        IonError::Io("ion version exceeds 32-bit signed integer".into())
    })?;

    let mut buf =
        Vec::with_capacity(8 + FORTRAN_ION_HDR_BYTES + 8 + data_bytes);
    buf.extend_from_slice(&rec1_len.to_le_bytes());
    buf.extend_from_slice(&x.to_le_bytes());
    buf.extend_from_slice(&z.to_le_bytes());
    buf.extend_from_slice(&nt_i32.to_le_bytes());
    buf.extend_from_slice(&reference.log_t_min.to_le_bytes());
    buf.extend_from_slice(&reference.log_t_max.to_le_bytes());
    buf.extend_from_slice(&reference.del_log_t.to_le_bytes());
    buf.extend_from_slice(&nq_i32.to_le_bytes());
    buf.extend_from_slice(&reference.log_q_min.to_le_bytes());
    buf.extend_from_slice(&reference.log_q_max.to_le_bytes());
    buf.extend_from_slice(&reference.del_log_q.to_le_bytes());
    buf.extend_from_slice(&ver_i32.to_le_bytes());
    buf.extend_from_slice(&rec1_len.to_le_bytes());

    buf.extend_from_slice(&rec2_len.to_le_bytes());
    for jt in 0..nt {
        for iq in 0..nq {
            for var_slice in tbl.iter().take(NUM_ION_VALS) {
                let src = (iq * nt + jt) * 4;
                for c in 0..4 {
                    buf.extend_from_slice(&var_slice[src + c].to_le_bytes());
                }
            }
        }
    }
    buf.extend_from_slice(&rec2_len.to_le_bytes());

    let pid = std::process::id();
    let file_name = cache_path
        .file_name()
        .and_then(|n| n.to_str())
        .unwrap_or("ion_cache.bin");
    let tmp_path = cache_path.with_file_name(format!(".{file_name}.tmp.{pid}"));
    {
        let mut f = fs::File::create(&tmp_path).map_err(|e| {
            IonError::Io(format!(
                "failed to create {}: {e}",
                tmp_path.display()
            ))
        })?;
        f.write_all(&buf).map_err(|e| {
            IonError::Io(format!("failed to write {}: {e}", tmp_path.display()))
        })?;
    }
    fs::rename(&tmp_path, cache_path).map_err(|e| {
        let _ = fs::remove_file(&tmp_path);
        IonError::Io(format!(
            "failed to rename {} to {}: {e}",
            tmp_path.display(),
            cache_path.display()
        ))
    })?;
    Ok(())
}

#[cfg(test)]
#[path = "unit_tests/inline/ion_cache.rs"]
mod tests;
