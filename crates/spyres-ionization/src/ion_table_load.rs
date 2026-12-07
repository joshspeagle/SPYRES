//! Four-dimensional $(Z, X, \log Q, \log T)$ ionization table loader and
//! full built-in $175 \times 102$ bicubic spline grid (`ion_tables_load.f90`).
//!
//! Provides [`IonTableGrid`], including:
//! - [`IonTableGrid::builtin`]: Lazily initialized full $175 \times 102$
//!   $(\log Q, \log T)$ grid (`iQ = 0..174`, $\log Q \in [-10.0, 5.66]$;
//!   `jT = 0..101`, $\log T \in [2.10, 8.16]$) across all 22 $(Z, X)$
//!   tables (`ion_tables_full.bin`), containing exact upstream MESA not-a-knot
//!   bicubic spline coefficients across $(Z, X)$.
//! - [`IonTableGrid::from_data_dir`]: Full 22-table ASCII loader (`ion_*.data`)
//!   that validates every table header against upstream `ion_read_sizes` and
//!   `Load1_ion_Table` checks, builds global $175 \times 102$ not-a-knot
//!   bicubic splines via [`spyres_interp2d::interp_mkbicub_db`], and
//!   sanitizes non-finite higher-order derivatives
//!   (`Check_ion_Interpolation_Data`).
//!
//! The embedded `ion_tables_full.bin` (`FMION001`) is rebuilt from the MESA
//! `26.4.1` ASCII tables by `scripts/data/build_ion_tables.py`, which also
//! writes the provenance manifest `ion_tables_full.toml` (SHA-256, source
//! tables, `Z = 1` suffix, and grid bounds) read by
//! [`IonTableGrid::try_from_embedded_full`].

use std::path::{Path, PathBuf};
use std::sync::OnceLock;

use rayon::prelude::*;
use spyres_math::{exp10, log10};
use spyres_utils::cache_envelope::{
    read_verified_cache, write_verified_cache_atomic,
};
use spyres_utils::resolve_spyres_cache_dir;
use spyres_utils::sha256::compute_sha256_bytes;

use crate::ion_ascii::{
    build_table_splines, compute_ion_dir_sha256, get_ion_table_filenames,
    ion_read_sizes, load1_ion_table, parse_ion_ascii_table,
    read_and_validate_ion_headers, IonAsciiHeader,
};
use crate::ion_cache::{
    decode_fmion001_table, embedded_ion_manifest, fmion_err, ion_cache_path,
    parse_fmion001_header, resolve_ion_data_dir, EmbeddedIonManifest,
    FMION_HEADER_BYTES, ION_CACHE_BUILDER_VERSION, ION_CACHE_MAGIC,
    ION_TABLES_FULL_BIN, ION_TABLES_FULL_NAME, ION_TABLES_MANIFEST_NAME,
};
use crate::{
    IonError, IonScalar, ION_XS, ION_ZS, NUM_ION_XS, NUM_ION_XS_FOR_Z,
    NUM_ION_ZS,
};

/// Minimum accepted `ion_*.data` format version (`min_version = 49`,
/// `ionization/public/ionization_def.f90:91`).
pub const ION_MIN_VERSION: i64 = 49;

/// Header comparison tolerance of `Load1_ion_Table`.
///
/// Upstream declares `real(dp), parameter :: tiny = 1e-6`
/// (`ionization/private/ion_tables_load.f90:236`); the default-real literal
/// `1e-6` is rounded to single precision before widening, giving
/// `f64::from(1.0e-6_f32)`.
pub const ION_HEADER_TINY: f64 = 9.999_999_974_752_427e-7;

/// Precomputed 4D $(Z, X, \log Q, \log T)$ ionization spline grid.
#[derive(Debug, Clone)]
pub struct IonTableGrid {
    /// Minimum $\log Q = \log_{10}\rho - 2\log_{10} T + 12$ on the grid.
    pub log_q_min: f64,
    /// Uniform grid spacing $\Delta \log Q$.
    pub del_log_q: f64,
    /// Number of $\log Q$ grid nodes (`>= 2`).
    pub num_log_qs: usize,
    /// Minimum $\log_{10} T$ on the grid.
    pub log_t_min: f64,
    /// Uniform grid spacing $\Delta \log_{10} T$.
    pub del_log_t: f64,
    /// Number of $\log_{10} T$ grid nodes (`>= 2`).
    pub num_log_ts: usize,
    /// Bicubic spline coefficients laid out as
    /// `[iz][ix][v][(iQ * num_log_ts + jT) * 4 + c]`.
    pub coeffs: Vec<Vec<Vec<Vec<f64>>>>,
}

impl IonTableGrid {
    /// Return the full $175 \times 102$ $(\log Q, \log T)$ ionization spline
    /// grid across all $(Z, X)$ compositions (`iQ = 0..174`, $\log Q \in
    /// [-10.0, 5.66]$; `jT = 0..101`, $\log T \in [2.10, 8.16]$), returning an
    /// error if cache verification or table loading fails.
    ///
    /// # Errors
    /// Returns [`IonError`] if a corrupt runtime cache is encountered or ASCII
    /// source tables fail validation.
    pub fn builtin_checked() -> Result<&'static Self, IonError> {
        static BUILTIN: OnceLock<Result<IonTableGrid, IonError>> =
            OnceLock::new();
        BUILTIN
            .get_or_init(Self::build_builtin_checked)
            .as_ref()
            .map_err(Clone::clone)
    }

    /// Return the full $175 \times 102$ $(\log Q, \log T)$ ionization spline
    /// grid across all $(Z, X)$ compositions.
    ///
    /// Prefer [`Self::builtin_checked`] on fallible paths (`PyO3`).
    ///
    /// # Panics
    /// Panics if [`Self::builtin_checked`] fails due to corrupted cache or
    /// malformed external ionization tables.
    #[must_use]
    pub fn builtin() -> &'static Self {
        Self::builtin_checked()
            .expect("verified IonTableGrid builtin load failed")
    }

    fn build_builtin_checked() -> Result<Self, IonError> {
        let dir_opt = resolve_ion_data_dir()?;
        Self::load_or_verify_cache(dir_opt.as_deref())
    }

    /// Load `IonTableGrid` from `ascii_dir` (when provided) or embedded bytes,
    /// using the versioned `FMCENV01` runtime cache under
    /// [`resolve_spyres_cache_dir`] without writing inside `SPYRES_DATA_DIR`.
    ///
    /// # Errors
    /// Returns [`IonError`] on corrupt runtime caches or malformed inputs.
    pub fn load_or_verify_cache(
        ascii_dir: Option<&Path>,
    ) -> Result<Self, IonError> {
        let cache_root = resolve_spyres_cache_dir();
        Self::load_or_verify_cache_in(ascii_dir, cache_root.as_deref())
    }

    #[doc(hidden)]
    pub fn load_or_verify_cache_in(
        ascii_dir: Option<&Path>,
        cache_root: Option<&Path>,
    ) -> Result<Self, IonError> {
        let source_sha = if let Some(dir) = ascii_dir {
            compute_ion_dir_sha256(dir, "ion", "")?
        } else {
            let sha = compute_sha256_bytes(ION_TABLES_FULL_BIN);
            let manifest = embedded_ion_manifest()?;
            if sha != manifest.sha256 {
                return Err(IonError::TableParse {
                    path: ION_TABLES_FULL_NAME.to_string(),
                    detail: format!(
                        "SHA-256 {sha} differs from {} recorded in {}",
                        manifest.sha256, ION_TABLES_MANIFEST_NAME
                    ),
                });
            }
            sha
        };
        // Upstream checks every table's text header on each load before it
        // looks at its cache (`ionization/private/ion_tables_load.f90:54-69,
        // 259-292`), so a cache entry cannot stand in for a directory whose
        // headers fail those checks.
        if let Some(dir) = ascii_dir {
            read_and_validate_ion_headers(dir, "ion", "")?;
        }
        let cache_file =
            cache_root.map(|root| ion_cache_path(root, &source_sha));
        if let Some(ref cp) = cache_file {
            if cp.is_file() {
                let payload = read_verified_cache(
                    cp,
                    ION_CACHE_BUILDER_VERSION,
                    ION_CACHE_MAGIC,
                    &source_sha,
                )
                .map_err(IonError::Io)?;
                return Self::decode_cache_payload(&payload);
            }
        }
        let grid = if let Some(dir) = ascii_dir {
            Self::from_data_dir(dir, "ion", "")?
        } else {
            Self::try_from_embedded_full()?
        };
        if let Some(ref cp) = cache_file {
            let payload = grid.encode_cache_payload()?;
            write_verified_cache_atomic(
                cp,
                ION_CACHE_BUILDER_VERSION,
                ION_CACHE_MAGIC,
                &source_sha,
                &payload,
            )
            .map_err(IonError::Io)?;
        }
        Ok(grid)
    }

    /// Construct the full $175 \times 102$ spline grid from the embedded compact
    /// binary `ion_tables_full.bin`, returning typed errors on corruption.
    ///
    /// Grid sizes and bounds come from the provenance manifest
    /// `ion_tables_full.toml` written by `scripts/data/build_ion_tables.py`
    /// from the MESA `26.4.1` ASCII table headers, and are cross-checked
    /// against the `FMION001` header.
    ///
    /// # Errors
    /// Returns [`IonError`] if the embedded payload or manifest is malformed.
    pub fn try_from_embedded_full() -> Result<Self, IonError> {
        Self::from_fmion001_bytes(ION_TABLES_FULL_BIN, embedded_ion_manifest()?)
    }

    #[allow(
        clippy::assigning_clones,
        clippy::cast_precision_loss,
        clippy::cast_sign_loss
    )]
    pub(crate) fn from_fmion001_bytes(
        bytes: &[u8],
        manifest: &EmbeddedIonManifest,
    ) -> Result<Self, IonError> {
        let (n_tables, n_vals, nq, nt) = parse_fmion001_header(bytes)?;
        manifest.check_fmion001(bytes.len(), n_tables, n_vals, nq, nt)?;
        let (lq_min, dq, lt_min, dt) = (
            manifest.log_q_min,
            manifest.del_log_q,
            manifest.log_t_min,
            manifest.del_log_t,
        );
        let scale = f64::from(manifest.value_scale);

        let mut pos = FMION_HEADER_BYTES;
        let mut raw_tables: Vec<Vec<Vec<f64>>> = Vec::with_capacity(n_tables);
        for _ in 0..n_tables {
            raw_tables.push(decode_fmion001_table(
                bytes, &mut pos, n_vals, nq, nt, scale,
            )?);
        }
        if pos != bytes.len() {
            return Err(fmion_err(format!(
                "{} trailing bytes after the last table",
                bytes.len() - pos
            )));
        }

        // Match `Make_ion_Interpolation_Data` (`ion_tables_load.f90:439-445`),
        // which uses `min + i * del` (unlike `do_read`'s sequential recurrence).
        let log_qs: Vec<f64> =
            (0..nq).map(|i| lq_min + (i as f64) * dq).collect();
        let log_ts: Vec<f64> =
            (0..nt).map(|j| lt_min + (j as f64) * dt).collect();
        let spline_tables: Vec<Vec<Vec<f64>>> = raw_tables
            .into_par_iter()
            .map(|raw| build_table_splines(&log_qs, &log_ts, &raw))
            .collect::<Result<Vec<_>, _>>()?;

        let mut coeffs = vec![vec![Vec::new(); NUM_ION_XS]; NUM_ION_ZS];
        let mut t_idx = 0usize;
        for (z_slot, &n_xs) in coeffs.iter_mut().zip(NUM_ION_XS_FOR_Z.iter()) {
            for x_slot in z_slot.iter_mut().take(n_xs) {
                *x_slot = spline_tables[t_idx].clone();
                t_idx += 1;
            }
            for ix in n_xs..NUM_ION_XS {
                z_slot[ix] = z_slot[n_xs - 1].clone();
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

    /// Construct the full $175 \times 102$ $(\log Q, \log T)$ spline grid from
    /// the embedded compact binary `ion_tables_full.bin`.
    ///
    /// # Panics
    /// Panics if the embedded `ion_tables_full.bin` bytes are corrupted.
    #[must_use]
    pub fn from_embedded_full() -> Self {
        Self::try_from_embedded_full()
            .expect("valid embedded ion_tables_full.bin")
    }

    /// Load the full 22-table $(Z, X, \log Q, \log T)$ grid from an upstream
    /// MESA `ionization_data` directory (such as `data/ionization_data`).
    ///
    /// Before reading any table body, every header is checked as upstream
    /// does: the first table (`ion_00z00x.data`) must have `version >=
    /// min_version` (`49`, `ionization/private/ion_tables_load.f90:54-69`),
    /// and each table must match the expected `(X, Z)` of its file name and
    /// the first table's version and grid (`num_logQs`, `num_logTs`,
    /// `logT_min`, `logT_max`, `del_logT`, `logQ_min`, `logQ_max`,
    /// `del_logQ`) within `tiny` (`ion_tables_load.f90:236, 259-290`).
    ///
    /// # Errors
    /// Returns [`IonError::TableParse`] naming the file and header field on
    /// any header violation, and [`IonError`] if any table file is missing or
    /// malformed.
    #[allow(clippy::assigning_clones, clippy::needless_range_loop)]
    pub fn from_data_dir(
        data_dir: &Path,
        file_prefix: &str,
        z1_suffix: &str,
    ) -> Result<Self, IonError> {
        let (entries, grid) =
            read_and_validate_ion_headers(data_dir, file_prefix, z1_suffix)?;
        let parsed: Vec<(usize, usize, Vec<Vec<f64>>)> = entries
            .into_par_iter()
            .map(|(iz, ix, path, _)| {
                Ok((iz, ix, parse_ion_ascii_table(&path, &grid)?))
            })
            .collect::<Result<_, IonError>>()?;
        let mut coeffs = vec![vec![Vec::new(); NUM_ION_XS]; NUM_ION_ZS];
        for (iz, ix, tbl) in parsed {
            coeffs[iz][ix] = tbl;
        }
        for iz in 0..NUM_ION_ZS {
            let n_xs = NUM_ION_XS_FOR_Z[iz];
            for ix in n_xs..NUM_ION_XS {
                coeffs[iz][ix] = coeffs[iz][n_xs - 1].clone();
            }
        }
        Ok(Self {
            log_q_min: grid.log_q_min,
            del_log_q: grid.del_log_q,
            num_log_qs: grid.num_log_qs,
            log_t_min: grid.log_t_min,
            del_log_t: grid.del_log_t,
            num_log_ts: grid.num_log_ts,
            coeffs,
        })
    }
}

/// Configuration returned by [`init_ion_tables`] (`Init_ion_tables` in
/// `ionization/private/ion_tables_load.f90:29-41`).
#[derive(Debug, Clone)]
pub struct IonTablesConfig {
    /// Directory holding `ion_*.data` files (`mesa_data_dir/ionization_data`).
    pub data_dir: PathBuf,
    /// Directory holding per-table `.bin` Fortran cache files.
    pub cache_dir: PathBuf,
    /// Filename prefix (typically `"ion"`).
    pub file_prefix: String,
    /// Suffix appended to `Z = 1.00` tables (e.g. `""`, `"_CO_0"`, `"_CO_1"`).
    pub z1_suffix: String,
    /// Whether to read/write per-table Fortran unformatted `.bin` caches.
    pub use_cache: bool,
    /// Reference grid metadata from [`ion_read_sizes`].
    pub reference: IonAsciiHeader,
}

/// Initializes ionization table loading configuration and reads reference grid
/// dimensions from the first composition table (`Init_ion_tables` in
/// `ionization/private/ion_tables_load.f90:29-41`).
///
/// # Errors
/// Returns [`IonError`] if the first table (`ion_00z00x.data`) cannot be read
/// or has version below [`ION_MIN_VERSION`].
pub fn init_ion_tables(
    data_dir: &Path,
    file_prefix: &str,
    z1_suffix: &str,
    cache_dir: Option<&Path>,
    use_cache: bool,
) -> Result<IonTablesConfig, IonError> {
    let reference = ion_read_sizes(data_dir, file_prefix, z1_suffix)?;
    let resolved_cache = match cache_dir {
        Some(dir) if !dir.as_os_str().is_empty() => dir.to_path_buf(),
        _ => data_dir.join("cache"),
    };
    Ok(IonTablesConfig {
        data_dir: data_dir.to_path_buf(),
        cache_dir: resolved_cache,
        file_prefix: file_prefix.to_string(),
        z1_suffix: z1_suffix.to_string(),
        use_cache,
        reference,
    })
}

/// Reads a single `(iz, ix)` composition table via [`get_ion_table_filenames`]
/// and [`load1_ion_table`] (`Load_ion_Table::read_one` in
/// `ionization/private/ion_tables_load.f90:157-174`).
///
/// # Errors
/// Returns [`IonError`] if the table fails header validation, parsing, or spline
/// construction.
pub fn read_one_ion_table(
    config: &IonTablesConfig,
    iz: usize,
    ix: usize,
) -> Result<Vec<Vec<f64>>, IonError> {
    let z = ION_ZS[iz];
    let x = ION_XS[ix];
    let (data_path, cache_path) = get_ion_table_filenames(
        &config.data_dir,
        &config.cache_dir,
        &config.file_prefix,
        &config.z1_suffix,
        z,
        x,
    );
    load1_ion_table(
        x,
        z,
        &config.reference,
        &data_path,
        Some(&cache_path),
        config.use_cache,
    )
}

/// Loads all valid `(Z, X)` composition tables with `Z + X <= 1.0000001` into
/// [`IonTableGrid`] (`Load_ion_Table::do_read` in
/// `ionization/private/ion_tables_load.f90:120-155`).
///
/// # Errors
/// Returns [`IonError`] if any table fails validation or spline fitting.
#[allow(clippy::assigning_clones)]
pub fn do_read_ion_tables(
    config: &IonTablesConfig,
) -> Result<IonTableGrid, IonError> {
    let mut coeffs = vec![vec![Vec::new(); NUM_ION_XS]; NUM_ION_ZS];
    for iz in 0..NUM_ION_ZS {
        let mut last_loaded = 0usize;
        for ix in 0..NUM_ION_XS {
            if ION_ZS[iz] + ION_XS[ix] > 1.000_000_1 {
                continue;
            }
            coeffs[iz][ix] = read_one_ion_table(config, iz, ix)?;
            last_loaded = ix;
        }
        for ix in (last_loaded + 1)..NUM_ION_XS {
            coeffs[iz][ix] = coeffs[iz][last_loaded].clone();
        }
    }
    Ok(IonTableGrid {
        log_q_min: config.reference.log_q_min,
        del_log_q: config.reference.del_log_q,
        num_log_qs: config.reference.num_log_qs,
        log_t_min: config.reference.log_t_min,
        del_log_t: config.reference.del_log_t,
        num_log_ts: config.reference.num_log_ts,
        coeffs,
    })
}

/// Loads the 4D ionization spline tables from `config` (`Load_ion_Table` in
/// `ionization/private/ion_tables_load.f90:107-176`).
///
/// # Errors
/// Returns [`IonError`] if any table fails validation or spline fitting.
pub fn load_ion_table(
    config: &IonTablesConfig,
) -> Result<IonTableGrid, IonError> {
    do_read_ion_tables(config)
}

/// Locate the 0-based cell index and clamp out-of-range coordinates
/// (`Locate_logQ` / `Locate_logT`), matching `ion_tables_eval.f90`.
///
/// Applies MESA's $+10^{-4}$ index bias (`INT((val - min) / delta + 1d-4)`)
/// using `fortran_cvttsd2si` (`#108`) and x86 signed-overflow clamping
/// while preserving dual derivative tangents inside the interior.
#[allow(
    clippy::cast_possible_truncation,
    clippy::cast_precision_loss,
    clippy::cast_sign_loss
)]
pub fn locate_axis<T: IonScalar>(
    val: T,
    min_val: f64,
    delta: f64,
    num_pts: usize,
) -> (usize, f64, f64, T) {
    let raw_1based =
        crate::fortran_cvttsd2si((val.val() - min_val) / delta + 1.0e-4)
            .wrapping_add(1);
    if raw_1based < 1 {
        (0, min_val, min_val + delta, T::from_f64(min_val))
    } else if (raw_1based as usize) >= num_pts {
        let idx = num_pts - 2;
        let x0 = min_val + (idx as f64) * delta;
        (idx, x0, x0 + delta, T::from_f64(x0 + delta))
    } else {
        let idx = (raw_1based - 1) as usize;
        let x0 = min_val + (idx as f64) * delta;
        (idx, x0, x0 + delta, val)
    }
}

/// Resolve `(linear, log10)` argument pairs (`Get_ion_Results`).
///
/// Computes `log10(v)` when only the linear argument is supplied, or
/// `exp10(lv)` when only the base-10 logarithm is supplied.
///
/// # Errors
/// Returns [`IonError::InvalidInput`] if both `lin` and `log10_val` are `None`.
pub(crate) fn resolve_pair(
    lin: Option<f64>,
    log10_val: Option<f64>,
    name: &'static str,
) -> Result<(f64, f64), IonError> {
    match (lin, log10_val) {
        (Some(v), Some(lv)) => Ok((v, lv)),
        (Some(v), None) => Ok((v, log10(v))),
        (None, Some(lv)) => Ok((exp10(lv), lv)),
        (None, None) => Err(IonError::InvalidInput {
            context: "eval_ionization",
            detail: format!("either {name} or log10_{name} must be provided"),
        }),
    }
}
