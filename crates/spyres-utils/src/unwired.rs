// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired port of the remaining public helpers in `utils/public/utils_lib.f90`.

use std::fs::{self, OpenOptions};
use std::io::Write as _;
use std::sync::atomic::{AtomicI32, Ordering};

use crate::array_utils::is_bad;
use crate::dict_avl::{do_integer_dict_map, AvlIntegerDict};
use crate::fortran_format::{FortranFormat, FortranValue};
use crate::idict_avl::{do_integer_idict_map, AvlIntegerIdict};
use crate::nan::{
    is_bad_qp, is_bad_sp, set_nan_dp_0d, set_nan_dp_1d, set_nan_dp_2d,
    set_nan_dp_3d, set_nan_dp_4d, QuadBits,
};
use crate::system_unwired::{cp, is_dir, mkdir_p, mv as sys_mv};

/// Upstream `const_def::strlen` (`const/public/const_def.f90:37`).
const STRLEN: usize = 256;

static OMP_MAX_THREADS_CACHE: AtomicI32 = AtomicI32::new(-1);
static OMP_ACTIVE_THREADS: AtomicI32 = AtomicI32::new(0);

/// Current OpenMP-equivalent thread index (`utils_OMP_GET_THREAD_NUM` in
/// `utils/public/utils_lib.f90:35-38`, `utils/private/utils_openmp.f90:33-36`).
///
/// `OMP_GET_THREAD_NUM` returns the calling thread's number in its team,
/// `0` outside a parallel region. The SPYRES counterpart of an OpenMP team
/// is the `rayon` pool, so this returns the index of the calling `rayon`
/// worker and `0` on a thread outside any pool.
#[must_use]
pub fn utils_omp_get_thread_num() -> i32 {
    rayon::current_thread_index()
        .and_then(|i| i32::try_from(i).ok())
        .unwrap_or(0)
}

/// Cached maximum thread count matching `utils_OMP_GET_MAX_THREADS`
/// (`utils/public/utils_lib.f90:41-44`, `utils/private/utils_openmp.f90:29-43`).
///
/// Matches upstream's one-shot cache (`if (omp_max_threads < 0)`): the first
/// call caches the active OpenMP thread count (set via
/// [`utils_omp_set_num_threads`], `OMP_NUM_THREADS`, or hardware parallelism),
/// and later [`utils_omp_set_num_threads`] calls do not overwrite the cached
/// `omp_max_threads` value.
#[must_use]
pub fn utils_omp_get_max_threads() -> i32 {
    let cached = OMP_MAX_THREADS_CACHE.load(Ordering::Relaxed);
    if cached >= 0 {
        return cached;
    }
    let active = OMP_ACTIVE_THREADS.load(Ordering::Relaxed);
    let detected = if active > 0 {
        active
    } else {
        std::env::var("OMP_NUM_THREADS")
            .ok()
            .and_then(|s| s.trim().parse::<i32>().ok())
            .filter(|&n| n > 0)
            .unwrap_or_else(|| {
                std::thread::available_parallelism()
                    .ok()
                    .and_then(|n| i32::try_from(n.get()).ok())
                    .unwrap_or(1)
            })
    };
    OMP_MAX_THREADS_CACHE.store(detected, Ordering::Relaxed);
    detected
}

/// Set the OpenMP-equivalent runtime thread count (`utils_OMP_SET_NUM_THREADS`
/// in `utils/public/utils_lib.f90:47-51`, `utils/private/utils_openmp.f90:45-49`).
///
/// Mirrors `eval_OMP_SET_NUM_THREADS`: forwards positive thread counts to the
/// runtime setting without invalidating [`utils_omp_get_max_threads`]'s cached
/// `omp_max_threads` once initialized.
pub fn utils_omp_set_num_threads(threads: i32) {
    if threads > 0 {
        OMP_ACTIVE_THREADS.store(threads, Ordering::Relaxed);
    }
}

/// Compiler of the MESA 26.4.1 reference build (`__GFORTRAN__` branch,
/// `utils/public/utils_lib.f90:62-73`).
const REFERENCE_COMPILER_NAME: &str = "gfortran";
/// `__GNUC__.__GNUC_MINOR__.__GNUC_PATCHLEVEL__` of the reference build's
/// gfortran (MESA SDK `x86_64-linux-26.6.1`), as the reference histories'
/// `compiler`/`build` header scalars record it (`"gfortran"`, `"15.2.0"`).
const REFERENCE_COMPILER_VERSION: &str = "15.2.0";

/// Return `(compiler_name, compiler_version_name)` matching
/// `get_compiler_version` (`utils/public/utils_lib.f90:54-79`).
///
/// Upstream fills both from preprocessor macros of the compiler that built
/// MESA. The reference build is gfortran, so the `#elif __GFORTRAN__`
/// branch (`utils_lib.f90:62-73`) runs: the name is `"gfortran"` and the
/// version is `trim(adjustl(i3))` of the three `__GNUC*__` macros joined by
/// `'.'`, which for the reference build is `"15.2.0"`.
#[must_use]
pub fn get_compiler_version() -> (String, String) {
    (
        REFERENCE_COMPILER_NAME.to_owned(),
        REFERENCE_COMPILER_VERSION.to_owned(),
    )
}

/// Read the MESA SDK version string from `MESASDK_VERSION` / `MESASDK_ROOT`
/// matching `get_mesasdk_version` (`utils/public/utils_lib.f90:82-120`).
///
/// Upstream checks `MESASDK_VERSION` first; under gfortran (`ierr /= 0` when
/// unset), `get_environment_variable` overwrites the initial `'unknown'`
/// value with blanks (`""`). When `MESASDK_VERSION` is set, missing or empty
/// `MESASDK_ROOT` (or an unreadable version script) preserves that fallback
/// string; otherwise line 5 (column 6 onward) of
/// `$MESASDK_ROOT/bin/mesasdk_version` is read and stripped of `"` characters.
#[must_use]
pub fn get_mesasdk_version() -> String {
    let Ok(env_version) = std::env::var("MESASDK_VERSION") else {
        return String::new();
    };
    let fallback = env_version.trim_end_matches(' ').to_owned();
    let Ok(mesasdk_root) = std::env::var("MESASDK_ROOT") else {
        return fallback;
    };
    let root_trim = mesasdk_root.trim_end_matches(' ');
    if root_trim.is_empty() {
        return fallback;
    }
    let filename = format!("{root_trim}/bin/mesasdk_version");
    let Ok(contents) = fs::read_to_string(filename) else {
        return fallback;
    };
    let Some(line5) = contents.lines().nth(4) else {
        return fallback;
    };
    let raw = line5.get(5..).unwrap_or("");
    strip(raw, "\"")
}

/// Remove every character in `set` from `string` preserving character order
/// and trimming trailing ASCII spaces (`trim` semantics of Fortran fixed-width
/// `strip` in `utils/public/utils_lib.f90:123-139`).
#[must_use]
pub fn strip(string: &str, set: &str) -> String {
    let mut out = String::with_capacity(string.len());
    for ch in string.chars() {
        if !set.contains(ch) {
            out.push(ch);
        }
    }
    out.trim_end_matches(' ').to_owned()
}

/// Walk every entry of `dict` in AVL tree order via `fcn`
/// (`integer_dict_map` in `utils/public/utils_lib.f90:718-731`).
pub fn integer_dict_map<F>(dict: &AvlIntegerDict, fcn: &mut F)
where
    F: FnMut(&str, i64) -> i32,
{
    let _ = do_integer_dict_map(dict, fcn);
}

/// Walk every entry of `idict` in AVL tree order via `fcn`
/// (`integer_idict_map` in `utils/public/utils_lib.f90:797-809`).
pub fn integer_idict_map<F>(idict: &AvlIntegerIdict, fcn: &mut F)
where
    F: FnMut(i32, i32, i32) -> i32,
{
    let _ = do_integer_idict_map(idict, fcn);
}

/// Convert ASCII lowercase letters `'a'..='z'` to uppercase `'A'..='Z'`
/// (`StrUpCase` in `utils/public/utils_lib.f90:827-836`).
#[must_use]
pub fn str_up_case(input: &str) -> String {
    input.to_ascii_uppercase()
}

/// Convert ASCII uppercase letters `'A'..='Z'` to lowercase `'a'..='z'`
/// (`StrLowCase` in `utils/public/utils_lib.f90:839-848`).
#[must_use]
pub fn str_low_case(input: &str) -> String {
    input.to_ascii_lowercase()
}

/// Create `folder` and any missing parent directories, failing on non-zero
/// status (`mkdir` in `utils/public/utils_lib.f90:851-864`).
///
/// # Errors
/// Returns `Err` with upstream's error code message if directory creation fails.
pub fn mkdir(folder: &str) -> Result<(), String> {
    let res = mkdir_p(folder);
    if res != 0 {
        return Err(format!(
            "mkdir failed for {} (error code {res})",
            folder.trim_end_matches(' ')
        ));
    }
    Ok(())
}

/// Contained error helper for [`mv`]
/// (`mv::error` in `utils/public/utils_lib.f90:888-892`).
///
/// # Errors
/// Always returns `Err` describing the failed move and error code.
pub fn mv_error(file_in: &str, file_out: &str, res: i32) -> Result<(), String> {
    Err(format!(
        "mv failed for '{}' '{}' (Error code: {res})",
        file_in.trim_end_matches(' '),
        file_out.trim_end_matches(' ')
    ))
}

/// Move `file_in` to `file_out`, honoring optional `skip_errors`
/// (`mv` in `utils/public/utils_lib.f90:866-894`).
///
/// # Errors
/// Returns `Err` via [`mv_error`] when `sys_mv` fails and `skip_errors` is not
/// `Some(true)`.
pub fn mv(
    file_in: &str,
    file_out: &str,
    skip_errors: Option<bool>,
) -> Result<(), String> {
    let res = sys_mv(file_in, file_out);
    if res != 0 && skip_errors != Some(true) {
        return mv_error(file_in, file_out, res);
    }
    Ok(())
}

/// Contained error helper for [`cp_file`]
/// (`cp_file::error` in `utils/public/utils_lib.f90:918-922`).
///
/// # Errors
/// Always returns `Err` describing the failed copy and error code.
pub fn cp_file_error(
    file_in: &str,
    file_out: &str,
    res: i32,
) -> Result<(), String> {
    Err(format!(
        "cp failed for '{}' '{}' (Error code: {res})",
        file_in.trim_end_matches(' '),
        file_out.trim_end_matches(' ')
    ))
}

/// Copy `file_in` to `file_out`, honoring optional `skip_errors`
/// (`cp_file` in `utils/public/utils_lib.f90:896-924`).
///
/// # Errors
/// Returns `Err` via [`cp_file_error`] when `cp` fails and `skip_errors` is
/// not `Some(true)`.
pub fn cp_file(
    file_in: &str,
    file_out: &str,
    skip_errors: Option<bool>,
) -> Result<(), String> {
    let res = cp(file_in, file_out);
    if res != 0 && skip_errors != Some(true) {
        return cp_file_error(file_in, file_out, res);
    }
    Ok(())
}

/// Return `true` when directory `folder` exists
/// (`folder_exists` in `utils/public/utils_lib.f90:926-932`).
#[must_use]
pub fn folder_exists(folder: &str) -> bool {
    is_dir(folder)
}

/// Opens `filename` for `write` as `append_line` and its siblings do
/// (`utils/public/utils_lib.f90:996-1000`): `position='append'` unless
/// `initialize`, else the default `position='asis'`, both with the default
/// `status='unknown'` (the file is created when missing). Under `'asis'` a
/// sequential write at the start of an existing file ends the file after
/// the records written, so the file is truncated only when there is at
/// least one record to write; an open and close with no record leaves the
/// file as it was.
fn write_records(
    filename: &str,
    initialize: bool,
    records: &[String],
) -> Result<(), String> {
    let path = filename.trim_end_matches(' ');
    let mut opts = OpenOptions::new();
    opts.write(true).create(true);
    if !initialize {
        opts.append(true);
    }
    let mut file = opts
        .open(path)
        .map_err(|e| format!("open {path} failed: {e}"))?;
    if records.is_empty() {
        return Ok(());
    }
    if initialize {
        file.set_len(0)
            .map_err(|e| format!("truncate {path} failed: {e}"))?;
    }
    let mut text = String::new();
    for rec in records {
        text.push_str(rec);
        text.push('\n');
    }
    file.write_all(text.as_bytes())
        .map_err(|e| format!("write {path} failed: {e}"))
}

/// Parses `format_str` (`character(len=256)`, trailing blanks ignored) as
/// the format of one `WRITE`. `utils` is compiled with `-fno-sign-zero`
/// (`utils/makefile_header:132`), so a negative value printed as zero
/// loses its minus sign.
fn parse_write_format(format_str: &str) -> Result<FortranFormat, String> {
    Ok(
        FortranFormat::parse_statement(format_str.trim_end_matches(' '))?
            .with_sign_zero(false),
    )
}

/// Writes `arry` with one formatted `WRITE` to `filename`, creating it or
/// writing from its start when `initialize` is `true` and appending
/// otherwise (`append_line` in `utils/public/utils_lib.f90:987-1008`). The
/// statement may produce several records when `format_str` reverts.
///
/// # Errors
/// Returns `Err` when `filename` cannot be opened (upstream's `ierr`), or
/// when `format_str` is malformed, does not take `real(dp)` items, or the
/// write fails (gfortran stops the run in those cases).
pub fn append_line(
    arry: &[f64],
    filename: &str,
    format_str: &str,
    initialize: bool,
) -> Result<(), String> {
    let format = parse_write_format(format_str)?;
    let items: Vec<FortranValue<'_>> =
        arry.iter().map(|&v| FortranValue::Real(v)).collect();
    let records = format.write_statement(&items)?;
    write_records(filename, initialize, &records)
}

/// Writes each element of `arry` with its own formatted `WRITE` to
/// `filename` (`append_data` in `utils/public/utils_lib.f90:1011-1034`).
///
/// # Errors
/// As [`append_line`].
pub fn append_data(
    arry: &[f64],
    filename: &str,
    format_str: &str,
    initialize: bool,
) -> Result<(), String> {
    let format = parse_write_format(format_str)?;
    let mut records = Vec::new();
    for &val in arry {
        records.extend(format.write_statement(&[FortranValue::Real(val)])?);
    }
    write_records(filename, initialize, &records)
}

/// Writes each element of `arry` with its own formatted `WRITE` to
/// `filename`, writing `-1d99` in place of an element for which `is_bad`
/// holds (`append_data_filter_badnums` in
/// `utils/public/utils_lib.f90:1036-1063`).
///
/// # Errors
/// As [`append_line`].
pub fn append_data_filter_badnums(
    arry: &[f64],
    filename: &str,
    format_str: &str,
    initialize: bool,
) -> Result<(), String> {
    let format = parse_write_format(format_str)?;
    let mut records = Vec::new();
    for &val in arry {
        let out_val = if is_bad(val) { -1.0e99 } else { val };
        records.extend(format.write_statement(&[FortranValue::Real(out_val)])?);
    }
    write_records(filename, initialize, &records)
}

/// Select `str1` when `flag` is `true` else `str2`, truncating to
/// `STRLEN = 256` bytes and trimming trailing ASCII spaces to match Fortran
/// `character(len=strlen)` assignment (`switch_str` in
/// `utils/public/utils_lib.f90:1087-1102`).
#[must_use]
pub fn switch_str(str1: &str, str2: &str, flag: bool) -> String {
    let chosen = if flag { str1 } else { str2 };
    let trimmed = chosen.trim_end_matches(' ').as_bytes();
    let cut = &trimmed[..trimmed.len().min(STRLEN)];
    String::from_utf8_lossy(cut)
        .trim_end_matches(' ')
        .to_owned()
}

/// Return `true` when `real(sp)` scalar `x` is `NaN` or `+-Inf`
/// (`is_bad_real` in `utils/public/utils_lib.f90:1148-1151`).
#[must_use]
#[inline]
pub const fn is_bad_real(x: f32) -> bool {
    is_bad_sp(x)
}

/// Return `true` when IEEE-754 binary128 scalar `x` is `NaN` or `+-Inf`
/// (`is_bad_quad` in `utils/public/utils_lib.f90:1154-1157`).
#[must_use]
#[inline]
pub const fn is_bad_quad(x: QuadBits) -> bool {
    is_bad_qp(x)
}

/// Fill a 1-D `f64` slice with signaling `NaN`s (`SNAN_64`)
/// (`fill_with_NaNs` in `utils/public/utils_lib.f90:1159-1162`).
#[inline]
pub fn fill_with_nans(ptr: &mut [f64]) {
    set_nan_dp_1d(ptr, None);
}

/// Fill a 2-D `f64` array with signaling `NaN`s (`SNAN_64`)
/// (`fill_with_NaNs_2D` in `utils/public/utils_lib.f90:1165-1168`).
#[inline]
pub fn fill_with_nans_2d(ptr: &mut [Vec<f64>]) {
    set_nan_dp_2d(ptr, None);
}

/// Fill a 3-D `f64` array with signaling `NaN`s (`SNAN_64`)
/// (`fill_with_NaNs_3D` in `utils/public/utils_lib.f90:1171-1174`).
#[inline]
pub fn fill_with_nans_3d(ptr: &mut [Vec<Vec<f64>>]) {
    set_nan_dp_3d(ptr, None);
}

/// Fill a 4-D `f64` array with signaling `NaN`s (`SNAN_64`)
/// (`fill_with_NaNs_4D` in `utils/public/utils_lib.f90:1177-1180`).
#[inline]
pub fn fill_with_nans_4d(ptr: &mut [Vec<Vec<Vec<f64>>>]) {
    set_nan_dp_4d(ptr, None);
}

/// Set scalar `x` to signaling `NaN` (`SNAN_64`)
/// (`set_to_NaN` in `utils/public/utils_lib.f90:1182-1187`).
#[inline]
pub fn set_to_nan(x: &mut f64) {
    set_nan_dp_0d(x, None);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nan::SNAN_64;

    #[test]
    fn smoke_utils_lib_unwired_strings_omp_fs_and_nan_wrappers() {
        assert_eq!(utils_omp_get_thread_num(), 0);
        utils_omp_set_num_threads(4);
        assert_eq!(utils_omp_get_max_threads(), 4);
        assert_eq!(
            get_compiler_version(),
            ("gfortran".to_owned(), "15.2.0".to_owned())
        );
        let _ = get_mesasdk_version();
        assert_eq!(strip("\"12.3.4\"", "\""), "12.3.4");
        assert_eq!(str_up_case("aBc_12"), "ABC_12");
        assert_eq!(str_low_case("aBc_12"), "abc_12");
        assert_eq!(switch_str("yes   ", "no", true), "yes");
        assert_eq!(switch_str("yes", "no  ", false), "no");

        let mut dict = AvlIntegerDict::new();
        dict.define("a", 10);
        let mut sum = 0;
        integer_dict_map(&dict, &mut |_, v| {
            sum += v;
            0
        });
        assert_eq!(sum, 10);

        let mut idict = AvlIntegerIdict::new();
        idict.define(1, 2, 20);
        let mut isum = 0;
        integer_idict_map(&idict, &mut |_, _, v| {
            isum += v;
            0
        });
        assert_eq!(isum, 20);

        assert!(is_bad_real(f32::NAN));
        assert!(!is_bad_real(1.0_f32));
        assert!(is_bad_quad([0, 0x7fff_0000_0000_0000]));
        assert!(!is_bad_quad([0, 0x3fff_0000_0000_0000]));

        let mut s = 0.0_f64;
        set_to_nan(&mut s);
        assert_eq!(s.to_bits(), SNAN_64);
        let mut a1 = vec![0.0_f64; 2];
        let mut a2 = vec![vec![0.0_f64; 2]; 2];
        let mut a3 = vec![vec![vec![0.0_f64; 2]; 2]; 2];
        let mut a4 = vec![vec![vec![vec![0.0_f64; 2]; 2]; 2]; 2];
        fill_with_nans(&mut a1);
        fill_with_nans_2d(&mut a2);
        fill_with_nans_3d(&mut a3);
        fill_with_nans_4d(&mut a4);
        assert_eq!(a1[0].to_bits(), SNAN_64);
        assert_eq!(a2[1][0].to_bits(), SNAN_64);
        assert_eq!(a3[0][1][1].to_bits(), SNAN_64);
        assert_eq!(a4[1][1][0][1].to_bits(), SNAN_64);

        let dir = std::env::temp_dir()
            .join(format!("spyres_utils_lib_{}", std::process::id()));
        let dir_s = dir.to_string_lossy().into_owned();
        mkdir(&dir_s).expect("mkdir succeeds");
        assert!(folder_exists(&dir_s));
        let f1 = dir.join("data.txt");
        let f2 = dir.join("data2.txt");
        let f3 = dir.join("data3.txt");
        let f1s = f1.to_string_lossy().into_owned();
        let f2s = f2.to_string_lossy().into_owned();
        let f3s = f3.to_string_lossy().into_owned();
        let fmt = "(1pes26.16e3)";
        append_line(&[1.0, 2.0], &f1s, fmt, true).expect("append_line");
        append_data(&[3.0], &f1s, fmt, false).expect("append_data");
        append_data_filter_badnums(&[4.0, f64::NAN], &f1s, fmt, false)
            .expect("append_data_filter_badnums");
        let content = fs::read_to_string(&f1).expect("read appended");
        let last_val: f64 = content
            .lines()
            .last()
            .expect("last line")
            .trim()
            .parse()
            .expect("parse filtered f64");
        assert_eq!(last_val.to_bits(), (-1.0e99_f64).to_bits());
        cp_file(&f1s, &f2s, None).expect("cp_file");
        mv(&f2s, &f3s, None).expect("mv");
        assert!(!f2.exists() && f3.exists());
        assert!(mv("/nonexistent_spyres_src", &f2s, Some(true)).is_ok());
        assert!(mv("/nonexistent_spyres_src", &f2s, None).is_err());
        assert!(cp_file("/nonexistent_spyres_src", &f2s, Some(true)).is_ok());
        assert!(cp_file("/nonexistent_spyres_src", &f2s, None).is_err());
        fs::remove_dir_all(&dir).expect("cleanup temp dir");
    }
}
