// SPDX-License-Identifier: GPL-3.0-or-later
//! Unwired verbatim ports of remaining `astero/private/adipls_support.f90`
//! routines (`redist_amdl`, `check_arg_data`, `is_bad`, `read_and_store`,
//! `read_fgong_file`, `dump`, and `show_adipls_results`).

use std::fmt::Write as _;
use std::fs;
use std::path::Path;

use spyres_adipls::{
    fgong_amdl, store_amdl, AmdlAa, FgongModel, StoreAmdlOutput, IAA_ARG,
    IVARMD,
};
use spyres_autodiff::f_max_mesa;
use spyres_const::{LSUN, MSUN, RSUN};
use spyres_star::controls::StarError;
use spyres_star::pulse::write::fortran_0pe;
use spyres_star::pulse::write::fortran_1pe;

use crate::pulse::gyre_support::OscResult;

/// Parsed contents of an FGONG text file read by [`read_fgong_file`]
/// (`astero/private/adipls_support.f90:911-971`).
#[derive(Debug, Clone, PartialEq)]
pub struct FgongFileData {
    /// Number of mesh zones `nn`.
    pub nn: usize,
    /// Number of global header quantities `iconst`.
    pub iconst: usize,
    /// Number of zone variables `ivar`.
    pub ivar: usize,
    /// FGONG format version integer `ivers`.
    pub ivers: i32,
    /// Validated FGONG globals and flattened column-major zone array.
    pub model: FgongModel,
}

/// Redistributes the stored AMDL mesh via caller-supplied `srdist` kernel
/// (`store_model_for_adipls::redist_amdl`,
/// `astero/private/adipls_support.f90:303-324`).
///
/// Upstream allocates `aa_new(iaa_arg, nn_new)` and `x_new(nn_new)` and replaces
/// `(x, aa, nn)` after calling `srdist`. Since `srdist` itself is not yet
/// ported in `spyres-adipls`, `srdist_fn` supplies the redistribution kernel.
///
/// # Errors
/// Returns [`StarError::MicrophysicsError`] if `srdist_fn` returns
/// `ierr_param < 0`.
pub fn redist_amdl<F>(
    store: &mut StoreAmdlOutput,
    do_redistribute_mesh: bool,
    nn_redist: usize,
    i_paramset: i32,
    i_inout: i32,
    mut srdist_fn: F,
) -> Result<(), StarError>
where
    F: FnMut(
        i32,
        i32,
        &[f64],
        &AmdlAa,
        &[f64; 8],
        usize,
        usize,
        usize,
        usize,
    ) -> (i32, Vec<f64>, AmdlAa),
{
    if !do_redistribute_mesh {
        return Ok(());
    }
    let nn_new = nn_redist;
    let (ierr_param, x_new, aa_new) = srdist_fn(
        i_paramset,
        i_inout,
        &store.x,
        &store.aa,
        &store.data,
        store.nn,
        nn_new,
        IVARMD,
        IAA_ARG,
    );
    store.aa = aa_new;
    store.x = x_new;
    store.nn = nn_new;
    if ierr_param < 0 {
        return Err(StarError::MicrophysicsError(format!(
            "redist_amdl: srdist failed with ierr_param={ierr_param}"
        )));
    }
    Ok(())
}

/// Relative/absolute tolerance comparison helper
/// (`check_arg_data::is_bad`, `astero/private/adipls_support.f90:598,644-649`).
#[must_use]
pub fn is_bad(v1: f64, v2: f64) -> bool {
    const RTOL: f64 = 1.0e-9;
    const ATOL: f64 = 1.0e-9;
    let err = (v1 - v2).abs() / (ATOL + RTOL * f_max_mesa(v1.abs(), v2.abs()));
    err > 1.0
}

/// Verifies `data(8)`, `x(nn)`, and `aa(ldaa, nn)` against reference ADIPLS
/// argument buffers (`astero/private/adipls_support.f90:591-652`).
///
/// Upstream checks `ldaa == iaa_arg`, `nn == nn_arg`, `data(1:8)`, `x(1:nn)`,
/// and `aa(1:iaa_arg, 1:nn)`. Notice upstream loops `i = 1..iaa_arg` even when
/// `store_amdl` left rows `6..=9` uninitialized (`#169`); here rows unset in
/// both `aa` and `aa_arg` are skipped instead of reading uninitialized memory.
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on any dimension or tolerance mismatch,
/// or [`StarError::MicrophysicsError`] if reading an AMDL row fails.
pub fn check_arg_data(
    nn: usize,
    data: &[f64; 8],
    ldaa: usize,
    aa: &AmdlAa,
    x: &[f64],
    nn_arg: usize,
    data_arg: &[f64; 8],
    aa_arg: &AmdlAa,
    x_arg: &[f64],
) -> Result<(), StarError> {
    if ldaa != IAA_ARG {
        return Err(StarError::InvalidInput(format!(
            "check_arg_data: ldaa ({ldaa}) /= iaa_arg ({IAA_ARG})"
        )));
    }
    if nn != nn_arg {
        return Err(StarError::InvalidInput(format!(
            "check_arg_data: nn ({nn}) /= nn_arg ({nn_arg})"
        )));
    }
    if x.len() != nn
        || x_arg.len() != nn_arg
        || aa.nn() != nn
        || aa_arg.nn() != nn_arg
    {
        return Err(StarError::InvalidInput(format!(
            "check_arg_data: array lengths do not match nn={nn}"
        )));
    }
    for i in 0..8 {
        if is_bad(data[i], data_arg[i]) {
            return Err(StarError::InvalidInput(format!(
                "check_arg_data: data({}) /= data_arg({}): {} vs {}",
                i + 1,
                i + 1,
                data[i],
                data_arg[i]
            )));
        }
    }
    for j in 0..nn {
        if is_bad(x[j], x_arg[j]) {
            return Err(StarError::InvalidInput(format!(
                "check_arg_data: x({}) /= x_arg({}): {} vs {}",
                j + 1,
                j + 1,
                x[j],
                x_arg[j]
            )));
        }
        for i in 1..=IAA_ARG {
            let lhs_set = aa.is_row_set(i).map_err(|e| {
                StarError::MicrophysicsError(format!("check_arg_data: {e}"))
            })?;
            let rhs_set = aa_arg.is_row_set(i).map_err(|e| {
                StarError::MicrophysicsError(format!("check_arg_data: {e}"))
            })?;
            match (lhs_set, rhs_set) {
                (true, true) => {
                    let v1 = aa.get(i, j).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "check_arg_data: {e}"
                        ))
                    })?;
                    let v2 = aa_arg.get(i, j).map_err(|e| {
                        StarError::MicrophysicsError(format!(
                            "check_arg_data: {e}"
                        ))
                    })?;
                    if is_bad(v1, v2) {
                        return Err(StarError::InvalidInput(format!(
                            "check_arg_data: aa({i}, {}) /= aa_arg({i}, {}): {v1} vs {v2}",
                            j + 1,
                            j + 1
                        )));
                    }
                }
                (false, false) => {}
                (true, false) | (false, true) => {
                    return Err(StarError::InvalidInput(format!(
                        "check_arg_data: aa row {i} initialization mismatch \
                         (lhs_set={lhs_set}, rhs_set={rhs_set})"
                    )));
                }
            }
        }
    }
    Ok(())
}

/// Parses fixed-width `4i10` integers from a single line
/// (`astero/private/adipls_support.f90:921,946`).
fn parse_4i10(line: &str) -> Result<[i32; 4], StarError> {
    let mut out = [0_i32; 4];
    for (idx, slot) in out.iter_mut().enumerate() {
        let start = idx * 10;
        let end = (start + 10).min(line.len());
        let field = if start < line.len() {
            line[start..end].trim()
        } else {
            ""
        };
        if field.is_empty() {
            return Err(StarError::InvalidInput(format!(
                "read_fgong_file: missing integer field {} in '{line}'",
                idx + 1
            )));
        }
        *slot = field.parse::<i32>().map_err(|e| {
            StarError::InvalidInput(format!(
                "read_fgong_file: failed parsing '{field}' as i32: {e}"
            ))
        })?;
    }
    Ok(out)
}

/// Reads `count` floating-point values formatted as `5e16.9` starting at
/// line cursor `line_idx` (`astero/private/adipls_support.f90:922,954,961`).
fn read_5e16_block(
    lines: &[&str],
    line_idx: &mut usize,
    count: usize,
    label: &str,
) -> Result<Vec<f64>, StarError> {
    let mut vals = Vec::with_capacity(count);
    while vals.len() < count {
        let line = lines.get(*line_idx).copied().ok_or_else(|| {
            StarError::InvalidInput(format!(
                "read_fgong_file: unexpected EOF reading {label}"
            ))
        })?;
        *line_idx += 1;
        for col in 0..5 {
            if vals.len() == count {
                break;
            }
            let start = col * 16;
            let end = (start + 16).min(line.len());
            let raw = if start < line.len() {
                line[start..end].trim()
            } else {
                ""
            };
            if raw.is_empty() {
                return Err(StarError::InvalidInput(format!(
                    "read_fgong_file: missing float field reading {label} in '{line}'"
                )));
            }
            let normalized = raw.replace(['D', 'd'], "E");
            let val = normalized.parse::<f64>().map_err(|e| {
                StarError::InvalidInput(format!(
                    "read_fgong_file: failed parsing '{raw}' as f64: {e}"
                ))
            })?;
            vals.push(val);
        }
    }
    Ok(vals)
}

/// Reads an FGONG pulsation model file matching upstream formatting
/// (`astero/private/adipls_support.f90:911-971`).
///
/// Upstream reads 4 header lines, `(nn, iconst, ivar, ivers)` with `(4i10)`,
/// `glob(1:iconst)` with `(5e16.9)`, and `nn` zone records of `var(1:ivar, n)`
/// each with `(5e16.9)`.
///
/// # Errors
/// Returns [`StarError::IoError`] if `fin` cannot be read, or
/// [`StarError::InvalidInput`] if dimensions or numbers fail parsing.
pub fn read_fgong_file(fin: &Path) -> Result<FgongFileData, StarError> {
    let text = fs::read_to_string(fin).map_err(|e| {
        StarError::IoError(format!("failed to open {}: {e}", fin.display()))
    })?;
    let lines: Vec<&str> = text.lines().collect();
    if lines.len() < 5 {
        return Err(StarError::InvalidInput(format!(
            "read_fgong_file: failed to read 4 header lines and dimensions from {}",
            fin.display()
        )));
    }
    let mut cursor = 4;
    let [nn_i32, iconst_i32, ivar_i32, ivers] = parse_4i10(lines[cursor])?;
    cursor += 1;
    if nn_i32 <= 0 || iconst_i32 <= 0 || ivar_i32 <= 0 {
        return Err(StarError::InvalidInput(format!(
            "read_fgong_file: non-positive dimensions nn={nn_i32}, \
             iconst={iconst_i32}, ivar={ivar_i32}"
        )));
    }
    let nn = nn_i32 as usize;
    let iconst = iconst_i32 as usize;
    let ivar = ivar_i32 as usize;
    let glob = read_5e16_block(&lines, &mut cursor, iconst, "globals")?;
    let mut var = Vec::with_capacity(ivar * nn);
    for _ in 0..nn {
        let zone_vals = read_5e16_block(&lines, &mut cursor, ivar, "vars")?;
        var.extend_from_slice(&zone_vals);
    }
    let model = FgongModel::new(glob, ivar, nn, var).map_err(|e| {
        StarError::InvalidInput(format!("read_fgong_file: {e}"))
    })?;
    Ok(FgongFileData {
        nn,
        iconst,
        ivar,
        ivers,
        model,
    })
}

/// Reads an FGONG file (defaulting to `test.fgong`), converts it to intermediate
/// AMDL arrays via [`fgong_amdl`], and stores it via [`store_amdl`]
/// (`astero/private/adipls_support.f90:655-685`).
///
/// # Errors
/// Propagates I/O or validation errors from [`read_fgong_file`],
/// [`fgong_amdl`], or [`store_amdl`].
pub fn read_and_store(
    fname: Option<&Path>,
    iriche: i32,
    iturpr: &mut i32,
    cgrav: f64,
) -> Result<StoreAmdlOutput, StarError> {
    let default_path = Path::new("test.fgong");
    let path = fname.unwrap_or(default_path);
    let fgong = read_fgong_file(path)?;
    let amdl = fgong_amdl(cgrav, &fgong.model).map_err(|e| {
        StarError::MicrophysicsError(format!(
            "read_and_store failed in fgong_amdl: {e}"
        ))
    })?;
    let stored = store_amdl(amdl.nn, iriche, *iturpr, amdl.data, &amdl.aa)
        .map_err(|e| {
            StarError::MicrophysicsError(format!(
                "read_and_store failed in store_amdl: {e}"
            ))
        })?;
    *iturpr = stored.iturpr;
    Ok(stored)
}

const VAR_IDXS_TAIL: [usize; 30] = [
    3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 21, 22, 23,
    24, 25, 29, 30, 31, 32, 33, 34, 35, 36,
];

/// Formats an FGONG `(glob, var)` array into the diagnostic dump layout of
/// [`dump`] (`astero/private/adipls_support.f90:1001-1056`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] if `nn == 0`, `glob.len() < 14`,
/// `ivar < 36`, or `var.len() < ivar * nn`.
pub fn format_fgong_dump(
    nn: usize,
    glob: &[f64],
    var: &[f64],
    ivar: usize,
) -> Result<String, StarError> {
    if nn == 0 || glob.len() < 14 || ivar < 36 || var.len() < ivar * nn {
        return Err(StarError::InvalidInput(format!(
            "dump: expected nn>=1, glob>=14, ivar>=36, var>=ivar*nn \
             (got nn={nn}, glob={}, ivar={ivar}, var={})",
            glob.len(),
            var.len()
        )));
    }
    let var_at = |v1: usize, k0: usize| -> f64 { var[k0 * ivar + (v1 - 1)] };
    let offset = usize::from(var_at(1, 0) <= 1.0);
    let mut out = String::new();
    for h in [
        "num_zones",
        "star_mass",
        "star_radius",
        "star_L",
        "initial_z",
        "mlt_alpha",
        "star_age",
        "star_Teff",
    ] {
        let _ = write!(out, "{h:>24}");
    }
    out.push('\n');
    let _ = write!(out, "{:>24}", nn - offset);
    for val in [
        glob[0] / MSUN,
        glob[1] / RSUN,
        glob[2] / LSUN,
        glob[3],
        glob[5],
        glob[12],
        glob[13],
    ] {
        out.push_str(&fortran_0pe(val, 24, 12, None));
    }
    out.push('\n');

    let _ = write!(out, "{:>5}", "i");
    for col in [
        "r",
        "m",
        "temperature",
        "pressure",
        "density",
        "xh1",
        "luminosity",
        "opacity",
        "eps",
        "gamma1",
        "grada",
        "chiT_div_chiRho",
        "cp",
        "free_e",
        "brunt_A",
        "dxdt_nuc_h1",
        "z",
        "dr_to_surf",
        "eps_grav",
        "xhe3",
        "xc12",
        "xc13",
        "xn14",
        "xo16",
        "xh2",
        "xhe4",
        "xli7",
        "xbe7",
        "xn15",
        "xo17",
        "xo18",
        "xne20",
    ] {
        let _ = write!(out, "{col:>24}");
    }
    out.push('\n');

    for k in offset..nn {
        let _ = write!(out, "{:>5}", k + 1 - offset);
        out.push_str(&fortran_0pe(var_at(1, k), 24, 12, None));
        let mass = spyres_math::exp(var_at(2, k)) * glob[0];
        out.push_str(&fortran_0pe(mass, 24, 12, None));
        for &v1 in &VAR_IDXS_TAIL {
            out.push_str(&fortran_0pe(var_at(v1, k), 24, 12, None));
        }
        out.push('\n');
    }
    Ok(out)
}

/// Writes FGONG diagnostic data to `filename_for_dump`
/// (`astero/private/adipls_support.f90:975-1059`).
///
/// Does nothing and returns `Ok(())` when `filename_for_dump` is empty (`:985`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on undersized FGONG slices or
/// [`StarError::IoError`] if writing the file fails.
pub fn dump(
    filename_for_dump: &Path,
    nn: usize,
    glob: &[f64],
    var: &[f64],
    ivar: usize,
) -> Result<(), StarError> {
    if filename_for_dump.as_os_str().is_empty()
        || filename_for_dump.to_string_lossy().trim().is_empty()
    {
        return Ok(());
    }
    let text = format_fgong_dump(nn, glob, var, ivar)?;
    fs::write(filename_for_dump, text).map_err(|e| {
        StarError::IoError(format!(
            "dump fgong failed to write {}: {e}",
            filename_for_dump.display()
        ))
    })
}

/// Formats ADIPLS oscillation results using MESA format `'4'`
/// (`a55, 3i12, 99(1pd26.16)`) followed by a blank line
/// (`astero/private/adipls_support.f90:1062-1069`).
#[must_use]
pub fn show_adipls_results(results: &[OscResult]) -> String {
    let mut out = String::new();
    for (idx, mode) in results.iter().enumerate() {
        let _ = writeln!(
            out,
            "{:>55}{:12}{:12}{:12}{}{}",
            "ADIPLS",
            idx + 1,
            mode.el,
            mode.order,
            fortran_1pe(mode.cyclic_freq, 26, 16, None),
            fortran_1pe(mode.inertia, 26, 16, None),
        );
    }
    out.push('\n');
    out
}

#[cfg(test)]
mod tests {
    use std::path::Path;

    use spyres_adipls::{AmdlAa, StoreAmdlOutput, IAA_ARG};

    use std::fmt::Write as _;

    use super::{
        check_arg_data, dump, format_fgong_dump, is_bad, read_and_store,
        read_fgong_file, redist_amdl, show_adipls_results,
    };
    use crate::pulse::gyre_support::OscResult;

    #[test]
    fn smoke_is_bad_and_check_arg_data() {
        assert!(!is_bad(1.0, 1.0 + 1.0e-12));
        assert!(is_bad(1.0, 1.1));
        let mut aa = AmdlAa::new_unset(2);
        for row in [1, 2, 3, 4, 5, 10] {
            aa.set_row(row, vec![0.5, 1.0]).unwrap();
        }
        let data = [1.0; 8];
        let x = [0.1, 1.0];
        assert!(
            check_arg_data(2, &data, IAA_ARG, &aa, &x, 2, &data, &aa, &x)
                .is_ok()
        );
    }

    #[test]
    fn smoke_redist_amdl_noop_and_callback() {
        let aa = AmdlAa::new_unset(2);
        let mut store = StoreAmdlOutput {
            nn: 2,
            iturpr: 0,
            data: [0.0; 8],
            x: vec![0.0, 1.0],
            aa,
        };
        redist_amdl(
            &mut store,
            false,
            4,
            1,
            0,
            |_, _, _, _, _, _, _, _, _| unreachable!(),
        )
        .unwrap();
        redist_amdl(
            &mut store,
            true,
            3,
            1,
            0,
            |_, _, _, _, _, _, nn_new, _, _| {
                (0, vec![0.0, 0.5, 1.0], AmdlAa::new_unset(nn_new))
            },
        )
        .unwrap();
        assert_eq!(store.nn, 3);
    }

    #[test]
    fn smoke_read_fgong_dump_and_show() {
        let tmp = std::env::temp_dir().join("spyres_astero_fgong_smoke");
        let _ = std::fs::create_dir_all(&tmp);
        let fgong_path = tmp.join("test.fgong");
        let mut content = String::from(
            "h1\nh2\nh3\nh4\n         3        15        36      1300\n",
        );
        let mut glob = [0.0_f64; 15];
        glob[0] = 1.989e33;
        glob[1] = 6.96e10;
        glob[2] = 3.84e33;
        for chunk in glob.chunks(5) {
            for v in chunk {
                let _ = write!(content, "{v:16.9E}");
            }
            content.push('\n');
        }
        for (z, rad) in [0.5_f64, 3.0e10, 6.96e10].into_iter().enumerate() {
            let mut row = vec![0.0_f64; 36];
            row[0] = rad;
            row[1] = -2.0 + 0.5 * (z as f64);
            row[2] = 1.0e7;
            row[3] = 1.0e15;
            row[4] = 1.0;
            row[9] = 5.0 / 3.0;
            row[14] = if z < 2 { 20.0 } else { 0.0 };
            for chunk in row.chunks(5) {
                for v in chunk {
                    let _ = write!(content, "{v:16.9E}");
                }
                content.push('\n');
            }
        }
        std::fs::write(&fgong_path, content).unwrap();
        let parsed = read_fgong_file(&fgong_path).unwrap();
        assert_eq!(parsed.nn, 3);
        let dump_str = format_fgong_dump(
            parsed.nn,
            &parsed.model.glob,
            &parsed.model.var,
            parsed.ivar,
        )
        .unwrap();
        assert!(dump_str.contains("num_zones"));
        dump(
            Path::new(""),
            parsed.nn,
            &parsed.model.glob,
            &parsed.model.var,
            parsed.ivar,
        )
        .unwrap();
        let mut iturpr = 0;
        let stored =
            read_and_store(Some(&fgong_path), 0, &mut iturpr, 6.674e-8)
                .unwrap();
        assert!(stored.nn > 0);
        let shown = show_adipls_results(&[OscResult {
            el: 0,
            order: 10,
            em: 0,
            inertia: 1.0e-5,
            cyclic_freq: 2000.0,
            growth_rate: 0.0,
        }]);
        assert!(shown.contains("ADIPLS"));
        let _ = std::fs::remove_dir_all(&tmp);
    }
}
