// SPDX-License-Identifier: GPL-3.0-or-later
//! Atmosphere table loader (`FATM0001` binary unpacker and `table_atm.f90` ASCII parser).
//!
//! Provides both the embedded binary unpacker (`parse_atm_tables`) and genuine
//! runtime ASCII loading matching upstream `atm/private/table_atm.f90`
//! (`table_atm_init`, `load_table_summary`, and `load_atm_table`).

use crate::table::{AtmTableInfo, AtmTables};
use crate::types::{
    AtmError, ATM_TABLE_DB_WD_TAU_25, ATM_TABLE_PHOTOSPHERE, ATM_TABLE_TAU_1,
    ATM_TABLE_TAU_10, ATM_TABLE_TAU_100, ATM_TABLE_TAU_1M1,
    ATM_TABLE_WD_TAU_25, TABLE_ATM_VERSION,
};
use crate::utils::create_e2_interpolant;
use spyres_autodiff::f_min_mesa;
use spyres_interp2d::{interp_mkbicub_db, BicubicBc};
use spyres_math::str_to_double;
use std::fs;
use std::path::Path;
use std::sync::LazyLock;

const ATM_TABLES_BIN: &[u8] = include_bytes!("../data/atm_tables.bin");

static BUILTIN_ATM_TABLES: LazyLock<AtmTables> =
    LazyLock::new(|| parse_atm_tables(ATM_TABLES_BIN));

/// Upstream summary filename mapping (`table_atm_init` in
/// `atm/private/table_atm.f90:46-59`).
pub const ATM_SUMMARY_FILES: [(i32, &str); 7] = [
    (ATM_TABLE_PHOTOSPHERE, "table_summary.txt"),
    (ATM_TABLE_TAU_100, "table100_summary.txt"),
    (ATM_TABLE_TAU_10, "table10_summary.txt"),
    (ATM_TABLE_TAU_1, "table1_summary.txt"),
    (ATM_TABLE_TAU_1M1, "table1m1_summary.txt"),
    (ATM_TABLE_WD_TAU_25, "table_wd_25_summary.txt"),
    (ATM_TABLE_DB_WD_TAU_25, "table_db_wd_25_summary.txt"),
];

/// Returns the lazily unpacked built-in atmosphere tables.
pub(crate) fn builtin_atm_tables() -> &'static AtmTables {
    &BUILTIN_ATM_TABLES
}

/// Summary metadata loaded by [`load_table_summary`] before individual $Z$
/// slices are parsed by [`load_atm_table`].
#[derive(Debug, Clone)]
pub struct AtmTableSummary {
    /// Table identifier (`ATM_TABLE_*`).
    pub id: i32,
    /// Number of metallicity slices (`nZ`).
    pub nz: usize,
    /// Number of $T_{\mathrm{eff}}$ nodes (`nT`).
    pub nt: usize,
    /// Number of $\log g$ nodes (`ng`).
    pub ng: usize,
    /// Whether this table includes tabulated temperatures (`id != ATM_TABLE_PHOTOSPHERE`).
    pub has_temp: bool,
    /// Effective temperature grid (`Teff_array(1:nT)`).
    pub teff_array: Vec<f64>,
    /// Surface gravity grid (`logg_array(1:ng)`).
    pub logg_array: Vec<f64>,
    /// Minimum valid $T_{\mathrm{eff}}$ bound across $Z$ slices (`Teff_bound(1:ng)`).
    pub teff_bound: Vec<f64>,
    /// Metallicity grid $\log_{10}(Z / Z_{\odot})$ per slice.
    pub log_z: Vec<f64>,
    /// $[\alpha/\mathrm{Fe}]$ per slice.
    pub alpha_fe: Vec<f64>,
    /// Atmosphere mixture tag per slice (`atm_mix`).
    pub atm_mix: Vec<String>,
    /// Table ASCII filename relative to `atm_data` per slice.
    pub table_atm_files: Vec<String>,
    /// Whether slice `iz` has already been loaded via [`load_atm_table`].
    pub have_atm_table: Vec<bool>,
}

fn read_u32(bytes: &[u8], pos: &mut usize) -> usize {
    let v =
        u32::from_le_bytes(bytes[*pos..*pos + 4].try_into().unwrap()) as usize;
    *pos += 4;
    v
}

fn read_f64(bytes: &[u8], pos: &mut usize) -> f64 {
    let v = f64::from_le_bytes(bytes[*pos..*pos + 8].try_into().unwrap());
    *pos += 8;
    v
}

fn read_f64_vec(bytes: &[u8], pos: &mut usize, n: usize) -> Vec<f64> {
    (0..n).map(|_| read_f64(bytes, pos)).collect()
}

fn fit_atm_bicubic(
    logg_array: &[f64],
    teff_array: &[f64],
    z_grid: &[f64],
    context: &'static str,
) -> Result<(Vec<[f64; 4]>, bool, bool), AtmError> {
    interp_mkbicub_db(
        logg_array,
        teff_array,
        z_grid,
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
        BicubicBc::NotAKnot,
        &[],
    )
    .map_err(|e| AtmError::CallbackError {
        context,
        detail: e.to_string(),
    })
}

fn parse_atm_tables(bytes: &[u8]) -> AtmTables {
    assert_eq!(&bytes[..8], b"FATM0001", "invalid atm_tables.bin magic");
    let mut pos = 8;
    let n_e2 = read_u32(bytes, &mut pos);
    let mut e2_x = Vec::with_capacity(n_e2);
    let mut e2_y = Vec::with_capacity(n_e2);
    for _ in 0..n_e2 {
        e2_x.push(read_f64(bytes, &mut pos));
        e2_y.push(read_f64(bytes, &mut pos));
    }
    let (_, e2_f) = create_e2_interpolant()
        .expect("failed to fit E2 interp_pm from e2_pairs");

    let n_sets = read_u32(bytes, &mut pos);
    let mut sets = Vec::with_capacity(n_sets);
    for _ in 0..n_sets {
        let id = read_u32(bytes, &mut pos) as i32;
        let nz = read_u32(bytes, &mut pos);
        let nt = read_u32(bytes, &mut pos);
        let ng = read_u32(bytes, &mut pos);
        let has_temp = bytes[pos] != 0;
        pos += 1;

        let log_z = read_f64_vec(bytes, &mut pos, nz);
        let alpha_fe = read_f64_vec(bytes, &mut pos, nz);
        let teff_array = read_f64_vec(bytes, &mut pos, nt);
        let logg_array = read_f64_vec(bytes, &mut pos, ng);
        let teff_bound = read_f64_vec(bytes, &mut pos, ng);

        let mut pgas_splines = Vec::with_capacity(nz);
        let mut iling = false;
        let mut ilint = false;

        for _ in 0..nz {
            let mut z_grid = vec![0.0_f64; ng * nt];
            for it in 0..nt {
                for ig in 0..ng {
                    z_grid[ig * nt + it] = read_f64(bytes, &mut pos);
                }
            }
            let (coeffs, ig_lin, it_lin) = fit_atm_bicubic(
                &logg_array,
                &teff_array,
                &z_grid,
                "parse_atm_tables::Pgas",
            )
            .expect("failed to fit Pgas bicubic spline");
            iling = ig_lin;
            ilint = it_lin;
            pgas_splines.push(coeffs);
        }

        let mut temp_splines = Vec::new();
        if has_temp {
            temp_splines.reserve(nz);
            for _ in 0..nz {
                let mut z_grid = vec![0.0_f64; ng * nt];
                for it in 0..nt {
                    for ig in 0..ng {
                        z_grid[ig * nt + it] = read_f64(bytes, &mut pos);
                    }
                }
                let (coeffs, _, _) = fit_atm_bicubic(
                    &logg_array,
                    &teff_array,
                    &z_grid,
                    "parse_atm_tables::T",
                )
                .expect("failed to fit T bicubic spline");
                temp_splines.push(coeffs);
            }
        }

        sets.push(AtmTableInfo {
            id,
            nz,
            nt,
            ng,
            has_temp,
            iling,
            ilint,
            log_z,
            alpha_fe,
            teff_array,
            logg_array,
            teff_bound,
            pgas_splines,
            temp_splines,
        });
    }

    AtmTables { e2_x, e2_f, sets }
}

fn parse_table_version_line(
    line: &str,
    path: &Path,
    context: &'static str,
) -> Result<i32, AtmError> {
    // Format `(14x,i4)` in `table_atm.f90:125, 520`.
    let tail = line.get(14..).ok_or_else(|| AtmError::CallbackError {
        context,
        detail: format!("truncated version line in {}", path.display()),
    })?;
    let tok = tail.get(..4).unwrap_or(tail).trim();
    tok.parse::<i32>().map_err(|e| AtmError::CallbackError {
        context,
        detail: format!(
            "invalid table version '{tok}' in {}: {e}",
            path.display()
        ),
    })
}

fn parse_table_header_metadata(
    line: &str,
    ng: usize,
    path: &Path,
    context: &'static str,
) -> Result<(f64, f64, String, Vec<usize>), AtmError> {
    // Format `1` (`13x,f5.2,8x,f4.1,1x,a8,1x,15x,99i4`) in `table_atm.f90:139, 605`.
    let slice_err = || AtmError::CallbackError {
        context,
        detail: format!("truncated table header line in {}", path.display()),
    };
    let s_log_z = line.get(13..18).ok_or_else(slice_err)?;
    let s_alpha_fe = line.get(26..30).ok_or_else(slice_err)?;
    let s_mix = line.get(31..39).ok_or_else(slice_err)?;
    let s_tail = line.get(55..).ok_or_else(slice_err)?;

    let parse_f = |slice: &str, label: &str| -> Result<f64, AtmError> {
        str_to_double(slice.trim()).map_err(|e| AtmError::CallbackError {
            context,
            detail: format!(
                "invalid {label} '{}' in {}: {e}",
                slice.trim(),
                path.display()
            ),
        })
    };
    let log_z = parse_f(s_log_z, "logZ")?;
    let alpha_fe = parse_f(s_alpha_fe, "alphaFe")?;
    let atm_mix = s_mix.to_string();

    let mut ibound = Vec::with_capacity(ng);
    for tok in s_tail.split_whitespace().take(ng) {
        let v = tok.parse::<usize>().map_err(|e| AtmError::CallbackError {
            context,
            detail: format!(
                "invalid ibound '{tok}' in {}: {e}",
                path.display()
            ),
        })?;
        ibound.push(v);
    }
    if ibound.len() != ng {
        return Err(AtmError::CallbackError {
            context,
            detail: format!(
                "expected {ng} valid-range indices in {}, got {}",
                path.display(),
                ibound.len()
            ),
        });
    }
    Ok((log_z, alpha_fe, atm_mix, ibound))
}

fn read_n_floats_across_lines(
    lines: &mut std::str::Lines<'_>,
    count: usize,
    path: &Path,
    context: &'static str,
) -> Result<Vec<f64>, AtmError> {
    let mut out = Vec::with_capacity(count);
    while out.len() < count {
        let line = lines.next().ok_or_else(|| AtmError::CallbackError {
            context,
            detail: format!("unexpected EOF in {}", path.display()),
        })?;
        for tok in line.split_whitespace() {
            let v =
                str_to_double(tok).map_err(|e| AtmError::CallbackError {
                    context,
                    detail: format!(
                        "invalid float '{tok}' in {}: {e}",
                        path.display()
                    ),
                })?;
            out.push(v);
            if out.len() == count {
                break;
            }
        }
    }
    Ok(out)
}

fn read_tbl_rows(
    lines: &mut std::str::Lines<'_>,
    nt: usize,
    ng: usize,
    path: &Path,
    context: &'static str,
) -> Result<(Vec<f64>, Vec<f64>), AtmError> {
    let mut teff_tmp = Vec::with_capacity(nt);
    let mut data_tmp = vec![-1.0_f64; ng * nt];
    for it in 0..nt {
        let buf = lines.next().ok_or_else(|| AtmError::CallbackError {
            context,
            detail: format!("unexpected EOF at row {it} of {}", path.display()),
        })?;
        let mut vals = Vec::with_capacity(ng + 1);
        for tok in buf.split_whitespace() {
            let v =
                str_to_double(tok).map_err(|e| AtmError::CallbackError {
                    context,
                    detail: format!(
                        "invalid data float '{tok}' in {}: {e}",
                        path.display()
                    ),
                })?;
            vals.push(v);
        }
        if vals.len() < ng + 1 {
            return Err(AtmError::CallbackError {
                context,
                detail: format!(
                    "expected {} values on row {it} of {}, got {}",
                    ng + 1,
                    path.display(),
                    vals.len()
                ),
            });
        }
        teff_tmp.push(vals[0]);
        for ig in 0..ng {
            data_tmp[ig * nt + it] = vals[ig + 1];
        }
    }
    Ok((teff_tmp, data_tmp))
}

/// Loads one `table*_summary.txt` file from `atm_data_dir`
/// (`load_table_summary` in `atm/private/table_atm.f90:67-157`).
///
/// # Errors
/// Returns [`AtmError`] if the summary file is missing or malformed.
pub fn load_table_summary(
    atm_data_dir: &Path,
    id: i32,
    fname: &str,
) -> Result<AtmTableSummary, AtmError> {
    let path = atm_data_dir.join(fname);
    let text =
        fs::read_to_string(&path).map_err(|e| AtmError::CallbackError {
            context: "load_table_summary",
            detail: format!(
                "missing or unreadable atm summary {}: {e}",
                path.display()
            ),
        })?;
    let mut lines = text.lines();
    let _ = lines.next();
    let dims_line = lines.next().ok_or_else(|| AtmError::CallbackError {
        context: "load_table_summary",
        detail: format!("missing dimensions line in {}", path.display()),
    })?;
    let dims: Vec<usize> = dims_line
        .split_whitespace()
        .map(|tok| {
            tok.parse::<usize>().map_err(|e| AtmError::CallbackError {
                context: "load_table_summary",
                detail: format!(
                    "invalid dimension '{tok}' in {}: {e}",
                    path.display()
                ),
            })
        })
        .collect::<Result<_, _>>()?;
    if dims.len() < 3 || dims[0] == 0 || dims[1] == 0 || dims[2] == 0 {
        return Err(AtmError::CallbackError {
            context: "load_table_summary",
            detail: format!("invalid (nZ, nT, ng) in {}", path.display()),
        });
    }
    let (nz, nt, ng) = (dims[0], dims[1], dims[2]);
    let _ = lines.next();

    let mut table_atm_files = Vec::with_capacity(nz);
    let mut log_z = Vec::with_capacity(nz);
    let mut alpha_fe = Vec::with_capacity(nz);
    let mut atm_mix = Vec::with_capacity(nz);
    let mut ibound = Vec::with_capacity(nz);

    for _ in 0..nz {
        let tbl_file = lines
            .next()
            .ok_or_else(|| AtmError::CallbackError {
                context: "load_table_summary",
                detail: format!("missing table filename in {}", path.display()),
            })?
            .trim()
            .to_string();
        let ver_line = lines.next().ok_or_else(|| AtmError::CallbackError {
            context: "load_table_summary",
            detail: format!("missing version line in {}", path.display()),
        })?;
        let _ =
            parse_table_version_line(ver_line, &path, "load_table_summary")?;
        let hdr_line = lines.next().ok_or_else(|| AtmError::CallbackError {
            context: "load_table_summary",
            detail: format!("missing header line in {}", path.display()),
        })?;
        let (lz, afe, mix, ib) = parse_table_header_metadata(
            hdr_line,
            ng,
            &path,
            "load_table_summary",
        )?;
        table_atm_files.push(tbl_file);
        log_z.push(lz);
        alpha_fe.push(afe);
        atm_mix.push(mix);
        ibound.push(ib);
    }

    let _ = lines.next();
    let teff_array = read_n_floats_across_lines(
        &mut lines,
        nt,
        &path,
        "load_table_summary::Teff_array",
    )?;
    let _ = lines.next();
    let logg_array = read_n_floats_across_lines(
        &mut lines,
        ng,
        &path,
        "load_table_summary::logg_array",
    )?;

    let mut teff_bound = Vec::with_capacity(ng);
    for ig in 0..ng {
        let mut min_teff = f64::INFINITY;
        for ib_row in &ibound {
            let idx_1based = ib_row[ig];
            if idx_1based == 0 || idx_1based > nt {
                return Err(AtmError::CallbackError {
                    context: "load_table_summary",
                    detail: format!(
                        "ibound index {idx_1based} out of range 1..={nt} in {}",
                        path.display()
                    ),
                });
            }
            let t = teff_array[idx_1based - 1];
            if t < min_teff {
                min_teff = t;
            }
        }
        teff_bound.push(min_teff);
    }

    Ok(AtmTableSummary {
        id,
        nz,
        nt,
        ng,
        has_temp: id != ATM_TABLE_PHOTOSPHERE,
        teff_array,
        logg_array,
        teff_bound,
        log_z,
        alpha_fe,
        atm_mix,
        table_atm_files,
        have_atm_table: vec![false; nz],
    })
}

/// Initializes all 7 `table_atm` summaries from `atm_data_dir`
/// (`table_atm_init` in `atm/private/table_atm.f90:34-62`).
///
/// # Errors
/// Returns [`AtmError`] if any of the 7 summary files is missing or malformed.
pub fn table_atm_init(
    atm_data_dir: &Path,
    _use_cache: bool,
) -> Result<Vec<(AtmTableSummary, AtmTableInfo)>, AtmError> {
    let mut out = Vec::with_capacity(ATM_SUMMARY_FILES.len());
    for &(id, fname) in &ATM_SUMMARY_FILES {
        let summary = load_table_summary(atm_data_dir, id, fname)?;
        let info = AtmTableInfo {
            id: summary.id,
            nz: summary.nz,
            nt: summary.nt,
            ng: summary.ng,
            has_temp: summary.has_temp,
            iling: false,
            ilint: false,
            log_z: summary.log_z.clone(),
            alpha_fe: summary.alpha_fe.clone(),
            teff_array: summary.teff_array.clone(),
            logg_array: summary.logg_array.clone(),
            teff_bound: summary.teff_bound.clone(),
            pgas_splines: vec![Vec::new(); summary.nz],
            temp_splines: if summary.has_temp {
                vec![Vec::new(); summary.nz]
            } else {
                Vec::new()
            },
        };
        out.push((summary, info));
    }
    Ok(out)
}

/// Loads one metallicity slice `iz` from `atm_data_dir` into `summary` and
/// `info`, fitting bicubic splines for $P_{\mathrm{gas}}$ and (if present) $T$
/// (`load_atm_table` in `atm/private/table_atm.f90:485-669`).
///
/// # Errors
/// Returns [`AtmError`] if the table file is missing, has a mismatched version
/// or grid, or spline fitting fails.
pub fn load_atm_table(
    atm_data_dir: &Path,
    summary: &mut AtmTableSummary,
    iz: usize,
    info: &mut AtmTableInfo,
) -> Result<(), AtmError> {
    if iz >= summary.nz {
        return Err(AtmError::InvalidArgument {
            context: "load_atm_table",
            detail: format!("iz={iz} out of bounds (nz={})", summary.nz),
        });
    }
    let path = atm_data_dir.join(&summary.table_atm_files[iz]);
    let text =
        fs::read_to_string(&path).map_err(|e| AtmError::CallbackError {
            context: "load_atm_table",
            detail: format!(
                "missing or unreadable atm table {}: {e}",
                path.display()
            ),
        })?;
    let mut lines = text.lines();

    let ver_line = lines.next().ok_or_else(|| AtmError::CallbackError {
        context: "load_atm_table",
        detail: format!("missing version line in {}", path.display()),
    })?;
    let text_file_version =
        parse_table_version_line(ver_line, &path, "load_atm_table")?;
    if text_file_version != TABLE_ATM_VERSION {
        return Err(AtmError::CallbackError {
            context: "load_atm_table",
            detail: format!(
                "atm table {} version {text_file_version} != {TABLE_ATM_VERSION}",
                path.display()
            ),
        });
    }

    let hdr_line = lines.next().ok_or_else(|| AtmError::CallbackError {
        context: "load_atm_table",
        detail: format!("missing header line in {}", path.display()),
    })?;
    let (log_z, alpha_fe, atm_mix, ibound_tmp) = parse_table_header_metadata(
        hdr_line,
        summary.ng,
        &path,
        "load_atm_table",
    )?;
    summary.log_z[iz] = log_z;
    summary.alpha_fe[iz] = alpha_fe;
    summary.atm_mix[iz] = atm_mix;
    info.log_z[iz] = log_z;
    info.alpha_fe[iz] = alpha_fe;

    let logg_hdr = lines.next().ok_or_else(|| AtmError::CallbackError {
        context: "load_atm_table",
        detail: format!("missing logg header line in {}", path.display()),
    })?;
    // Format `2` (`15x,99(9x,f5.2,1x)`) in `table_atm.f90:553, 606`.
    let mut logg_tmp = Vec::with_capacity(summary.ng);
    for ig in 0..summary.ng {
        let start = 15 + ig * 15 + 9;
        let end = start + 5;
        let slice = logg_hdr.get(start..end).ok_or_else(|| {
            AtmError::CallbackError {
                context: "load_atm_table",
                detail: format!(
                    "truncated logg column {ig} in {}",
                    path.display()
                ),
            }
        })?;
        let val = str_to_double(slice.trim()).map_err(|e| {
            AtmError::CallbackError {
                context: "load_atm_table",
                detail: format!(
                    "invalid logg '{slice}' in {}: {e}",
                    path.display()
                ),
            }
        })?;
        logg_tmp.push(val);
    }

    let (teff_pgas, pgas_grid) = read_tbl_rows(
        &mut lines,
        summary.nt,
        summary.ng,
        &path,
        "load_atm_table::Pgas",
    )?;
    let (teff_tmp, temp_grid_opt) = if summary.id == ATM_TABLE_PHOTOSPHERE {
        (teff_pgas, None)
    } else {
        let _ = lines.next().ok_or_else(|| AtmError::CallbackError {
            context: "load_atm_table",
            detail: format!("missing T header line in {}", path.display()),
        })?;
        let (teff_t, t_grid) = read_tbl_rows(
            &mut lines,
            summary.nt,
            summary.ng,
            &path,
            "load_atm_table::T",
        )?;
        let _ = teff_pgas;
        (teff_t, Some(t_grid))
    };

    for i in 0..summary.nt {
        if (teff_tmp[i] - summary.teff_array[i]).abs() > 1.0e-10 * teff_tmp[i] {
            return Err(AtmError::CallbackError {
                context: "load_atm_table",
                detail: format!(
                    "Teff mismatch at {i} in {}: {} vs {}",
                    path.display(),
                    teff_tmp[i],
                    summary.teff_array[i]
                ),
            });
        }
    }
    for i in 0..summary.ng {
        if (logg_tmp[i] - summary.logg_array[i]).abs()
            > 1.0e-10 * logg_tmp[i].abs()
        {
            return Err(AtmError::CallbackError {
                context: "load_atm_table",
                detail: format!(
                    "logg mismatch at {i} in {}: {} vs {}",
                    path.display(),
                    logg_tmp[i],
                    summary.logg_array[i]
                ),
            });
        }
    }

    for i in 0..summary.ng {
        let idx_1based = ibound_tmp[i];
        if idx_1based == 0 || idx_1based > summary.nt {
            return Err(AtmError::CallbackError {
                context: "load_atm_table",
                detail: format!(
                    "ibound index {idx_1based} out of range 1..={} in {}",
                    summary.nt,
                    path.display()
                ),
            });
        }
        // Upstream `atm/private/table_atm.f90:636` (`table_atm.o:0x3864`: `minsd src, dst`
        // keeps `teff_tmp` as `src` on NaN/-0.0 equality).
        let bound_t =
            f_min_mesa(summary.teff_bound[i], teff_tmp[idx_1based - 1]);
        summary.teff_bound[i] = bound_t;
        info.teff_bound[i] = bound_t;
    }

    let (pgas_coeffs, iling, ilint) = fit_atm_bicubic(
        &summary.logg_array,
        &summary.teff_array,
        &pgas_grid,
        "load_atm_table::Pgas",
    )?;
    info.iling = iling;
    info.ilint = ilint;
    info.pgas_splines[iz] = pgas_coeffs;

    if let Some(temp_grid) = temp_grid_opt {
        let (temp_coeffs, iling_t, ilint_t) = fit_atm_bicubic(
            &summary.logg_array,
            &summary.teff_array,
            &temp_grid,
            "load_atm_table::T",
        )?;
        info.iling = iling_t;
        info.ilint = ilint_t;
        info.temp_splines[iz] = temp_coeffs;
    }

    summary.have_atm_table[iz] = true;
    Ok(())
}

/// Initializes summaries and loads every metallicity slice for all 7 tables
/// from `atm_data_dir`, constructing the $E_2(x)$ spline via
/// [`create_e2_interpolant`].
///
/// # Errors
/// Returns [`AtmError`] if any ASCII file fails validation or spline fitting.
pub fn load_atm_tables_from_data_dir(
    atm_data_dir: &Path,
    use_cache: bool,
) -> Result<AtmTables, AtmError> {
    let (e2_x, e2_f) = create_e2_interpolant()?;
    let entries = table_atm_init(atm_data_dir, use_cache)?;
    let mut sets = Vec::with_capacity(entries.len());
    for (mut summary, mut info) in entries {
        for iz in 0..summary.nz {
            load_atm_table(atm_data_dir, &mut summary, iz, &mut info)?;
        }
        sets.push(info);
    }
    Ok(AtmTables { e2_x, e2_f, sets })
}
