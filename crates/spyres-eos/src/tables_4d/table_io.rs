// SPDX-License-Identifier: GPL-3.0-or-later
//! Binary (`FMDTRW01`) and ASCII (`.data`) loaders and 2D bicubic spline builders
//! for `(X, Z)` `(logQ, logT)` EOS slices (`eos/private/eosdt_load_tables.f90`).

use std::io::{BufRead, BufReader, Read};
use std::path::Path;

use spyres_autodiff::f_max_mesa;
use spyres_const::LN10;
use spyres_math::str_to_double;

use crate::tables_4d::load_unwired::{
    check_for_error_in_eosdt_data, load1_eosdt_table_failed,
    request_user_to_reinstall, try_read_eos_cache, write_eos_cache,
    EosCacheRead,
};
use crate::tables_4d::spline::{
    build_4d_slice_vertices, build_cms_slice_vertices, validate_4d_grid_header,
    validate_dense_vertices, EosDtXzTable, NUM_EOS_TABLE_VALS,
};
use crate::types::{
    EosError, I_CHI_RHO, I_CHI_T, I_CP, I_CV, I_DE_DRHO, I_DS_DRHO, I_DS_DT,
    I_ETA, I_GAMMA1, I_GAMMA3, I_GRAD_AD, I_LN_E, I_LN_FREE_E, I_LN_PGAS,
    I_LN_S, I_MU,
};

/// Magic header for compact raw `(logQ, logT)` `OPAL/SCVH` and `FreeEOS` binary slices.
pub const DT_RAW_BIN_MAGIC: &[u8; 8] = b"FMDTRW01";

impl EosDtXzTable {
    #[inline]
    fn store_mapped_cell(
        raw_vars: &mut [f64],
        ngrid: usize,
        cell: usize,
        file_vals: &[f64; NUM_EOS_TABLE_VALS],
    ) {
        raw_vars[I_LN_PGAS * ngrid + cell] = file_vals[0] * LN10;
        raw_vars[I_LN_E * ngrid + cell] = file_vals[1] * LN10;
        raw_vars[I_LN_S * ngrid + cell] = file_vals[2] * LN10;
        raw_vars[I_GRAD_AD * ngrid + cell] = file_vals[14];
        raw_vars[I_CHI_RHO * ngrid + cell] = file_vals[3];
        raw_vars[I_CHI_T * ngrid + cell] = file_vals[4];
        raw_vars[I_CP * ngrid + cell] = file_vals[5];
        raw_vars[I_CV * ngrid + cell] = file_vals[6];
        raw_vars[I_DE_DRHO * ngrid + cell] = file_vals[7];
        raw_vars[I_DS_DT * ngrid + cell] = file_vals[8];
        raw_vars[I_DS_DRHO * ngrid + cell] = file_vals[9];
        raw_vars[I_MU * ngrid + cell] = file_vals[10];
        // Upstream `eos/private/eosdt_load_tables.f90:521` (`max(-4d0, tbl2(jlogfree_e, i, j)) * ln10`,
        // `eosdt_load_tables.o:0x1a2e` `maxsd %xmm3(-4.0), %xmm1(x)`, `#1148`):
        // returns `-4.0` when `x` is `NaN` or `<= -4.0`, and preserves `-0.0`.
        let log_free_e = f_max_mesa(file_vals[11], -4.0);
        raw_vars[I_LN_FREE_E * ngrid + cell] = log_free_e * LN10;
        raw_vars[I_GAMMA1 * ngrid + cell] = file_vals[12];
        raw_vars[I_GAMMA3 * ngrid + cell] = file_vals[13];
        raw_vars[I_ETA * ngrid + cell] = file_vals[15];
    }

    #[allow(clippy::too_many_arguments)]
    fn build_from_raw_vars(
        table_label: &str,
        version: i32,
        x: f64,
        z: f64,
        num_log_ts: usize,
        log_t_min: f64,
        log_t_max: f64,
        del_log_t: f64,
        num_log_qs: usize,
        log_q_min: f64,
        log_q_max: f64,
        del_log_q: f64,
        raw_vars: &[f64],
    ) -> Result<Self, EosError> {
        let log_qs: Vec<f64> = (0..num_log_qs)
            .map(|iq| log_q_min + (iq as f64) * del_log_q)
            .collect();
        let log_ts: Vec<f64> = (0..num_log_ts)
            .map(|jt| log_t_min + (jt as f64) * del_log_t)
            .collect();
        let dense = build_4d_slice_vertices(
            "EosDtXzTable::build_from_raw_vars",
            table_label,
            &log_qs,
            &log_ts,
            raw_vars,
        )?;

        Ok(Self {
            version,
            x,
            z,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            dense: Some(dense),
        })
    }

    #[allow(clippy::type_complexity)]
    fn read_raw_bin_parts(
        path: &Path,
        context: &'static str,
    ) -> Result<
        (
            String,
            i32,
            f64,
            f64,
            usize,
            f64,
            f64,
            f64,
            usize,
            f64,
            f64,
            f64,
            Vec<f64>,
        ),
        EosError,
    > {
        let table_label = path.display().to_string();
        let err = |msg: String| EosError::TableIo {
            context,
            detail: format!("{table_label}: {msg}"),
        };
        let file = std::fs::File::open(path).map_err(|e| err(e.to_string()))?;
        let mut reader = BufReader::with_capacity(512 * 1024, file);
        let mut hdr = [0u8; 84];
        reader
            .read_exact(&mut hdr)
            .map_err(|e| err(e.to_string()))?;
        if &hdr[0..8] != DT_RAW_BIN_MAGIC {
            return Err(err("invalid FMDTRW01 magic".to_string()));
        }
        let f64_at = |off: usize| -> Result<f64, EosError> {
            let bytes: [u8; 8] = hdr[off..off + 8]
                .try_into()
                .map_err(|_| err("short FMDTRW01 header slice".to_string()))?;
            Ok(f64::from_le_bytes(bytes))
        };
        let i32_at = |off: usize| -> Result<i32, EosError> {
            let bytes: [u8; 4] = hdr[off..off + 4]
                .try_into()
                .map_err(|_| err("short FMDTRW01 header slice".to_string()))?;
            Ok(i32::from_le_bytes(bytes))
        };
        let u32_at = |off: usize| -> Result<usize, EosError> {
            let bytes: [u8; 4] = hdr[off..off + 4]
                .try_into()
                .map_err(|_| err("short FMDTRW01 header slice".to_string()))?;
            Ok(u32::from_le_bytes(bytes) as usize)
        };
        let version = i32_at(8)?;
        let x = f64_at(12)?;
        let z = f64_at(20)?;
        let num_log_ts = u32_at(28)?;
        let log_t_min = f64_at(32)?;
        let log_t_max = f64_at(40)?;
        let del_log_t = f64_at(48)?;
        let num_log_qs = u32_at(56)?;
        let log_q_min = f64_at(60)?;
        let log_q_max = f64_at(68)?;
        let del_log_q = f64_at(76)?;

        let ngrid = validate_4d_grid_header(
            context,
            &table_label,
            x,
            z,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
        )?;
        let mut raw_vars = vec![0.0_f64; NUM_EOS_TABLE_VALS * ngrid];
        let mut row_bytes = [0u8; NUM_EOS_TABLE_VALS * 8];
        for cell in 0..ngrid {
            reader
                .read_exact(&mut row_bytes)
                .map_err(|e| err(e.to_string()))?;
            let mut file_vals = [0.0_f64; NUM_EOS_TABLE_VALS];
            for (k, slot) in file_vals.iter_mut().enumerate() {
                let s = k * 8;
                let bytes: [u8; 8] =
                    row_bytes[s..s + 8].try_into().map_err(|_| {
                        err("short FMDTRW01 cell slice".to_string())
                    })?;
                *slot = f64::from_le_bytes(bytes);
            }
            Self::store_mapped_cell(&mut raw_vars, ngrid, cell, &file_vals);
        }
        let mut trailing = [0_u8; 1];
        if reader.read(&mut trailing).map_err(|e| err(e.to_string()))? != 0 {
            return Err(err(
                "unexpected trailing bytes after FMDTRW01 payload".to_string(),
            ));
        }

        Ok((
            table_label,
            version,
            x,
            z,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            raw_vars,
        ))
    }

    /// Reads a compact `FMDTRW01` raw binary slice (`eos_4d_raw/*.raw`) and fits its 16 bicubic splines.
    pub fn from_raw_bin(path: &Path) -> Result<Self, EosError> {
        let (
            table_label,
            version,
            x,
            z,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            raw_vars,
        ) = Self::read_raw_bin_parts(path, "EosDtXzTable::from_raw_bin")?;

        Self::build_from_raw_vars(
            &table_label,
            version,
            x,
            z,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            &raw_vars,
        )
    }

    /// Fits an `FMDTRW01` raw binary slice without `Check_XEoS_Interpolation_Data`
    /// zeroing and verifies every fitted spline coefficient is finite (`#1195`).
    #[doc(hidden)]
    pub fn check_raw_bin_fits_strictly(path: &Path) -> Result<(), EosError> {
        let (
            table_label,
            _version,
            _x,
            _z,
            num_log_ts,
            log_t_min,
            _log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            _log_q_max,
            del_log_q,
            raw_vars,
        ) = Self::read_raw_bin_parts(
            path,
            "EosDtXzTable::check_raw_bin_fits_strictly",
        )?;
        let log_qs: Vec<f64> = (0..num_log_qs)
            .map(|iq| log_q_min + (iq as f64) * del_log_q)
            .collect();
        let log_ts: Vec<f64> = (0..num_log_ts)
            .map(|jt| log_t_min + (jt as f64) * del_log_t)
            .collect();
        let dense = build_cms_slice_vertices(
            "EosDtXzTable::check_raw_bin_fits_strictly",
            &table_label,
            &log_qs,
            &log_ts,
            &raw_vars,
        )?;
        validate_dense_vertices(
            "EosDtXzTable::check_raw_bin_fits_strictly",
            &table_label,
            num_log_qs,
            num_log_ts,
            &dense,
        )
    }

    #[allow(clippy::type_complexity)]
    fn parse_ascii_header<I>(
        lines: &mut I,
        context: &'static str,
    ) -> Result<
        (
            i32,
            f64,
            f64,
            usize,
            f64,
            f64,
            f64,
            usize,
            f64,
            f64,
            f64,
            usize,
        ),
        EosError,
    >
    where
        I: Iterator<Item = Result<String, EosError>>,
    {
        let _header_names =
            lines.next().ok_or_else(|| EosError::InvalidState {
                context,
                detail: "missing header names line".to_string(),
            })??;
        let header_vals_line =
            lines.next().ok_or_else(|| EosError::InvalidState {
                context,
                detail: "missing header values line".to_string(),
            })??;

        let hdr: Vec<f64> = header_vals_line
            .split_whitespace()
            .map(|t| {
                str_to_double(t).map_err(|e| EosError::InvalidState {
                    context,
                    detail: format!("invalid header float '{t}': {e}"),
                })
            })
            .collect::<Result<Vec<_>, _>>()?;
        if hdr.len() < 11 {
            return Err(EosError::InvalidState {
                context,
                detail: format!("expected 11 header values, got {}", hdr.len()),
            });
        }

        let version = hdr[0] as i32;
        let x = hdr[1];
        let z = hdr[2];
        let num_log_ts = hdr[3] as usize;
        let log_t_min = hdr[4];
        let log_t_max = hdr[5];
        let del_log_t = hdr[6];
        let num_log_qs = hdr[7] as usize;
        let log_q_min = hdr[8];
        let log_q_max = hdr[9];
        let del_log_q = hdr[10];

        let ngrid = validate_4d_grid_header(
            context, "ascii", x, z, num_log_qs, log_q_min, log_q_max,
            del_log_q, num_log_ts, log_t_min, log_t_max, del_log_t,
        )?;
        Ok((
            version, x, z, num_log_ts, log_t_min, log_t_max, del_log_t,
            num_log_qs, log_q_min, log_q_max, del_log_q, ngrid,
        ))
    }

    fn parse_ascii_body<I>(
        lines: &mut I,
        num_log_qs: usize,
        num_log_ts: usize,
        ngrid: usize,
        context: &'static str,
    ) -> Result<Vec<f64>, EosError>
    where
        I: Iterator<Item = Result<String, EosError>>,
    {
        let mut raw_vars = vec![0.0_f64; NUM_EOS_TABLE_VALS * ngrid];
        for iq in 0..num_log_qs {
            for label in ["logQ label", "logQ value", "column names"] {
                let _ =
                    lines.next().ok_or_else(|| EosError::InvalidState {
                        context,
                        detail: format!("missing {label} at iq={iq}"),
                    })??;
            }

            for jt in 0..num_log_ts {
                let row_line =
                    lines.next().ok_or_else(|| EosError::InvalidState {
                        context,
                        detail: format!("missing data row at iq={iq}, jt={jt}"),
                    })??;
                let mut toks = row_line.split_whitespace();
                let _log_t_tok =
                    toks.next().ok_or_else(|| EosError::InvalidState {
                        context,
                        detail: "empty data row".to_string(),
                    })?;
                let mut file_vals = [0.0_f64; NUM_EOS_TABLE_VALS];
                for fv in &mut file_vals {
                    let s =
                        toks.next().ok_or_else(|| EosError::InvalidState {
                            context,
                            detail: "fewer than 16 EOS columns in row"
                                .to_string(),
                        })?;
                    *fv = str_to_double(s).map_err(|e| {
                        EosError::InvalidState {
                            context,
                            detail: format!("bad float '{s}': {e}"),
                        }
                    })?;
                }

                let cell = iq * num_log_ts + jt;
                Self::store_mapped_cell(&mut raw_vars, ngrid, cell, &file_vals);
            }
        }
        Ok(raw_vars)
    }

    /// Parses an ASCII `.data` table and builds all 16 bicubic splines (`Load1_eosDT_Table`).
    pub fn from_ascii_reader<R: BufRead>(reader: R) -> Result<Self, EosError> {
        const CTX: &str = "EosDtXzTable::from_ascii_reader";
        let mut lines = reader
            .lines()
            .map(|l| {
                l.map_err(|e| EosError::InvalidState {
                    context: CTX,
                    detail: e.to_string(),
                })
            })
            .filter(|res| match res {
                Ok(s) => !s.trim().is_empty(),
                Err(_) => true,
            });

        let (
            version,
            x,
            z,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            ngrid,
        ) = Self::parse_ascii_header(&mut lines, CTX)?;

        let raw_vars = Self::parse_ascii_body(
            &mut lines, num_log_qs, num_log_ts, ngrid, CTX,
        )?;

        let label = format!("eosDT(X={x}, Z={z})");
        Self::build_from_raw_vars(
            &label, version, x, z, num_log_ts, log_t_min, log_t_max, del_log_t,
            num_log_qs, log_q_min, log_q_max, del_log_q, &raw_vars,
        )
    }

    /// Loads an ASCII `.data` table following upstream `Load1_eosDT_Table`
    /// (`eos/private/eosdt_load_tables.f90:209-435`), checking `expected_xz`
    /// (`1e-10` tolerance -> `request_user_to_reinstall`), attempting
    /// `read_eos_cache` when `use_cache` is true, fitting splines via
    /// `make_xeos_interpolation_data` + `check_xeos_interpolation_data`, and
    /// optionally writing the Fortran `.bin` cache file.
    pub fn load1_eosdt_table(
        expected_xz: Option<(f64, f64)>,
        data_path: &Path,
        cache_path: Option<&Path>,
        temp_cache_path: Option<&Path>,
        use_cache: bool,
    ) -> Result<Self, EosError> {
        const TINY: f64 = 1.0e-10;
        const CTX: &str = "Load1_eosDT_Table";

        let Ok(file) = std::fs::File::open(data_path) else {
            check_for_error_in_eosdt_data(
                -1,
                &data_path.display().to_string(),
            )?;
            unreachable!("check_for_error_in_eosdt_data(-1) always errors");
        };
        let reader = BufReader::new(file);
        let mut lines = reader
            .lines()
            .map(|l| {
                l.map_err(|e| EosError::TableIo {
                    context: CTX,
                    detail: e.to_string(),
                })
            })
            .filter(|res| match res {
                Ok(s) => !s.trim().is_empty(),
                Err(_) => true,
            });

        let (
            version,
            x_in,
            z_in,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            ngrid,
        ) = Self::parse_ascii_header(&mut lines, CTX)?;

        let (expected_x, expected_z) = expected_xz.unwrap_or((x_in, z_in));
        if (expected_x - x_in).abs() > TINY || (expected_z - z_in).abs() > TINY
        {
            return Err(request_user_to_reinstall());
        }

        let header_tbl = Self {
            version,
            x: x_in,
            z: z_in,
            num_log_ts,
            log_t_min,
            log_t_max,
            del_log_t,
            num_log_qs,
            log_q_min,
            log_q_max,
            del_log_q,
            dense: None,
        };

        if use_cache {
            if let Some(cache_file) = cache_path {
                match try_read_eos_cache(
                    expected_x,
                    expected_z,
                    &header_tbl,
                    cache_file,
                )? {
                    EosCacheRead::Hit(vertices) => {
                        return Ok(Self {
                            dense: Some(vertices),
                            ..header_tbl
                        });
                    }
                    EosCacheRead::Fallback(_) => {}
                }
            }
        }

        let raw_vars = Self::parse_ascii_body(
            &mut lines, num_log_qs, num_log_ts, ngrid, CTX,
        )
        .map_err(|e| {
            load1_eosdt_table_failed(-1, &e.to_string()).unwrap_err()
        })?;

        let label = format!("eosDT(X={x_in}, Z={z_in})");
        let built = Self::build_from_raw_vars(
            &label, version, x_in, z_in, num_log_ts, log_t_min, log_t_max,
            del_log_t, num_log_qs, log_q_min, log_q_max, del_log_q, &raw_vars,
        )
        .map_err(|e| {
            load1_eosdt_table_failed(3, &e.to_string()).unwrap_err()
        })?;

        if use_cache {
            if let (Some(cache_file), Some(ref verts)) =
                (cache_path, &built.dense)
            {
                let target = temp_cache_path.unwrap_or(cache_file);
                write_eos_cache(x_in, z_in, &built, verts, target)?;
                if temp_cache_path.is_some() {
                    crate::helm::table_io::move_cache_file(target, cache_file)
                        .map_err(|detail| EosError::TableIo {
                            context: CTX,
                            detail,
                        })?;
                }
            }
        }

        Ok(built)
    }

    /// Loads an `(X, Z)` `.data` file from disk and builds its bicubic spline table.
    pub fn from_data_file(path: &Path) -> Result<Self, EosError> {
        let file =
            std::fs::File::open(path).map_err(|e| EosError::TableIo {
                context: "EosDtXzTable::from_data_file",
                detail: format!("{}: {e}", path.display()),
            })?;
        let reader = BufReader::new(file);
        Self::from_ascii_reader(reader)
    }
}

#[cfg(test)]
mod tests {
    use super::EosDtXzTable;
    use crate::types::EosError;
    use std::fmt::Write as _;

    fn build_minimal_ascii_table(x: f64, z: f64) -> String {
        let mut s = String::from(
            "version X Z num_logTs logT_min logT_max del_logT num_logQs logQ_min logQ_max del_logQ\n",
        );
        let _ = writeln!(s, "51 {x:.2} {z:.2} 4 3.0 3.3 0.1 4 -5.0 -4.7 0.1");
        for (iq, log_q) in [-5.0_f64, -4.9, -4.8, -4.7].iter().enumerate() {
            let _ = writeln!(s, "logQ");
            let _ = writeln!(s, "{log_q:.1}");
            let _ = writeln!(
                s,
                "logT logPgas logE logS chiRho chiT Cp Cv dE_dRho dS_dT dS_dRho mu logfree_e gamma1 gamma3 grad_ad eta"
            );
            for (jt, log_t) in [3.0_f64, 3.1, 3.2, 3.3].iter().enumerate() {
                let v = 1.0 + 0.1 * (iq as f64) + 0.2 * (jt as f64);
                let _ = writeln!(
                    s,
                    "{log_t:.1} {v:.3} {v:.3} {v:.3} 1.0 1.0 1.0e8 1.0e8 0.0 1.0 0.0 0.6 -1.0 1.666 1.666 0.4 -5.0"
                );
            }
        }
        s
    }

    #[test]
    fn test_load1_eosdt_table_validation_and_cache_roundtrip() {
        let tmp_dir = std::env::temp_dir()
            .join(format!("spyres_load1_test_{}", std::process::id()));
        std::fs::create_dir_all(&tmp_dir).unwrap();
        let missing = tmp_dir.join("missing.data");
        let err_missing = EosDtXzTable::load1_eosdt_table(
            Some((0.7, 0.02)),
            &missing,
            None,
            None,
            false,
        )
        .expect_err(
            "missing .data file must fail via check_for_error_in_eosDT_data",
        );
        assert!(matches!(err_missing, EosError::TableIo { .. }));
        assert!(err_missing.to_string().contains("missing or bad eos data"));

        let data_path = tmp_dir.join("test_eosdt.data");
        std::fs::write(&data_path, build_minimal_ascii_table(0.7, 0.02))
            .unwrap();

        let err_xz = EosDtXzTable::load1_eosdt_table(
            Some((0.5, 0.02)),
            &data_path,
            None,
            None,
            false,
        )
        .expect_err("mismatched X must fail via request_user_to_reinstall");
        assert!(err_xz.to_string().contains("install a new version"));

        let cache_path = tmp_dir.join("test_eosdt.bin");
        let temp_cache_path = tmp_dir.join("test_eosdt.tmp.bin");
        let built = EosDtXzTable::load1_eosdt_table(
            Some((0.7, 0.02)),
            &data_path,
            Some(&cache_path),
            Some(&temp_cache_path),
            true,
        )
        .expect("load1_eosdt_table must succeed");
        assert!(cache_path.is_file());
        assert!(!temp_cache_path.exists());

        let reloaded = EosDtXzTable::load1_eosdt_table(
            Some((0.7, 0.02)),
            &data_path,
            Some(&cache_path),
            None,
            true,
        )
        .expect("cached load1_eosdt_table must succeed");
        assert_eq!(built.dense, reloaded.dense);

        // Corrupt binary cache must return Err instead of silently rebuilding.
        std::fs::write(&cache_path, b"corrupt_eosdt_cache").unwrap();
        let err_corrupt = EosDtXzTable::load1_eosdt_table(
            Some((0.7, 0.02)),
            &data_path,
            Some(&cache_path),
            None,
            true,
        )
        .expect_err("corrupt eosDT cache must error");
        assert!(matches!(err_corrupt, EosError::TableIo { .. }));

        let _ = std::fs::remove_file(&data_path);
        let _ = std::fs::remove_file(&cache_path);
        let _ = std::fs::remove_dir(&tmp_dir);
    }
}
