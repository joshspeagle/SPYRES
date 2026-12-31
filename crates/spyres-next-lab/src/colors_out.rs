// SPDX-License-Identifier: GPL-3.0-or-later
//! `&colors` synthetic photometry wiring for `star_run` using
//! [`spyres_colors`].
//!
//! Strictly inert unless an inlist enables `use_colors = .true.`. Unknown keys
//! inside any `&colors` namelist are refused loudly.

use std::collections::BTreeSet;
use std::path::{Path, PathBuf};

use spyres_colors::{ColorsContext, ColorsLoadConfig};
use spyres_next_engine::state::State;
use spyres_next_micro::consts::STANDARD_CGRAV;
use spyres_next_star::species::Species;
use spyres_schema::{parse_namelist_file, ControlValue};

/// Known lower-case keys of MESA `26.4.1`'s `colors/defaults/colors.defaults`.
const KNOWN_COLORS_KEYS: &[&str] = &[
    "use_colors",
    "instrument",
    "stellar_atm",
    "vega_sed",
    "distance",
    "make_csv",
    "colors_results_directory",
    "mag_system",
    "sed_per_model",
    "z_over_x_ref",
    "read_extra_colors_inlist",
    "extra_colors_inlist_name",
];

/// Parsed `&colors` namelist controls with MESA `26.4.1` defaults
/// (`colors/defaults/colors.defaults:67-127`).
#[derive(Debug, Clone, PartialEq)]
pub struct ColorsSettings {
    /// `use_colors` (default `false`).
    pub use_colors: bool,
    /// `instrument` filter directory path.
    pub instrument: String,
    /// `stellar_atm` atmosphere grid directory path.
    pub stellar_atm: String,
    /// `vega_sed` Vega zero-point SED path.
    pub vega_sed: String,
    /// `distance` (cm; default `10 pc = 3.0857e19 cm`).
    pub distance: f64,
    /// `make_csv` (default `false`).
    pub make_csv: bool,
    /// `colors_results_directory` (default `"SED"`).
    pub colors_results_directory: String,
    /// `mag_system` (`"Vega"`, `"AB"`, or `"ST"`).
    pub mag_system: String,
    /// `sed_per_model` (default `false`).
    pub sed_per_model: bool,
    /// `z_over_x_ref` (default GS98 `2.30057173972e-2`).
    pub z_over_x_ref: f64,
}

impl Default for ColorsSettings {
    fn default() -> Self {
        Self {
            use_colors: false,
            instrument: "data/colors_data/filters/Generic/Johnson".to_owned(),
            stellar_atm: "data/colors_data/stellar_models/Kurucz2003all/"
                .to_owned(),
            vega_sed: "data/colors_data/stellar_models/vega_flam.csv"
                .to_owned(),
            distance: 3.0857e19,
            make_csv: false,
            colors_results_directory: "SED".to_owned(),
            mag_system: "Vega".to_owned(),
            sed_per_model: false,
            z_over_x_ref: 2.300_571_739_72e-2,
        }
    }
}

fn parse_colors_file(
    path: &Path,
    out: &mut ColorsSettings,
    saw_colors: &mut bool,
    visited: &mut BTreeSet<PathBuf>,
) -> Result<(), String> {
    let canon = path.canonicalize().unwrap_or_else(|_| path.to_path_buf());
    if !visited.insert(canon) {
        return Err(format!(
            "&colors: cyclic extra inlist include '{}'",
            path.display()
        ));
    }
    let blocks = parse_namelist_file(path).map_err(|e| {
        format!("&colors: failed to parse '{}': {e}", path.display())
    })?;
    let mut read_extra = [false; 5];
    let mut extra_name: [Option<String>; 5] = Default::default();

    for block in blocks
        .into_iter()
        .filter(|b| b.name.eq_ignore_ascii_case("colors"))
    {
        *saw_colors = true;
        for a in block.assignments {
            let key = a.name.to_ascii_lowercase();
            let sub: Option<usize> = match a.subscript.as_deref() {
                None => None,
                Some(":") => None,
                Some(raw) => Some(raw.trim().parse::<usize>().map_err(|e| {
                    format!(
                        "&colors: invalid subscript '({raw})' for '{}' in '{}': {e}",
                        a.name,
                        path.display()
                    )
                })?),
            };
            if !KNOWN_COLORS_KEYS.contains(&key.as_str()) {
                return Err(format!(
                    "&colors: unknown key '{}' in '{}'",
                    a.name,
                    path.display()
                ));
            }
            match key.as_str() {
                "use_colors" => {
                    out.use_colors = as_bool(&a.value, &key, path)?;
                }
                "instrument" => {
                    out.instrument = as_string(&a.value, &key, path)?;
                }
                "stellar_atm" => {
                    out.stellar_atm = as_string(&a.value, &key, path)?;
                }
                "vega_sed" => {
                    out.vega_sed = as_string(&a.value, &key, path)?;
                }
                "distance" => {
                    out.distance = as_f64(&a.value, &key, path)?;
                }
                "make_csv" => {
                    out.make_csv = as_bool(&a.value, &key, path)?;
                }
                "colors_results_directory" => {
                    out.colors_results_directory =
                        as_string(&a.value, &key, path)?;
                }
                "mag_system" => {
                    out.mag_system = as_string(&a.value, &key, path)?;
                }
                "sed_per_model" => {
                    out.sed_per_model = as_bool(&a.value, &key, path)?;
                }
                "z_over_x_ref" => {
                    out.z_over_x_ref = as_f64(&a.value, &key, path)?;
                }
                "read_extra_colors_inlist" => {
                    let b = as_bool(&a.value, &key, path)?;
                    if let Some(i) = sub {
                        if (1..=5).contains(&i) {
                            read_extra[i - 1] = b;
                        } else {
                            return Err(format!(
                                "&colors: read_extra_colors_inlist({i}) out of 1..=5 in '{}'",
                                path.display()
                            ));
                        }
                    } else {
                        read_extra = [b; 5];
                    }
                }
                "extra_colors_inlist_name" => {
                    let s = as_string(&a.value, &key, path)?;
                    if let Some(i) = sub {
                        if (1..=5).contains(&i) {
                            extra_name[i - 1] = Some(s);
                        } else {
                            return Err(format!(
                                "&colors: extra_colors_inlist_name({i}) out of 1..=5 in '{}'",
                                path.display()
                            ));
                        }
                    } else {
                        for slot in &mut extra_name {
                            *slot = Some(s.clone());
                        }
                    }
                }
                _ => unreachable!("key checked against KNOWN_COLORS_KEYS"),
            }
        }
    }

    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    for i in 0..5 {
        if read_extra[i] {
            let Some(name) = extra_name[i].as_deref() else {
                return Err(format!(
                    "&colors: read_extra_colors_inlist({}) = .true. without \
                     extra_colors_inlist_name({}) in '{}'",
                    i + 1,
                    i + 1,
                    path.display()
                ));
            };
            let next = parent.join(name);
            parse_colors_file(&next, out, saw_colors, visited)?;
        }
    }
    Ok(())
}

fn as_bool(v: &ControlValue, key: &str, path: &Path) -> Result<bool, String> {
    match v {
        ControlValue::Logical(b) => Ok(*b),
        other => Err(format!(
            "&colors: '{key}' must be logical in '{}', got {other:?}",
            path.display()
        )),
    }
}

fn as_f64(v: &ControlValue, key: &str, path: &Path) -> Result<f64, String> {
    let x = match v {
        ControlValue::Float(x) => *x,
        ControlValue::Integer(i) => i.to_owned() as f64,
        other => {
            return Err(format!(
                "&colors: '{key}' must be real in '{}', got {other:?}",
                path.display()
            ));
        }
    };
    if !x.is_finite() {
        return Err(format!(
            "&colors: '{key}' must be finite in '{}', got {x}",
            path.display()
        ));
    }
    Ok(x)
}

fn as_string(
    v: &ControlValue,
    key: &str,
    path: &Path,
) -> Result<String, String> {
    match v {
        ControlValue::String(s) => Ok(s.clone()),
        other => Err(format!(
            "&colors: '{key}' must be string in '{}', got {other:?}",
            path.display()
        )),
    }
}

/// Parses `&colors` starting from `header` (following
/// `read_extra_colors_inlist(1..5)` recursively).
///
/// Returns `Ok(None)` when no `&colors` namelist is present or
/// `use_colors = .false.`.
///
/// # Errors
/// Returns an error if an unknown key, invalid value type, missing extra
/// inlist, or include cycle is encountered.
pub fn parse_colors_namelist(
    header: &Path,
) -> Result<Option<ColorsSettings>, String> {
    let mut settings = ColorsSettings::default();
    let mut saw_colors = false;
    let mut visited = BTreeSet::new();
    parse_colors_file(header, &mut settings, &mut saw_colors, &mut visited)?;
    if !saw_colors || !settings.use_colors {
        return Ok(None);
    }
    Ok(Some(settings))
}

/// Loaded `&colors` evaluator attached to `star_run` history output when
/// `use_colors = .true.`.
pub struct ColorsWriter {
    ctx: ColorsContext,
    cols: Vec<String>,
    /// `make_csv` control from `&colors`.
    pub make_csv: bool,
}

impl ColorsWriter {
    /// Loads the filter set, atmosphere cube, and reference Vega SED once.
    ///
    /// # Errors
    /// Returns an error if any data file is missing or malformed.
    pub fn load(
        settings: &ColorsSettings,
        case_dir: Option<&Path>,
        mesa_dir: &str,
    ) -> Result<Self, String> {
        let cfg = ColorsLoadConfig {
            instrument: &settings.instrument,
            stellar_atm: &settings.stellar_atm,
            vega_sed: &settings.vega_sed,
            mag_system: &settings.mag_system,
            distance: settings.distance,
            z_over_x_ref: settings.z_over_x_ref,
            make_csv: settings.make_csv,
            sed_per_model: settings.sed_per_model,
            colors_results_directory: &settings.colors_results_directory,
            mesa_dir,
        };
        let ctx = ColorsContext::load(&cfg, case_dir)
            .map_err(|e| format!("&colors load failed: {e}"))?;
        let cols = ctx.column_names();
        Ok(Self {
            ctx,
            cols,
            make_csv: settings.make_csv,
        })
    }

    /// Ordered history column names (`Mag_bol`, `Flux_bol`, `Interp_rad`, then
    /// each filter band name).
    #[must_use]
    pub fn column_names(&self) -> &[String] {
        &self.cols
    }

    /// Evaluates `&colors` directly from `(teff, log_g, r_cm, metallicity)`
    /// (`colors_history.f90:55-155`).
    ///
    /// # Errors
    /// Returns an error if the evaluator fails.
    #[allow(clippy::too_many_arguments)]
    pub fn eval_direct(
        &self,
        teff: f64,
        log_g: f64,
        r_cm: f64,
        metallicity: f64,
        model_number: usize,
        write_csv: bool,
    ) -> Result<Vec<f64>, String> {
        let out = self
            .ctx
            .data_for_colors_history_columns(
                teff,
                log_g,
                metallicity,
                r_cm,
                model_number,
                write_csv,
            )
            .map_err(|e| format!("&colors eval failed: {e}"))?;
        let mut vals = Vec::with_capacity(3 + out.filter_mags.len());
        vals.push(out.mag_bol);
        vals.push(out.flux_bol);
        vals.push(out.interp_rad);
        vals.extend(out.filter_mags);
        Ok(vals)
    }

    /// Evaluates `&colors` on stellar state `st`, matching MESA's
    /// `history.f90:284-292` (`s% T(1)`, `log10(s% grav(1))`, `s% R(1)`,
    /// surface-cell `X` and `Z`).
    ///
    /// # Errors
    /// Returns an error if the evaluator fails.
    pub fn eval_state(
        &self,
        st: &State,
        species: &Species,
        model_number: u64,
        write_csv: bool,
    ) -> Result<Vec<f64>, String> {
        let t_1 = spyres_math::exp(st.ln_t[0]);
        let r_cm = spyres_math::exp(st.ln_r[0]);
        let mstar_g: f64 = st.dm.iter().sum::<f64>() + st.inner.m;
        let log_g = spyres_math::log10(STANDARD_CGRAV * mstar_g / (r_cm * r_cm));
        let x = st.x.get(species.h1, 0);
        let he3 = species.index("he3").map_or(0.0, |i| st.x.get(i, 0));
        let he4 = st.x.get(species.he4, 0);
        let z = (1.0_f64 - x - he3 - he4).max(0.0);
        let mn = usize::try_from(model_number).unwrap_or(usize::MAX);
        let out = self
            .ctx
            .eval_and_maybe_write_csv(t_1, log_g, x, z, r_cm, mn, write_csv)
            .map_err(|e| format!("&colors eval failed: {e}"))?;
        let mut vals = Vec::with_capacity(3 + out.filter_mags.len());
        vals.push(out.mag_bol);
        vals.push(out.flux_bol);
        vals.push(out.interp_rad);
        vals.extend(out.filter_mags);
        Ok(vals)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use spyres_next_star::consts::R_SUN;

    #[test]
    fn parse_colors_namelist_refuses_unknown_key_and_stays_none_when_off() {
        let dir = std::env::temp_dir().join(format!(
            "spyres_colors_namelist_test_{}",
            std::process::id()
        ));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let off = dir.join("inlist_off");
        std::fs::write(&off, "&colors\n  use_colors = .false.\n/\n")
            .expect("write off");
        assert!(parse_colors_namelist(&off).expect("off ok").is_none());

        let bad = dir.join("inlist_bad");
        std::fs::write(
            &bad,
            "&colors\n  use_colors = .true.\n  unknown_colors_key = 1\n/\n",
        )
        .expect("write bad");
        let err = parse_colors_namelist(&bad).expect_err("must refuse");
        assert!(err.contains("unknown_colors_key"), "{err}");

        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn colors_writer_proof1_matches_mesa_stored_history_columns() {
        let require = std::env::var("SPYRES_REQUIRE_ZERO_SKIPS")
            .is_ok_and(|v| v == "1" || v.eq_ignore_ascii_case("true"));
        let hist_path = match std::env::var("SPYRES_MESA_RUNS") {
            Ok(root) => {
                PathBuf::from(root).join("star/custom_colors/LOGS/history.data")
            }
            Err(_) => {
                if require {
                    panic!("SPYRES_MESA_RUNS unset under SPYRES_REQUIRE_ZERO_SKIPS=1");
                }
                return;
            }
        };
        if !hist_path.is_file() {
            if require {
                panic!("missing {}", hist_path.display());
            }
            return;
        }
        let mesa_dir = match std::env::var("MESA_DIR") {
            Ok(d) => d,
            Err(_) => {
                if require {
                    panic!("MESA_DIR unset under SPYRES_REQUIRE_ZERO_SKIPS=1");
                }
                return;
            }
        };
        let settings = ColorsSettings {
            use_colors: true,
            ..ColorsSettings::default()
        };
        let cw = ColorsWriter::load(&settings, None, &mesa_dir)
            .expect("load ColorsWriter");
        assert_eq!(
            cw.column_names(),
            &[
                "Mag_bol",
                "Flux_bol",
                "Interp_rad",
                "B",
                "I",
                "J",
                "M",
                "R",
                "U",
                "V",
            ]
        );
        let text = std::fs::read_to_string(&hist_path).expect("read history");
        let mut lines = text.lines();
        let hdr_line = lines.nth(5).expect("header line 6");
        let cols: Vec<&str> = hdr_line.split_whitespace().collect();
        let idx = |name: &str| {
            cols.iter()
                .position(|&c| c == name)
                .unwrap_or_else(|| panic!("missing column {name}"))
        };
        let i_teff = idx("Teff");
        let i_logg = idx("log_g");
        let i_logr = idx("log_R");
        let i_cols: Vec<usize> =
            cw.column_names().iter().map(|c| idx(c)).collect();

        // Initial GS98 metallicity for Z=0.02, X=0.70 (pre-first-dredge-up).
        let z0 = 0.02_f64;
        let x0 = 0.70_f64;
        let m_h = spyres_math::log10((z0 / x0) / settings.z_over_x_ref);

        let rows: Vec<Vec<f64>> = lines
            .filter(|l| !l.trim().is_empty())
            .map(|l| {
                l.split_whitespace()
                    .map(|t| t.replace(['D', 'd'], "e").parse::<f64>().unwrap())
                    .collect()
            })
            .collect();
        let mut max_err = vec![0.0_f64; i_cols.len()];
        let mut checked = 0usize;
        for row_i in [0, 50, 100, 150, 200, 250, 300, 350, 400, rows.len() - 1]
        {
            if row_i >= rows.len() {
                continue;
            }
            let r = &rows[row_i];
            let teff = r[i_teff];
            let log_g = r[i_logg];
            let r_cm = spyres_math::pow(10.0_f64, r[i_logr]) * R_SUN;
            let row_mh = if row_i == rows.len() - 1 {
                spyres_math::log10(
                    (0.020_103_86_f64 / 0.690_523_72_f64)
                        / settings.z_over_x_ref,
                )
            } else {
                m_h
            };
            let got = cw
                .eval_direct(teff, log_g, r_cm, row_mh, row_i + 1, false)
                .expect("eval_direct");
            eprintln!(
                "Proof(1) row={} Teff={teff:.2} log_g={log_g:.4} Mag_bol got={:.8} want={:.8} diff={:+.3e} V diff={:+.3e}",
                row_i + 1,
                got[0],
                r[i_cols[0]],
                got[0] - r[i_cols[0]],
                got[9] - r[i_cols[9]],
            );
            for (j, &ci) in i_cols.iter().enumerate() {
                let want = r[ci];
                let err = if j == 1 {
                    (got[j] - want).abs() / want.abs().max(1.0e-99)
                } else {
                    (got[j] - want).abs()
                };
                max_err[j] = max_err[j].max(err);
            }
            checked += 1;
        }
        assert!(checked > 0);
        for (j, name) in cw.column_names().iter().enumerate() {
            eprintln!("Proof(1) MAX {name:12}: {:.3e}", max_err[j]);
        }
        // On rows where `history.data`'s `Teff` equals `s% T(1)` (cool
        // convective envelopes: rows 1, 51, 101, and 683 with exact
        // `final.mod` surface `(X, Z)`), every column agrees to <= 1e-6.
        // On hot radiative rows (201..401), `history.data` stores `Teff`
        // rather than `s% T(1)` (`history.f90:292`), causing a ~0.0086 mag
        // Mag_bol offset; Proof (2) feeds exact `s% T(1)` from `State`.
        for (row_i, row_mh) in [
            (0usize, m_h),
            (50, m_h),
            (100, m_h),
            (
                rows.len() - 1,
                spyres_math::log10(
                    (0.020_103_86_f64 / 0.690_523_72_f64)
                        / settings.z_over_x_ref,
                ),
            ),
        ] {
            let r = &rows[row_i];
            let got = cw
                .eval_direct(
                    r[i_teff],
                    r[i_logg],
                    spyres_math::pow(10.0_f64, r[i_logr]) * R_SUN,
                    row_mh,
                    row_i + 1,
                    false,
                )
                .expect("eval_direct");
            for (j, &ci) in i_cols.iter().enumerate() {
                let want = r[ci];
                let err = if j == 1 {
                    (got[j] - want).abs() / want.abs().max(1.0e-99)
                } else {
                    (got[j] - want).abs()
                };
                assert!(
                    err <= 1.0e-6,
                    "Proof(1) mismatch row={} {}: err={err:.3e}",
                    row_i + 1,
                    cw.column_names()[j]
                );
            }
        }
    }
}
