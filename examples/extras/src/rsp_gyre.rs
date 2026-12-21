// SPDX-License-Identifier: GPL-3.0-or-later
//! `rsp_gyre` extras handler ported from
//! `tests/case_extras/rsp_extras.py::RspGyreExtras` and
//! `star/test_suite/rsp_gyre/src/run_star_extras.f90`.

use std::fmt::Write as _;
use std::fs;
use std::path::{Path, PathBuf};

use spyres_const::{CLIGHT, CRAD, LSUN, MSUN, RSUN, STANDARD_CGRAV};
use spyres_gyre::mesa::GyreMesa;
use spyres_gyre::mode::Mode;
use spyres_gyre::GyreError;
use spyres_star::export_gyre;
use spyres_star::pulse::gyre_data::star_get_pulse_data_gyre;
use spyres_star::rsp::eos_kap::RspChemCache;
use spyres_star::{ExtrasDirective, StarError, StarExtras, StarModel};

use crate::rsp_format::fortran_e;
use crate::rsp_period_limit::RspPeriodLimitExtras;

const MAX_MODES: usize = 3;

/// Mode eigenfunction payload extracted from GYRE for `rsp_gyre`.
#[derive(Debug, Clone, PartialEq)]
pub struct GyreModeData {
    /// Radial mode order `n_pg`.
    pub n_pg: i32,
    /// Real part of mode frequency in Hz.
    pub freq_re: f64,
    /// Dimensionless radial coordinate `x = r / R`.
    pub x: Vec<f64>,
    /// Complex radial displacement `(re, im)` (`xi_r / R`).
    pub xi_r: Vec<(f64, f64)>,
    /// Complex horizontal displacement `(re, im)` (`xi_h / R`).
    pub xi_h: Vec<(f64, f64)>,
    /// Differential work `dW / dx`.
    pub dw_dx: Vec<f64>,
}

/// `rsp_gyre` extras handler (`star/test_suite/rsp_gyre/src/run_star_extras.f90`).
///
/// Delegates `extras_finish_step` to [`RspPeriodLimitExtras`] and implements
/// `other_rsp_linear_analysis` over `spyres_gyre::mesa::GyreMesa`.
#[derive(Debug, Clone)]
pub struct RspGyreExtras {
    base: RspPeriodLimitExtras,
    case_dir: Option<PathBuf>,
    mesa_dir: Option<PathBuf>,
}

impl Default for RspGyreExtras {
    fn default() -> Self {
        Self::new()
    }
}

impl RspGyreExtras {
    /// Constructs an `rsp_gyre` extras handler matching upstream flags
    /// (`emit_eight_history_columns = false`, `write_lina_file = false`,
    /// `emit_sign_lc = false`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            base: RspPeriodLimitExtras::new(false, false, false),
            case_dir: None,
            mesa_dir: None,
        }
    }

    /// Sets an explicit `MESA_DIR` root used to construct `GYRE_DIR`.
    ///
    /// When unset, [`StarExtras::other_rsp_linear_analysis`] falls back to
    /// the `MESA_DIR` environment variable and then `"mesa"`.
    #[must_use]
    pub fn with_mesa_dir(mut self, mesa_dir: PathBuf) -> Self {
        self.mesa_dir = Some(mesa_dir);
        self
    }

    fn resolve_mesa_dir(&self) -> String {
        if let Some(dir) = &self.mesa_dir {
            return dir.to_string_lossy().into_owned();
        }
        match std::env::var("MESA_DIR") {
            Ok(val) if !val.trim().is_empty() => val,
            _ => String::from("mesa"),
        }
    }
}

impl StarExtras for RspGyreExtras {
    fn set_staged_case_dir(&mut self, case_dir: &Path) {
        self.base.set_staged_case_dir(case_dir);
        self.case_dir = Some(case_dir.to_path_buf());
    }

    fn extras_finish_step(&mut self, model: &mut StarModel) -> ExtrasDirective {
        self.base.extras_finish_step(model)
    }

    fn other_rsp_linear_analysis(
        &mut self,
        model: &mut StarModel,
        _chem: &RspChemCache,
        _log_dir: Option<&Path>,
    ) -> Result<bool, StarError> {
        let Some(case_dir) = self.case_dir.clone() else {
            return Err(StarError::InvalidInput(String::from(
                "rsp_gyre: set_staged_case_dir was not called before \
                 other_rsp_linear_analysis (trait/runner gap tracked in #1833)",
            )));
        };
        let gyre_in_path = case_dir.join("gyre.in");
        let gyre_in = fs::read_to_string(&gyre_in_path).map_err(|e| {
            StarError::IoError(format!(
                "rsp_gyre: failed reading '{}': {e}",
                gyre_in_path.display()
            ))
        })?;
        let mut gyre = GyreMesa::init(&gyre_in)
            .map_err(|e| StarError::InvalidInput(format!("rsp_gyre: {e}")))?;
        let mesa_dir = self.resolve_mesa_dir();
        set_mesa_constants(&mut gyre, &mesa_dir)
            .map_err(|e| StarError::InvalidInput(format!("rsp_gyre: {e}")))?;

        let gyre_str = export_gyre(model, false, false, false)
            .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        let gyre_data_path = case_dir.join("gyre.data");
        fs::write(&gyre_data_path, gyre_str).map_err(|e| {
            StarError::IoError(format!(
                "rsp_gyre: failed writing '{}': {e}",
                gyre_data_path.display()
            ))
        })?;

        let (global_data, point_data) =
            star_get_pulse_data_gyre(model, false, false, false)
                .map_err(|e| StarError::InvalidInput(e.to_string()))?;
        gyre.set_model(
            &global_data,
            &point_data,
            model.controls.gyre_data_schema,
        )
        .map_err(|e| StarError::InvalidInput(format!("rsp_gyre: {e}")))?;

        let mut mode_list = Vec::new();
        let mut cb = |md: &Mode<'_>| -> Result<i32, GyreError> {
            mode_list.push(extract_mode(md)?);
            Ok(0)
        };
        gyre.get_modes(0, &mut cb)
            .map_err(|e| StarError::InvalidInput(format!("rsp_gyre: {e}")))?;

        apply_gyre_modes_to_model(model, &mode_list, &case_dir)?;
        Ok(true)
    }
}

/// Applies extracted GYRE modes to `model` and writes `eigfunc.<n_pg>.dat`.
///
/// Matches `rsp_set_gyre_linear_analysis`
/// (`star/test_suite/rsp_gyre/src/run_star_extras.f90:140-262`):
/// sets `model.v`, `model.xh(i_v, :)`, `model.v_center = 0.0`,
/// `model.aux.rsp.period`, and `model.aux.rsp.period_lin`, and leaves
/// `model.aux.rsp.lina_periods` and `model.aux.rsp.lina_growth_rates`
/// untouched (`#1727`).
///
/// # Errors
/// Returns [`StarError::InvalidInput`] on `n_pg < 1` (`#169`), invalid mode
/// mixing weights, mismatched grid size, zero surface displacement, or missing
/// solved period for `mode_for_setting_periodlin`, or [`StarError::IoError`] if
/// writing `eigfunc.<n_pg>.dat` fails.
pub fn apply_gyre_modes_to_model(
    model: &mut StarModel,
    mode_list: &[GyreModeData],
    run_dir: &Path,
) -> Result<(), StarError> {
    let collected = collect_gyre_modes(mode_list, run_dir)?;
    let (periods, npts, v_modes) =
        (collected.periods, collected.npts, collected.v_modes);

    let x_ctrl = &model.controls.x_ctrl;
    if x_ctrl.len() < 6 {
        return Err(StarError::InvalidInput(format!(
            "rsp_gyre: x_ctrl len {} < 6 in rsp_set_gyre_linear_analysis",
            x_ctrl.len()
        )));
    }
    let amix1 = x_ctrl[3];
    let amix2 = x_ctrl[4];
    let velkm = x_ctrl[5];
    if amix1 + amix2 > 1.0 {
        return Err(StarError::InvalidInput(String::from(
            "rsp_gyre: x_ctrl(4) + x_ctrl(5) exceeds 1.0 in \
             rsp_set_gyre_linear_analysis",
        )));
    }
    let amix_f = 1.0 - (amix1 + amix2);

    let nz = model.nz;
    let expected_n = nz.saturating_sub(1);
    for (frac, count, label) in [
        (amix_f, npts[0], "fundamental"),
        (amix1, npts[1], "1st overtone"),
        (amix2, npts[2], "2nd overtone"),
    ] {
        if frac > 0.0 && count != expected_n {
            return Err(StarError::InvalidInput(format!(
                "rsp_gyre: {label} npts={count} != nz-1={expected_n}; \
                 interpolation from GYRE grid to model is unimplemented"
            )));
        }
    }

    let mut v_star = vec![0.0_f64; nz];
    if velkm != 0.0 && expected_n > 0 {
        let mode_val = |m_idx: usize, pt_idx: usize| -> f64 {
            v_modes[m_idx].get(pt_idx).copied().unwrap_or(0.0)
        };
        let surf_idx = expected_n - 1;
        let v_surf = amix_f * mode_val(0, surf_idx)
            + amix1 * mode_val(1, surf_idx)
            + amix2 * mode_val(2, surf_idx);
        if v_surf == 0.0 {
            return Err(StarError::InvalidInput(String::from(
                "rsp_gyre: zero surface radial displacement at outer point",
            )));
        }
        let scale = 1.0e5 * velkm / v_surf;
        for i in 0..expected_n {
            let k = nz - 1 - i;
            v_star[k] = scale
                * (amix_f * mode_val(0, i)
                    + amix1 * mode_val(1, i)
                    + amix2 * mode_val(2, i));
        }
        if nz >= 2 {
            v_star[0] = v_star[1];
        }
    }

    let mode_idx = model.controls.rsp.mode_for_setting_periodlin;
    if mode_idx >= MAX_MODES || periods[mode_idx] <= 0.0 {
        return Err(StarError::InvalidInput(format!(
            "rsp_gyre: missing solved period for \
             mode_for_setting_periodlin={mode_idx}"
        )));
    }

    model.v = v_star;
    if let Some(i_v) = model.layout.i_v {
        let nv = model.layout.nvar_hydro;
        for k in 0..model.nz {
            if let Some(slot) = model.xh.get_mut(k * nv + i_v) {
                *slot = model.v[k];
            }
        }
    }
    model.v_center = 0.0;
    model.aux.rsp.period = periods[mode_idx];
    model.aux.rsp.period_lin = periods[mode_idx];
    Ok(())
}

struct CollectedGyreModes {
    periods: [f64; MAX_MODES],
    npts: [usize; MAX_MODES],
    v_modes: [Vec<f64>; MAX_MODES],
}

fn collect_gyre_modes(
    mode_list: &[GyreModeData],
    run_dir: &Path,
) -> Result<CollectedGyreModes, StarError> {
    let mut periods = [0.0_f64; MAX_MODES];
    let mut npts = [0_usize; MAX_MODES];
    let mut v_modes: [Vec<f64>; MAX_MODES] =
        [Vec::new(), Vec::new(), Vec::new()];
    let mut num_written = 0_usize;

    for md in mode_list {
        if num_written >= MAX_MODES {
            continue;
        }
        num_written += 1;
        let Ok(n_pg_usize) = usize::try_from(md.n_pg) else {
            return invalid_n_pg(md.n_pg);
        };
        if n_pg_usize < 1 {
            return invalid_n_pg(md.n_pg);
        }
        if n_pg_usize > MAX_MODES {
            continue;
        }
        let idx = n_pg_usize - 1;
        periods[idx] = 1.0 / md.freq_re;
        npts[idx] = md.x.len();
        v_modes[idx] = md.xi_r.iter().map(|&(xr, _)| xr).collect();
        write_eigfunc(run_dir, md)?;
    }
    Ok(CollectedGyreModes {
        periods,
        npts,
        v_modes,
    })
}

fn invalid_n_pg<T>(n_pg: i32) -> Result<T, StarError> {
    // `period(md%n_pg)` with `n_pg < 1` indexes out of bounds upstream
    // (`star/test_suite/rsp_gyre/src/run_star_extras.f90:233-238`; #169).
    Err(StarError::InvalidInput(format!(
        "rsp_gyre: mode order n_pg={n_pg} < 1 would index period(n_pg) out of \
         bounds (star/test_suite/rsp_gyre/src/run_star_extras.f90:233; #169)"
    )))
}

/// Writes `eigfunc.<n_pg>.dat` in upstream `6(1X,A24)` / `6(1X,E24.16)` format
/// (`star/test_suite/rsp_gyre/src/run_star_extras.f90:244-257`).
///
/// # Errors
/// Returns [`StarError::IoError`] if writing the file fails.
pub fn write_eigfunc(
    run_dir: &Path,
    md: &GyreModeData,
) -> Result<(), StarError> {
    let header = [
        "x=r/R",
        "Real(xi_r/R)",
        "Imag(xi_r/R)",
        "Real(xi_h/R)",
        "Imag(xi_h/R)",
        "dW/dx",
    ];
    let mut out = String::new();
    for label in header {
        out.push(' ');
        let _ = write!(out, "{label:>24}");
    }
    out.push('\n');
    for k in 0..md.x.len() {
        let vals = [
            md.x[k],
            md.xi_r[k].0,
            md.xi_r[k].1,
            md.xi_h[k].0,
            md.xi_h[k].1,
            md.dw_dx[k],
        ];
        for v in vals {
            out.push(' ');
            out.push_str(&fortran_e(v, 24, 16));
        }
        out.push('\n');
    }
    let path = run_dir.join(format!("eigfunc.{}.dat", md.n_pg));
    fs::write(&path, out).map_err(|e| {
        StarError::IoError(format!(
            "rsp_gyre: failed writing '{}': {e}",
            path.display()
        ))
    })
}

fn set_mesa_constants(
    gyre: &mut GyreMesa,
    mesa_dir: &str,
) -> Result<(), GyreError> {
    for (name, value) in [
        ("G_GRAVITY", STANDARD_CGRAV),
        ("C_LIGHT", CLIGHT),
        ("A_RADIATION", CRAD),
        ("M_SUN", MSUN),
        ("R_SUN", RSUN),
        ("L_SUN", LSUN),
    ] {
        gyre.set_constant(name, value)?;
    }
    gyre.set_constant_str(
        "GYRE_DIR",
        &format!("{}/gyre/gyre", mesa_dir.trim_end()),
    )
}

fn extract_mode(md: &Mode<'_>) -> Result<GyreModeData, GyreError> {
    let freq = md.freq("HZ")?;
    let n = md.wave.n;
    let mut x = Vec::with_capacity(n);
    let mut xi_r = Vec::with_capacity(n);
    let mut xi_h = Vec::with_capacity(n);
    let mut dw_dx = Vec::with_capacity(n);
    for j in 1..=n {
        x.push(md.wave.x(j));
        let xr = md.wave.xi_r(j)?;
        let xh = md.wave.xi_h(j)?;
        xi_r.push((xr.re, xr.im));
        xi_h.push((xh.re, xh.im));
        dw_dx.push(md.wave.dw_dx(j)?);
    }
    Ok(GyreModeData {
        n_pg: md.n_pg,
        freq_re: freq.re,
        x,
        xi_r,
        xi_h,
        dw_dx,
    })
}
