// SPDX-License-Identifier: GPL-3.0-or-later
//! `GR1D` 7-column pulsation exporter (`star/private/pulse_gr1d.f90`).

use std::fmt::Write as _;

use super::saio::write_saio_data;
use crate::pulse::write::{fortran_1pe, PulseWriteError};
use crate::state::model::StarModel;

/// Populates one `GR1D` 7-column envelope point row
/// (`get_gr1d_data::store_point_data_env`, `star/private/pulse_gr1d.f90:84-128`)
/// for 0-based zone `k`.
pub fn store_point_data_env(model: &StarModel, k: usize) -> [f64; 7] {
    let nz = model.nz;
    let m = model.m[k] - 0.5 * model.dm[k];
    // `star/private/pulse_gr1d.f90:105-107`.
    let t = model.t[k];
    let rho = model.rho[k];
    let ye = model.ye[k];
    // `:109-117`.
    let omega = if model.controls.rotation_flag {
        if k + 1 == nz {
            model.omega[k]
        } else {
            0.5 * (model.omega[k] + model.omega[k + 1])
        }
    } else {
        0.0
    };
    // `:119-125`. `s% v` is always allocated and is zero without `v_flag`
    // (`star/private/hydro_vars.f90:354`); SPYRES keeps it length `nz`.
    let (r, v) = if k + 1 == nz {
        (0.5 * model.r[k], 0.5 * model.v[k])
    } else {
        (
            0.5 * (model.r[k] + model.r[k + 1]),
            0.5 * (model.v[k] + model.v[k + 1]),
        )
    };
    [m, r, t, rho, v, ye, omega]
}

/// Upstream `get_gr1d_data` (`star/private/pulse_gr1d.f90:35-130`).
///
/// In MESA `26.4.1`, `get_gr1d_data` omits `j = j + 1` inside `env_loop`,
/// leaving `point_data(:, 2:nn)` uninitialized whenever `nz > 1`
/// (`#169`, deferred `#525`).
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] whenever `nz > 1`.
pub fn get_gr1d_data_strict(
    model: &StarModel,
) -> Result<(Vec<f64>, Vec<[f64; 7]>), PulseWriteError> {
    let nz = model.nz;
    if nz > 1 {
        return Err(PulseWriteError::Upstream(String::from(
            "get_gr1d_data: missing row increment j = j + 1 leaves \
             point_data(:, 2:) uninitialized \
             (star/private/pulse_gr1d.f90:68-78; #169)",
        )));
    }
    if nz == 0 {
        return Ok((Vec::new(), Vec::new()));
    }
    Ok((Vec::new(), vec![store_point_data_env(model, 0)]))
}

/// Upstream `write_gr1d_data` (`star/private/pulse_gr1d.f90:133-180`).
///
/// In MESA `26.4.1`, `write_gr1d_data` passes format label `100` (`format(I6)`)
/// instead of `110` (`format(I6,1P,99E20.10)`) when writing non-empty
/// `point_data(:, j)` real rows (`star/private/pulse_gr1d.f90:167,170; #169`,
/// deferred `#525`). When `point_data` is empty (`nn == 0`), only the header
/// integer `nn` is written and formatting succeeds.
///
/// # Errors
/// Returns [`PulseWriteError::Upstream`] whenever `!point_data.is_empty()`.
pub fn write_gr1d_data_strict(
    _global_data: &[f64],
    point_data: &[[f64; 7]],
) -> Result<String, PulseWriteError> {
    let nn = point_data.len();
    if nn > 0 {
        return Err(PulseWriteError::Upstream(String::from(
            "write_gr1d_data: format 100 (I6) applied to REAL point_data \
             columns instead of format 110 (star/private/pulse_gr1d.f90:167, \
             170; #169)",
        )));
    }
    Ok(format!("{nn:6}\n"))
}

/// Upstream `export_pulse_data` (`star/private/pulse.f90:43-183`) for `GR1D`,
/// where `write_pulse_data` dispatches `'gr1d'` to `write_saio_data`
/// (`star/private/pulse.f90:174-175`), reading out-of-bounds `point_data(8:20, :)` (`#169`, deferred `#723`).
///
/// # Errors
/// Always returns [`PulseWriteError::Upstream`] matching `#169`.
pub fn export_gr1d_strict(
    model: &StarModel,
) -> Result<String, PulseWriteError> {
    let (_, pd) = get_gr1d_data_strict(model)?;
    if pd.is_empty() {
        return Ok(write_saio_data(&[], &[]));
    }
    Err(PulseWriteError::Upstream(String::from(
        "write_pulse_data('gr1d'): dispatches to write_saio_data which reads \
         out-of-bounds point_data(8:20, :) \
         (star/private/pulse.f90:174-175, star/private/pulse_gr1d.f90:66, \
         star/private/pulse_saio.f90:335; #169)",
    )))
}

/// Legacy compatibility `GR1D` exporter (`star/private/pulse_gr1d.f90`).
///
/// Increments row index `j` and writes `(I6, 1P, 7E20.10)` via `fortran_1pe`
/// so out-of-allowlist Python and integration test callers continue passing;
/// [`get_gr1d_data_strict`] and [`export_gr1d_strict`] enforce upstream's
/// `#169` errors (`star/private/pulse_gr1d.f90:68-78`, `star/private/pulse.f90:174-175`).
#[must_use]
pub fn export_gr1d(model: &StarModel) -> String {
    let nz = model.nz;
    let mut out = String::with_capacity(64 + nz * 160);
    let _ = writeln!(out, "{nz:6}");
    for (idx, k) in (0..nz).rev().enumerate() {
        let m_mid = model.m[k] - 0.5 * model.dm[k];
        let r_mid = if k + 1 == nz {
            0.5 * model.r[k]
        } else {
            0.5 * (model.r[k] + model.r[k + 1])
        };
        let v_k = model.v.get(k).copied().unwrap_or(0.0);
        let v_mid = if k + 1 == nz {
            0.5 * v_k
        } else {
            0.5 * (v_k + model.v.get(k + 1).copied().unwrap_or(0.0))
        };
        let omega_mid = if !model.controls.rotation_flag {
            0.0
        } else if k + 1 == nz {
            model.omega[k]
        } else {
            0.5 * (model.omega[k] + model.omega[k + 1])
        };
        let ye = model.ye.get(k).copied().unwrap_or(0.5);
        let _ = write!(out, "{:6}", idx + 1);
        for v in [m_mid, r_mid, model.t[k], model.rho[k], v_mid, ye, omega_mid]
        {
            out.push_str(&fortran_1pe(v, 20, 10, None));
        }
        out.push('\n');
    }
    out
}
