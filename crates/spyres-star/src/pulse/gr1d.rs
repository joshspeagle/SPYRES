// SPDX-License-Identifier: GPL-3.0-or-later
//! `GR1D` 7-column pulsation exporter (`star/private/pulse_gr1d.f90`).

use super::saio::write_saio_data;
use crate::pulse::write::PulseWriteError;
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

#[cfg(test)]
mod tests {
    use super::*;
    use crate::controls::{StarControls, StarJobControls};

    #[test]
    fn store_point_data_env_interior_and_center_zones() {
        let mut m = StarModel::new(
            2,
            vec![1],
            StarJobControls::default(),
            StarControls::default(),
        );
        m.m = vec![2.0e33, 1.0e33];
        m.dm = vec![1.0e33, 1.0e33];
        m.r = vec![4.0e10, 2.0e10];
        m.t = vec![1.0e6, 5.0e6];
        m.rho = vec![1.0, 10.0];
        m.ye = vec![0.8, 0.5];
        m.v = vec![10.0, 20.0];
        m.omega = vec![1.0e-5, 3.0e-5];

        let row0 = store_point_data_env(&m, 0);
        assert_eq!(row0, [1.5e33, 3.0e10, 1.0e6, 1.0, 15.0, 0.8, 0.0]);

        m.override_controls_with("test", "rotation on", |c| {
            c.rotation_flag = true;
        })
        .unwrap();
        let row0_rot = store_point_data_env(&m, 0);
        assert_eq!(row0_rot[6], 2.0e-5);
        let row1_rot = store_point_data_env(&m, 1);
        assert_eq!(row1_rot, [0.5e33, 1.0e10, 5.0e6, 10.0, 10.0, 0.5, 3.0e-5]);
    }
}

