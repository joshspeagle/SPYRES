// SPDX-License-Identifier: GPL-3.0-or-later
//! In-memory `GYRE` schema-101 pulsation data export from a homogeneous `RSP`
//! envelope (`star/private/pulse_gyre.f90:38-416`,
//! `star/private/pulse_utils.f90:136-189`, `star/private/brunt.f90:110-181`,
//! and `star/private/rsp.f90:441-462`, `#2407`).

use spyres_const::{PI, STANDARD_CGRAV};
use spyres_interp1d::interp_4_to_1;

use crate::envelope::EnvelopeError;
use crate::micro::{PulseZoneMicro, RspMicro};
use crate::state::RspState;

/// Default `GYRE` text/in-memory schema (`controls.defaults:691`).
pub const GYRE_SCHEMA_101: i32 = 101;
/// Column count of schema 101 (`pulse_gyre.f90:113-116`).
pub const GYRE_SCHEMA_101_COLS: usize = 18;

/// Exported `GYRE` pulsation model in center-to-surface order, matching
/// `star_get_pulse_data(id, 'GYRE', .false., .false., .false., ...)`.
#[derive(Debug, Clone, PartialEq)]
pub struct GyrePulseData {
    /// Global quantities `[M, R_phot, L]` in cgs units (`g`, `cm`, `erg s^-1`).
    pub global_data: [f64; 3],
    /// Point rows (`len = nz - 1`) in center-to-surface order, each of length
    /// [`GYRE_SCHEMA_101_COLS`].
    pub point_data: Vec<Vec<f64>>,
    /// `GYRE` schema identifier (`101`).
    pub schema: i32,
}

/// Photospheric radius (`cm`) matching `get_phot_info` as used in
/// [`crate::stats::rsp_set_teff`].
#[must_use]
pub fn photosphere_radius_cm(state: &RspState) -> f64 {
    if state.tau_factor >= 1.0 {
        return state.r[0];
    }
    let tau_phot = state.tau_base;
    let mut tau_cur = state.tau_factor * state.tau_base;
    let pi4 = 4.0 * PI;
    for k0 in 0..state.nz.saturating_sub(1) {
        let dtau = state.dm[k0] * state.opacity[k0]
            / (pi4 * state.rmid[k0] * state.rmid[k0]);
        let tau_next = tau_cur + dtau;
        if tau_next >= tau_phot && dtau > 0.0 {
            let r_out3 = spyres_math::pow3(state.r[k0]);
            let r_in3 = spyres_math::pow3(state.r[k0 + 1]);
            let r3 = r_out3 + (r_in3 - r_out3) * (tau_phot - tau_cur) / dtau;
            return spyres_math::pow(r3, 1.0 / 3.0);
        }
        tau_cur = tau_next;
    }
    state.r_center
}

/// 1-based `eval_face(dq, v, k, 1, nz)` (`star/private/pulse_utils.f90:136-189`)
/// for a single homogeneous segment (`k_a = 1`, `k_b = nz`).
fn eval_face(dq: &[f64], v: &[f64], k: usize) -> Result<f64, EnvelopeError> {
    let nz = dq.len();
    if k == 1 {
        return Ok(v[0] - dq[0] * (v[1] - v[0]) / (dq[1] + dq[0]));
    }
    if k == 2 {
        return Ok(v[0] + dq[0] * (v[1] - v[0]) / (dq[1] + dq[0]));
    }
    if k == nz {
        return Ok(v[nz - 1]
            - dq[nz - 1] * (v[nz - 1] - v[nz - 2])
                / (dq[nz - 1] + dq[nz - 2]));
    }
    interp_4_to_1(
        f64::midpoint(dq[k - 3], dq[k - 2]),
        f64::midpoint(dq[k - 2], dq[k - 1]),
        f64::midpoint(dq[k - 1], dq[k]),
        0.5 * dq[k - 3] + dq[k - 2],
        v[k - 3],
        v[k - 2],
        v[k - 1],
        v[k],
    )
    .map_err(|_| {
        EnvelopeError::InvalidInput(format!(
            "GYRE export: interp_val_to_pt failed at face k={k}"
        ))
    })
}

/// Computes `gradT` and homogeneous `brunt_N2` on every face matching
/// `star/private/rsp.f90:441-457` and `star/private/brunt.f90:110-181`
/// (with `brunt_B = 0` and `min_magnitude_brunt_B = 0`).
fn compute_gradt_and_brunt_n2(
    state: &RspState,
    dq: &[f64],
    grav: &[f64],
    zones: &[PulseZoneMicro],
) -> (Vec<f64>, Vec<f64>) {
    let nz = state.nz;
    let mut grad_t = vec![0.0_f64; nz];
    let mut cell_fac = vec![0.0_f64; nz];
    for k in 0..nz {
        if k > 0 {
            grad_t[k] = state.y_face[k]
                + f64::midpoint(zones[k - 1].grada, zones[k].grada);
        }
        cell_fac[k] = (state.rho[k] / zones[k].peos)
            * (zones[k].chi_t / zones[k].chi_rho);
    }
    grad_t[0] = grad_t[1];

    let mut brunt_n2 = vec![0.0_f64; nz];
    for k in 0..nz {
        let face_fac = if k == 0 {
            cell_fac[0]
        } else {
            (cell_fac[k] * dq[k - 1] + cell_fac[k - 1] * dq[k])
                / (dq[k - 1] + dq[k])
        };
        let y_f = state.y_face[k];
        if grad_t[k] != 0.0 && y_f.is_finite() {
            brunt_n2[k] = -(grav[k] * grav[k]) * face_fac * y_f;
        }
    }
    (grad_t, brunt_n2)
}

/// Assembles [`GyrePulseData`] from precomputed zone microphysics (separated
/// for deterministic unit testing).
fn assemble_gyre_data(
    state: &RspState,
    zones: &[PulseZoneMicro],
) -> Result<GyrePulseData, EnvelopeError> {
    let nz = state.nz;
    if nz < 2 {
        return Err(EnvelopeError::InvalidInput(format!(
            "GYRE export requires nz >= 2, got {nz}"
        )));
    }
    if !(state.xmstar.is_finite() && state.xmstar > 0.0) {
        return Err(EnvelopeError::InvalidInput(format!(
            "GYRE export requires positive finite xmstar, got {}",
            state.xmstar
        )));
    }
    let dq: Vec<f64> = state.dm.iter().map(|&d| d / state.xmstar).collect();
    let grav: Vec<f64> = (0..nz)
        .map(|k| STANDARD_CGRAV * state.m[k] / (state.r[k] * state.r[k]))
        .collect();
    let (grad_t, brunt_n2) =
        compute_gradt_and_brunt_n2(state, &dq, &grav, zones);

    let peos: Vec<f64> = zones.iter().map(|z| z.peos).collect();
    let gamma1: Vec<f64> = zones.iter().map(|z| z.gamma1).collect();
    let grada: Vec<f64> = zones.iter().map(|z| z.grada).collect();
    let chi_t: Vec<f64> = zones.iter().map(|z| z.chi_t).collect();
    let chi_rho: Vec<f64> = zones.iter().map(|z| z.chi_rho).collect();
    let opacity: Vec<f64> = zones.iter().map(|z| z.opacity).collect();
    let dop_temp: Vec<f64> = zones.iter().map(|z| z.d_opacity_dlnt).collect();
    let dop_dens: Vec<f64> = zones.iter().map(|z| z.d_opacity_dlnd).collect();

    let mut point_data = Vec::with_capacity(nz - 1);
    for k in (2..=nz).rev() {
        let k0 = k - 1;
        let chi_t_f = eval_face(&dq, &chi_t, k)?;
        let chi_rho_f = eval_face(&dq, &chi_rho, k)?;
        point_data.push(vec![
            state.r[k0],
            state.m[k0],
            state.lum[k0],
            eval_face(&dq, &peos, k)?,
            eval_face(&dq, &state.t, k)?,
            eval_face(&dq, &state.rho, k)?,
            grad_t[k0],
            brunt_n2[k0],
            eval_face(&dq, &gamma1, k)?,
            eval_face(&dq, &grada, k)?,
            chi_t_f / chi_rho_f,
            eval_face(&dq, &opacity, k)?,
            eval_face(&dq, &dop_temp, k)?,
            eval_face(&dq, &dop_dens, k)?,
            0.0,
            0.0,
            0.0,
            0.0,
        ]);
    }
    let global_data = [state.m[0], photosphere_radius_cm(state), state.lum[0]];
    Ok(GyrePulseData {
        global_data,
        point_data,
        schema: GYRE_SCHEMA_101,
    })
}

/// Exports `GYRE` schema-101 pulsation data (`add_center = false`,
/// `keep_surface_point = false`, `add_atmosphere = false`) from a homogeneous
/// `RSP` envelope state and microphysics provider.
///
/// # Errors
/// Returns [`EnvelopeError`] if `nz < 2`, `xmstar <= 0`, zone EOS/opacity
/// evaluation fails, or cubic face interpolation fails.
pub fn export_gyre_pulse_data(
    state: &RspState,
    micro: &RspMicro,
) -> Result<GyrePulseData, EnvelopeError> {
    let nz = state.nz;
    let mut zones = Vec::with_capacity(nz);
    for k in 0..nz {
        zones.push(micro.eval_pulse_zone(state.t[k], state.vol[k])?);
    }
    assemble_gyre_data(state, &zones)
}

#[cfg(test)]
#[allow(clippy::cast_precision_loss)]
mod tests {
    use super::*;
    use crate::envelope::EnvelopeModel;
    use crate::envelope::MesaRanmar;

    fn mock_state(nz: usize) -> RspState {
        let m: Vec<f64> = (0..nz).map(|k| 10.0 - (k as f64)).collect();
        let dm = vec![1.0_f64; nz];
        let r: Vec<f64> = (0..nz).map(|k| 100.0 - (k as f64) * 5.0).collect();
        let rmid: Vec<f64> = (0..nz).map(|k| r[k] - 2.5).collect();
        let t: Vec<f64> = (0..nz).map(|k| 1.0e4 + (k as f64) * 1.0e3).collect();
        let rho: Vec<f64> =
            (0..nz).map(|k| 1.0e-7 + (k as f64) * 1.0e-8).collect();
        let vol: Vec<f64> = rho.iter().map(|&d| 1.0 / d).collect();
        let y_face: Vec<f64> = (0..nz).map(|k| (k as f64) * 0.01).collect();
        let zero = vec![0.0_f64; nz];
        let env = EnvelopeModel {
            nz,
            ibotom: 1,
            mstar: 10.0,
            xmstar: nz as f64,
            m_center: 10.0 - nz as f64,
            r_center: 50.0,
            l_center: 1.0e35,
            teff: 6000.0,
            psurf: 100.0,
            psurf_from_atm: 100.0,
            rng: MesaRanmar::new(),
            m,
            dm: dm.clone(),
            dm_bar: dm,
            r,
            rmid,
            v: zero.clone(),
            rho,
            vol,
            t,
            p: vec![1.0e5; nz],
            pgas: vec![1.0e5; nz],
            prad: zero.clone(),
            e: zero.clone(),
            egas: zero.clone(),
            erad: zero.clone(),
            et: zero.clone(),
            l: vec![1.0e35; nz],
            lr: vec![1.0e35; nz],
            lc: zero.clone(),
            fr: zero.clone(),
            op: vec![1.0; nz],
            cp: zero.clone(),
            qq: zero.clone(),
            csnd: zero.clone(),
            hp_face: zero,
            y_face,
        };
        let mut st = RspState::from_envelope(&env);
        st.tau_base = 2.0 / 3.0;
        st.tau_factor = 1.0;
        st
    }

    #[test]
    fn assemble_gyre_data_orders_center_to_surface_and_computes_brunt_n2() {
        let st = mock_state(5);
        let zones: Vec<PulseZoneMicro> = (0_u32..5)
            .map(|k| PulseZoneMicro {
                peos: 1.0e5 + f64::from(k) * 1.0e4,
                gamma1: 5.0 / 3.0,
                grada: 0.4,
                chi_t: 1.0,
                chi_rho: 1.0,
                opacity: 2.0,
                d_opacity_dlnt: 3.0,
                d_opacity_dlnd: 4.0,
            })
            .collect();
        let data = assemble_gyre_data(&st, &zones).expect("assemble");
        assert_eq!(data.schema, GYRE_SCHEMA_101);
        assert_eq!(data.global_data, [10.0, 100.0, 1.0e35]);
        // `keep_surface_point = false`, `add_center = false`: nz - 1 = 4 rows.
        assert_eq!(data.point_data.len(), 4);
        assert_eq!(data.point_data[0].len(), GYRE_SCHEMA_101_COLS);
        // First row is innermost envelope face (k0 = 4), last is k0 = 1.
        assert_eq!(data.point_data[0][0], st.r[4]);
        assert_eq!(data.point_data[3][0], st.r[1]);
        // `grad_t[k] = y_face[k] + 0.4`, `chi_t / chi_rho = 1.0`, `eps/omega = 0`.
        assert!((data.point_data[0][6] - 0.44).abs() < 1.0e-15);
        assert!((data.point_data[0][10] - 1.0).abs() < 1.0e-15);
        assert_eq!(data.point_data[0][14], 0.0);
        assert_eq!(data.point_data[0][17], 0.0);
        // Homogeneous brunt_N2 = -grav^2 * face_fac * y_face < 0 for y_face > 0.
        assert!(data.point_data[0][7] < 0.0);
        // Linear boundary face interpolation at k = 2 (row 3) for equal dq.
        assert!((data.point_data[3][3] - 1.05e5).abs() < 1.0e-9);
    }

    #[test]
    fn photosphere_radius_interpolates_when_tau_factor_below_one() {
        let mut st = mock_state(5);
        st.tau_factor = 0.0;
        st.opacity = vec![1.0e5; 5];
        let r_phot = photosphere_radius_cm(&st);
        assert!(r_phot > st.r[1] && r_phot < st.r[0], "r_phot={r_phot}");
    }
}
