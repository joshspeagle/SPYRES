// SPDX-License-Identifier: GPL-3.0-or-later
//! Inline unit tests for [`RspLcOut`] and [`calc_lc`]
//! (`star/private/rsp_step.f90:2218-2318`).

use super::*;
use crate::controls::{StarControls, StarJobControls};
use crate::rsp::config::RspConfig;

fn build_lc_unit_fixture(
    alfa: f64,
    w_val: f64,
) -> (StarModel, RspDerivedConsts, RspHydWork) {
    let nz = 6;
    let ctrl = StarControls {
        rsp: RspConfig {
            nz,
            alfa,
            alfac: 1.0,
            alfas: 1.0,
            efl0: 1.0e2,
            nz_div_ibotom: 3.0,
            ..RspConfig::default()
        },
        ..StarControls::default()
    };
    let mut model =
        StarModel::new(nz, Vec::new(), StarJobControls::default(), ctrl);
    let dc = RspDerivedConsts::from_config(&model.controls.rsp, nz);
    for k0 in 0..nz {
        model.r[k0] = 5.0e11 - 4.0e10 * (k0 as f64);
        model.aux.rsp.vol_rsp[k0] = 1.37e5 * (1.37 + 0.37 * (k0 as f64));
        model.t[k0] = 6.5e3 * (2.13 + 1.13 * (k0 as f64));
        model.aux.rsp.et_rsp[k0] = w_val * w_val;
        model.aux.rsp.pii_rsp[k0] = 1.25e7 * (1.0 + 0.1 * (k0 as f64));
    }
    let mut wk = RspHydWork::from_model(&model);
    for i in 1..=nz {
        wk.dpii_dvol_00[i] = -3.7e2 * (i as f64);
        wk.dpii_dvol_out[i] = 2.9e2 * (i as f64);
    }
    (model, dc, wk)
}

#[test]
fn test_calc_lc_dvol_partials_and_boundary_guards() {
    let (mut model, dc, wk) = build_lc_unit_fixture(1.5, 2.5e5);
    assert_eq!(dc.ibotom, 2);

    // Faces i = 0, i <= IBOTOM, and surface i = NZN zero all outputs including dLc_dVol_*.
    for i in [0_usize, 1, 2, 6] {
        let out = calc_lc(&mut model, &dc, &wk, i);
        assert_eq!(out.lc_00, 0.0);
        assert_eq!(out.dlc_dvol_00, 0.0);
        assert_eq!(out.dlc_dvol_out, 0.0);
    }

    // Active interior face i = 3 (`k0 = 3`, `ko = 2`) and top edge i = 5 (`dlc_dw_out == 0`).
    let out3 = calc_lc(&mut model, &dc, &wk, 3);
    let k0 = 3;
    let ko = 2;
    let (v0, vo) = (model.aux.rsp.vol_rsp[k0], model.aux.rsp.vol_rsp[ko]);
    let (t0, to) = (model.t[k0], model.t[ko]);
    let r_k = model.r[k0];
    let pii = model.aux.rsp.pii_rsp[k0];
    let pom3 = 0.5 * (wk.w[k0] + wk.w[ko]);
    let pom0 =
        dc.p4 * r_k * r_k * (dc.alfac / dc.alfas) * 0.5 * (t0 / v0 + to / vo);
    let pom = pom0 * pom3;
    let pom2 = dc.p4 * r_k * r_k * pii * pom3 * 0.5 * (dc.alfac / dc.alfas);
    assert_eq!(
        out3.dlc_dvol_00.to_bits(),
        (pom * wk.dpii_dvol_00[3] - pom2 * t0 / (v0 * v0)).to_bits()
    );
    assert_eq!(
        out3.dlc_dvol_out.to_bits(),
        (pom * wk.dpii_dvol_out[3] - pom2 * to / (vo * vo)).to_bits()
    );

    let out5 = calc_lc(&mut model, &dc, &wk, 5);
    assert_ne!(out5.dlc_dvol_00, 0.0);
    assert_ne!(out5.dlc_dvol_out, 0.0);
    assert_ne!(out5.dlc_dw_00, 0.0);
    assert_eq!(out5.dlc_dw_out, 0.0);

    // ALFA == 0 and w < EFL0 * 1e-8 guards zero all outputs.
    let (mut model_z, dc_z, wk_z) = build_lc_unit_fixture(0.0, 2.5e5);
    assert_eq!(calc_lc(&mut model_z, &dc_z, &wk_z, 3).dlc_dvol_00, 0.0);

    let (mut model_lw, dc_lw, wk_lw) = build_lc_unit_fixture(1.5, 5.0e-7);
    let out_lw = calc_lc(&mut model_lw, &dc_lw, &wk_lw, 3);
    assert_eq!(out_lw.dlc_dvol_00, 0.0);
    assert_eq!(out_lw.dlc_dvol_out, 0.0);
}
