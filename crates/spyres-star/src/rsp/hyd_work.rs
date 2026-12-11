// SPDX-License-Identifier: GPL-3.0-or-later
//! Analytical partial-derivative workspace [`RspHydWork`] and boundary-zeroing
//! helper for the nonlinear `RSP` `HYD` solver (`star/private/rsp_def.f90:118-137`,
//! `star/private/rsp_step.f90:2063-2134`).

use crate::controls::StarError;
use crate::rsp::def::RspDerivedConsts;
use crate::state::model::StarModel;

/// Workspace holding turbulent speed `w` (`k0 = 0..nzn`) and 1-based Smolec
/// (`i = 1..=nzn`) partial derivatives for `HYD` (`star/private/rsp_def.f90:118-137`).
#[derive(Debug, Clone)]
pub struct RspHydWork {
    /// Envelope zone count `NZN`.
    pub nzn: usize,
    /// Turbulent speed $w_k = \sqrt{e_{t,k}}$ (`k0 = 0..nzn`, $\mathrm{cm\,s^{-1}}$).
    pub w: Vec<f64>,
    /// Radial derivative $\partial V_k / \partial r_{\mathrm{in}}$ (`i = 1..=nzn`).
    pub dvol_dr_in: Vec<f64>,
    /// Radial derivative $\partial V_k / \partial r_{00}$ (`i = 1..=nzn`).
    pub dvol_dr_00: Vec<f64>,
    /// Gas pressure derivative $\partial P_{\mathrm{gas}} / \partial V$ (`i = 1..=nzn`).
    pub d_pg_dvol: Vec<f64>,
    /// Gas pressure derivative $\partial P_{\mathrm{gas}} / \partial T$ (`i = 1..=nzn`).
    pub d_pg_dt: Vec<f64>,
    /// Gas pressure radial derivative $\partial P_{\mathrm{gas}} / \partial r_{00}$ (`i = 1..=nzn`).
    pub d_pg_dr_00: Vec<f64>,
    /// Gas pressure radial derivative $\partial P_{\mathrm{gas}} / \partial r_{\mathrm{in}}$ (`i = 1..=nzn`).
    pub d_pg_dr_in: Vec<f64>,
    /// Partial of the specific gas energy $e_{\mathrm{gas}}$ with respect to $V$ (`i = 1..=nzn`).
    pub d_egas_dvol: Vec<f64>,
    /// Partial of the specific gas energy $e_{\mathrm{gas}}$ with respect to $T$ (`i = 1..=nzn`).
    pub d_egas_dt: Vec<f64>,
    /// Partial of the specific gas energy $e_{\mathrm{gas}}$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub d_egas_dr_00: Vec<f64>,
    /// Partial of the specific gas energy $e_{\mathrm{gas}}$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub d_egas_dr_in: Vec<f64>,
    /// Partial of the specific heat $c_P$ with respect to $V$ (`i = 1..=nzn`).
    pub dcp_dvol: Vec<f64>,
    /// Partial of the specific heat $c_P$ with respect to $T$ (`i = 1..=nzn`).
    pub dcp_dt: Vec<f64>,
    /// Partial of the specific heat $c_P$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dcp_dr_00: Vec<f64>,
    /// Partial of the specific heat $c_P$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dcp_dr_in: Vec<f64>,
    /// Partial of the thermal expansion coefficient $Q$ with respect to $V$ (`i = 1..=nzn`).
    pub dqq_dvol: Vec<f64>,
    /// Partial of the thermal expansion coefficient $Q$ with respect to $T$ (`i = 1..=nzn`).
    pub dqq_dt: Vec<f64>,
    /// Partial of the thermal expansion coefficient $Q$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dqq_dr_00: Vec<f64>,
    /// Partial of the thermal expansion coefficient $Q$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dqq_dr_in: Vec<f64>,
    /// Partial of the Rosseland opacity $\kappa$ with respect to $V$ (`i = 1..=nzn`).
    pub dk_dvol: Vec<f64>,
    /// Partial of the Rosseland opacity $\kappa$ with respect to $T$ (`i = 1..=nzn`).
    pub dk_dt: Vec<f64>,
    /// Partial of the Rosseland opacity $\kappa$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dk_dr_00: Vec<f64>,
    /// Partial of the Rosseland opacity $\kappa$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dk_dr_in: Vec<f64>,
    /// Radiation pressure derivative $\partial P_{\mathrm{rad}} / \partial e_r$ (`i = 1..=nzn`).
    pub d_pr_der: Vec<f64>,
    /// Radiation pressure derivative $\partial P_{\mathrm{rad}} / \partial V$ (`i = 1..=nzn`).
    pub d_pr_dvol: Vec<f64>,
    /// Radiation pressure radial derivative $\partial P_{\mathrm{rad}} / \partial r_{00}$ (`i = 1..=nzn`).
    pub d_pr_dr_00: Vec<f64>,
    /// Radiation pressure radial derivative $\partial P_{\mathrm{rad}} / \partial r_{\mathrm{in}}$ (`i = 1..=nzn`).
    pub d_pr_dr_in: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial V_{00}$ (`i = 1..=nzn`).
    pub dhp_dvol_00: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial V_{\mathrm{out}}$ (`i = 1..=nzn`).
    pub dhp_dvol_out: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial r_{\mathrm{in}}$ (`i = 1..=nzn`).
    pub dhp_dr_in: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial r_{00}$ (`i = 1..=nzn`).
    pub dhp_dr_00: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial r_{\mathrm{out}}$ (`i = 1..=nzn`).
    pub dhp_dr_out: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial T_{00}$ (`i = 1..=nzn`).
    pub dhp_dt_00: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial T_{\mathrm{out}}$ (`i = 1..=nzn`).
    pub dhp_dt_out: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial e_{r,00}$ (`i = 1..=nzn`).
    pub dhp_der_00: Vec<f64>,
    /// Face pressure scale height derivative $\partial H_p / \partial e_{r,\mathrm{out}}$ (`i = 1..=nzn`).
    pub dhp_der_out: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dy_dr_00: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dy_dr_in: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $r$ at the `out` neighbour (`i = 1..=nzn`).
    pub dy_dr_out: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $V$ at the `00` neighbour (`i = 1..=nzn`).
    pub dy_dvol_00: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $V$ at the `out` neighbour (`i = 1..=nzn`).
    pub dy_dvol_out: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $T$ at the `00` neighbour (`i = 1..=nzn`).
    pub dy_dt_00: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $T$ at the `out` neighbour (`i = 1..=nzn`).
    pub dy_dt_out: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $e_r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dy_der_00: Vec<f64>,
    /// Partial of the face superadiabatic product $Y$ with respect to $e_r$ at the `out` neighbour (`i = 1..=nzn`).
    pub dy_der_out: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial r_{00}$ (`i = 1..=nzn`).
    pub dpii_dr_00: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial r_{\mathrm{in}}$ (`i = 1..=nzn`).
    pub dpii_dr_in: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial r_{\mathrm{out}}$ (`i = 1..=nzn`).
    pub dpii_dr_out: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial V_{00}$ (`i = 1..=nzn`).
    pub dpii_dvol_00: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial V_{\mathrm{out}}$ (`i = 1..=nzn`).
    pub dpii_dvol_out: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial T_{00}$ (`i = 1..=nzn`).
    pub dpii_dt_00: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial T_{\mathrm{out}}$ (`i = 1..=nzn`).
    pub dpii_dt_out: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial e_{r,00}$ (`i = 1..=nzn`).
    pub dpii_der_00: Vec<f64>,
    /// Turbulent flux source $\Pi$ derivative $\partial \Pi / \partial e_{r,\mathrm{out}}$ (`i = 1..=nzn`).
    pub dpii_der_out: Vec<f64>,
    /// Partial of the artificial-viscosity pressure $P_{\mathrm{vsc}}$ with respect to $V$ (`i = 1..=nzn`).
    pub d_pvsc_dvol: Vec<f64>,
    /// Partial of the artificial-viscosity pressure $P_{\mathrm{vsc}}$ with respect to $T$ (`i = 1..=nzn`).
    pub d_pvsc_dt: Vec<f64>,
    /// Partial of the artificial-viscosity pressure $P_{\mathrm{vsc}}$ with respect to $e_r$ (`i = 1..=nzn`).
    pub d_pvsc_der: Vec<f64>,
    /// Partial of the artificial-viscosity pressure $P_{\mathrm{vsc}}$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub d_pvsc_dr_in: Vec<f64>,
    /// Partial of the artificial-viscosity pressure $P_{\mathrm{vsc}}$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub d_pvsc_dr_00: Vec<f64>,
    /// Partial of the turbulent pressure $P_{\mathrm{trb}}$ with respect to $V$ at the `00` neighbour (`i = 1..=nzn`).
    pub dptrb_dvol_00: Vec<f64>,
    /// Partial of the turbulent pressure $P_{\mathrm{trb}}$ with respect to $w$ at the `00` neighbour (`i = 1..=nzn`).
    pub dptrb_dw_00: Vec<f64>,
    /// Partial of the turbulent pressure $P_{\mathrm{trb}}$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dptrb_dr_00: Vec<f64>,
    /// Partial of the turbulent pressure $P_{\mathrm{trb}}$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dptrb_dr_in: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $V$ at the `out` neighbour (`i = 1..=nzn`).
    pub dchi_dvol_out: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $V$ at the `00` neighbour (`i = 1..=nzn`).
    pub dchi_dvol_00: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $V$ at the `in` neighbour (`i = 1..=nzn`).
    pub dchi_dvol_in: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $T$ at the `out` neighbour (`i = 1..=nzn`).
    pub dchi_dt_out: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $T$ at the `00` neighbour (`i = 1..=nzn`).
    pub dchi_dt_00: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $T$ at the `in` neighbour (`i = 1..=nzn`).
    pub dchi_dt_in: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $e_r$ at the `out` neighbour (`i = 1..=nzn`).
    pub dchi_der_out: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $e_r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dchi_der_00: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $e_r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dchi_der_in: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $w$ at the `00` neighbour (`i = 1..=nzn`).
    pub dchi_dw_00: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $r$ at the `out` neighbour (`i = 1..=nzn`).
    pub dchi_dr_out: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dchi_dr_00: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dchi_dr_in: Vec<f64>,
    /// Partial of the eddy viscosity $\chi$ with respect to $r$ at the `in2` neighbour (`i = 1..=nzn`).
    pub dchi_dr_in2: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $V$ at the `out` neighbour (`i = 1..=nzn`).
    pub deq_dvol_out: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $V$ at the `00` neighbour (`i = 1..=nzn`).
    pub deq_dvol_00: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $V$ at the `in` neighbour (`i = 1..=nzn`).
    pub deq_dvol_in: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $r$ at the `out` neighbour (`i = 1..=nzn`).
    pub deq_dr_out: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub deq_dr_00: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub deq_dr_in: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $r$ at the `in2` neighbour (`i = 1..=nzn`).
    pub deq_dr_in2: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $T$ at the `out` neighbour (`i = 1..=nzn`).
    pub deq_dt_out: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $T$ at the `00` neighbour (`i = 1..=nzn`).
    pub deq_dt_00: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $T$ at the `in` neighbour (`i = 1..=nzn`).
    pub deq_dt_in: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $e_r$ at the `out` neighbour (`i = 1..=nzn`).
    pub deq_der_out: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $e_r$ at the `00` neighbour (`i = 1..=nzn`).
    pub deq_der_00: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $e_r$ at the `in` neighbour (`i = 1..=nzn`).
    pub deq_der_in: Vec<f64>,
    /// Partial of the shear dissipation $E_q$ with respect to $w$ at the `00` neighbour (`i = 1..=nzn`).
    pub deq_dw_00: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dc_dr_00: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $r$ at the `out` neighbour (`i = 1..=nzn`).
    pub dc_dr_out: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dc_dr_in: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $r$ at the `in2` neighbour (`i = 1..=nzn`).
    pub dc_dr_in2: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $V$ at the `00` neighbour (`i = 1..=nzn`).
    pub dc_dvol_00: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $V$ at the `out` neighbour (`i = 1..=nzn`).
    pub dc_dvol_out: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $V$ at the `in` neighbour (`i = 1..=nzn`).
    pub dc_dvol_in: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $T$ at the `00` neighbour (`i = 1..=nzn`).
    pub dc_dt_00: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $T$ at the `out` neighbour (`i = 1..=nzn`).
    pub dc_dt_out: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $T$ at the `in` neighbour (`i = 1..=nzn`).
    pub dc_dt_in: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $e_r$ at the `00` neighbour (`i = 1..=nzn`).
    pub dc_der_00: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $e_r$ at the `out` neighbour (`i = 1..=nzn`).
    pub dc_der_out: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $e_r$ at the `in` neighbour (`i = 1..=nzn`).
    pub dc_der_in: Vec<f64>,
    /// Partial of the turbulent coupling `COUPL` with respect to $w$ at the `00` neighbour (`i = 1..=nzn`).
    pub dc_dw_00: Vec<f64>,
}

impl RspHydWork {
    /// Allocates [`RspHydWork`] for `model.nz` zones and extracts $w_k = \sqrt{e_{t,k}}$.
    #[must_use]
    pub fn from_model(model: &StarModel) -> Self {
        let nzn = model.nz;
        let sz = nzn + 2;
        let w = (0..nzn).map(|k| model.aux.rsp.et_rsp[k].sqrt()).collect();
        Self {
            nzn,
            w,
            dvol_dr_in: vec![0.0; sz],
            dvol_dr_00: vec![0.0; sz],
            d_pg_dvol: vec![0.0; sz],
            d_pg_dt: vec![0.0; sz],
            d_pg_dr_00: vec![0.0; sz],
            d_pg_dr_in: vec![0.0; sz],
            d_egas_dvol: vec![0.0; sz],
            d_egas_dt: vec![0.0; sz],
            d_egas_dr_00: vec![0.0; sz],
            d_egas_dr_in: vec![0.0; sz],
            dcp_dvol: vec![0.0; sz],
            dcp_dt: vec![0.0; sz],
            dcp_dr_00: vec![0.0; sz],
            dcp_dr_in: vec![0.0; sz],
            dqq_dvol: vec![0.0; sz],
            dqq_dt: vec![0.0; sz],
            dqq_dr_00: vec![0.0; sz],
            dqq_dr_in: vec![0.0; sz],
            dk_dvol: vec![0.0; sz],
            dk_dt: vec![0.0; sz],
            dk_dr_00: vec![0.0; sz],
            dk_dr_in: vec![0.0; sz],
            d_pr_der: vec![0.0; sz],
            d_pr_dvol: vec![0.0; sz],
            d_pr_dr_00: vec![0.0; sz],
            d_pr_dr_in: vec![0.0; sz],
            dhp_dvol_00: vec![0.0; sz],
            dhp_dvol_out: vec![0.0; sz],
            dhp_dr_in: vec![0.0; sz],
            dhp_dr_00: vec![0.0; sz],
            dhp_dr_out: vec![0.0; sz],
            dhp_dt_00: vec![0.0; sz],
            dhp_dt_out: vec![0.0; sz],
            dhp_der_00: vec![0.0; sz],
            dhp_der_out: vec![0.0; sz],
            dy_dr_00: vec![0.0; sz],
            dy_dr_in: vec![0.0; sz],
            dy_dr_out: vec![0.0; sz],
            dy_dvol_00: vec![0.0; sz],
            dy_dvol_out: vec![0.0; sz],
            dy_dt_00: vec![0.0; sz],
            dy_dt_out: vec![0.0; sz],
            dy_der_00: vec![0.0; sz],
            dy_der_out: vec![0.0; sz],
            dpii_dr_00: vec![0.0; sz],
            dpii_dr_in: vec![0.0; sz],
            dpii_dr_out: vec![0.0; sz],
            dpii_dvol_00: vec![0.0; sz],
            dpii_dvol_out: vec![0.0; sz],
            dpii_dt_00: vec![0.0; sz],
            dpii_dt_out: vec![0.0; sz],
            dpii_der_00: vec![0.0; sz],
            dpii_der_out: vec![0.0; sz],
            d_pvsc_dvol: vec![0.0; sz],
            d_pvsc_dt: vec![0.0; sz],
            d_pvsc_der: vec![0.0; sz],
            d_pvsc_dr_in: vec![0.0; sz],
            d_pvsc_dr_00: vec![0.0; sz],
            dptrb_dvol_00: vec![0.0; sz],
            dptrb_dw_00: vec![0.0; sz],
            dptrb_dr_00: vec![0.0; sz],
            dptrb_dr_in: vec![0.0; sz],
            dchi_dvol_out: vec![0.0; sz],
            dchi_dvol_00: vec![0.0; sz],
            dchi_dvol_in: vec![0.0; sz],
            dchi_dt_out: vec![0.0; sz],
            dchi_dt_00: vec![0.0; sz],
            dchi_dt_in: vec![0.0; sz],
            dchi_der_out: vec![0.0; sz],
            dchi_der_00: vec![0.0; sz],
            dchi_der_in: vec![0.0; sz],
            dchi_dw_00: vec![0.0; sz],
            dchi_dr_out: vec![0.0; sz],
            dchi_dr_00: vec![0.0; sz],
            dchi_dr_in: vec![0.0; sz],
            dchi_dr_in2: vec![0.0; sz],
            deq_dvol_out: vec![0.0; sz],
            deq_dvol_00: vec![0.0; sz],
            deq_dvol_in: vec![0.0; sz],
            deq_dr_out: vec![0.0; sz],
            deq_dr_00: vec![0.0; sz],
            deq_dr_in: vec![0.0; sz],
            deq_dr_in2: vec![0.0; sz],
            deq_dt_out: vec![0.0; sz],
            deq_dt_00: vec![0.0; sz],
            deq_dt_in: vec![0.0; sz],
            deq_der_out: vec![0.0; sz],
            deq_der_00: vec![0.0; sz],
            deq_der_in: vec![0.0; sz],
            deq_dw_00: vec![0.0; sz],
            dc_dr_00: vec![0.0; sz],
            dc_dr_out: vec![0.0; sz],
            dc_dr_in: vec![0.0; sz],
            dc_dr_in2: vec![0.0; sz],
            dc_dvol_00: vec![0.0; sz],
            dc_dvol_out: vec![0.0; sz],
            dc_dvol_in: vec![0.0; sz],
            dc_dt_00: vec![0.0; sz],
            dc_dt_out: vec![0.0; sz],
            dc_dt_in: vec![0.0; sz],
            dc_der_00: vec![0.0; sz],
            dc_der_out: vec![0.0; sz],
            dc_der_in: vec![0.0; sz],
            dc_dw_00: vec![0.0; sz],
        }
    }
}

/// Zeros turbulent dissipation and pressure fields on radiative inner (`1..=ibotom`)
/// and outermost (`nzn`) zones (`zero_boundaries` in `star/private/rsp_step.f90:2063-2134`).
///
/// # Errors
///
/// Returns [`StarError::InvalidInput`] when `IBOTOM > NZN`: upstream's
/// `do I = 1,IBOTOM` (`:2066`) then writes cell `k = NZN+1-I <= 0` past the
/// start of the arrays, and when `NZN == 0`, where the closing
/// `do I = NZN,NZN` (`:2100`) writes cell `k = 1` and work entry `0` of empty
/// arrays; neither has defined behaviour (`#169`).
pub fn zero_boundaries(
    model: &mut StarModel,
    dc: &RspDerivedConsts,
    wk: &mut RspHydWork,
) -> Result<(), StarError> {
    if wk.nzn == 0 {
        return Err(StarError::InvalidInput(
            "zero_boundaries with NZN = 0 writes cell k = 1 of empty arrays \
             (star/private/rsp_step.f90:2100-2133); upstream behaviour is \
             undefined (#169)"
                .to_string(),
        ));
    }
    if dc.ibotom > wk.nzn {
        return Err(StarError::InvalidInput(format!(
            "zero_boundaries with IBOTOM = {} > NZN = {} writes cell \
             k = NZN+1-I <= 0 past the start of the arrays \
             (star/private/rsp_step.f90:2066-2068); upstream behaviour is \
             undefined (#169)",
            dc.ibotom, wk.nzn
        )));
    }
    let clear_i = |model: &mut StarModel, wk: &mut RspHydWork, i: usize| {
        let k0 = wk.nzn - i;
        model.aux.rsp.eq_rsp[k0] = 0.0;
        wk.deq_dr_in2[i] = 0.0;
        wk.deq_dr_in[i] = 0.0;
        wk.deq_dr_00[i] = 0.0;
        wk.deq_dr_out[i] = 0.0;
        wk.deq_dt_in[i] = 0.0;
        wk.deq_dt_00[i] = 0.0;
        wk.deq_dt_out[i] = 0.0;
        wk.deq_dw_00[i] = 0.0;
        model.aux.rsp.chi_rsp[k0] = 0.0;
        wk.dchi_dr_in2[i] = 0.0;
        wk.dchi_dr_in[i] = 0.0;
        wk.dchi_dr_00[i] = 0.0;
        wk.dchi_dr_out[i] = 0.0;
        wk.dchi_dt_in[i] = 0.0;
        wk.dchi_dt_00[i] = 0.0;
        wk.dchi_dt_out[i] = 0.0;
        wk.dchi_dw_00[i] = 0.0;
        model.aux.rsp.coupl_rsp[k0] = 0.0;
        wk.dc_dr_00[i] = 0.0;
        wk.dc_dr_out[i] = 0.0;
        wk.dc_dr_in[i] = 0.0;
        wk.dc_dr_in2[i] = 0.0;
        wk.dc_dt_in[i] = 0.0;
        wk.dc_dt_00[i] = 0.0;
        wk.dc_dt_out[i] = 0.0;
        wk.dc_dw_00[i] = 0.0;
        model.aux.rsp.ptrb_rsp[k0] = 0.0;
        wk.dptrb_dr_00[i] = 0.0;
        wk.dptrb_dr_in[i] = 0.0;
        wk.dptrb_dw_00[i] = 0.0;
    };
    for i in 1..=dc.ibotom {
        clear_i(model, wk, i);
    }
    clear_i(model, wk, wk.nzn);
    Ok(())
}
