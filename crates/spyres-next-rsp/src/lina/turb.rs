// SPDX-License-Identifier: GPL-3.0-or-later
//! `LINA` microphysical partials, face pressure scale-height partials,
//! and turbulence/convective-flux linearization (`star/private/rsp_lina.f90:255-610`).

use spyres_const::PI;

use crate::envelope::{DerivedConsts, EnvelopeError, EnvelopeGrid};

/// 1-based (`1..=nzn`) microphysical & volumetric partials for `LINA`.
pub(super) struct LinaZoneMicro {
    pub(super) p: Vec<f64>,
    pub(super) dpv: Vec<f64>,
    pub(super) dp_dt_00: Vec<f64>,
    pub(super) dev: Vec<f64>,
    pub(super) de_dt_00: Vec<f64>,
    pub(super) cps: Vec<f64>,
    pub(super) cpv: Vec<f64>,
    pub(super) dcp_dt_00: Vec<f64>,
    pub(super) qqs: Vec<f64>,
    pub(super) qqv: Vec<f64>,
    pub(super) dqq_dt_00: Vec<f64>,
    pub(super) k: Vec<f64>,
    pub(super) dk_dv_00: Vec<f64>,
    pub(super) dk_dt_00: Vec<f64>,
    pub(super) dvr: Vec<f64>,
    pub(super) dvrm: Vec<f64>,
    pub(super) dp_dr_00: Vec<f64>,
    pub(super) dp_dr_in: Vec<f64>,
    dcp_dr_00: Vec<f64>,
    dcp_dr_in: Vec<f64>,
    dqq_dr_00: Vec<f64>,
    dqq_dr_in: Vec<f64>,
}

impl LinaZoneMicro {
    pub(super) fn new(nzn: usize) -> Self {
        let len = nzn + 2;
        Self {
            p: vec![0.0; len],
            dpv: vec![0.0; len],
            dp_dt_00: vec![0.0; len],
            dev: vec![0.0; len],
            de_dt_00: vec![0.0; len],
            cps: vec![0.0; len],
            cpv: vec![0.0; len],
            dcp_dt_00: vec![0.0; len],
            qqs: vec![0.0; len],
            qqv: vec![0.0; len],
            dqq_dt_00: vec![0.0; len],
            k: vec![0.0; len],
            dk_dv_00: vec![0.0; len],
            dk_dt_00: vec![0.0; len],
            dvr: vec![0.0; len],
            dvrm: vec![0.0; len],
            dp_dr_00: vec![0.0; len],
            dp_dr_in: vec![0.0; len],
            dcp_dr_00: vec![0.0; len],
            dcp_dr_in: vec![0.0; len],
            dqq_dr_00: vec![0.0; len],
            dqq_dr_in: vec![0.0; len],
        }
    }

    pub(super) fn update_radial_chain(&mut self, i: usize) {
        self.dp_dr_00[i] = self.dpv[i] * self.dvr[i];
        self.dp_dr_in[i] = self.dpv[i] * self.dvrm[i];
        self.dcp_dr_00[i] = self.cpv[i] * self.dvr[i];
        self.dcp_dr_in[i] = self.cpv[i] * self.dvrm[i];
        self.dqq_dr_00[i] = self.qqv[i] * self.dvr[i];
        self.dqq_dr_in[i] = self.qqv[i] * self.dvrm[i];
    }
}

struct HpFacePartials {
    dr_in: Vec<f64>,
    dr_00: Vec<f64>,
    dr_out: Vec<f64>,
    dt_00: Vec<f64>,
    dt_out: Vec<f64>,
}

fn eval_hp_face_partials(
    dc: &DerivedConsts,
    grid: &mut EnvelopeGrid,
    mc: &LinaZoneMicro,
) -> HpFacePartials {
    let nzn = grid.nzn;
    let len = nzn + 2;
    let mut hp = HpFacePartials {
        dr_in: vec![0.0; len],
        dr_00: vec![0.0; len],
        dr_out: vec![0.0; len],
        dt_00: vec![0.0; len],
        dt_out: vec![0.0; len],
    };
    for i in 1..nzn {
        let pom = grid.r[i] * grid.r[i] / (2.0 * dc.g * grid.m[i]);
        grid.hp_face[i] =
            pom * (mc.p[i] * grid.vol[i] + mc.p[i + 1] * grid.vol[i + 1]);
        hp.dr_in[i] =
            pom * (mc.p[i] * mc.dvrm[i] + grid.vol[i] * mc.dp_dr_in[i]);
        hp.dr_00[i] = 2.0 * grid.hp_face[i] / grid.r[i]
            + pom
                * (mc.p[i] * mc.dvr[i]
                    + grid.vol[i] * mc.dp_dr_00[i]
                    + mc.p[i + 1] * mc.dvrm[i + 1]
                    + grid.vol[i + 1] * mc.dp_dr_in[i + 1]);
        hp.dr_out[i] = pom
            * (mc.p[i + 1] * mc.dvr[i + 1]
                + grid.vol[i + 1] * mc.dp_dr_00[i + 1]);
        hp.dt_00[i] = pom * grid.vol[i] * mc.dp_dt_00[i];
        hp.dt_out[i] = pom * grid.vol[i + 1] * mc.dp_dt_00[i + 1];
    }
    let pom_n = grid.r[nzn] * grid.r[nzn] / (2.0 * dc.g * grid.m[nzn]);
    grid.hp_face[nzn] = pom_n * mc.p[nzn] * grid.vol[nzn];
    hp.dr_in[nzn] =
        pom_n * (mc.p[nzn] * mc.dvrm[nzn] + grid.vol[nzn] * mc.dp_dr_in[nzn]);
    hp.dr_00[nzn] = 2.0 * grid.hp_face[nzn] / grid.r[nzn]
        + pom_n * (mc.p[nzn] * mc.dvr[nzn] + grid.vol[nzn] * mc.dp_dr_00[nzn]);
    hp.dt_00[nzn] = pom_n * grid.vol[nzn] * mc.dp_dt_00[nzn];
    hp
}

/// Turbulence & convective-flux partials for `do_LINA`
/// (`star/private/rsp_lina.f90:255-610`).
pub(super) struct LinaTurbPartials {
    pub(super) dc_dr_in2: Vec<f64>,
    pub(super) dc_dr_in: Vec<f64>,
    pub(super) dc_dr_00: Vec<f64>,
    pub(super) dc_dr_out: Vec<f64>,
    pub(super) dc_dt_in: Vec<f64>,
    pub(super) dc_dt_00: Vec<f64>,
    pub(super) dc_dt_out: Vec<f64>,
    pub(super) dc_dw_00: Vec<f64>,
    pub(super) dlcxm: Vec<f64>,
    pub(super) dlcx0: Vec<f64>,
    pub(super) dlcxp: Vec<f64>,
    pub(super) dlcy0: Vec<f64>,
    pub(super) dlcyp: Vec<f64>,
    pub(super) dlcz0: Vec<f64>,
    pub(super) dlczp: Vec<f64>,
    pub(super) dltxm: Vec<f64>,
    pub(super) dltx0: Vec<f64>,
    pub(super) dltxp: Vec<f64>,
    pub(super) dlty0: Vec<f64>,
    pub(super) dltyp: Vec<f64>,
    pub(super) dltz0: Vec<f64>,
    pub(super) dltzp: Vec<f64>,
    pub(super) pturb: Vec<f64>,
    pub(super) dptrb_dw_00: Vec<f64>,
    pub(super) dptrb_dr_00: Vec<f64>,
    pub(super) dptrb_dr_in: Vec<f64>,
    pub(super) evuu0: Vec<f64>,
    pub(super) evuum: Vec<f64>,
}

impl LinaTurbPartials {
    pub(super) fn new(nzn: usize) -> Self {
        let len = nzn + 2;
        Self {
            dc_dr_in2: vec![0.0; len],
            dc_dr_in: vec![0.0; len],
            dc_dr_00: vec![0.0; len],
            dc_dr_out: vec![0.0; len],
            dc_dt_in: vec![0.0; len],
            dc_dt_00: vec![0.0; len],
            dc_dt_out: vec![0.0; len],
            dc_dw_00: vec![0.0; len],
            dlcxm: vec![0.0; len],
            dlcx0: vec![0.0; len],
            dlcxp: vec![0.0; len],
            dlcy0: vec![0.0; len],
            dlcyp: vec![0.0; len],
            dlcz0: vec![0.0; len],
            dlczp: vec![0.0; len],
            dltxm: vec![0.0; len],
            dltx0: vec![0.0; len],
            dltxp: vec![0.0; len],
            dlty0: vec![0.0; len],
            dltyp: vec![0.0; len],
            dltz0: vec![0.0; len],
            dltzp: vec![0.0; len],
            pturb: vec![0.0; len],
            dptrb_dw_00: vec![0.0; len],
            dptrb_dr_00: vec![0.0; len],
            dptrb_dr_in: vec![0.0; len],
            evuu0: vec![0.0; len],
            evuum: vec![0.0; len],
        }
    }

    #[allow(clippy::similar_names, clippy::too_many_lines)]
    pub(super) fn evaluate(
        &mut self,
        dc: &DerivedConsts,
        efl02: f64,
        grid: &mut EnvelopeGrid,
        mc: &LinaZoneMicro,
    ) -> Result<(), EnvelopeError> {
        let nzn = grid.nzn;
        let alfa = dc.alfa;
        let alfap = dc.alfap;
        let alfat = dc.alfat;

        if nzn == 0 || alfa == 0.0 {
            if nzn > 0 {
                grid.et[1..=nzn].fill(0.0);
            }
            return Ok(());
        }
        grid.et[nzn] = 0.0;
        if dc.ibotom > nzn + 1 {
            return Err(EnvelopeError::InvalidInput(format!(
                "LINA turbulence partials: IBOTOM = {} > NZN+1 = {}",
                dc.ibotom,
                nzn + 1
            )));
        }
        grid.et[1..=dc.ibotom].fill(0.0);

        let hp = eval_hp_face_partials(dc, grid, mc);
        let len = nzn + 2;
        let mut pii = vec![0.0_f64; len];
        let mut dpii_dr_in = vec![0.0_f64; len];
        let mut dpii_dr_00 = vec![0.0_f64; len];
        let mut dpii_dr_out = vec![0.0_f64; len];
        let mut dpii_dt_00 = vec![0.0_f64; len];
        let mut dpii_dt_out = vec![0.0_f64; len];

        for i in 1..nzn {
            let qc_i = mc.qqs[i] / mc.cps[i];
            let qc_ip1 = mc.qqs[i + 1] / mc.cps[i + 1];
            let pom = f64::midpoint(qc_i, qc_ip1);
            let pom2 = 0.5 * (mc.p[i + 1] - mc.p[i]);
            let igr1 = pom * (mc.p[i + 1] - mc.p[i])
                - (spyres_math::libm_log(grid.t[i + 1])
                    - spyres_math::libm_log(grid.t[i]));
            let igr1x0 = pom2
                * ((mc.dqq_dr_00[i] - qc_i * mc.dcp_dr_00[i]) / mc.cps[i]
                    + (mc.dqq_dr_in[i + 1] - qc_ip1 * mc.dcp_dr_in[i + 1])
                        / mc.cps[i + 1])
                + pom * (mc.dp_dr_in[i + 1] - mc.dp_dr_00[i]);
            let igr1xm = pom2 * (mc.dqq_dr_in[i] - qc_i * mc.dcp_dr_in[i])
                / mc.cps[i]
                - pom * mc.dp_dr_in[i];
            let igr1xp = pom2
                * (mc.dqq_dr_00[i + 1] - qc_ip1 * mc.dcp_dr_00[i + 1])
                / mc.cps[i + 1]
                + pom * mc.dp_dr_00[i + 1];
            let igr1y0 = pom2 * (mc.dqq_dt_00[i] - qc_i * mc.dcp_dt_00[i])
                / mc.cps[i]
                - pom * mc.dp_dt_00[i]
                + 1.0 / grid.t[i];
            let igr1yp = pom2
                * (mc.dqq_dt_00[i + 1] - qc_ip1 * mc.dcp_dt_00[i + 1])
                / mc.cps[i + 1]
                + pom * mc.dp_dt_00[i + 1]
                - 1.0 / grid.t[i + 1];

            let vsum = grid.vol[i] + grid.vol[i + 1];
            let pom_v = 2.0 / vsum;
            let pom2_v = 8.0 * PI * (grid.r[i] * grid.r[i]) / grid.dm_bar[i]
                * grid.hp_face[i];
            let igr2 =
                4.0 * PI * (grid.r[i] * grid.r[i]) * grid.hp_face[i] * pom_v
                    / grid.dm_bar[i];
            let igr2x0 = 2.0 * igr2 / grid.r[i]
                + igr2 / grid.hp_face[i] * hp.dr_00[i]
                - pom2_v / (vsum * vsum) * (mc.dvr[i] + mc.dvrm[i + 1]);
            let igr2xm = -pom2_v / (vsum * vsum) * mc.dvrm[i]
                + igr2 / grid.hp_face[i] * hp.dr_in[i];
            let igr2xp = -pom2_v / (vsum * vsum) * mc.dvr[i + 1]
                + igr2 / grid.hp_face[i] * hp.dr_out[i];
            let igr2y0 = igr2 / grid.hp_face[i] * hp.dt_00[i];
            let igr2yp = igr2 / grid.hp_face[i] * hp.dt_out[i];

            grid.y_face[i] = igr1 * igr2;
            let dy_dr_00 = igr1 * igr2x0 + igr2 * igr1x0;
            let dy_dr_in = igr1 * igr2xm + igr2 * igr1xm;
            let dy_dr_out = igr1 * igr2xp + igr2 * igr1xp;
            let dy_dt_00 = igr1 * igr2y0 + igr2 * igr1y0;
            let dy_dt_out = igr1 * igr2yp + igr2 * igr1yp;

            let c_scale = dc.alfas * alfa;
            let cp_avg = f64::midpoint(mc.cps[i], mc.cps[i + 1]);
            pii[i] = c_scale * cp_avg * grid.y_face[i];
            dpii_dr_in[i] = c_scale
                * (cp_avg * dy_dr_in + grid.y_face[i] * 0.5 * mc.dcp_dr_in[i]);
            dpii_dr_00[i] = c_scale
                * (cp_avg * dy_dr_00
                    + grid.y_face[i]
                        * 0.5
                        * (mc.dcp_dr_00[i] + mc.dcp_dr_in[i + 1]));
            dpii_dr_out[i] = c_scale
                * (cp_avg * dy_dr_out
                    + grid.y_face[i] * 0.5 * mc.dcp_dr_00[i + 1]);
            dpii_dt_00[i] = c_scale
                * (cp_avg * dy_dt_00 + grid.y_face[i] * 0.5 * mc.dcp_dt_00[i]);
            dpii_dt_out[i] = c_scale
                * (cp_avg * dy_dt_out
                    + grid.y_face[i] * 0.5 * mc.dcp_dt_00[i + 1]);
        }

        if dc.ibotom == 0 {
            return Err(EnvelopeError::InvalidInput(
                "LINA turbulence partials require IBOTOM >= 1".to_owned(),
            ));
        }

        for i in (dc.ibotom + 1)..nzn {
            let pom = f64::midpoint(
                pii[i] / grid.hp_face[i],
                pii[i - 1] / grid.hp_face[i - 1],
            );
            let pom2 = grid.t[i] * mc.p[i] * mc.qqs[i] / mc.cps[i];
            let pom3 = grid.et[i].sqrt();
            let tem1 = 0.5 * pom2 * pom3;
            let temi = -pii[i] / (grid.hp_face[i] * grid.hp_face[i]);
            let temm =
                -pii[i - 1] / (grid.hp_face[i - 1] * grid.hp_face[i - 1]);

            let dsrc_dr_out =
                tem1 * (dpii_dr_out[i] / grid.hp_face[i] + temi * hp.dr_out[i]);
            let mut dsrc_dr_00 = tem1
                * (dpii_dr_00[i] / grid.hp_face[i]
                    + dpii_dr_out[i - 1] / grid.hp_face[i - 1]
                    + temi * hp.dr_00[i]
                    + temm * hp.dr_out[i - 1]);
            let mut dsrc_dr_in = tem1
                * (dpii_dr_in[i] / grid.hp_face[i]
                    + dpii_dr_00[i - 1] / grid.hp_face[i - 1]
                    + temi * hp.dr_in[i]
                    + temm * hp.dr_00[i - 1]);
            let dsrc_dr_in2 = tem1
                * (dpii_dr_in[i - 1] / grid.hp_face[i - 1]
                    + temm * hp.dr_in[i - 1]);
            let dsrc_dt_out =
                tem1 * (dpii_dt_out[i] / grid.hp_face[i] + temi * hp.dt_out[i]);
            let mut dsrc_dt_00 = tem1
                * (dpii_dt_00[i] / grid.hp_face[i]
                    + dpii_dt_out[i - 1] / grid.hp_face[i - 1]
                    + temi * hp.dt_00[i]
                    + temm * hp.dt_out[i - 1]);
            let dsrc_dt_in = tem1
                * (dpii_dt_00[i - 1] / grid.hp_face[i - 1]
                    + temm * hp.dt_00[i - 1]);
            let dsrc_dw_00 = pom * pom2 * 0.5 / grid.et[i].sqrt();

            let tem2 = pom * pom3;
            dsrc_dt_00 += tem2 / mc.cps[i]
                * (mc.p[i] * mc.qqs[i]
                    + grid.t[i] * mc.qqs[i] * mc.dp_dt_00[i]
                    + grid.t[i] * mc.p[i] * mc.dqq_dt_00[i]
                    - grid.t[i] * mc.p[i] * mc.qqs[i] / mc.cps[i]
                        * mc.dcp_dt_00[i]);
            dsrc_dr_00 += tem2 * grid.t[i] / mc.cps[i]
                * (mc.qqs[i] * mc.dp_dr_00[i] + mc.p[i] * mc.dqq_dr_00[i]
                    - mc.p[i] * mc.qqs[i] / mc.cps[i] * mc.dcp_dr_00[i]);
            dsrc_dr_in += tem2 * grid.t[i] / mc.cps[i]
                * (mc.qqs[i] * mc.dp_dr_in[i] + mc.p[i] * mc.dqq_dr_in[i]
                    - mc.p[i] * mc.qqs[i] / mc.cps[i] * mc.dcp_dr_in[i]);

            let pom_d = (dc.cede / alfa)
                * (spyres_math::libm_pow(grid.et[i], 1.5)
                    - spyres_math::libm_pow(efl02, 1.5));
            let pom2_d = f64::midpoint(grid.hp_face[i], grid.hp_face[i - 1]);
            let tem3 = -0.5 * pom_d / (pom2_d * pom2_d);
            let dd_dr_out = tem3 * hp.dr_out[i];
            let dd_dr_00 = tem3 * (hp.dr_00[i] + hp.dr_out[i - 1]);
            let dd_dr_in = tem3 * (hp.dr_in[i] + hp.dr_00[i - 1]);
            let dd_dr_in2 = tem3 * hp.dr_in[i - 1];
            let dd_dt_out = tem3 * hp.dt_out[i];
            let dd_dt_00 = tem3 * (hp.dt_00[i] + hp.dt_out[i - 1]);
            let dd_dt_in = tem3 * hp.dt_00[i - 1];
            let dd_dw_00 = 1.5 * (dc.cede / alfa) / pom2_d * grid.et[i].sqrt();

            let (
                mut ddr_dr_out,
                mut ddr_dr_00,
                mut ddr_dr_in,
                mut ddr_dr_in2,
                mut ddr_dt_out,
                mut ddr_dt_00,
                mut ddr_dt_in,
                mut ddr_dw_00,
            ) = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0);
            if dc.gammar != 0.0 {
                let pr = (dc.gammar * dc.gammar) / (alfa * alfa) * 4.0 * dc.sig;
                let pr2 = spyres_math::pow3(grid.t[i])
                    * spyres_math::pow2(grid.vol[i])
                    / (mc.cps[i] * mc.k[i]);
                let pr4 = f64::midpoint(
                    spyres_math::pow2(grid.hp_face[i]),
                    spyres_math::pow2(grid.hp_face[i - 1]),
                );
                let dampr = pr * pr2 * grid.et[i] / pr4;
                let tr1 = -dampr / pr4;
                ddr_dr_out = tr1 * (grid.hp_face[i] * hp.dr_out[i]);
                ddr_dr_00 = tr1
                    * (grid.hp_face[i] * hp.dr_00[i]
                        + grid.hp_face[i - 1] * hp.dr_out[i - 1]);
                ddr_dr_in = tr1
                    * (grid.hp_face[i] * hp.dr_in[i]
                        + grid.hp_face[i - 1] * hp.dr_00[i - 1]);
                ddr_dr_in2 = tr1 * (grid.hp_face[i - 1] * hp.dr_in[i - 1]);
                ddr_dt_out = tr1 * (grid.hp_face[i] * hp.dt_out[i]);
                ddr_dt_00 = tr1
                    * (grid.hp_face[i] * hp.dt_00[i]
                        + grid.hp_face[i - 1] * hp.dt_out[i - 1]);
                ddr_dt_in = tr1 * (grid.hp_face[i - 1] * hp.dt_00[i - 1]);
                ddr_dw_00 = pr * pr2 / pr4;

                let tr2 = pr * grid.et[i] / pr4;
                let cpk = mc.cps[i] * mc.k[i];
                ddr_dr_00 += tr2
                    * spyres_math::pow3(grid.t[i])
                    * (2.0 * grid.vol[i] * mc.dvr[i]
                        - grid.vol[i]
                            * grid.vol[i]
                            * (1.0 / mc.cps[i] * mc.dcp_dr_00[i]
                                + 1.0 / mc.k[i] * mc.dk_dv_00[i] * mc.dvr[i]))
                    / cpk;
                ddr_dr_in += tr2
                    * spyres_math::pow3(grid.t[i])
                    * (2.0 * grid.vol[i] * mc.dvrm[i]
                        - grid.vol[i]
                            * grid.vol[i]
                            * (1.0 / mc.cps[i] * mc.dcp_dr_in[i]
                                + 1.0 / mc.k[i] * mc.dk_dv_00[i] * mc.dvrm[i]))
                    / cpk;
                ddr_dt_00 += tr2
                    * spyres_math::pow2(grid.vol[i])
                    * (3.0 * spyres_math::pow2(grid.t[i])
                        - spyres_math::pow3(grid.t[i])
                            * (1.0 / mc.cps[i] * mc.dcp_dt_00[i]
                                + 1.0 / mc.k[i] * mc.dk_dt_00[i]))
                    / cpk;
            }

            self.dc_dr_00[i] = dsrc_dr_00 - dd_dr_00 - ddr_dr_00;
            self.dc_dr_out[i] = dsrc_dr_out - dd_dr_out - ddr_dr_out;
            self.dc_dr_in[i] = dsrc_dr_in - dd_dr_in - ddr_dr_in;
            self.dc_dr_in2[i] = dsrc_dr_in2 - dd_dr_in2 - ddr_dr_in2;
            self.dc_dt_in[i] = dsrc_dt_in - dd_dt_in - ddr_dt_in;
            self.dc_dt_00[i] = dsrc_dt_00 - dd_dt_00 - ddr_dt_00;
            self.dc_dt_out[i] = dsrc_dt_out - dd_dt_out - ddr_dt_out;
            self.dc_dw_00[i] = dsrc_dw_00 - dd_dw_00 - ddr_dw_00;
        }

        for i in dc.ibotom..nzn {
            let pom = 4.0
                * PI
                * (grid.r[i] * grid.r[i])
                * f64::midpoint(
                    grid.t[i] / grid.vol[i],
                    grid.t[i + 1] / grid.vol[i + 1],
                )
                * (dc.alfac / dc.alfas);
            let pom3 = f64::midpoint(grid.et[i].sqrt(), grid.et[i + 1].sqrt());
            let mut lc_i = pom * pii[i] * pom3;
            if grid.et[i] != 0.0 {
                self.dlcz0[i] = pom * pii[i] * 0.25 / grid.et[i].sqrt();
            }
            if grid.et[i + 1] != 0.0 {
                self.dlczp[i] = pom * pii[i] * 0.25 / grid.et[i + 1].sqrt();
            }
            let pom2 = 4.0
                * PI
                * (grid.r[i] * grid.r[i])
                * pii[i]
                * 0.5
                * (dc.alfac / dc.alfas)
                * pom3;
            let pom_w = pom * pom3;
            self.dlcx0[i] = pom_w * dpii_dr_00[i] + 2.0 * lc_i / grid.r[i]
                - pom2
                    * (grid.t[i] / (grid.vol[i] * grid.vol[i]) * mc.dvr[i]
                        + grid.t[i + 1] / (grid.vol[i + 1] * grid.vol[i + 1])
                            * mc.dvrm[i + 1]);
            self.dlcxm[i] = pom_w * dpii_dr_in[i]
                - pom2 * grid.t[i] / (grid.vol[i] * grid.vol[i]) * mc.dvrm[i];
            self.dlcxp[i] = pom_w * dpii_dr_out[i]
                - pom2 * grid.t[i + 1] / (grid.vol[i + 1] * grid.vol[i + 1])
                    * mc.dvr[i + 1];
            self.dlcy0[i] = pom_w * dpii_dt_00[i] + pom2 / grid.vol[i];
            self.dlcyp[i] = pom_w * dpii_dt_out[i] + pom2 / grid.vol[i + 1];

            if i == dc.ibotom {
                self.dlcz0[i] = 0.0;
            }
            if i == nzn - 1 {
                self.dlczp[i] = 0.0;
            }
            if grid.et[i] < efl02 * 1.0e-10 {
                lc_i = 0.0;
                self.dlcx0[i] = 0.0;
                self.dlcxm[i] = 0.0;
                self.dlcxp[i] = 0.0;
                self.dlcy0[i] = 0.0;
                self.dlcyp[i] = 0.0;
                self.dlcz0[i] = 0.0;
                self.dlczp[i] = 0.0;
            }
            let _ = lc_i;

            if alfat != 0.0 {
                let pt = -(2.0 / 3.0)
                    * alfa
                    * alfat
                    * spyres_math::pow2(
                        4.0 * PI * spyres_math::pow2(grid.r[i]),
                    );
                let pt2 = grid.hp_face[i]
                    * f64::midpoint(
                        1.0 / spyres_math::pow2(grid.vol[i]),
                        1.0 / spyres_math::pow2(grid.vol[i + 1]),
                    );
                let pt3 = (spyres_math::libm_pow(grid.et[i + 1], 1.5)
                    - spyres_math::libm_pow(grid.et[i], 1.5))
                    / grid.dm_bar[i];
                let lt_i = pt * pt2 * pt3;
                self.dltx0[i] = 4.0 * lt_i / grid.r[i]
                    + lt_i / pt2
                        * grid.hp_face[i]
                        * (-(1.0 / spyres_math::pow3(grid.vol[i]) * mc.dvr[i])
                            - 1.0 / spyres_math::pow3(grid.vol[i + 1])
                                * mc.dvrm[i + 1])
                    + lt_i / grid.hp_face[i] * hp.dr_00[i];
                self.dltxm[i] = lt_i / pt2
                    * grid.hp_face[i]
                    * (-(1.0 / spyres_math::pow3(grid.vol[i]) * mc.dvrm[i]))
                    + lt_i / grid.hp_face[i] * hp.dr_in[i];
                self.dltxp[i] = lt_i / pt2
                    * grid.hp_face[i]
                    * (-(1.0 / spyres_math::pow3(grid.vol[i + 1])
                        * mc.dvr[i + 1]))
                    + lt_i / grid.hp_face[i] * hp.dr_out[i];
                self.dlty0[i] = lt_i / grid.hp_face[i] * hp.dt_00[i];
                self.dltyp[i] = lt_i / grid.hp_face[i] * hp.dt_out[i];
                self.dltz0[i] =
                    -pt * pt2 * 1.5 * grid.et[i].sqrt() / grid.dm_bar[i];
                self.dltzp[i] =
                    pt * pt2 * 1.5 * grid.et[i + 1].sqrt() / grid.dm_bar[i];
                if i == nzn - 1 {
                    self.dltzp[i] = 0.0;
                }
            }
        }

        for i in (dc.ibotom + 1)..nzn {
            if alfap != 0.0 {
                self.pturb[i] = alfap * grid.et[i] / grid.vol[i];
                self.dptrb_dw_00[i] = alfap / grid.vol[i];
                let tem1 = -alfap * grid.et[i] / (grid.vol[i] * grid.vol[i]);
                self.dptrb_dr_00[i] = tem1 * mc.dvr[i];
                self.dptrb_dr_in[i] = tem1 * mc.dvrm[i];
            }
            let pom1 = 1.0 / (grid.vol[i] * grid.vol[i]) / grid.dm[i];
            if dc.alfam >= 0.0 {
                let pom =
                    (16.0 / 3.0) * PI * alfa * dc.alfam * grid.et[i].sqrt();
                let r3_i = spyres_math::pow3(grid.r[i]);
                let r3_m = spyres_math::pow3(grid.r[i - 1]);
                let pom2 = (r3_i * r3_i + r3_m * r3_m)
                    * (grid.hp_face[i] + grid.hp_face[i - 1])
                    * 0.25;
                self.evuu0[i] = pom * pom1 * pom2 / grid.r[i];
                self.evuum[i] = -pom * pom1 * pom2 / grid.r[i - 1];
            } else {
                let pom = -(16.0 / 3.0)
                    * PI
                    * alfa
                    * dc.alfam.abs()
                    * grid.et[i].sqrt();
                let pom2 = (spyres_math::pow3(grid.r[i])
                    + spyres_math::pow3(grid.r[i - 1]))
                    * (grid.hp_face[i] + grid.hp_face[i - 1])
                    * 0.25;
                self.evuu0[i] = pom * pom1 * pom2 / grid.r[i];
                self.evuum[i] = -pom * pom1 * pom2 / grid.r[i - 1];
            }
        }
        Ok(())
    }
}
