// SPDX-License-Identifier: GPL-3.0-or-later
//! Lossless zone-vector accessors and resize helpers for [`RspState`]
//! (`star/private/rsp_def.f90:240-620`). Photos carry the whole
//! [`RspState`] through `serde` ([`crate::io::photo_io`]).

use crate::rsp::def::{RspState, F_EDD_ISOTROPIC};

impl RspState {
    /// Returns mutable references to all `50` zone-indexed `RSP` vectors.
    pub fn zone_vecs_mut(&mut self) -> [&mut Vec<f64>; 50] {
        [
            &mut self.et_rsp,
            &mut self.w,
            &mut self.erad_rsp,
            &mut self.fr_rsp,
            &mut self.lc_rsp,
            &mut self.lt_rsp,
            &mut self.ptrb_rsp,
            &mut self.pvsc_rsp,
            &mut self.egas_rsp,
            &mut self.hp_face,
            &mut self.vol_rsp,
            &mut self.f_edd_rsp,
            &mut self.y_face_rsp,
            &mut self.pii_rsp,
            &mut self.chi_rsp,
            &mut self.coupl_rsp,
            &mut self.eq_rsp,
            &mut self.uq_rsp,
            &mut self.qq_rsp,
            &mut self.source_rsp,
            &mut self.damp_rsp,
            &mut self.dampr_rsp,
            &mut self.vol_start,
            &mut self.w_start,
            &mut self.fr_start,
            &mut self.erad_start,
            &mut self.egas_start,
            &mut self.pgas_start,
            &mut self.prad_start,
            &mut self.opacity_start,
            &mut self.qq_start,
            &mut self.lc_start,
            &mut self.lt_start,
            &mut self.t_start_rsp,
            &mut self.r_start_rsp,
            &mut self.v_start_rsp,
            &mut self.csound_start_rsp,
            &mut self.pvsc_start,
            &mut self.ptrb_start,
            &mut self.chi_start,
            &mut self.coupl_start,
            &mut self.ppp0,
            &mut self.ppq0,
            &mut self.ppt0,
            &mut self.ppc0,
            &mut self.vv0,
            &mut self.work,
            &mut self.workq,
            &mut self.workt,
            &mut self.workc,
        ]
    }

    /// Resizes all zone-indexed `RSP` vectors to `nz`.
    pub fn resize(&mut self, nz: usize) {
        for v in self.zone_vecs_mut() {
            v.resize(nz, 0.0);
        }
        self.f_edd_rsp.fill(F_EDD_ISOTROPIC);
    }
}
