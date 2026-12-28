// SPDX-License-Identifier: GPL-3.0-or-later
//! Static hydrostatic `RSP` envelope integrator (`STAH`, `ZNVAR`, `CFLUX`;
//! `star/private/rsp_build.f90:301-986`).

use spyres_const::{CRAD, PI};
use spyres_num::{eval_brent_safe_zero, NumError};

use super::{
    eop, eval_total_eos_kap, BuildScalars, DerivedConsts, EnvelopeError,
    EnvelopeGrid,
};
use crate::micro::RspMicro;
use crate::params::RspParams;

/// Initial outer zone mass $\Delta m_N$ and inner geometric growth ratio $H$
/// (`ZNVAR` in `star/private/rsp_build.f90:839-919`).
#[allow(clippy::doc_markdown, clippy::many_single_char_names)]
fn znvar(
    micro: &RspMicro,
    dc: &DerivedConsts,
    l: f64,
    te: f64,
    mx: f64,
) -> Result<(f64, f64), EnvelopeError> {
    let h = 1.02_f64;
    let t0 = spyres_math::pow(0.5_f64, 0.25) * te;
    let r = (l / (4.0 * PI * dc.sig)).sqrt() / (te * te);
    let dtau = 0.003_f64;
    let x = micro.composition().x;
    let kap0 = if t0 < 4700.0 {
        1.0e-3
    } else if t0 > 5100.0 {
        1.0e-2 * (1.0 + x)
    } else {
        let a = (t0 - 4700.0) / 400.0;
        a * 1.0e-2 * (1.0 + x) + (1.0 - a) * 1.0e-3
    };
    let g_m_dtau_div_r2 = dc.g * mx * dtau / (r * r);
    let prad = CRAD * spyres_math::pow4(t0) / 3.0;
    let p_init = g_m_dtau_div_r2 / kap0 + prad;
    let (mut v, _) = eop(micro, t0, p_init)?;
    let mut kap = kap0;
    for _ in 1..=25 {
        let out = eval_total_eos_kap(micro, t0, v)?;
        kap = out.op;
        let residual = out.p - (prad + g_m_dtau_div_r2 / kap);
        if residual.abs() < 1.0e-6 * out.p {
            break;
        }
        let d_res_dlnv =
            out.dpv * v + g_m_dtau_div_r2 * (out.opv * v) / (kap * kap);
        v = spyres_math::exp(spyres_math::log(v) - residual / d_res_dlnv);
    }
    Ok((h, 4.0 * PI * spyres_math::pow2(r) * dtau / kap))
}

#[derive(Debug, Clone, Copy, Default)]
struct StahStepVars {
    e_0: f64,
    e_1: f64,
    t_0: f64,
    t_1: f64,
    t4_0: f64,
    t4_1: f64,
    v_0: f64,
    v_1: f64,
    p_0: f64,
    p_1: f64,
    qq_0: f64,
    qq_1: f64,
    cp_0: f64,
    cp_1: f64,
    op_0: f64,
    op_1: f64,
    r_1: f64,
    m_0: f64,
    dm_0: f64,
    dm_bar_0: f64,
    hp_0: f64,
    igr_0: f64,
    lc_0: f64,
    lr_0: f64,
    w_0: f64,
}

impl StahStepVars {
    fn cflux(&mut self, dc: &DerivedConsts, n: usize) {
        if dc.alfa == 0.0 {
            self.w_0 = 0.0;
            self.lc_0 = 0.0;
            return;
        }
        self.hp_0 = (self.r_1 * self.r_1) / (dc.g * self.m_0)
            * (self.p_0 * self.v_0 + self.p_1 * self.v_1)
            / 2.0;
        let pom = dc.p4 * (self.r_1 * self.r_1) * self.hp_0
            / self.dm_bar_0
            / (self.v_0 + self.v_1)
            * 2.0;
        self.igr_0 = pom
            * (f64::midpoint(self.qq_0 / self.cp_0, self.qq_1 / self.cp_1)
                * (self.p_1 - self.p_0)
                - (spyres_math::libm_log(self.t_1)
                    - spyres_math::libm_log(self.t_0)));
        let ff = (2.0_f64 / 3.0).sqrt()
            * 0.5
            * ((self.e_0 + self.p_0 * self.v_0) / self.t_0
                + (self.e_1 + self.p_1 * self.v_1) / self.t_1);
        let gg = dc.alfas
            * dc.alfa
            * f64::midpoint(self.cp_0, self.cp_1)
            * self.igr_0;
        let gpf = gg / ff;
        #[allow(clippy::neg_cmp_op_on_partial_ord)]
        if n <= dc.ibotom || !(self.igr_0 > 0.0) {
            self.lc_0 = 0.0;
            self.w_0 = 0.0;
            return;
        }
        self.w_0 = (dc.alfa / dc.cede
            * ff
            * gpf
            * (self.t_0 * self.p_0 * self.qq_0 / self.cp_0
                + self.t_1 * self.p_1 * self.qq_1 / self.cp_1)
            * 0.5)
            .sqrt();
        let pii = ff * self.w_0 * gpf;
        self.lc_0 = dc.p4
            * (self.r_1 * self.r_1)
            * (self.t_0 / self.v_0 + self.t_1 / self.v_1)
            * 0.5
            * pii
            * (dc.alfac / dc.alfas);
    }

    fn eval_t_residual(
        &mut self,
        micro: &RspMicro,
        dc: &DerivedConsts,
        n: usize,
        l: f64,
    ) -> Result<f64, EnvelopeError> {
        let (v, out) = eop(micro, self.t_0, self.p_0)?;
        self.v_0 = v;
        (self.e_0, self.cp_0, self.qq_0, self.op_0) =
            (out.e, out.cp, out.qq, out.op);
        self.cflux(dc, n);
        let tt =
            4.0 * dc.sig * (dc.p4 * dc.p4) * spyres_math::powi_f90(self.r_1, 4)
                / (3.0 * self.dm_bar_0 * l);
        self.t4_0 = spyres_math::powi_f90(self.t_0, 4);
        self.lr_0 = tt * (self.t4_0 / self.op_0 - self.t4_1 / self.op_1)
            / (1.0
                - spyres_math::libm_log(self.op_0 / self.op_1)
                    / spyres_math::libm_log(self.t4_0 / self.t4_1))
            * l;
        Ok((self.lr_0 + self.lc_0) / l - 1.0)
    }
}

fn store_stah_zone(
    grid: &mut EnvelopeGrid,
    w_face: &mut [f64],
    s: &StahStepVars,
    n: usize,
) {
    grid.r[n] = s.r_1;
    grid.p[n] = s.p_0;
    grid.vol[n] = s.v_0;
    grid.e[n] = s.e_0;
    grid.t[n] = s.t_0;
    grid.k[n] = s.op_0;
    grid.m[n] = s.m_0;
    grid.dm[n] = s.dm_0;
    grid.dm_bar[n] = s.dm_bar_0;
    grid.hp_face[n] = s.hp_0;
    grid.y_face[n] = s.igr_0;
    grid.cps[n] = s.cp_0;
    grid.qqs[n] = s.qq_0;
    grid.lc[n] = s.lc_0;
    grid.lr[n] = s.lr_0;
    w_face[n] = s.w_0;
}

#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
fn solve_stah_zone_t(
    micro: &RspMicro,
    dc: &DerivedConsts,
    s: &mut StahStepVars,
    n: usize,
    l: f64,
) -> Result<bool, EnvelopeError> {
    let tmax = 0.99 * spyres_math::libm_pow(3.0 * s.p_0 / CRAD, 0.25);
    let lnt_min = spyres_math::log(s.t_1);
    let lnt_max = spyres_math::log(tmax);
    s.t_0 = spyres_math::exp(lnt_min);
    let r_min = s.eval_t_residual(micro, dc, n, l)?;
    s.t_0 = spyres_math::exp(lnt_max);
    let r_max = s.eval_t_residual(micro, dc, n, l)?;
    let mut residual_err: Option<EnvelopeError> = None;
    let root = eval_brent_safe_zero(
        lnt_min,
        lnt_max,
        1.0e-14,
        1.0e-5,
        1.0e-5,
        |lnt| {
            s.t_0 = spyres_math::exp(lnt);
            s.eval_t_residual(micro, dc, n, l).map_err(|e| {
                residual_err = Some(e);
                NumError::NonFiniteValue("STAH get_T")
            })
        },
        r_min,
        r_max,
    );
    let lnt = match root {
        Ok((lnt, _)) => lnt,
        Err(e) => {
            return Err(residual_err.unwrap_or_else(|| {
                EnvelopeError::ConvergenceFailure(format!(
                    "STAH get_T root find: {e}"
                ))
            }));
        }
    };
    s.t_0 = spyres_math::exp(lnt);
    let _ = s.eval_t_residual(micro, dc, n, l)?;
    s.t4_0 = spyres_math::pow4(s.t_0);

    loop {
        let (v, out) = eop(micro, s.t_0, s.p_0)?;
        s.v_0 = v;
        (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out.e, out.cp, out.qq, out.op);
        s.cflux(dc, n);
        if s.lc_0 < l {
            break;
        }
        s.t_0 -= 10.0 * (s.lc_0 / l);
        if s.t_0 <= 0.0 {
            return Err(EnvelopeError::ConvergenceFailure(
                "STAH T_0 <= 0 in Lc_loop1".to_owned(),
            ));
        }
        s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
    }

    let tt = 4.0 * dc.sig * (dc.p4 * dc.p4) * spyres_math::powi_f90(s.r_1, 4)
        / (3.0 * s.dm_bar_0 * l);
    s.lr_0 = tt * (s.t4_0 / s.op_0 - s.t4_1 / s.op_1)
        / (1.0
            - spyres_math::libm_log(s.op_0 / s.op_1)
                / spyres_math::libm_log(s.t4_0 / s.t4_1))
        * l;
    let mut f1 = (s.lr_0 + s.lc_0) / l - 1.0;
    let mut d = s.t4_0 / 1.0e3;
    for _ in 1..=10_000 {
        while (d / s.t4_0).abs() > 0.5 {
            d = 0.5 * s.t4_0 * d.signum();
        }
        s.t4_0 -= d;
        s.t_0 = s.t4_0.sqrt().sqrt();
        loop {
            let (v, out) = eop(micro, s.t_0, s.p_0)?;
            s.v_0 = v;
            (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out.e, out.cp, out.qq, out.op);
            s.cflux(dc, n);
            if s.lc_0 < l {
                break;
            }
            s.t_0 -= 10.0 * (s.lc_0 / l);
            if s.t_0 <= 0.0 {
                return Err(EnvelopeError::ConvergenceFailure(
                    "STAH T_0 <= 0 in Lc_loop".to_owned(),
                ));
            }
            s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
        }
        s.lr_0 = tt * (s.t4_0 / s.op_0 - s.t4_1 / s.op_1)
            / (1.0
                - spyres_math::libm_log(s.op_0 / s.op_1)
                    / spyres_math::libm_log(s.t4_0 / s.t4_1))
            * l;
        let f2 = (s.lr_0 + s.lc_0) / l - 1.0;
        #[allow(clippy::float_cmp)]
        if f2.abs() < 1.0e-10 || f2 == f1 {
            return Ok(true);
        }
        // Matches upstream `star/private/rsp_build.f90:772`
        // (`D = F2*(T4_0-T4_0)/(F2-F1)`), preserving exact bisection parity.
        #[allow(clippy::eq_op)]
        {
            d = f2 * (s.t4_0 - s.t4_0) / (f2 - f1);
        }
        f1 = f2;
    }
    Ok(false)
}

fn stah_failed(
    adjusting_dmn: bool,
    dmn_cnt: usize,
    ig: &mut usize,
    dmn: &mut f64,
    n: usize,
    igr_0: f64,
) -> Result<(), EnvelopeError> {
    if !adjusting_dmn || dmn_cnt > 1 || *ig > 54 {
        return Err(EnvelopeError::ConvergenceFailure(format!(
            "STAH: no convergence in STA inner loop at zone {n} (IGR = {igr_0})"
        )));
    }
    *ig += 1;
    *dmn *= 0.25;
    *dmn -= *dmn / 1.0e3;
    Ok(())
}

fn stah_change_nzn(
    grid: &mut EnvelopeGrid,
    w_face: &mut [f64],
    n: usize,
) -> usize {
    let nzn = grid.nzn - n;
    grid.nzn = nzn;
    for i in 1..=nzn {
        grid.r[i] = grid.r[i + n];
        grid.p[i] = grid.p[i + n];
        grid.vol[i] = grid.vol[i + n];
        grid.e[i] = grid.e[i + n];
        grid.t[i] = grid.t[i + n];
        grid.k[i] = grid.k[i + n];
        grid.m[i] = grid.m[i + n];
        grid.dm[i] = grid.dm[i + n];
        grid.dm_bar[i] = grid.dm_bar[i + n];
        grid.hp_face[i] = grid.hp_face[i + n];
        grid.y_face[i] = grid.y_face[i + n];
        grid.cps[i] = grid.cps[i + n];
        grid.qqs[i] = grid.qqs[i + n];
        grid.lc[i] = grid.lc[i + n];
        grid.lr[i] = grid.lr[i + n];
        w_face[i] = w_face[i + n];
    }
    nzn
}

/// Integrates the static hydrostatic `RSP` envelope (`STAH`,
/// `star/private/rsp_build.f90:301-836`).
#[allow(clippy::too_many_lines, clippy::similar_names)]
pub(super) fn stah(
    params: &RspParams,
    micro: &RspMicro,
    dc: &DerivedConsts,
    scalars: &mut BuildScalars,
) -> Result<EnvelopeGrid, EnvelopeError> {
    let mut nzn = params.nz;
    let mx = params.mass * dc.sunm;
    let l = params.lum * dc.sunl;
    let te = params.teff;
    let th0 = params.t_anchor;
    let tin = params.t_inner;
    let nzt = params.nz_outer;
    let fsub = params.dq_1_factor;
    let th0_tol = params.t_anchor_tolerance;
    let tin_tol = params.t_inner_tolerance;
    let max_outer_tries = params.max_outer_dm_tries;
    let max_inner_tries = params.max_inner_scale_tries;

    let (mut h, mut dmn) = znvar(micro, dc, l, te, mx)?;
    let mut dmn_cnt = 1_usize;
    let mut h_cnt = 1_usize;
    let mut adjusting_dmn = true;
    let (mut have_dmn_large, mut have_dmn_small) = (false, false);
    let (mut dmn_large, mut dmn_small) = (0.0_f64, 0.0_f64);
    let (mut have_h_large, mut have_h_small) = (false, false);
    let (mut h_large, mut h_small) = (0.0_f64, 0.0_f64);

    let mut grid = EnvelopeGrid::new(nzn);
    let mut w_face = vec![0.0_f64; nzn + 2];
    let mut s = StahStepVars {
        hp_0: f64::from_bits(0x7FF4_0000_0000_0000),
        igr_0: f64::from_bits(0x7FF4_0000_0000_0000),
        ..StahStepVars::default()
    };
    let mut ig = 0_usize;
    let mut n: usize;

    'top: loop {
        s.dm_0 = dmn * fsub;
        s.m_0 = mx;
        s.dm_bar_0 = 0.5 * s.dm_0;
        let we = spyres_math::powi_f90(te, 4);
        s.t4_0 = 0.5 * we;
        s.t_0 = spyres_math::pow(0.5_f64, 0.25) * te;
        s.r_1 = (l / (dc.p4 * dc.sig * we)).sqrt();
        let psurf = if params.use_atm_grey_with_kap_for_psurf {
            return Err(EnvelopeError::InvalidInput(
                "use_atm_grey_with_kap_for_psurf is not yet ported in \
                 spyres-next-rsp"
                    .to_owned(),
            ));
        } else if params.use_prad_for_psurf {
            CRAD * spyres_math::pow4(s.t_0) / 3.0
        } else {
            0.0
        };
        scalars.psurf_from_atm = psurf;
        s.p_0 = psurf
            + dc.g * s.m_0 * s.dm_bar_0
                / (dc.p4 * spyres_math::powi_f90(s.r_1, 4));
        let (v0, out0) = eop(micro, s.t_0, s.p_0)?;
        s.v_0 = v0;
        (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out0.e, out0.cp, out0.qq, out0.op);
        (s.w_0, s.lc_0, s.lr_0) = (0.0, 0.0, l);
        n = nzn;

        store_stah_zone(&mut grid, &mut w_face, &s, n);

        'zone: loop {
            s.r_1 = spyres_math::pow(
                spyres_math::pow3(s.r_1) - 3.0 * s.v_0 * s.dm_0 / dc.p4,
                1.0 / 3.0,
            );
            n -= 1;
            if n == 0 || s.t_0 >= tin {
                h_cnt += 1;
                let hh = if s.t_0 < tin {
                    h_small = h;
                    have_h_small = true;
                    if have_h_large {
                        f64::midpoint(h_large, h_small)
                    } else {
                        h * 1.05
                    }
                } else {
                    h_large = h;
                    have_h_large = true;
                    if have_h_small {
                        f64::midpoint(h_large, h_small)
                    } else {
                        h / 1.05
                    }
                };
                if n == 0 && (grid.t[1] - tin).abs() < tin * tin_tol {
                    let m_center_raw = s.m_0 - s.dm_0;
                    scalars.mstar = params.mass * dc.sunm;
                    scalars.xmstar = scalars.mstar - m_center_raw;
                    scalars.m_center = scalars.mstar - scalars.xmstar;
                    scalars.l_center = params.lum * dc.sunl;
                    scalars.r_center = s.r_1;
                    break 'top;
                }
                if h_cnt >= max_inner_tries {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "STAH failed to satisfy T_inner ({tin}) in \
                         {max_inner_tries} tries"
                    )));
                }
                let n1 = nzn - nzt + 1;
                s.r_1 = grid.r[n1];
                s.v_0 = grid.vol[n1];
                s.p_0 = grid.p[n1];
                s.t_0 = grid.t[n1];
                s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
                s.m_0 = grid.m[n1];
                s.dm_0 = grid.dm[n1];
                s.op_0 = grid.k[n1];
                s.hp_0 = grid.hp_face[n1];
                s.igr_0 = grid.y_face[n1];
                s.qq_0 = grid.qqs[n1];
                s.cp_0 = grid.cps[n1];
                s.lc_0 = grid.lc[n1];
                s.e_0 = grid.e[n1];
                n = n1;
                h = hh;
                continue 'zone;
            }

            (s.p_1, s.v_1, s.op_1, s.t4_1) = (s.p_0, s.v_0, s.op_0, s.t4_0);
            s.m_0 -= s.dm_0;
            let dml = s.dm_0;
            (s.cp_1, s.qq_1, s.t_1, s.e_1) =
                (s.cp_0, s.qq_0, s.t4_1.sqrt().sqrt(), s.e_0);
            if n == nzn - 1 {
                s.dm_0 = dmn;
            } else if s.t_1 > th0 {
                s.dm_0 *= h;
            }
            s.dm_bar_0 = f64::midpoint(s.dm_0, dml);
            s.p_0 = s.p_1
                + dc.g * s.m_0 * s.dm_bar_0
                    / (dc.p4 * spyres_math::powi_f90(s.r_1, 4));

            if !solve_stah_zone_t(micro, dc, &mut s, n, l)? {
                stah_failed(
                    adjusting_dmn,
                    dmn_cnt,
                    &mut ig,
                    &mut dmn,
                    n,
                    s.igr_0,
                )?;
                continue 'top;
            }

            s.t_0 = s.t4_0.sqrt().sqrt();
            let (vv, outv) = eop(micro, s.t_0, s.p_0)?;
            s.v_0 = vv;
            (s.e_0, s.cp_0, s.qq_0, s.op_0) =
                (outv.e, outv.cp, outv.qq, outv.op);
            if n != nzn {
                s.cflux(dc, n);
                if s.lc_0 >= l {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "STAH get_V: Lc_0 = {} >= L = {l} at N={n}",
                        s.lc_0
                    )));
                }
            }

            if (nzn - n + 1 == nzt || s.t_0 >= th0) && adjusting_dmn {
                if dmn_cnt >= max_outer_tries {
                    return Err(EnvelopeError::ConvergenceFailure(format!(
                        "STAH failed to satisfy T_anchor ({th0}) in \
                         {max_outer_tries} tries"
                    )));
                }
                dmn_cnt += 1;
                if s.t_0 < th0 {
                    dmn_small = dmn;
                    have_dmn_small = true;
                    dmn = if have_dmn_large {
                        f64::midpoint(dmn_large, dmn_small)
                    } else {
                        dmn * 2.0
                    };
                } else {
                    dmn_large = dmn;
                    have_dmn_large = true;
                    dmn = if have_dmn_small {
                        f64::midpoint(dmn_large, dmn_small)
                    } else {
                        dmn * 0.5
                    };
                }
                if nzn - n + 1 == nzt && (s.t_0 - th0).abs() < th0_tol * th0 {
                    adjusting_dmn = false;
                }
                continue 'top;
            }

            store_stah_zone(&mut grid, &mut w_face, &s, n);
        }
    }

    if n != 0 {
        nzn = stah_change_nzn(&mut grid, &mut w_face, n);
    }

    let efl02 = dc.efl0 * dc.efl0;
    grid.et[1] = efl02;
    for i in 2..=nzn {
        let et_i = (spyres_math::pow2(w_face[i]) * grid.dm[i]
            + spyres_math::pow2(w_face[i - 1]) * grid.dm[i - 1])
            / (grid.dm[i] + grid.dm[i - 1]);
        grid.et[i] = if et_i <= efl02 { efl02 } else { et_i };
    }
    Ok(grid)
}
