// SPDX-License-Identifier: GPL-3.0-or-later
//! Static `RSP` envelope integrator (`STAH`, `ZNVAR`, and `CFLUX` matching
//! `star/private/rsp_build.f90:301-986`).

use spyres_const::{CRAD, PI};
use spyres_num::{eval_brent_safe_zero, NumError};

use crate::controls::StarError;
use crate::rsp::def::RspDerivedConsts;
use crate::rsp::eos_kap::{get_surf_p_t_kap, RspChemCache};
use crate::rsp::grid::{eop, mesa_eos_kap, RspEnvGrid};
use crate::state::model::StarModel;

/// Initial outer zone mass $\Delta m_N$ and growth ratio $H$ (`ZNVAR` in `star/private/rsp_build.f90:839-919`).
pub fn znvar(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    nzn: usize,
    l: f64,
    te: f64,
    mx: f64,
) -> Result<(f64, f64), StarError> {
    let h = 1.02_f64;
    let t0 = spyres_math::pow(0.5_f64, 0.25) * te;
    let r = (l / (4.0 * PI * dc.sig)).sqrt() / (te * te);
    let dtau = 0.003_f64;
    let kap0 = if t0 < 4700.0 {
        1.0e-3
    } else if t0 > 5100.0 {
        1.0e-2 * (1.0 + chem.x)
    } else {
        let a = (t0 - 4700.0) / 400.0;
        a * 1.0e-2 * (1.0 + chem.x) + (1.0 - a) * 1.0e-3
    };
    let g_m_dtau_div_r2 = dc.g * mx * dtau / (r * r);
    let prad = CRAD * spyres_math::pow4(t0) / 3.0;
    let p_init = g_m_dtau_div_r2 / kap0 + prad;
    let (mut v, _) = eop(model, chem, nzn, t0, p_init)?;
    let mut kap = kap0;
    for _ in 1..=25 {
        let out = mesa_eos_kap(model, chem, 0, nzn, t0, v)?;
        kap = out.op;
        let residual = out.p - (prad + g_m_dtau_div_r2 / kap);
        if residual.abs() < 1.0e-6 * out.p {
            break;
        }
        let d_res_dlnv =
            out.dpv * v + g_m_dtau_div_r2 * (out.opv * v) / (kap * kap);
        // `star/private/rsp_build.f90:906,910` binds `log`/`exp` to `math_lib` via `use rsp_def`.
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
    fn cflux(&mut self, dc: &RspDerivedConsts, n: usize) {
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
        // `star/private/rsp_build.f90:941` calls `dlog` (#198).
        self.igr_0 = pom
            * ((self.qq_0 / self.cp_0 + self.qq_1 / self.cp_1) / 2.0
                * (self.p_1 - self.p_0)
                - (spyres_math::libm_log(self.t_1)
                    - spyres_math::libm_log(self.t_0)));
        let ff = (2.0_f64 / 3.0).sqrt()
            * 0.5
            * ((self.e_0 + self.p_0 * self.v_0) / self.t_0
                + (self.e_1 + self.p_1 * self.v_1) / self.t_1);
        let gg =
            dc.alfas * dc.alfa * (0.5 * (self.cp_0 + self.cp_1)) * self.igr_0;
        let gpf = gg / ff;
        // `if(IGR_0>0.d0) ... else Lc_0=0` (`star/private/rsp_build.f90:958,978`):
        // a NaN `IGR_0` takes the `else` branch.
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
        model: &mut StarModel,
        chem: &RspChemCache,
        dc: &RspDerivedConsts,
        nzn: usize,
        n: usize,
        l: f64,
    ) -> Result<f64, StarError> {
        let (v, out) = eop(model, chem, nzn, self.t_0, self.p_0)?;
        self.v_0 = v;
        (self.e_0, self.cp_0, self.qq_0, self.op_0) =
            (out.e, out.cp, out.qq, out.op);
        self.cflux(dc, n);
        let tt =
            4.0 * dc.sig * (dc.p4 * dc.p4) * spyres_math::powi_f90(self.r_1, 4)
                / (3.0 * self.dm_bar_0 * l);
        self.t4_0 = spyres_math::powi_f90(self.t_0, 4);
        // `star/private/rsp_build.f90:639` calls `dlog` (#198).
        // No guard on `dlog(T4_0/T4_1) == 0` upstream (`:638-639`).
        self.lr_0 = tt * (self.t4_0 / self.op_0 - self.t4_1 / self.op_1)
            / (1.0
                - spyres_math::libm_log(self.op_0 / self.op_1)
                    / spyres_math::libm_log(self.t4_0 / self.t4_1))
            * l;
        Ok((self.lr_0 + self.lc_0) / l - 1.0)
    }
}

/// Integrates the static `RSP` envelope (`STAH` in `star/private/rsp_build.f90:301-836`)
/// and initializes zone $e_t = w^2$ (`star/private/rsp_build.f90:151-167`).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
pub fn stah(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    mx: f64,
    l: f64,
    te: f64,
    th0: f64,
    tin: f64,
    nzt: usize,
    mut nzn: usize,
) -> Result<RspEnvGrid, StarError> {
    let fsub = model.controls.rsp.dq_1_factor;
    let th0_tol = model.controls.rsp.t_anchor_tolerance;
    let tin_tol = model.controls.rsp.t_inner_tolerance;
    let max_outer_tries = model.controls.rsp.max_outer_dm_tries;
    let max_inner_tries = model.controls.rsp.max_inner_scale_tries;

    let (mut h, mut dmn) = znvar(model, chem, dc, nzn, l, te, mx)?;
    let mut dmn_cnt = 1_usize;
    let mut h_cnt = 1_usize;
    let mut adjusting_dmn = true;
    let (mut have_dmn_large, mut have_dmn_small) = (false, false);
    let (mut dmn_large, mut dmn_small) = (0.0_f64, 0.0_f64);
    let (mut have_h_large, mut have_h_small) = (false, false);
    let (mut h_large, mut h_small) = (0.0_f64, 0.0_f64);

    let mut grid = RspEnvGrid::new(nzn);
    let mut w_face = vec![0.0_f64; nzn + 2];
    // `HP_0` and `IGR_0` are local reals set only by `CFLUX`
    // (`star/private/rsp_build.f90:322`), so under `-finit-real=snan` they
    // hold the signalling NaN until the first `CFLUX` call (#1491).
    let mut s = StahStepVars {
        hp_0: f64::from_bits(0x7FF4_0000_0000_0000),
        igr_0: f64::from_bits(0x7FF4_0000_0000_0000),
        ..StahStepVars::default()
    };
    // `IG` counts `failed` calls (`star/private/rsp_build.f90:332,789`).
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
        let psurf = if model.controls.rsp.use_atm_grey_with_kap_for_psurf {
            let (_, ps, _, _) = get_surf_p_t_kap(
                model,
                chem,
                mx,
                s.r_1,
                l,
                model.controls.rsp.tau_surf_for_atm_grey_with_kap,
                1.0e-2,
            )?;
            ps
        } else if model.controls.rsp.use_prad_for_psurf {
            CRAD * spyres_math::pow4(s.t_0) / 3.0
        } else {
            0.0
        };
        model.aux.rsp.psurf_from_atm = psurf;
        s.p_0 = psurf
            + dc.g * s.m_0 * s.dm_bar_0
                / (dc.p4 * spyres_math::powi_f90(s.r_1, 4));
        let (v0, out0) = eop(model, chem, nzn, s.t_0, s.p_0)?;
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
                        0.5 * (h_large + h_small)
                    } else {
                        h * 1.05
                    }
                } else {
                    h_large = h;
                    have_h_large = true;
                    if have_h_small {
                        0.5 * (h_large + h_small)
                    } else {
                        h / 1.05
                    }
                };
                // `star/private/rsp_build.f90:369` (`N==0 .and. abs(T(1)-TIN)<TIN*TIN_tol`)
                if n == 0 && (grid.t[1] - tin).abs() < tin * tin_tol {
                    let m_center_raw = s.m_0 - s.dm_0;
                    model.mstar = model.controls.rsp_mass * dc.sunm;
                    model.xmstar = model.mstar - m_center_raw;
                    model.m_center = model.mstar - model.xmstar;
                    model.l_center = model.controls.rsp_l * dc.sunl;
                    model.r_center = s.r_1;
                    model.v_center = 0.0;
                    break 'top;
                }
                if h_cnt >= max_inner_tries {
                    return Err(StarError::ConvergenceFailure(format!(
                        "STAH failed to satisfy T_inner ({tin}) in {max_inner_tries} tries"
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
            s.dm_bar_0 = 0.5 * (s.dm_0 + dml);
            s.p_0 = s.p_1
                + dc.g * s.m_0 * s.dm_bar_0
                    / (dc.p4 * spyres_math::powi_f90(s.r_1, 4));

            if !solve_stah_zone_t(model, chem, dc, &mut s, nzn, n, l)? {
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
            let (vv, outv) = eop(model, chem, nzn, s.t_0, s.p_0)?;
            s.v_0 = vv;
            (s.e_0, s.cp_0, s.qq_0, s.op_0) =
                (outv.e, outv.cp, outv.qq, outv.op);
            if n != nzn {
                s.cflux(dc, n);
                // `get_V` (`star/private/rsp_build.f90:508-513`): `stop`.
                if s.lc_0 >= l {
                    return Err(StarError::ConvergenceFailure(format!(
                        "STAH get_V: Lc_0 = {} >= L = {l} at N={n}",
                        s.lc_0
                    )));
                }
            }

            if (nzn - n + 1 == nzt || s.t_0 >= th0) && adjusting_dmn {
                if dmn_cnt >= max_outer_tries {
                    return Err(StarError::ConvergenceFailure(format!(
                        "STAH failed to satisfy T_anchor ({th0}) in {max_outer_tries} tries"
                    )));
                }
                dmn_cnt += 1;
                if s.t_0 < th0 {
                    dmn_small = dmn;
                    have_dmn_small = true;
                    dmn = if have_dmn_large {
                        0.5 * (dmn_large + dmn_small)
                    } else {
                        dmn * 2.0
                    };
                } else {
                    dmn_large = dmn;
                    have_dmn_large = true;
                    dmn = if have_dmn_small {
                        0.5 * (dmn_large + dmn_small)
                    } else {
                        dmn * 0.5
                    };
                }
                // `star/private/rsp_build.f90:420` (`NZN-N+1==NZT .and. abs(T_0-TH0)<TH0_tol*TH0`)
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

fn store_stah_zone(
    grid: &mut RspEnvGrid,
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

fn solve_stah_zone_t(
    model: &mut StarModel,
    chem: &RspChemCache,
    dc: &RspDerivedConsts,
    s: &mut StahStepVars,
    nzn: usize,
    n: usize,
    l: f64,
) -> Result<bool, StarError> {
    // `star/private/rsp_build.f90:668` evaluates `**0.25d0` via `libm` (#198), whereas
    // `log`/`exp` at `:655,669-670,691` bind to `math_lib` via `use rsp_def`.
    let tmax = 0.99 * spyres_math::libm_pow(3.0 * s.p_0 / CRAD, 0.25);
    let lnt_min = spyres_math::log(s.t_1);
    let lnt_max = spyres_math::log(tmax);
    // `get_T_estimate` (`star/private/rsp_build.f90:659-695`): both bracket
    // residuals are evaluated and `safe_root_with_brackets` runs
    // unconditionally (no ordering or sign check, `num/private/mod_root.f90:42`).
    // Its only `ierr` source is the residual's `EOP`, whose every failure
    // stops the run (`star/private/rsp_relax_env.f90:55-123`), so the
    // estimate always succeeds and the `T4_1*1.2` fallback of `get_T`
    // (`:701-713`, including its `RSP_testing` `Prad` loop) is unreachable.
    s.t_0 = spyres_math::exp(lnt_min);
    let r_min = s.eval_t_residual(model, chem, dc, nzn, n, l)?;
    s.t_0 = spyres_math::exp(lnt_max);
    let r_max = s.eval_t_residual(model, chem, dc, nzn, n, l)?;
    let mut residual_err: Option<StarError> = None;
    // `star/private/rsp_build.f90:678` calls `safe_root_with_brackets` ->
    // `mod_root.f90:42` -> `eval_brent_safe_zero` (ignoring `imax`).
    let root = eval_brent_safe_zero(
        lnt_min,
        lnt_max,
        1.0e-14,
        1.0e-5,
        1.0e-5,
        |lnt| {
            s.t_0 = spyres_math::exp(lnt);
            s.eval_t_residual(model, chem, dc, nzn, n, l).map_err(|e| {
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
                StarError::ConvergenceFailure(format!(
                    "STAH get_T root find: {e}"
                ))
            }));
        }
    };
    s.t_0 = spyres_math::exp(lnt);
    let _ = s.eval_t_residual(model, chem, dc, nzn, n, l)?;
    // `T4_0 = T_0*T_0*T_0*T_0` (`star/private/rsp_build.f90:702`).
    s.t4_0 = spyres_math::pow4(s.t_0);

    loop {
        let (v, out) = eop(model, chem, nzn, s.t_0, s.p_0)?;
        s.v_0 = v;
        (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out.e, out.cp, out.qq, out.op);
        s.cflux(dc, n);
        if s.lc_0 < l {
            break;
        }
        s.t_0 -= 10.0 * (s.lc_0 / l);
        if s.t_0 <= 0.0 {
            return Err(StarError::ConvergenceFailure(String::from(
                "STAH T_0 <= 0 in Lc_loop1",
            )));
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
            let (v, out) = eop(model, chem, nzn, s.t_0, s.p_0)?;
            s.v_0 = v;
            (s.e_0, s.cp_0, s.qq_0, s.op_0) = (out.e, out.cp, out.qq, out.op);
            s.cflux(dc, n);
            if s.lc_0 < l {
                break;
            }
            s.t_0 -= 10.0 * (s.lc_0 / l);
            if s.t_0 <= 0.0 {
                return Err(StarError::ConvergenceFailure(String::from(
                    "STAH T_0 <= 0 in Lc_loop",
                )));
            }
            s.t4_0 = spyres_math::powi_f90(s.t_0, 4);
        }
        s.lr_0 = tt * (s.t4_0 / s.op_0 - s.t4_1 / s.op_1)
            / (1.0
                - spyres_math::libm_log(s.op_0 / s.op_1)
                    / spyres_math::libm_log(s.t4_0 / s.t4_1))
            * l;
        let f2 = (s.lr_0 + s.lc_0) / l - 1.0;
        if f2.abs() < 1.0e-10 || f2 == f1 {
            return Ok(true);
        }
        // Matches upstream `star/private/rsp_build.f90:772` (`D = F2*(T4_0-T4_0)/(F2-F1)`),
        // preserving exact outer-anchor and inner-scale bisection parity.
        #[allow(clippy::eq_op)]
        {
            d = f2 * (s.t4_0 - s.t4_0) / (f2 - f1);
        }
        f1 = f2;
    }
    // `star/private/rsp_build.f90:741-748`: `I > 10000` returns `.false.`,
    // or stops with `mesa_error` under `RSP_testing`.
    if model.controls.rsp.testing {
        return Err(StarError::ConvergenceFailure(format!(
            "STAH get_T failed at N={n}, T_0={}",
            s.t_0
        )));
    }
    Ok(false)
}

/// Inner-loop retry and failure guard (`STAH::failed` in
/// `star/private/rsp_build.f90:781-790`).
///
/// # Errors
/// Returns [`StarError::ConvergenceFailure`] once `adjusting_dmn` is false,
/// `dmn_cnt > 1`, or `ig > 54`.
pub(crate) fn stah_failed(
    adjusting_dmn: bool,
    dmn_cnt: usize,
    ig: &mut usize,
    dmn: &mut f64,
    n: usize,
    igr_0: f64,
) -> Result<(), StarError> {
    if !adjusting_dmn || dmn_cnt > 1 || *ig > 54 {
        return Err(StarError::ConvergenceFailure(format!(
            "STAH: no convergence in STA inner loop at zone {n} (IGR = {igr_0})"
        )));
    }
    *ig += 1;
    *dmn *= 0.25;
    *dmn -= *dmn / 1.0e3;
    Ok(())
}

/// Shifts retained envelope zones down by `n` (`STAH::change_NZN` in
/// `star/private/rsp_build.f90:814-834`).
pub(crate) fn stah_change_nzn(
    grid: &mut RspEnvGrid,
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

#[cfg(test)]
mod tests {
    use super::{stah_change_nzn, stah_failed, RspEnvGrid};
    use crate::controls::StarError;

    #[test]
    fn stah_failed_retries_then_errors_at_limit() {
        let mut ig = 54_usize;
        let mut dmn = 1.0_f64;
        stah_failed(true, 1, &mut ig, &mut dmn, 7, 1.5).expect("retry allowed");
        assert_eq!(ig, 55);
        assert_eq!(dmn.to_bits(), (0.25_f64 - 0.25_f64 / 1.0e3).to_bits());

        let err = stah_failed(true, 1, &mut ig, &mut dmn, 7, 1.5)
            .expect_err("ig > 54 must fail");
        assert!(matches!(
            err,
            StarError::ConvergenceFailure(ref m)
                if m.contains("zone 7 (IGR = 1.5)")
        ));
        assert!(stah_failed(false, 1, &mut 0, &mut dmn, 3, 0.5).is_err());
        assert!(stah_failed(true, 2, &mut 0, &mut dmn, 3, 0.5).is_err());
    }

    #[test]
    fn stah_change_nzn_shifts_all_envelope_arrays() {
        let mut grid = RspEnvGrid::new(5);
        let mut w_face = vec![0.0_f64; 7];
        for i in 1..=5 {
            let v = f64::from(u32::try_from(i).expect("idx"));
            grid.r[i] = 10.0 + v;
            grid.p[i] = 20.0 + v;
            grid.vol[i] = 30.0 + v;
            grid.e[i] = 40.0 + v;
            grid.t[i] = 50.0 + v;
            grid.k[i] = 60.0 + v;
            grid.m[i] = 70.0 + v;
            grid.dm[i] = 80.0 + v;
            grid.dm_bar[i] = 90.0 + v;
            grid.hp_face[i] = 100.0 + v;
            grid.y_face[i] = 110.0 + v;
            grid.cps[i] = 120.0 + v;
            grid.qqs[i] = 130.0 + v;
            grid.lc[i] = 140.0 + v;
            grid.lr[i] = 150.0 + v;
            w_face[i] = 160.0 + v;
        }
        let nzn = stah_change_nzn(&mut grid, &mut w_face, 2);
        assert_eq!(nzn, 3);
        assert_eq!(grid.nzn, 3);
        for i in 1..=3 {
            let shifted = f64::from(u32::try_from(i + 2).expect("idx"));
            assert_eq!(grid.r[i].to_bits(), (10.0 + shifted).to_bits());
            assert_eq!(grid.p[i].to_bits(), (20.0 + shifted).to_bits());
            assert_eq!(grid.vol[i].to_bits(), (30.0 + shifted).to_bits());
            assert_eq!(grid.e[i].to_bits(), (40.0 + shifted).to_bits());
            assert_eq!(grid.t[i].to_bits(), (50.0 + shifted).to_bits());
            assert_eq!(grid.k[i].to_bits(), (60.0 + shifted).to_bits());
            assert_eq!(grid.m[i].to_bits(), (70.0 + shifted).to_bits());
            assert_eq!(grid.dm[i].to_bits(), (80.0 + shifted).to_bits());
            assert_eq!(grid.dm_bar[i].to_bits(), (90.0 + shifted).to_bits());
            assert_eq!(grid.hp_face[i].to_bits(), (100.0 + shifted).to_bits());
            assert_eq!(grid.y_face[i].to_bits(), (110.0 + shifted).to_bits());
            assert_eq!(grid.cps[i].to_bits(), (120.0 + shifted).to_bits());
            assert_eq!(grid.qqs[i].to_bits(), (130.0 + shifted).to_bits());
            assert_eq!(grid.lc[i].to_bits(), (140.0 + shifted).to_bits());
            assert_eq!(grid.lr[i].to_bits(), (150.0 + shifted).to_bits());
            assert_eq!(w_face[i].to_bits(), (160.0 + shifted).to_bits());
        }
    }
}
