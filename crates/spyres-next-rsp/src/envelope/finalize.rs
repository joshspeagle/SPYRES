// SPDX-License-Identifier: GPL-3.0-or-later
//! Finalization of the static `RSP` envelope (`cleanup_for_LINA`,
//! `copy_results`, `finish_build_rsp_model`, and `set_star_vars_rsp`).

use spyres_const::{CRAD, PI};

use super::{
    vol_shell_qp, BuildScalars, DerivedConsts, EnvelopeError, EnvelopeGrid,
    EnvelopeModel, MesaRanmar, F_EDD_ISOTROPIC,
};
use crate::micro::RspMicro;
use crate::params::RspParams;

/// Normalizes `dq[0..nz]` and fills `q[0..nz]` (surface-to-center enclosed
/// mass fraction), matching `star_utils.f90:712-752`.
fn set_dq_q_and_m(
    dq: &mut [f64],
    q: &mut [f64],
    m: &mut [f64],
    dm: &mut [f64],
    m_center: f64,
    xmstar: f64,
) -> Result<(), EnvelopeError> {
    let nz = dq.len();
    let sum_dq: f64 = dq.iter().sum();
    if !(sum_dq > 0.0 && sum_dq.is_finite()) {
        return Err(EnvelopeError::InvalidInput(format!(
            "bad sum(dq) = {sum_dq}"
        )));
    }
    for d in dq.iter_mut() {
        *d /= sum_dq;
    }
    q[0] = 1.0;
    for k in 1..nz {
        q[k] = q[k - 1] - dq[k - 1];
    }
    for k in 0..nz {
        m[k] = m_center + q[k] * xmstar;
        dm[k] = dq[k] * xmstar;
    }
    Ok(())
}

/// Fills `dm_bar[0..nz]` using MESA's `RSP` convention
/// (`star/private/star_utils.f90:651-666`).
fn set_dm_bar_rsp(dm: &[f64], dm_bar: &mut [f64]) {
    let nz = dm.len();
    for k in 1..nz - 1 {
        dm_bar[k] = f64::midpoint(dm[k - 1], dm[k]);
    }
    dm_bar[0] = 0.5 * dm[0];
    dm_bar[nz - 1] = f64::midpoint(dm[nz - 2], dm[nz - 1]);
}

/// Runs `cleanup_for_LINA` (`star/private/rsp_def.f90:719-782`) +
/// `copy_results` (`:778-861`) rounding on `grid`, returning rounded
/// `r_center` and `m_center`.
#[allow(clippy::many_single_char_names)]
pub(super) fn cleanup_grid(
    dc: &DerivedConsts,
    scalars: &mut BuildScalars,
    grid: &mut EnvelopeGrid,
) -> Result<(), EnvelopeError> {
    let nzn = grid.nzn;
    if nzn < 2 {
        return Err(EnvelopeError::InvalidInput(format!(
            "cleanup_for_LINA requires nzn >= 2, got {nzn}"
        )));
    }
    let mut dq = vec![0.0_f64; nzn];
    let mut q = vec![0.0_f64; nzn];
    let mut m = vec![0.0_f64; nzn];
    let mut dm = vec![0.0_f64; nzn];
    let mut dm_bar = vec![0.0_f64; nzn];
    let mut r = vec![0.0_f64; nzn];
    let mut t = vec![0.0_f64; nzn];
    let mut et = vec![0.0_f64; nzn];
    let mut rho = vec![0.0_f64; nzn];

    for i in 1..=nzn {
        let k = nzn - i;
        m[k] = grid.m[i];
        dq[k] = spyres_math::f_div_mesa(grid.dm[i], scalars.xmstar);
        r[k] = grid.r[i];
        t[k] = grid.t[i];
        let w = spyres_math::f_sqrt_mesa(grid.et[i]);
        et[k] = spyres_math::f_mul_mesa(w, w);
    }
    dq[nzn - 1] = spyres_math::f_div_mesa(
        spyres_math::f_sub_mesa(m[nzn - 1], scalars.m_center),
        scalars.xmstar,
    );
    set_dq_q_and_m(
        &mut dq,
        &mut q,
        &mut m,
        &mut dm,
        scalars.m_center,
        scalars.xmstar,
    )?;
    set_dm_bar_rsp(&dm, &mut dm_bar);

    for i in 1..=nzn {
        let k = nzn - i;
        let w = spyres_math::f_sqrt_mesa(et[k]);
        et[k] = spyres_math::f_mul_mesa(w, w);
        r[k] = spyres_math::exp(spyres_math::log(r[k]));
        t[k] = spyres_math::exp(spyres_math::log(t[k]));
    }
    for i in 1..=nzn {
        let k = nzn - i;
        let vol = if i == 1 {
            dc.p43 / dm[k]
                * (spyres_math::pow3(r[k])
                    - spyres_math::pow3(scalars.r_center))
        } else {
            vol_shell_qp(dc.p43 / dm[k], r[k], r[k + 1])
        };
        rho[k] = spyres_math::exp(spyres_math::log(1.0 / vol));
        let vol_rev = 1.0 / rho[k];
        if i == 1 {
            scalars.r_center = spyres_math::pow(
                spyres_math::pow3(r[k]) - vol_rev * dm[k] / dc.p43,
                1.0 / 3.0,
            );
        }
    }
    scalars.m_center = scalars.mstar - scalars.xmstar;

    for i in 1..=nzn {
        let k = nzn - i;
        grid.m[i] = m[k];
        grid.dm[i] = dm[k];
        grid.dm_bar[i] = dm_bar[k];
        grid.r[i] = r[k];
        grid.vol[i] = 1.0 / rho[k];
        grid.t[i] = t[k];
        grid.et[i] = et[k];
    }
    Ok(())
}

/// Converts a finalized `EnvelopeGrid` into MESA's 0-based surface-to-center
/// [`EnvelopeModel`] following `finish_build_rsp_model` + `set_star_vars_rsp` +
/// `init_hyd::eval_vars` (`star/private/rsp_def.f90:440-586`,
/// `star/private/rsp.f90:154-201`).
#[allow(clippy::many_single_char_names, clippy::too_many_lines)]
pub(super) fn finalize_envelope(
    params: &RspParams,
    micro: &RspMicro,
    dc: &DerivedConsts,
    scalars: &mut BuildScalars,
    rng: MesaRanmar,
    grid: &EnvelopeGrid,
) -> Result<EnvelopeModel, EnvelopeError> {
    let nz = grid.nzn;
    let mut m = vec![0.0_f64; nz];
    let mut dm = vec![0.0_f64; nz];
    let mut dm_bar = vec![0.0_f64; nz];
    let mut dq = vec![0.0_f64; nz];
    let mut q = vec![0.0_f64; nz];
    let mut r = vec![0.0_f64; nz];
    let mut rmid = vec![0.0_f64; nz];
    let mut t = vec![0.0_f64; nz];
    let mut rho = vec![0.0_f64; nz];
    let mut vol = vec![0.0_f64; nz];
    let mut et = vec![0.0_f64; nz];
    let mut lr = vec![0.0_f64; nz];
    let mut lc = vec![0.0_f64; nz];
    let mut l = vec![0.0_f64; nz];
    let mut fr = vec![0.0_f64; nz];
    let mut hp_face = vec![0.0_f64; nz];
    let mut y_face = vec![0.0_f64; nz];

    // `finish_build_rsp_model` (`rsp_def.f90:490-515`, `rsp.f90:165-190`).
    for i in 1..=nz {
        let k = nz - i;
        m[k] = grid.m[i];
        dm[k] = grid.dm[i];
        dm_bar[k] = grid.dm_bar[i];
        r[k] = grid.r[i];
        t[k] = grid.t[i];
        let w = spyres_math::f_sqrt_mesa(grid.et[i]);
        et[k] = spyres_math::f_mul_mesa(w, w);
        lr[k] = grid.lr[i];
        lc[k] = grid.lc[i];
        l[k] = grid.lr[i] + grid.lc[i];
        fr[k] = grid.lr[i] / (4.0 * PI * spyres_math::pow2(r[k]));
        hp_face[k] = grid.hp_face[i];
        y_face[k] = grid.y_face[i];
        if spyres_utils::is_bad(l[k]) {
            return Err(EnvelopeError::InvalidInput(format!(
                "bad L at k={k}: {}",
                l[k]
            )));
        }
        if spyres_utils::is_bad(grid.vol[i]) || grid.vol[i] <= 0.0 {
            return Err(EnvelopeError::InvalidInput(format!(
                "bad Vol at k={k}: {}",
                grid.vol[i]
            )));
        }
        dq[k] = spyres_math::f_div_mesa(dm[k], scalars.xmstar);
    }
    dq[nz - 1] = spyres_math::f_div_mesa(
        spyres_math::f_sub_mesa(m[nz - 1], scalars.m_center),
        scalars.xmstar,
    );
    set_dq_q_and_m(
        &mut dq,
        &mut q,
        &mut m,
        &mut dm,
        scalars.m_center,
        scalars.xmstar,
    )?;

    // `set_star_vars_rsp` (`rsp_def.f90:520-586`).
    let sum_dm = dm.iter().copied().fold(0.0_f64, spyres_math::f_add_mesa);
    for k in 0..nz {
        dq[k] = spyres_math::f_div_mesa(dm[k], sum_dm);
    }
    scalars.xmstar = sum_dm;
    set_dq_q_and_m(
        &mut dq,
        &mut q,
        &mut m,
        &mut dm,
        scalars.m_center,
        scalars.xmstar,
    )?;
    m[0] = scalars.mstar;
    for k in 1..nz {
        dm[k - 1] = dq[k - 1] * scalars.xmstar;
        m[k] = m[k - 1] - dm[k - 1];
    }
    dm[nz - 1] = m[nz - 1] - scalars.m_center;
    set_dm_bar_rsp(&dm, &mut dm_bar);

    for k in 0..nz {
        let r_in = if k + 1 == nz {
            scalars.r_center
        } else {
            r[k + 1]
        };
        let vol_s = dc.p43 / dm[k]
            * (spyres_math::pow3(r[k]) - spyres_math::pow3(r_in));
        rmid[k] = f64::midpoint(r[k], r_in);
        if spyres_utils::is_bad(vol_s) {
            return Err(EnvelopeError::InvalidInput(format!(
                "set_star_vars: bad Vol({k}) = {vol_s}"
            )));
        }
        rho[k] = spyres_math::exp(spyres_math::log(1.0 / vol_s));
        vol[k] = 1.0 / rho[k];
        t[k] = spyres_math::exp(spyres_math::log(t[k]));
        r[k] = spyres_math::exp(spyres_math::log(r[k]));
    }

    // `init_hyd::eval_vars`: 106-bit shell volumes + combined EOS/opacity.
    let mut p = vec![0.0_f64; nz];
    let mut pgas = vec![0.0_f64; nz];
    let mut prad = vec![0.0_f64; nz];
    let mut e = vec![0.0_f64; nz];
    let mut egas = vec![0.0_f64; nz];
    let mut erad = vec![0.0_f64; nz];
    let mut op = vec![0.0_f64; nz];
    let mut cp = vec![0.0_f64; nz];
    let mut qq = vec![0.0_f64; nz];
    let mut csnd = vec![0.0_f64; nz];
    for i in 1..=nz {
        let k = nz - i;
        let t1 = dc.p43 / dm[k];
        vol[k] = if i == 1 {
            t1 * (spyres_math::pow3(r[k]) - spyres_math::pow3(scalars.r_center))
        } else {
            vol_shell_qp(t1, r[k], r[k + 1])
        };
        rho[k] = 1.0 / vol[k];
        let o = micro.eval_t_v(t[k], vol[k])?;
        pgas[k] = o.pgas;
        erad[k] = CRAD * spyres_math::powi_f90(t[k], 4) * vol[k];
        prad[k] = F_EDD_ISOTROPIC * erad[k] / vol[k];
        p[k] = pgas[k] + prad[k];
        egas[k] = o.egas;
        e[k] = o.egas + erad[k];
        op[k] = o.op;
        cp[k] = o.cp;
        qq[k] = o.q;
        csnd[k] = o.csnd;
    }

    let psurf = if params.psurf > 0.0 {
        params.psurf
    } else if params.set_psurf_to_multiple_of_initial_p1 > 0.0 {
        params.set_psurf_to_multiple_of_initial_p1 * p[0]
    } else {
        scalars.psurf_from_atm
    };

    Ok(EnvelopeModel {
        nz,
        ibotom: dc.ibotom,
        mstar: scalars.mstar,
        xmstar: scalars.xmstar,
        m_center: scalars.m_center,
        r_center: scalars.r_center,
        l_center: scalars.l_center,
        teff: params.teff,
        psurf,
        psurf_from_atm: scalars.psurf_from_atm,
        rng,
        m,
        dm,
        dm_bar,
        r,
        rmid,
        v: vec![0.0; nz],
        rho,
        vol,
        t,
        p,
        pgas,
        prad,
        e,
        egas,
        erad,
        et,
        l,
        lr,
        lc,
        fr,
        op,
        cp,
        qq,
        csnd,
        hp_face,
        y_face,
    })
}
