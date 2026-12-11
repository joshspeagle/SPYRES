// SPDX-License-Identifier: GPL-3.0-or-later
//! Reaction-network electrostatic screening (`net_screen.f90` lines 1–529).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::NuclideCatalog;
use spyres_const::{LN10, ONE_THIRD, PI, TWO_13};
use spyres_math::{cospi, sinpi};
use spyres_rates::{
    screen_chugunov, screen_salpeter, ScreenEval, ScreenInfo, Screening,
    ScreeningMode,
};

use crate::screen_combo::set_combo_screen_rates;
use crate::types::{
    NetError, NetGeneralInfo, ScreenPairParams, ICO55, ICO57, IH2,
};

/// Initializes cached `(A, Z)` screening parameters for every reaction in `g`
/// (`make_screening_tables` / `screen_net(..., init=.true., ...)` in
/// `net/private/net_screen.f90:36-123`).
///
/// # Errors
/// Returns [`NetError`] if any reaction has `id == 0` or references an
/// unknown nuclide ID.
pub fn try_init_screening_tables(
    g: &mut NetGeneralInfo,
) -> Result<(), NetError> {
    let nuclides = NuclideCatalog::builtin_ref();
    let req_nuclide = |cid: usize| {
        nuclides
            .get_by_id(cid)
            .ok_or_else(|| NetError::InvalidReactionOrIso(format!("id={cid}")))
    };
    for i in 0..g.num_reactions {
        if g.reactions[i].id == 0 {
            return Err(NetError::InvalidReactionOrIso(format!(
                "reaction '{}' has id=0 in make_screening_tables (net/private/net_screen.f90:88)",
                g.reactions[i].name
            )));
        }
        let sinfo = g.reactions[i].screening_isos;
        if sinfo[2] > 0 {
            try_init_screen_triple(
                nuclides,
                &mut g.screen_params[i],
                sinfo[0] as usize,
                sinfo[1] as usize,
                sinfo[2] as usize,
            )?;
        } else if sinfo[1] > 0 {
            let e1 = req_nuclide(sinfo[0] as usize)?;
            let e2 = req_nuclide(sinfo[1] as usize)?;
            g.screen_params[i] = init_az_info(
                e1.z_plus_n as f64,
                e1.z as f64,
                e2.z_plus_n as f64,
                e2.z as f64,
            );
        }
    }
    Ok(())
}

/// Initializes cached `(A, Z)` screening parameters for every reaction in `g`
/// (`make_screening_tables` in `net/private/net_screen.f90`).
///
/// Prefer [`try_init_screening_tables`] when propagating invalid nuclide/reaction
/// errors cleanly.
///
/// # Panics
/// Panics if a reaction references an unknown nuclide ID or has `id == 0`.
pub fn init_screening_tables(g: &mut NetGeneralInfo) {
    if let Err(err) = try_init_screening_tables(g) {
        panic!("init_screening_tables: {err}");
    }
}

fn try_init_screen_triple(
    nuclides: &NuclideCatalog,
    slot: &mut ScreenPairParams,
    mut i1: usize,
    mut i2: usize,
    mut i3: usize,
) -> Result<(), NetError> {
    let req_nuclide = |cid: usize| {
        nuclides
            .get_by_id(cid)
            .ok_or_else(|| NetError::InvalidReactionOrIso(format!("id={cid}")))
    };
    let mut e1 = req_nuclide(i1)?;
    let mut e2 = req_nuclide(i2)?;
    let mut e3 = req_nuclide(i3)?;
    if e2.z == 0 {
        if e1.z == 0 {
            return Ok(());
        }
        std::mem::swap(&mut i1, &mut i2);
        std::mem::swap(&mut e1, &mut e2);
    }
    if e3.z == 0 {
        std::mem::swap(&mut i1, &mut i3);
        std::mem::swap(&mut e1, &mut e3);
    }
    let a1 = e1.z_plus_n as f64;
    let z1 = e1.z as f64;
    let a2 = e2.z_plus_n as f64;
    let z2 = e2.z as f64;
    let a3 = e3.z_plus_n as f64;
    let z3 = e3.z as f64;
    *slot = init_az_info(a2, z2, a3, z3);
    if z1 == 0.0 {
        return Ok(());
    }
    *slot = init_az_info(a1, z1, a2 + a3, z2 + z3);
    Ok(())
}

#[must_use]
fn init_az_info(a1: f64, z1: f64, a2: f64, z2: f64) -> ScreenPairParams {
    if z1 <= 0.0 || z2 <= 0.0 {
        return ScreenPairParams::default();
    }
    let z12 = z1 + z2;
    let zs13 = spyres_math::pow(z12, ONE_THIRD);
    let zs13inv = 1.0 / zs13;
    let zhat = spyres_math::pow(z12, 5.0 / 3.0)
        - spyres_math::pow(z1, 5.0 / 3.0)
        - spyres_math::pow(z2, 5.0 / 3.0);
    let zhat2 = spyres_math::pow(z12, 5.0 / 12.0)
        - spyres_math::pow(z1, 5.0 / 12.0)
        - spyres_math::pow(z2, 5.0 / 12.0);
    // Preserve gfortran `maxsd 1d-99, z1*z2/z12` operand order (`rates/private/screen5.f90:57`).
    let lzav =
        (5.0 / 3.0) * spyres_math::log(f_max_mesa(z1 * z2 / z12, 1.0e-99));
    let aznut =
        spyres_math::pow(z1 * z1 * z2 * z2 * a1 * a2 / (a1 + a2), ONE_THIRD);
    ScreenPairParams {
        zs13,
        zhat,
        zhat2,
        lzav,
        aznut,
        zs13inv,
    }
}

/// Applies plasma electrostatic screening and compound branch weighting across
/// all network reactions (`screen_net` in `net/private/net_screen.f90`).
///
/// `screening` is the `screening_mode` formula, or the installed
/// `other_screening` hook, which replaces it for every pair
/// (`rates/public/rates_lib.f90:632-633, 837-838`).
///
/// # Errors
/// Returns [`NetError`] if the `other_screening` hook fails, or if it would
/// read the screening context that upstream leaves unset at `zbar == 0`
/// (`rates/private/screen.f90:55`, `#169`).
#[allow(clippy::too_many_arguments)]
pub fn screen_net<'s>(
    g: &NetGeneralInfo,
    y: &[f64],
    temp: f64,
    den: f64,
    log_t: f64,
    log_rho: f64,
    rate_raw: &[f64],
    rate_raw_dt: &[f64],
    rate_raw_drho: &[f64],
    rate_screened: &mut [f64],
    rate_screened_dt: &mut [f64],
    rate_screened_drho: &mut [f64],
    screening: impl Into<Screening<'s>>,
    zbar: f64,
    abar: f64,
    z2bar: f64,
) -> Result<(), NetError> {
    let screening: Screening<'s> = screening.into();
    // `screen_set_context` (`net/private/net_screen.f90:79-82`); only the
    // `other_screening` hook reads the context, since the built-in formulas
    // below recompute what they need from the cell state.
    let sc = if screening.other.is_some() {
        ScreenInfo::set_context(
            temp,
            den,
            log_t,
            log_rho,
            zbar,
            abar,
            z2bar,
            screening.is_no_screening(),
            y,
            &g.z158,
        )
    } else {
        None
    };
    let ctx = PairContext {
        temp,
        den,
        log_t,
        zbar,
        abar,
        z2bar,
        screening,
        sc: sc.as_ref(),
    };
    let nuclides = NuclideCatalog::builtin_ref();
    let req_nuclide = |cid: usize| {
        nuclides
            .get_by_id(cid)
            .ok_or_else(|| NetError::InvalidReactionOrIso(format!("id={cid}")))
    };
    for i in 0..g.num_reactions {
        if g.reactions[i].id == 0 {
            return Err(NetError::InvalidReactionOrIso(format!(
                "reaction '{}' has id=0 in screen_net (net/private/net_screen.f90:88)",
                g.reactions[i].name
            )));
        }
        let sinfo = g.reactions[i].screening_isos;
        if sinfo[2] > 0 {
            let sc = eval_screen_triple(
                g,
                nuclides,
                i,
                sinfo[0] as usize,
                sinfo[1] as usize,
                sinfo[2] as usize,
                &ctx,
            )?;
            set_rate_screening(
                i,
                sc,
                rate_raw,
                rate_raw_dt,
                rate_raw_drho,
                rate_screened,
                rate_screened_dt,
                rate_screened_drho,
            );
        } else if sinfo[1] > 0 {
            let e1 = req_nuclide(sinfo[0] as usize)?;
            let e2 = req_nuclide(sinfo[1] as usize)?;
            let sc = eval_screening_pair(
                g,
                i,
                sinfo[0] as usize,
                e1.z_plus_n as f64,
                e1.z as f64,
                sinfo[1] as usize,
                e2.z_plus_n as f64,
                e2.z as f64,
                &ctx,
            )?;
            set_rate_screening(
                i,
                sc,
                rate_raw,
                rate_raw_dt,
                rate_raw_drho,
                rate_screened,
                rate_screened_dt,
                rate_screened_drho,
            );
        } else {
            rate_screened[i] = rate_raw[i];
            rate_screened_dt[i] = rate_raw_dt[i];
            rate_screened_drho[i] = rate_raw_drho[i];
        }
    }

    set_combo_screen_rates(
        g,
        y,
        rate_raw,
        rate_raw_dt,
        rate_raw_drho,
        rate_screened,
        rate_screened_dt,
        rate_screened_drho,
    )?;

    let nrattab = crate::rate_cache::global_logttab().len();
    if nrattab > 1 && (log_t < g.log_tcut_lim || log_t <= g.log_tcut_lo) {
        if log_t <= g.log_tcut_lo {
            for i in 0..g.num_reactions {
                if g.weak_reaction_index[i] > 0 {
                    continue;
                }
                rate_screened[i] = 0.0;
                rate_screened_dt[i] = 0.0;
                rate_screened_drho[i] = 0.0;
            }
        } else {
            let mut tfactor =
                (log_t - g.log_tcut_lo) / (g.log_tcut_lim - g.log_tcut_lo);
            // Reproduces upstream `Tfactor` overwrite before `sinpi(Tfactor*Tfactor)`
            // (`net/private/net_screen.f90:142-143`; deferred `#1228`).
            tfactor = 0.5 * (1.0 - cospi(tfactor * tfactor));
            let dtfactordt = 0.5 * PI * sinpi(tfactor * tfactor) * 2.0
                / ((g.log_tcut_lim - g.log_tcut_lo) * temp * LN10);
            for i in 0..g.num_reactions {
                if g.weak_reaction_index[i] > 0 {
                    continue;
                }
                rate_screened_dt[i] = tfactor * rate_screened_dt[i]
                    + dtfactordt * rate_screened[i];
                rate_screened_drho[i] *= tfactor;
                rate_screened[i] *= tfactor;
            }
        }
    }

    Ok(())
}

// Note: 0-based `i: usize` in `screen_net` satisfies `i < g.num_reactions`,
// corresponding to valid 1-based `i > 0` in `net_screen.f90:212`.
#[allow(clippy::too_many_arguments)]
fn set_rate_screening(
    i: usize,
    sc: ScreenEval,
    rate_raw: &[f64],
    rate_raw_dt: &[f64],
    rate_raw_drho: &[f64],
    rate_screened: &mut [f64],
    rate_screened_dt: &mut [f64],
    rate_screened_drho: &mut [f64],
) {
    rate_screened[i] = rate_raw[i] * sc.scor;
    rate_screened_dt[i] = rate_raw_dt[i] * sc.scor + rate_raw[i] * sc.dscor_dt;
    rate_screened_drho[i] =
        rate_raw_drho[i] * sc.scor + rate_raw[i] * sc.dscor_dd;
}

#[allow(clippy::too_many_arguments)]
fn eval_screen_triple(
    g: &NetGeneralInfo,
    nuclides: &NuclideCatalog,
    jscr: usize,
    mut i1: usize,
    mut i2: usize,
    mut i3: usize,
    ctx: &PairContext<'_, '_>,
) -> Result<ScreenEval, NetError> {
    let req_nuclide = |cid: usize| {
        nuclides
            .get_by_id(cid)
            .ok_or_else(|| NetError::InvalidReactionOrIso(format!("id={cid}")))
    };
    let mut e1 = req_nuclide(i1)?;
    let mut e2 = req_nuclide(i2)?;
    let mut e3 = req_nuclide(i3)?;
    if e2.z == 0 {
        if e1.z == 0 {
            // Upstream `net/private/net_screen.f90:270` (`#1228`) returns early
            // without assigning `rate_screened(i)` for `n + n + A`, leaving the
            // caller array unset (#169).
            return Err(NetError::IntegrationError(format!(
                "eval_screen_triple: unset rate_screened for n + n + A reaction '{}' (#169; deferred #1228)",
                g.reactions[jscr].name
            )));
        }
        std::mem::swap(&mut i1, &mut i2);
        std::mem::swap(&mut e1, &mut e2);
    }
    if e3.z == 0 {
        std::mem::swap(&mut i1, &mut i3);
        std::mem::swap(&mut e1, &mut e3);
    }
    let a1 = e1.z_plus_n as f64;
    let z1 = e1.z as f64;
    let a2 = e2.z_plus_n as f64;
    let z2 = e2.z as f64;
    let a3 = e3.z_plus_n as f64;
    let z3 = e3.z as f64;

    let sc2 = eval_screening_pair(g, jscr, i2, a2, z2, i3, a3, z3, ctx)?;
    if z1 == 0.0 {
        return Ok(sc2);
    }
    let sc1 =
        eval_screening_pair(g, jscr, i1, a1, z1, 0, a2 + a3, z2 + z3, ctx)?;
    Ok(ScreenEval {
        scor: sc1.scor * sc2.scor,
        dscor_dt: sc1.scor * sc2.dscor_dt + sc1.dscor_dt * sc2.scor,
        dscor_dd: sc1.scor * sc2.dscor_dd + sc1.dscor_dd * sc2.scor,
    })
}

/// Cell state and screening choice shared by every pair in one
/// `screen_net` call (the `sc` argument and the host-associated
/// `screening_mode` of `net/private/net_screen.f90:157-206`).
struct PairContext<'s, 'c> {
    temp: f64,
    den: f64,
    log_t: f64,
    zbar: f64,
    abar: f64,
    z2bar: f64,
    screening: Screening<'s>,
    sc: Option<&'c ScreenInfo>,
}

#[allow(clippy::too_many_arguments)]
fn eval_screening_pair(
    g: &NetGeneralInfo,
    jscr: usize,
    cid1: usize,
    a1: f64,
    z1: f64,
    cid2: usize,
    a2: f64,
    z2: f64,
    ctx: &PairContext<'_, '_>,
) -> Result<ScreenEval, NetError> {
    let PairContext {
        temp,
        den,
        log_t,
        zbar,
        abar,
        z2bar,
        screening,
        sc,
    } = *ctx;
    let screening_mode = screening.mode;
    if cid1 > 0 && cid2 > 0 {
        // Explicit bounds guard for invalid nuclide IDs (`net/private/net_screen.f90:181`; deferred `#169`).
        let i1 = *g.net_iso.get(cid1).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!(
                "screening_pair: unknown nuclide id {cid1}"
            ))
        })?;
        let i2 = *g.net_iso.get(cid2).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!(
                "screening_pair: unknown nuclide id {cid2}"
            ))
        })?;
        if (i1 == 0 || i2 == 0)
            && g.doing_approx21
            && !(cid1 == ICO55
                || cid1 == ICO57
                || cid2 == ICO55
                || cid2 == ICO57
                // Reproduces upstream duplicate `cid2 == ih2` branch condition
                // (`net/private/net_screen.f90:189`; deferred `#1228`).
                || cid2 == IH2)
        {
            return Ok(ScreenEval::UNSCREENED);
        }
    }
    if log_t < g.log_tcut_lo {
        return Ok(ScreenEval {
            scor: 0.0,
            dscor_dt: 0.0,
            dscor_dd: 0.0,
        });
    }
    // `screen_pair` (`rates/public/rates_lib.f90:837-838`): the installed
    // hook replaces the formula, before any charge or `zbar` check.
    if let Some(hook) = screening.other {
        // Upstream passes an unset `Screen_Info` at `zbar == 0`
        // (`rates/private/screen.f90:55`): explicit error, deferred `#826`.
        let sc = sc.ok_or_else(|| {
            NetError::IntegrationError(String::from(
                "other_screening: the screening context is unset at zbar = 0 \
                 (rates/private/screen.f90:55); upstream passes an undefined \
                 Screen_Info (#169, #826)",
            ))
        })?;
        return hook.other_screening(sc, z1, z2, a1, a2).map_err(|e| {
            NetError::IntegrationError(format!(
                "screen_pair failed in screening_pair: other_screening: {e}"
            ))
        });
    }
    if screening_mode == ScreeningMode::NoScreening
        || zbar == 0.0
        || z1 <= 0.0
        || z2 <= 0.0
    {
        return Ok(ScreenEval::UNSCREENED);
    }
    Ok(match screening_mode {
        ScreeningMode::NoScreening => ScreenEval::UNSCREENED,
        ScreeningMode::Salpeter => {
            screen_salpeter(temp, den, zbar, abar, z2bar, z1, z2)
        }
        ScreeningMode::Extended => fxt_screen5_with_params(
            temp,
            den,
            zbar,
            abar,
            z2bar,
            z1,
            z2,
            &g.screen_params[jscr],
        ),
        ScreeningMode::Chugunov => {
            screen_chugunov(temp, den, zbar, abar, a1, z1, a2, z2)
        }
    })
}

#[allow(clippy::too_many_arguments, clippy::similar_names)]
fn fxt_screen5_with_params(
    temp: f64,
    den: f64,
    zbar: f64,
    abar: f64,
    z2bar: f64,
    z1: f64,
    z2: f64,
    p: &ScreenPairParams,
) -> ScreenEval {
    if z1 <= 0.0 || z2 <= 0.0 {
        return ScreenEval::UNSCREENED;
    }
    let ytot = spyres_math::f_div_mesa(1.0, abar);
    let rr_ctx = spyres_math::f_mul_mesa(den, ytot);
    let tempi = spyres_math::f_div_mesa(1.0, temp);
    let dtempidt = spyres_math::f_mul_mesa(-tempi, tempi);
    let deni = spyres_math::f_div_mesa(1.0, den);
    let zsum = spyres_math::f_add_mesa(z2bar, zbar);
    let pp = spyres_math::f_sqrt_mesa(spyres_math::f_mul_mesa(
        spyres_math::f_mul_mesa(rr_ctx, tempi),
        zsum,
    ));
    let qq_ctx =
        spyres_math::f_mul_mesa(spyres_math::f_div_mesa(0.5, pp), zsum);
    let dppdt = qq_ctx * rr_ctx * dtempidt;
    let dppdd = qq_ctx * ytot * tempi;
    let qlam0z = 1.88e8 * tempi * pp;
    let qlam0zdt = 1.88e8 * (dtempidt * pp + tempi * dppdt);
    let qlam0zdd = 1.88e8 * tempi * dppdd;
    let taufac = ONE_THIRD * 4.248_719e3 * spyres_math::pow(tempi, ONE_THIRD);
    let taufacdt = -ONE_THIRD * taufac * tempi;
    let xni = spyres_math::pow(rr_ctx * zbar, ONE_THIRD);
    let dxnidd = ONE_THIRD * xni * deni;
    let aa = 2.27493e5 * tempi * xni;
    let daadt = 2.27493e5 * dtempidt * xni;
    let daadd = 2.27493e5 * tempi * dxnidd;

    let bb = z1 * z2;
    let mut gamp = aa;
    let mut gampdt = daadt;
    let mut gampdd = daadd;

    let qq = TWO_13 * bb * p.zs13inv;
    let mut gamef = qq * gamp;
    let mut gamefdt = qq * gampdt;
    let mut gamefdd = qq * gampdd;

    let tau12 = taufac * p.aznut;
    let tau12dt = taufacdt * p.aznut;

    let inv_tau = 1.0 / tau12;
    let mut alph12 = gamef * inv_tau;
    let mut alph12dt = (gamefdt - alph12 * tau12dt) * inv_tau;
    let mut alph12dd = gamefdd * inv_tau;

    if alph12 > 1.6 {
        alph12 = 1.6;
        alph12dt = 0.0;
        alph12dd = 0.0;
        gamef = alph12 * tau12;
        gamefdt = alph12 * tau12dt;
        gamefdd = 0.0;
        let q_lim = p.zs13 / (TWO_13 * bb);
        gamp = gamef * q_lim;
        gampdt = gamefdt * q_lim;
        gampdd = 0.0;
    }

    let h12w = bb * qlam0z;
    let dh12wdt = bb * qlam0zdt;
    let dh12wdd = bb * qlam0zdd;

    let mut h12 = h12w;
    let mut dh12dt = dh12wdt;
    let mut dh12dd = dh12wdd;

    if gamef > 0.3 {
        let gamp14 = spyres_math::pow(gamp, 0.25);
        let inv_gamp = 1.0 / gamp;
        let q_g14 = 0.25 * gamp14 * inv_gamp;
        let gamp14dt = q_g14 * gampdt;
        let gamp14dd = q_g14 * gampdd;

        let cc = 0.896434 * gamp * p.zhat
            - 3.44740 * gamp14 * p.zhat2
            - 0.5551 * (spyres_math::log(gamp) + p.lzav)
            - 2.996;
        let dccdt = 0.896434 * gampdt * p.zhat
            - 3.44740 * gamp14dt * p.zhat2
            - 0.5551 * inv_gamp * gampdt;
        let dccdd = 0.896434 * gampdd * p.zhat
            - 3.44740 * gamp14dd * p.zhat2
            - 0.5551 * inv_gamp * gampdd;

        let a3 = alph12 * alph12 * alph12;
        let da3 = 3.0 * alph12 * alph12;

        let qq_a = 0.014 + 0.0128 * alph12;
        let dqqdt = 0.0128 * alph12dt;
        let dqqdd = 0.0128 * alph12dd;

        let rr = 5.0 / 32.0 - alph12 * qq_a;
        let drrdt = -(alph12dt * qq_a + alph12 * dqqdt);
        let drrdd = -(alph12dd * qq_a + alph12 * dqqdd);

        let ss = tau12 * rr;
        let dssdt = tau12dt * rr + tau12 * drrdt;
        let dssdd = tau12 * drrdd;

        let tt = -0.0098 + 0.0048 * alph12;
        let dttdt = 0.0048 * alph12dt;
        let dttdd = 0.0048 * alph12dd;

        let uu = 0.0055 + alph12 * tt;
        let duudt = alph12dt * tt + alph12 * dttdt;
        let duudd = alph12dd * tt + alph12 * dttdd;

        let vv = gamef * alph12 * uu;
        let dvvdt = gamefdt * alph12 * uu
            + gamef * alph12dt * uu
            + gamef * alph12 * duudt;
        let dvvdd = gamefdd * alph12 * uu
            + gamef * alph12dd * uu
            + gamef * alph12 * duudd;

        h12 = cc - a3 * (ss + vv);
        let r_sv = da3 * (ss + vv);
        dh12dt = dccdt - r_sv * alph12dt - a3 * (dssdt + dvvdt);
        dh12dd = dccdd - r_sv * alph12dd - a3 * (dssdd + dvvdd);

        let rr_lg = 1.0 - 0.0562 * a3;
        let ss_lg = -0.0562 * da3;
        let (xlgfac, dxlgfacdt, dxlgfacdd) = if rr_lg >= 0.77 {
            (rr_lg, ss_lg * alph12dt, ss_lg * alph12dd)
        } else {
            (0.77, 0.0, 0.0)
        };
        h12 += spyres_math::log(xlgfac);
        let inv_xlg = 1.0 / xlgfac;
        dh12dt += inv_xlg * dxlgfacdt;
        dh12dd += inv_xlg * dxlgfacdd;

        if gamef <= 0.8 {
            let dgamma = 1.0 / (0.8 - 0.3);
            let rr_b = dgamma * (0.8 - gamef);
            let drrdt_b = -dgamma * gamefdt;
            let drrdd_b = -dgamma * gamefdd;
            let ss_b = dgamma * (gamef - 0.3);
            let dssdt_b = dgamma * gamefdt;
            let dssdd_b = dgamma * gamefdd;
            let vv_b = h12;
            h12 = h12w * rr_b + vv_b * ss_b;
            dh12dt = dh12wdt * rr_b
                + h12w * drrdt_b
                + dh12dt * ss_b
                + vv_b * dssdt_b;
            dh12dd = dh12wdd * rr_b
                + h12w * drrdd_b
                + dh12dd * ss_b
                + vv_b * dssdd_b;
        }
    }

    // Match gfortran `minsd 300d0, h12` then `maxsd 0d0, h12` (`rates/private/screen5.f90:268`).
    h12 = f_max_mesa(f_min_mesa(h12, 300.0), 0.0);
    let scor = spyres_math::exp(h12);
    let (dscor_dt, dscor_dd) = if h12 == 300.0 {
        (0.0, 0.0)
    } else {
        (scor * dh12dt, scor * dh12dd)
    };
    ScreenEval {
        scor,
        dscor_dt,
        dscor_dd,
    }
}
