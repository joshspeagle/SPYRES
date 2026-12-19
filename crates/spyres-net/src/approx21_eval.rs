// SPDX-License-Identifier: GPL-3.0-or-later
//! Temperature/density sensitivities (`approx21_dfdt_dfdrho`) and full
//! `approx21` evaluation driver (`eval_net_approx21_procs`).

use spyres_chem::NuclideCatalog;
use spyres_const::{AVO, CLIGHT, QCONV};
use spyres_rates::Screening;

use crate::approx21::{
    approx21_pa_pg_fractions, approx21_weak_rates, Approx21Indices,
};
use crate::approx21_dfdy::approx21_dfdy;
use crate::approx21_dydt::approx21_dydt;
use crate::approx21_eps::{
    approx21_d_epsneu_dy_with_qs, approx21_eps_info_with_qs,
    approx21_eval_ppii_fraction, Approx21PerReactionRates, Approx21ReactionQs,
};
use crate::approx21_special::{
    approx21_special_reactions, try_get_qs_rfe56ec_with_tables,
};
use crate::derivs_support::NetWorkState;
use crate::screen::screen_net;
use crate::types::{
    NetError, NetEvalResult, NetGeneralInfo, APPROX21_CO56_NUM_REACTIONS,
    APPROX21_NUM_REACTIONS, NUM_CATEGORIES,
};

/// Evaluates `approx21_dfdT_dfdRho` (`net/private/net_approx21.f90` lines 2655–2695).
#[allow(clippy::too_many_arguments, clippy::similar_names)]
pub fn approx21_dfdt_dfdrho(
    idx: &Approx21Indices,
    species: usize,
    y: &[f64],
    ratdum: &[f64],
    dratdumdt: &[f64],
    dratdumdd: &[f64],
    mion: &[f64],
    fe56ec_fake_factor_in: f64,
    min_t_for_fe56ec_fake_factor: f64,
    fe56ec_n_neut: i32,
    temp: f64,
    den: f64,
    dfdy: &[f64],
    dfdt: &mut [f64],
    dfdrho: &mut [f64],
    d_epstotal_dy: &mut [f64],
) -> Result<(), NetError> {
    dfdt[..species].fill(0.0);
    approx21_dydt(
        idx,
        y,
        ratdum,
        dratdumdt,
        true,
        fe56ec_fake_factor_in,
        min_t_for_fe56ec_fake_factor,
        fe56ec_n_neut,
        temp,
        den,
        dfdt,
    )?;
    dfdrho[..species].fill(0.0);
    approx21_dydt(
        idx,
        y,
        ratdum,
        dratdumdd,
        true,
        fe56ec_fake_factor_in,
        min_t_for_fe56ec_fake_factor,
        fe56ec_n_neut,
        temp,
        den,
        dfdrho,
    )?;
    let enuc_conv2 = -AVO * CLIGHT * CLIGHT;
    for j in 0..species {
        let mut xx = 0.0_f64;
        for i in 0..species {
            xx += dfdy[i * species + j] * mion[i];
        }
        d_epstotal_dy[j] = xx * enuc_conv2;
    }
    Ok(())
}

/// Evaluates `eval_net_approx21_procs` directly into `w`'s direct-export
/// buffers without allocating a [`NetEvalResult`] (`net/private/net_eval.f90`
/// lines 232–237, 302–440, and 621–672).
///
/// Returns `Some((eps_nuc, d_eps_nuc_dt, d_eps_nuc_drho, eps_neu_total))`;
/// the two derivatives are `None` with `just_dxdt`, where upstream never
/// sets them (`net_eval.f90:384`, #1993). With `rates_only` it returns
/// `None` after leaving the rates in `w`: upstream returns at
/// `net/private/net_eval.f90:204` and sets no energy output (#1993).
#[allow(clippy::too_many_arguments, clippy::type_complexity)]
pub(crate) fn eval_net_approx21_into(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    rates_only: bool,
    just_dxdt: bool,
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    weak_rate_factor: f64,
    screening: Screening<'_>,
    use_3a_fl87: bool,
) -> Result<Option<(f64, Option<f64>, Option<f64>, f64)>, NetError> {
    // The positions the last `approx21` net defined in the run set
    // (`net/private/net_approx21.f90:2981-3159`, #1656).
    let idx = g
        .approx21_positions
        .read()
        .map_err(|e| {
            NetError::IntegrationError(format!(
                "approx21 positions poisoned: {e}"
            ))
        })?
        .ok_or_else(|| {
            NetError::InvalidReactionOrIso(
                "approx21 evaluation before set_approx21 defined its positions"
                    .to_string(),
            )
        })?;
    if idx.plus_co56 != g.add_co56_to_approx21 {
        return Err(NetError::InvalidReactionOrIso(
            "approx21 positions from a net with a different approx21 variant (#1656)".to_string(),
        ));
    }
    let m = g.num_reactions;
    let total_r = if g.add_co56_to_approx21 {
        APPROX21_CO56_NUM_REACTIONS
    } else {
        APPROX21_NUM_REACTIONS
    };
    if w.rate_raw.len() < total_r {
        w.rate_raw.resize(total_r, 0.0);
        w.rate_raw_dt.resize(total_r, 0.0);
        w.rate_raw_drho.resize(total_r, 0.0);
        w.rate_screened.resize(total_r, 0.0);
        w.rate_screened_dt.resize(total_r, 0.0);
        w.rate_screened_drho.resize(total_r, 0.0);
        w.raw_rate.resize(total_r, 0.0);
        w.screened_rate.resize(total_r, 0.0);
        w.eps_nuc_rate.resize(total_r, 0.0);
        w.eps_neu_rate.resize(total_r, 0.0);
    }

    approx21_pa_pg_fractions(
        &idx,
        &mut w.rate_raw,
        &mut w.rate_raw_dt,
        &mut w.rate_raw_drho,
    );
    approx21_weak_rates(
        &idx,
        &mut w.rate_raw,
        &mut w.rate_raw_dt,
        &mut w.rate_raw_drho,
        temp,
        rho,
        ye,
        eta,
        weak_rate_factor,
        g.special_weak_rates.as_deref(),
        |pair| g.user_weak_table(pair),
    )?;

    screen_net(
        g,
        &w.y,
        temp,
        rho,
        log_t,
        log_rho,
        &w.rate_raw[..m],
        &w.rate_raw_dt[..m],
        &w.rate_raw_drho[..m],
        &mut w.rate_screened[..m],
        &mut w.rate_screened_dt[..m],
        &mut w.rate_screened_drho[..m],
        screening,
        zbar,
        abar,
        z2bar,
    )?;

    for i in m..total_r {
        w.rate_screened[i] = w.rate_raw[i];
        w.rate_screened_dt[i] = w.rate_raw_dt[i];
        w.rate_screened_drho[i] = w.rate_raw_drho[i];
    }

    let species = g.num_isos;
    w.ensure_direct_export_len(species);
    w.direct_eps_nuc_categories = [0.0; NUM_CATEGORIES];
    w.direct_dxdt[..species].fill(0.0);
    w.direct_d_eps_nuc_dx[..species].fill(0.0);
    w.direct_d_dxdt_drho[..species].fill(0.0);
    w.direct_d_dxdt_dt[..species].fill(0.0);
    w.direct_d_dxdt_dx[..species * species].fill(0.0);
    if rates_only {
        // Upstream returns here (`net/private/net_eval.f90:204`) with every
        // `intent(out)` energy output undefined (#169, #1993).
        return Ok(None);
    }

    let mut dratdumdy1 = vec![0.0_f64; total_r];
    let mut dratdumdy2 = vec![0.0_f64; total_r];
    let conv_eps_3a = QCONV * w.reaction_q(g, idx.ir3a)?;
    approx21_special_reactions(
        &idx,
        temp,
        rho,
        abar,
        zbar,
        &w.y,
        use_3a_fl87,
        conv_eps_3a,
        &mut w.rate_screened,
        &mut w.rate_screened_dt,
        &mut w.rate_screened_drho,
        &mut dratdumdy1,
        &mut dratdumdy2,
    )?;

    let mut dydt1 = vec![0.0_f64; species];
    approx21_dydt(
        &idx,
        &w.y,
        &w.rate_screened,
        &w.rate_screened,
        false,
        g.fe56ec_fake_factor,
        g.min_t_for_fe56ec_fake_factor,
        g.fe56ec_n_neut,
        temp,
        rho,
        &mut dydt1,
    )?;

    let qs = Approx21ReactionQs::from_caller_tables(
        g,
        &w.caller_reaction_qs,
        &w.caller_reaction_neu_qs,
    )?;
    let rfe56ec_qs = try_get_qs_rfe56ec_with_tables(
        g,
        &w.caller_reaction_qs,
        &w.caller_reaction_neu_qs,
    )?;

    let f_ii = approx21_eval_ppii_fraction(&idx, &w.y, &w.rate_screened);
    let mut per_rxn = Approx21PerReactionRates {
        total_r,
        net_rate_raw: &w.rate_raw,
        raw_rate: &mut w.raw_rate,
        screened_rate: &mut w.screened_rate,
        eps_nuc_rate: &mut w.eps_nuc_rate,
        eps_neu_rate: &mut w.eps_neu_rate,
    };
    let (eps_total, eps_neu_total) = approx21_eps_info_with_qs(
        g,
        &idx,
        &w.y,
        &dydt1,
        &w.rate_screened,
        f_ii,
        temp,
        true,
        &mut w.direct_eps_nuc_categories,
        &qs,
        rfe56ec_qs,
        Some(&mut per_rxn),
    );
    let eps_nuc = eps_total - eps_neu_total;

    let nuclides = NuclideCatalog::builtin_ref();
    let mut aion = Vec::with_capacity(species);
    for &cid in &g.chem_id[..species] {
        let ai = nuclides
            .get_by_id(cid)
            .ok_or_else(|| NetError::InvalidReactionOrIso(format!("id={cid}")))?
            .z_plus_n as f64;
        aion.push(ai);
    }
    for (i, &ai) in aion.iter().enumerate() {
        w.direct_dxdt[i] = dydt1[i] * ai;
    }
    if just_dxdt {
        // Upstream returns here (`net/private/net_eval.f90:384`): the
        // derivative outputs are never set (#169, #1993).
        w.set_eval_branch_dxdt_only();
        return Ok(Some((eps_nuc, None, None, eps_neu_total)));
    }

    let mut dfdy = vec![0.0_f64; species * species];
    approx21_dfdy(
        &idx,
        species,
        &w.y,
        &w.rate_screened,
        &dratdumdy1,
        &dratdumdy2,
        g.fe56ec_fake_factor,
        g.min_t_for_fe56ec_fake_factor,
        g.fe56ec_n_neut,
        temp,
        &mut dfdy,
    );

    let mut dfdt = vec![0.0_f64; species];
    let mut dfdrho = vec![0.0_f64; species];
    let mut d_epstotal_dy = vec![0.0_f64; species];
    approx21_dfdt_dfdrho(
        &idx,
        species,
        &w.y,
        &w.rate_screened,
        &w.rate_screened_dt,
        &w.rate_screened_drho,
        &g.mion,
        g.fe56ec_fake_factor,
        g.min_t_for_fe56ec_fake_factor,
        g.fe56ec_n_neut,
        temp,
        rho,
        &dfdy,
        &mut dfdt,
        &mut dfdrho,
        &mut d_epstotal_dy,
    )?;

    let mut dummy_cats = [0.0_f64; NUM_CATEGORIES];
    let (deps_total_dt, deps_neu_dt) = approx21_eps_info_with_qs(
        g,
        &idx,
        &w.y,
        &dfdt,
        &w.rate_screened_dt,
        f_ii,
        temp,
        false,
        &mut dummy_cats,
        &qs,
        rfe56ec_qs,
        None,
    );
    let d_eps_nuc_dt = deps_total_dt - deps_neu_dt;

    let (deps_total_drho, deps_neu_drho) = approx21_eps_info_with_qs(
        g,
        &idx,
        &w.y,
        &dfdrho,
        &w.rate_screened_drho,
        f_ii,
        temp,
        false,
        &mut dummy_cats,
        &qs,
        rfe56ec_qs,
        None,
    );
    let d_eps_nuc_drho = deps_total_drho - deps_neu_drho;

    let mut d_epsneu_dy = vec![0.0_f64; species];
    approx21_d_epsneu_dy_with_qs(
        &idx,
        &w.y,
        &w.rate_screened,
        &qs,
        &mut d_epsneu_dy,
    );

    for (i, &ai) in aion.iter().enumerate() {
        w.direct_d_eps_nuc_dx[i] = (d_epstotal_dy[i] - d_epsneu_dy[i]) / ai;
        w.direct_d_dxdt_drho[i] = dfdrho[i] * ai;
        w.direct_d_dxdt_dt[i] = dfdt[i] * ai;
        for (j, &aj) in aion.iter().enumerate() {
            w.direct_d_dxdt_dx[i * species + j] =
                dfdy[i * species + j] * ai / aj;
        }
    }
    w.set_eval_branch(true);
    Ok(Some((
        eps_nuc,
        Some(d_eps_nuc_dt),
        Some(d_eps_nuc_drho),
        eps_neu_total,
    )))
}

/// Evaluates `eval_net_approx21_procs` (`net/private/net_eval.f90` lines
/// 302–440 and 621–672). Note upstream does not forward `symbolic` into
/// `eval_net_approx21_procs` (`net_eval.f90:218-238`, `#1170` item 1 non-departure).
#[allow(clippy::too_many_arguments)]
pub fn eval_net_approx21_procs(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    rates_only: bool,
    just_dxdt: bool,
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    weak_rate_factor: f64,
    screening: Screening<'_>,
    use_3a_fl87: bool,
) -> Result<NetEvalResult, NetError> {
    let total_r = if g.add_co56_to_approx21 {
        APPROX21_CO56_NUM_REACTIONS
    } else {
        APPROX21_NUM_REACTIONS
    };
    let species = g.num_isos;
    let out = eval_net_approx21_into(
        g,
        w,
        rates_only,
        just_dxdt,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        weak_rate_factor,
        screening,
        use_3a_fl87,
    )?;
    let rate_raw = w.rate_raw[..total_r].to_vec();
    let rate_screened = w.rate_screened[..total_r].to_vec();
    // `rates_only` (`net/private/net_eval.f90:204`): only the rates (#1993).
    let Some((eps_nuc, d_eps_nuc_dt, d_eps_nuc_drho, eps_neu_total)) = out
    else {
        return Ok(NetEvalResult::rates_only(rate_raw, rate_screened));
    };
    // `just_dxdt` (`:384`) leaves the derivative outputs unset (#1993);
    // `d_eps_nuc_dt` is `None` exactly then.
    let derivs = d_eps_nuc_dt.is_some();
    Ok(NetEvalResult {
        eps_nuc: Some(eps_nuc),
        d_eps_nuc_drho,
        d_eps_nuc_dt,
        d_eps_nuc_dx: derivs.then(|| w.direct_d_eps_nuc_dx[..species].to_vec()),
        dxdt: Some(w.direct_dxdt[..species].to_vec()),
        d_dxdt_drho: derivs.then(|| w.direct_d_dxdt_drho[..species].to_vec()),
        d_dxdt_dt: derivs.then(|| w.direct_d_dxdt_dt[..species].to_vec()),
        d_dxdt_dx: derivs
            .then(|| w.direct_d_dxdt_dx[..species * species].to_vec()),
        eps_nuc_categories: Some(w.direct_eps_nuc_categories),
        eps_neu_total: Some(eps_neu_total),
        rate_raw,
        rate_screened,
    })
}
