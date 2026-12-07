// SPDX-License-Identifier: GPL-3.0-or-later
//! Reaction-network derivative accumulation helpers and special reaction
//! updates (`net_derivs_support.f90` and `net_eval.f90`).

use spyres_chem::NuclideCatalog;
use spyres_const::{AVO, QCONV};
use spyres_math::Quad;
use spyres_rates::eval_fl_epsnuc_3alf_with_derivs;
use spyres_utils::is_bad;

use crate::types::{
    NetError, NetGeneralInfo, IC12, IHE4, IN14, INE20, NUM_CATEGORIES, NUM_RVS,
};

pub(crate) use crate::weak_eval::is_weaklib_placeholder;
pub use crate::weak_eval::{
    eval_single_weak_blended, eval_single_weak_blended_with_table,
    eval_weak_blended_no_special, get_weaklib_rates,
};
pub use crate::work_state::{NetWorkOutputs, NetWorkState};

/// Evaluates `FL_epsnuc_3alf(T, Rho, Y, UE)` and its analytical `(T, Rho)`
/// partials matching `rates/private/pycno.f90:31-248` (`0 ULP` parity).
#[must_use]
pub fn fl_epsnuc_3alf_with_derivs(
    t: f64,
    rho: f64,
    y: f64,
    ue: f64,
) -> (f64, f64, f64) {
    eval_fl_epsnuc_3alf_with_derivs(t, rho, y, ue)
}

const R_MIN: f64 = 1.0e-99;

/// Accumulates reaction rate and Jacobian contributions for reaction `i` (0-based)
/// with reaction $Q$ and $Q_{\nu}$ (`do_in_out` in `net_derivs_support.f90`).
pub fn do_in_out(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    eps_nuc_mev: &mut [Quad; NUM_RVS],
    i: usize,
    r_in: f64,
    n_in: usize,
    i_in: [usize; 3],
    c_in: [f64; 3],
    n_out: usize,
    i_out: [usize; 3],
    c_out: [f64; 3],
    idr: [usize; 3],
    dr: [f64; 3],
    symbolic: bool,
    just_dydt: bool,
) -> Result<(), NetError> {
    let (q, qneu) = w.reaction_q_pair(g, i)?;
    do_in_out_neu(
        g,
        w,
        dydt,
        eps_nuc_mev,
        i,
        r_in,
        n_in,
        i_in,
        c_in,
        n_out,
        i_out,
        c_out,
        idr,
        dr,
        q,
        qneu,
        0.0,
        0.0,
        symbolic,
        just_dydt,
    )
}

/// Accumulates reaction rate, neutrino energy derivative, and Jacobian
/// contributions for reaction `i` (0-based) (`do_in_out_neu` in
/// `net_derivs_support.f90`).
pub fn do_in_out_neu(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    eps_nuc_mev: &mut [Quad; NUM_RVS],
    i: usize,
    r_in: f64,
    n_in: usize,
    i_in: [usize; 3],
    c_in: [f64; 3],
    n_out: usize,
    i_out: [usize; 3],
    c_out: [f64; 3],
    idr: [usize; 3],
    dr: [f64; 3],
    q: f64,
    qneu: f64,
    dqneu_dt: f64,
    dqneu_drho: f64,
    symbolic: bool,
    just_dydt: bool,
) -> Result<(), NetError> {
    let r = if r_in < R_MIN || w.rate_screened[i] < R_MIN {
        0.0
    } else {
        r_in
    };
    let category = usize::from(g.reactions[i].category);
    if category == 0 || category > NUM_CATEGORIES {
        return Err(NetError::IntegrationError(format!(
            "do_in_out_neu: invalid category {category} for reaction '{}' (net/private/net_derivs_support.f90:134)",
            g.reactions[i].name
        )));
    }
    let icat = category - 1;
    let d = w.rate_screened[i];
    let d1 = dr[0] * d;
    let d2 = dr[1] * d;
    let d3 = dr[2] * d;
    let rvs = [
        r * w.rate_screened[i],
        r * w.rate_screened_dt[i],
        r * w.rate_screened_drho[i],
    ];

    w.raw_rate[i] = w.rate_raw[i] * r * AVO;
    w.screened_rate[i] = w.rate_screened[i] * r * AVO;
    w.eps_nuc_rate[i] = w.rate_screened[i] * r * (q - qneu) * QCONV;
    w.eps_neu_rate[i] = w.rate_screened[i] * r * qneu * QCONV;

    let nuclides = NuclideCatalog::builtin_ref();
    let mut lhs = 0.0_f64;
    for j in 0..n_in {
        let ii = i_in[j];
        // Upstream checks only `ii <= 0` (`net_derivs_support.f90:253`); keep the
        // upper-bound guard per `#169` (tracked in `#1239`).
        if ii == 0 || ii > g.num_isos {
            return Err(NetError::IntegrationError(format!(
                "do_in_out: bad iso num for input {} of reaction '{}' (net/private/net_derivs_support.f90:253; #169; #1239)",
                j + 1,
                g.reactions[i].name
            )));
        }
        let cid = g.chem_id[ii - 1];
        let iso = nuclides.get_by_id(cid).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!("id={cid}"))
        })?;
        do_signed_iso(
            g.num_isos,
            w,
            dydt,
            -c_in[j],
            ii,
            &rvs,
            idr,
            [d1, d2, d3],
            symbolic,
            just_dydt,
            &g.reactions[i].name,
        )?;
        lhs += c_in[j] * ((iso.z + iso.n) as f64);
    }
    let mut rhs = 0.0_f64;
    for j in 0..n_out {
        let ii = i_out[j];
        // Upstream checks only `ii <= 0` (`net_derivs_support.f90:253`); keep the
        // upper-bound guard per `#169` (tracked in `#1239`).
        if ii == 0 || ii > g.num_isos {
            return Err(NetError::IntegrationError(format!(
                "do_in_out: bad iso num for output {} of reaction '{}' (net/private/net_derivs_support.f90:253; #169; #1239)",
                j + 1,
                g.reactions[i].name
            )));
        }
        let cid = g.chem_id[ii - 1];
        let iso = nuclides.get_by_id(cid).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!("id={cid}"))
        })?;
        do_signed_iso(
            g.num_isos,
            w,
            dydt,
            c_out[j],
            ii,
            &rvs,
            idr,
            [d1, d2, d3],
            symbolic,
            just_dydt,
            &g.reactions[i].name,
        )?;
        rhs += c_out[j] * ((iso.z + iso.n) as f64);
    }

    let q_net = q - qneu;
    eps_nuc_mev[0] += rvs[0] * q_net;
    // Accumulate left-to-right in `Quad` (`net_derivs_support.f90:174-175`).
    eps_nuc_mev[1] += rvs[1] * q_net;
    eps_nuc_mev[1] -= rvs[0] * dqneu_dt;
    eps_nuc_mev[2] += rvs[2] * q_net;
    eps_nuc_mev[2] -= rvs[0] * dqneu_drho;

    w.eps_nuc_categories[icat] += rvs[0] * q_net;
    w.eps_neu_total += rvs[0] * qneu;

    for (idx_k, dk) in idr.into_iter().zip([d1, d2, d3]) {
        if idx_k > g.num_isos {
            return Err(NetError::IntegrationError(format!(
                "do_in_out_neu: idr index {idx_k} exceeds num_isos {} for reaction '{}' (net/private/net_derivs_support.f90:182-186; #169; #1239)",
                g.num_isos,
                g.reactions[i].name
            )));
        }
        if idx_k > 0 {
            w.d_eps_nuc_dy[idx_k - 1] += dk * q_net;
        }
    }
    check_balance(&g.reactions[i].name, lhs, rhs)
}

fn check_balance(name: &str, lhs: f64, rhs: f64) -> Result<(), NetError> {
    let diff = lhs - rhs;
    if lhs != rhs && (diff.abs() >= 1.0e-6 || diff.is_nan()) {
        return Err(NetError::IntegrationError(format!(
            "non-conservation of nucleons in reaction '{name}': lhs aion sum={lhs}, rhs aion sum={rhs} (net/private/net_derivs_support.f90:439-450)"
        )));
    }
    Ok(())
}

fn do_signed_iso(
    ni: usize,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    signed_c: f64,
    i1: usize,
    rvs: &[f64; NUM_RVS],
    idr: [usize; 3],
    dr: [f64; 3],
    symbolic: bool,
    just_dydt: bool,
    rxn_name: &str,
) -> Result<(), NetError> {
    let missing_idr1 = |sites: &str| {
        NetError::IntegrationError(format!(
            "do_signed_iso: idr(1) == 0 for reaction '{rxn_name}' (net/private/net_derivs_support.f90:{sites}; #169)"
        ))
    };
    if i1 == 0 || i1 > ni {
        return Err(NetError::IntegrationError(format!(
            "do_signed_iso: iso slot {i1} out of bounds 1..={ni} for reaction '{rxn_name}' (net/private/net_derivs_support.f90:271,360; #169; #1239)"
        )));
    }
    let r1 = i1 - 1;
    if symbolic {
        if idr[0] == 0 {
            return Err(missing_idr1("286,375"));
        }
        for idx_k in idr {
            if idx_k == 0 {
                return Ok(());
            }
            if idx_k > ni {
                return Err(NetError::IntegrationError(format!(
                    "do_signed_iso: idr slot {idx_k} out of bounds 1..={ni} for reaction '{rxn_name}' (net/private/net_derivs_support.f90:290,379; #169; #1239)"
                )));
            }
            w.d_dydt_dy[r1 * ni + (idx_k - 1)] = 1.0;
        }
        return Ok(());
    }
    for j in 0..NUM_RVS {
        dydt[r1][j] += signed_c * rvs[j];
    }
    if just_dydt {
        return Ok(());
    }
    // Check `idr[0] == 0` only after `just_dydt` returns (`net_derivs_support.f90:318-321,405-408`).
    if idr[0] == 0 {
        return Err(missing_idr1("321,408"));
    }
    for (idx_k, dk) in idr.into_iter().zip(dr) {
        if idx_k == 0 {
            return Ok(());
        }
        if idx_k > ni {
            return Err(NetError::IntegrationError(format!(
                "do_signed_iso: idr slot {idx_k} out of bounds 1..={ni} for reaction '{rxn_name}' (net/private/net_derivs_support.f90:325,412; #169; #1239)"
            )));
        }
        w.d_dydt_dy[r1 * ni + (idx_k - 1)] += signed_c * dk;
    }
    Ok(())
}

/// Evaluates special composition-dependent reactions (`update_special_rates`
/// in `net/private/net_derivs.f90`).
pub fn update_special_rates(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    eps_nuc_mev: &mut [Quad; NUM_RVS],
    i: usize,
    temp: f64,
    den: f64,
    abar: f64,
    zbar: f64,
    rate_factors: &[f64],
    use_3a_fl87: bool,
    symbolic: bool,
    just_dydt: bool,
) -> Result<(), NetError> {
    let rxn = &g.reactions[i];
    if rxn.out_num[0] == 0 {
        return Ok(());
    }
    if rxn.name == "r_he4_he4_he4_to_c12" && use_3a_fl87 {
        let he4 = g.net_iso.get(IHE4).copied().unwrap_or(0);
        let c12 = g.net_iso.get(IC12).copied().unwrap_or(0);
        // Guard missing isotopes in special reaction (`net/private/net_derivs.f90:1756-1760`; `#169`).
        if he4 == 0 || c12 == 0 || he4 > w.y.len() || c12 > g.num_isos {
            return Err(NetError::IntegrationError(format!(
                "update_special_rates: missing he4 ({he4}) or c12 ({c12}) for '{}' (net/private/net_derivs.f90:1756-1760; #169)",
                rxn.name
            )));
        }
        let ue = abar / zbar;
        let y_he4 = w.y[he4 - 1];
        let x_he4 = 4.0 * y_he4;
        let (r, dr1) = if y_he4 < 1.0e-50 {
            w.rate_screened[i] = 0.0;
            w.rate_screened_dt[i] = 0.0;
            w.rate_screened_drho[i] = 0.0;
            (0.0, 0.0)
        } else {
            let (fl_eps, dfl_dt, dfl_drho) =
                fl_epsnuc_3alf_with_derivs(temp, den, x_he4, ue);
            let q = w.reaction_q(g, i)?;
            let conv = QCONV * q;
            let r_val = y_he4 * y_he4 * y_he4 / 6.0;
            let dr1_val = 0.5 * y_he4 * y_he4;
            let fac = rate_factors.get(i).copied().unwrap_or(1.0);
            w.rate_screened[i] = fl_eps / r_val * fac / conv;
            w.rate_screened_dt[i] = dfl_dt / r_val * fac / conv;
            w.rate_screened_drho[i] = dfl_drho / r_val * fac / conv;
            (r_val, dr1_val)
        };
        do_in_out(
            g,
            w,
            dydt,
            eps_nuc_mev,
            i,
            r,
            1,
            [he4, 0, 0],
            [3.0, 0.0, 0.0],
            1,
            [c12, 0, 0],
            [1.0, 0.0, 0.0],
            [he4, 0, 0],
            [dr1, 0.0, 0.0],
            symbolic,
            just_dydt,
        )?;
    } else if rxn.name == "rn14ag_lite" {
        let he4 = g.net_iso.get(IHE4).copied().unwrap_or(0);
        let n14 = g.net_iso.get(IN14).copied().unwrap_or(0);
        let ne20 = g.net_iso.get(INE20).copied().unwrap_or(0);
        // Guard missing isotopes in special reaction (`net/private/net_derivs.f90:1792-1796`; `#169`).
        if he4 == 0
            || n14 == 0
            || ne20 == 0
            || he4 > w.y.len()
            || n14 > w.y.len()
            || ne20 > g.num_isos
        {
            return Err(NetError::IntegrationError(format!(
                "update_special_rates: missing he4 ({he4}), n14 ({n14}), or ne20 ({ne20}) for '{}' (net/private/net_derivs.f90:1792-1796; #169)",
                rxn.name
            )));
        }
        let r = w.y[n14 - 1] * w.y[he4 - 1];
        let dr1 = w.y[n14 - 1];
        let dr2 = w.y[he4 - 1];
        do_in_out(
            g,
            w,
            dydt,
            eps_nuc_mev,
            i,
            r,
            2,
            [n14, he4, 0],
            [1.0, 1.5, 0.0],
            1,
            [ne20, 0, 0],
            [1.0, 0.0, 0.0],
            [he4, n14, 0],
            [dr1, dr2, 0.0],
            symbolic,
            just_dydt,
        )?;
    }
    Ok(())
}

/// Floors and renormalizes zone `zone_k_1based` mass fractions `xa[..species]`
/// (`do_clean1` in `net/private/net_eval.f90:822-850`, `tiny_x = 1d-99`).
///
/// Uses IEEE `< 1e-99` and `> 1.0` element checks rather than `.clamp` so
/// `-0.0` floors to `1e-99` and `NaN` values are preserved verbatim under
/// IEEE comparisons when `max_sum_abs <= 1.0`.
///
/// # Errors
/// Returns [`NetError::IntegrationError`] if `xa.len() < species`, if
/// `max_sum_abs > 1.0` and `sum(|xa|)` is bad or exceeds `max_sum_abs`, or if
/// `|sum(xa) - 1.0| > xsum_tol`.
#[allow(clippy::manual_clamp)]
pub fn do_clean1(
    species: usize,
    xa: &mut [f64],
    zone_k_1based: usize,
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), NetError> {
    const TINY_X: f64 = 1.0e-99;
    if xa.len() < species {
        return Err(NetError::IntegrationError(format!(
            "do_clean1: xa len {} < species {species} at zone {zone_k_1based} (#169)",
            xa.len()
        )));
    }
    let slice = &mut xa[..species];
    if max_sum_abs > 1.0 {
        let abs_sum: f64 = slice.iter().map(|v| v.abs()).sum();
        if is_bad(abs_sum) || abs_sum > max_sum_abs {
            return Err(NetError::IntegrationError(format!(
                "do_clean1: invalid sum(abs(xa))={abs_sum} (max_sum_abs={max_sum_abs}) at zone {zone_k_1based}"
            )));
        }
    }
    for val in slice.iter_mut() {
        if *val < TINY_X {
            *val = TINY_X;
        }
        if *val > 1.0 {
            *val = 1.0;
        }
    }
    let xsum: f64 = slice.iter().sum();
    if (xsum - 1.0).abs() > xsum_tol {
        return Err(NetError::IntegrationError(format!(
            "do_clean1: mass-fraction sum {xsum} outside tol {xsum_tol} at zone {zone_k_1based}"
        )));
    }
    for val in slice.iter_mut() {
        *val /= xsum;
    }
    Ok(())
}

/// Cleans and renormalizes mass fractions across 1-based zone range
/// `nzlo..=nzhi` in column-major `xa` (`(species, nz)`)
/// (`do_clean_up_fractions` in `net/private/net_eval.f90:801-820`).
///
/// # Errors
/// Returns [`NetError::IntegrationError`] if zone bounds exceed `(nz, xa.len())`
/// (`#169`) or if any cleaned zone fails [`do_clean1`].
pub fn do_clean_up_fractions(
    nzlo: usize,
    nzhi: usize,
    species: usize,
    nz: usize,
    xa: &mut [f64],
    max_sum_abs: f64,
    xsum_tol: f64,
) -> Result<(), NetError> {
    if nzlo > nzhi {
        return Ok(());
    }
    let required = nz.checked_mul(species).ok_or_else(|| {
        NetError::IntegrationError(format!(
            "do_clean_up_fractions: nz * species overflow ({nz} * {species}) (#169)"
        ))
    })?;
    if nzlo == 0 || nzhi > nz || xa.len() < required {
        return Err(NetError::IntegrationError(format!(
            "do_clean_up_fractions: invalid range {nzlo}..={nzhi} for nz={nz}, species={species}, len={} (#169)",
            xa.len()
        )));
    }
    if nzlo == nzhi {
        let start = (nzlo - 1) * species;
        return do_clean1(
            species,
            &mut xa[start..start + species],
            nzlo,
            max_sum_abs,
            xsum_tol,
        );
    }
    let mut last_err: Option<NetError> = None;
    for k in nzlo..=nzhi {
        let start = (k - 1) * species;
        if let Err(e) = do_clean1(
            species,
            &mut xa[start..start + species],
            k,
            max_sum_abs,
            xsum_tol,
        ) {
            last_err = Some(e);
        }
    }
    if let Some(e) = last_err {
        return Err(e);
    }
    Ok(())
}
