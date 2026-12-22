// SPDX-License-Identifier: GPL-3.0-or-later
//! General reaction-network RHS, analytical Jacobians, and energy generation
//! (`net_derivs.f90` and `net_eval.f90`).

use spyres_autodiff::{f_max_mesa, f_min_mesa};
use spyres_chem::NuclideCatalog;
use spyres_const::QCONV;
use spyres_rates::Screening;

use crate::approx21_eval::{eval_net_approx21_into, eval_net_approx21_procs};
use crate::derivs_paired::{
    get_basic_2_to_1_derivs, get_basic_2_to_2_derivs,
    get_general_1_to_1_derivs, get_general_2_to_1_derivs,
    get_general_2_to_2_derivs,
};
use crate::derivs_support::{
    do_in_out, do_in_out_neu, get_weaklib_rates, update_special_rates,
    NetWorkState,
};
use crate::screen::screen_net;
use crate::types::{
    NetError, NetEvalResult, NetGeneralInfo, ReaclibKind, IH1, IPROTON,
    NUM_CATEGORIES, NUM_RVS, RATTAB_TEMP_LO, RATTAB_TLO,
};
use spyres_math::Quad;

const MIN_Z_FOR_SWITCH_TO_PROT: i32 = 12;

fn nuclide_aion(
    nuclides: &NuclideCatalog,
    cid: usize,
) -> Result<f64, NetError> {
    nuclides
        .get_by_id(cid)
        .map(|n| n.z_plus_n as f64)
        .ok_or_else(|| NetError::InvalidReactionOrIso(format!("id={cid}")))
}

#[allow(clippy::too_many_arguments)]
/// Populates molar abundances $Y_i = X_i / A_i$ clamped to $[0, 1]$ per
/// `set_molar_abundances` (`net/private/net_eval.f90:757-799`).
///
/// # Errors
/// Returns [`NetError::IntegrationError`] when `x.len() != g.num_isos` or
/// `NetError::InvalidReactionOrIso` if an isotope ID is absent from the nuclide
/// catalog.
pub fn set_molar_abundances(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    x: &[f64],
) -> Result<(), NetError> {
    if x.len() != g.num_isos {
        return Err(NetError::IntegrationError(format!(
            "expected {} mass fractions, got {}",
            g.num_isos,
            x.len()
        )));
    }
    let nuclides = NuclideCatalog::builtin_ref();
    for (i, &cid) in g.chem_id.iter().enumerate() {
        let a = nuclide_aion(nuclides, cid)?;
        // Emulate `libnet.a` `net_eval.o` (`net_eval.f90:779`:
        // `min(1d0, max(n% x(i), 0d0)) / chem_isos% Z_plus_N(ci)`), whose
        // disassembly is `maxsd (%x), %xmm0(=0.0)` then `minsd %xmm2(=1.0), %xmm0`
        // (`NaN -> 1.0`, `-0.0 -> -0.0`; `#1148`).
        w.y[i] = f_min_mesa(f_max_mesa(0.0, x[i]), 1.0) / a;
    }
    Ok(())
}

fn eval_net_setup(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    x: &[f64],
    temp: &mut f64,
    log_t: &mut f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    use_suzuki: bool,
) -> Result<(), NetError> {
    set_molar_abundances(g, w, x)?;
    if *log_t < RATTAB_TLO {
        *log_t = RATTAB_TLO;
        *temp = RATTAB_TEMP_LO;
    }
    if g.num_wk_reactions > 0 {
        get_weaklib_rates(
            g,
            w,
            *temp,
            *log_t,
            rho,
            log_rho,
            ye,
            abar,
            zbar,
            z2bar,
            eta,
            d_eta_dln_t,
            d_eta_dln_rho,
            weak_rate_factor,
            use_suzuki,
        )?;
    }
    g.eval_raw_rates_from_tables(
        ye,
        *log_t,
        *temp,
        rho,
        rate_factors,
        &mut w.rate_raw[..g.num_reactions],
        &mut w.rate_raw_dt[..g.num_reactions],
        &mut w.rate_raw_drho[..g.num_reactions],
    )
}

/// Evaluates a nuclear reaction network at `(x, temp, log_t, rho, log_rho)`
/// (`eval_net` in `net/private/net_eval.f90`).
#[allow(clippy::too_many_arguments)]
pub fn eval_net<'s>(
    g: &NetGeneralInfo,
    rates_only: bool,
    just_dxdt: bool,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    screening: impl Into<Screening<'s>>,
    use_3a_fl87: bool,
    use_suzuki: bool,
    symbolic: bool,
) -> Result<NetEvalResult, NetError> {
    eval_net_with_qs(
        g,
        rates_only,
        just_dxdt,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        rate_factors,
        weak_rate_factor,
        &[],
        &[],
        screening,
        use_3a_fl87,
        use_suzuki,
        symbolic,
    )
}

/// Evaluates a nuclear reaction network with optional caller-supplied
/// `reaction_qs` and `reaction_neu_qs` arrays (`eval_net` in
/// `net/private/net_eval.f90`, `#731`).
#[allow(clippy::too_many_arguments)]
pub fn eval_net_with_qs<'s>(
    g: &NetGeneralInfo,
    rates_only: bool,
    just_dxdt: bool,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    screening: impl Into<Screening<'s>>,
    use_3a_fl87: bool,
    use_suzuki: bool,
    symbolic: bool,
) -> Result<NetEvalResult, NetError> {
    let screening: Screening<'s> = screening.into();
    let mut w = NetWorkState::new(g);
    eval_net_result_with_work_and_qs(
        g,
        &mut w,
        rates_only,
        just_dxdt,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        rate_factors,
        weak_rate_factor,
        reaction_qs,
        reaction_neu_qs,
        screening,
        use_3a_fl87,
        use_suzuki,
        symbolic,
    )
}

/// Collects `(actual_Qs, actual_neuQs, from_weaklib)` matching
/// `net/private/net_eval.f90:173-188` (`net_get_with_Qs`).
pub(crate) fn collect_actual_qs(
    g: &NetGeneralInfo,
    w: &NetWorkState,
) -> Result<(Vec<f64>, Vec<f64>, Vec<bool>), NetError> {
    let nr = g.num_reactions;
    let mut actual_qs = Vec::with_capacity(nr);
    let mut actual_neu_qs = Vec::with_capacity(nr);
    let mut from_weaklib = Vec::with_capacity(nr);
    for i in 0..nr {
        let (mut q, mut qneu) = w.reaction_q_pair(g, i)?;
        let mut is_weaklib = false;
        let weak_id = g.weak_reaction_index[i];
        if weak_id > 0 && g.weaklib_ids[weak_id - 1] > 0 {
            let wk = weak_id - 1;
            is_weaklib = true;
            q = w.wk_q[wk];
            qneu = w.wk_qneu[wk];
        }
        actual_qs.push(q);
        actual_neu_qs.push(qneu);
        from_weaklib.push(is_weaklib);
    }
    Ok((actual_qs, actual_neu_qs, from_weaklib))
}

/// Evaluates `eval_net` with explicit caller `reaction_qs` and
/// `reaction_neu_qs` into a reusable [`NetWorkState`].
#[allow(clippy::too_many_arguments)]
pub(crate) fn eval_net_result_with_work_and_qs(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    rates_only: bool,
    just_dxdt: bool,
    x: &[f64],
    mut temp: f64,
    mut log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    screening: Screening<'_>,
    use_3a_fl87: bool,
    use_suzuki: bool,
    symbolic: bool,
) -> Result<NetEvalResult, NetError> {
    w.reset(g);
    w.set_caller_qs(reaction_qs, reaction_neu_qs);
    eval_net_setup(
        g,
        w,
        x,
        &mut temp,
        &mut log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        rate_factors,
        weak_rate_factor,
        use_suzuki,
    )?;

    if g.doing_approx21 {
        // Upstream `net_eval.f90:218-238, 350-440` does not pass `symbolic`
        // into `eval_net_approx21_procs` (`#1170` item 1 non-departure).
        return eval_net_approx21_procs(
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
        );
    }

    screen_net(
        g,
        &w.y,
        temp,
        rho,
        log_t,
        log_rho,
        &w.rate_raw[..g.num_reactions],
        &w.rate_raw_dt[..g.num_reactions],
        &w.rate_raw_drho[..g.num_reactions],
        &mut w.rate_screened[..g.num_reactions],
        &mut w.rate_screened_dt[..g.num_reactions],
        &mut w.rate_screened_drho[..g.num_reactions],
        screening,
        zbar,
        abar,
        z2bar,
    )?;

    let ni = g.num_isos;
    let nr = g.num_reactions;
    if rates_only {
        // `net/private/net_eval.f90:204`: only the rates are set (#1993).
        return Ok(NetEvalResult::rates_only(
            w.rate_raw[..nr].to_vec(),
            w.rate_screened[..nr].to_vec(),
        ));
    }

    let mut stack_dydt = [[Quad::ZERO; NUM_RVS]; 128];
    let mut heap_dydt = Vec::new();
    let dydt: &mut [[Quad; NUM_RVS]] = if ni <= 128 {
        &mut stack_dydt[..ni]
    } else {
        heap_dydt.resize(ni, [Quad::ZERO; NUM_RVS]);
        &mut heap_dydt[..]
    };
    let mut eps_nuc_mev = [Quad::ZERO; NUM_RVS];
    get_derivs(
        g,
        w,
        dydt,
        &mut eps_nuc_mev,
        temp,
        rho,
        abar,
        zbar,
        rate_factors,
        use_3a_fl87,
        symbolic,
        just_dxdt,
    )?;

    let mut res = NetEvalResult::rates_only(
        w.rate_raw[..nr].to_vec(),
        w.rate_screened[..nr].to_vec(),
    );
    if symbolic {
        // `net/private/net_eval.f90:250-257`: only `d_dxdt_dx` (#1993).
        res.d_dxdt_dx = Some(w.d_dydt_dy[..ni * ni].to_vec());
        return Ok(res);
    }

    let nuclides = NuclideCatalog::builtin_ref();
    let mut stack_aion = [1.0_f64; 128];
    let mut heap_aion = Vec::new();
    let aion: &mut [f64] = if ni <= 128 {
        &mut stack_aion[..ni]
    } else {
        heap_aion.resize(ni, 1.0);
        &mut heap_aion[..]
    };
    for (i, a_slot) in aion.iter_mut().enumerate() {
        *a_slot = nuclide_aion(nuclides, g.chem_id[i])?;
    }
    let mut cats = [0.0; NUM_CATEGORIES];
    for k in 0..NUM_CATEGORIES {
        cats[k] = QCONV * w.eps_nuc_categories[k];
    }
    res.eps_nuc_categories = Some(cats);
    let mut dxdt = vec![0.0; ni];
    for i in 0..ni {
        dxdt[i] = (Quad::from_f64(aion[i]) * dydt[i][0]).to_f64();
    }
    res.dxdt = Some(dxdt);
    // `store_partials` runs only without `just_dxdt`
    // (`net/private/net_eval.f90:277`); otherwise these stay unset (#1993).
    if !just_dxdt {
        let mut d_eps_nuc_dx = vec![0.0; ni];
        let mut d_dxdt_drho = vec![0.0; ni];
        let mut d_dxdt_dt = vec![0.0; ni];
        let mut d_dxdt_dx = vec![0.0; ni * ni];
        for i in 0..ni {
            let a_i = aion[i];
            d_eps_nuc_dx[i] = QCONV * w.d_eps_nuc_dy[i] / a_i;
            d_dxdt_drho[i] = (Quad::from_f64(a_i) * dydt[i][2]).to_f64();
            d_dxdt_dt[i] = (Quad::from_f64(a_i) * dydt[i][1]).to_f64();
            for (j, &a_j) in aion.iter().enumerate() {
                d_dxdt_dx[i * ni + j] = w.d_dydt_dy[i * ni + j] * a_i / a_j;
            }
        }
        res.d_eps_nuc_dx = Some(d_eps_nuc_dx);
        res.d_dxdt_drho = Some(d_dxdt_drho);
        res.d_dxdt_dt = Some(d_dxdt_dt);
        res.d_dxdt_dx = Some(d_dxdt_dx);
    }
    // Set on every non-`approx21` path past `get_derivs`, including
    // `just_dxdt`, where `eps_nuc_MeV` stays at the zero of
    // `net/private/net_derivs.f90:98` (`net_eval.f90:279-283`).
    res.eps_nuc = Some((eps_nuc_mev[0] * QCONV).to_f64());
    res.d_eps_nuc_dt = Some((eps_nuc_mev[1] * QCONV).to_f64());
    res.d_eps_nuc_drho = Some((eps_nuc_mev[2] * QCONV).to_f64());
    res.eps_neu_total = Some(w.eps_neu_total * QCONV);
    Ok(res)
}

/// Executes `f` with a thread-local [`NetWorkState`] keyed by [`NetGeneralInfo::identity_id`]
/// and sized for `g`, avoiding per-zone heap allocations and cross-network cache
/// aliasing in multi-zone sequential or parallel loops.
pub fn with_thread_local_work<R>(
    g: &NetGeneralInfo,
    f: impl FnOnce(&mut NetWorkState) -> R,
) -> R {
    thread_local! {
        static WORK: std::cell::RefCell<
            std::collections::HashMap<u64, NetWorkState>,
        > = std::cell::RefCell::new(std::collections::HashMap::new());
    }
    WORK.with(|cell| {
        let mut map = cell.borrow_mut();
        let entry = map
            .entry(g.identity_id)
            .or_insert_with(|| NetWorkState::new(g));
        if entry.y.len() != g.num_isos
            || entry.rate_raw.len() < g.num_reactions.max(120)
            || entry.wk_lambda.len() != g.num_wk_reactions
        {
            *entry = NetWorkState::new(g);
        }
        f(entry)
    })
}

/// Evaluates a nuclear reaction network in place using a reusable
/// [`NetWorkState`] with zero heap allocations.
///
/// For non-`approx21` networks, sets `NetWorkState::outputs` to `Molar`
/// (`eps_nuc_categories`, `d_eps_nuc_dy`, `d_dydt_dy`, `eps_neu_total`) and
/// fills `dydt`. When `g.doing_approx21` is true, sets
/// `NetWorkState::outputs` to `DirectCgs` and leaves `dydt` and the molar
/// buffers unwritten, as upstream never writes `n% dydt` or `n% d_dydt_dy`
/// on that path (`net/private/net_eval.f90:215-238`, #1991). Returns
/// `(eps_nuc, d_eps_nuc_dt, d_eps_nuc_drho, eps_neu_total)` in
/// $\mathrm{erg\,g^{-1}\,s^{-1}}$. The two derivatives are `None` after an
/// `approx21` evaluation with `just_dxdt`, where upstream never sets them
/// (`net_eval.f90:384`, #1993); they are always `Some` for other networks.
#[allow(clippy::too_many_arguments)]
pub fn eval_net_with_work<'s>(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    just_dxdt: bool,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    screening: impl Into<Screening<'s>>,
    use_3a_fl87: bool,
    use_suzuki: bool,
) -> Result<(f64, Option<f64>, Option<f64>, f64), NetError> {
    eval_net_with_work_and_qs(
        g,
        w,
        dydt,
        just_dxdt,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        rate_factors,
        weak_rate_factor,
        &[],
        &[],
        screening,
        use_3a_fl87,
        use_suzuki,
    )
}

/// Evaluates a nuclear reaction network in place using a reusable
/// [`NetWorkState`] with optional caller `reaction_qs` / `reaction_neu_qs`
/// overrides (`#731`).
#[allow(clippy::too_many_arguments)]
pub fn eval_net_with_work_and_qs<'s>(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    just_dxdt: bool,
    x: &[f64],
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    screening: impl Into<Screening<'s>>,
    use_3a_fl87: bool,
    use_suzuki: bool,
) -> Result<(f64, Option<f64>, Option<f64>, f64), NetError> {
    eval_net_with_work_and_qs_and_hook(
        g,
        w,
        dydt,
        just_dxdt,
        x,
        temp,
        log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        rate_factors,
        weak_rate_factor,
        reaction_qs,
        reaction_neu_qs,
        screening,
        use_3a_fl87,
        use_suzuki,
        None,
    )
}

/// Arguments passed to `other_net_derivs` (`net/public/net_def.f90:252-268`,
/// `net/private/net_derivs.f90:204-208`).
pub struct OtherNetDerivsArgs<'a> {
    /// Network metadata.
    pub g: &'a NetGeneralInfo,
    /// Electron degeneracy parameter (`eta`).
    pub eta: f64,
    /// Electron fraction (`ye`).
    pub ye: f64,
    /// `log10(T / K)` (`logtemp`).
    pub logtemp: f64,
    /// Temperature `T` (K) (`temp`).
    pub temp: f64,
    /// Mass density `rho` (g cm^-3) (`den`).
    pub den: f64,
    /// Mean atomic weight (`abar`).
    pub abar: f64,
    /// Mean charge (`zbar`).
    pub zbar: f64,
    /// Number of reactions (`num_reactions`).
    pub num_reactions: usize,
    /// Per-reaction multipliers (`rate_factors`).
    pub rate_factors: &'a [f64],
    /// Whether only symbolic Jacobian structure is requested (`symbolic`).
    pub symbolic: bool,
    /// Whether only `dydt` is requested (`just_dydt`).
    pub just_dydt: bool,
}

/// User-defined network-derivative callback invoked at the end of `get_derivs`
/// when `use_other_net_derivs` is set on a non-`approx` net
/// (`star/private/net.f90:85-91`, `net/private/net_derivs.f90:204-208`).
pub trait OtherNetDerivsHook: Send + Sync {
    /// Adjusts `dydt` and `eps_nuc_mev` in place.
    ///
    /// # Errors
    /// Returning `Err` mirrors upstream `ierr /= 0`.
    fn call(
        &self,
        args: &OtherNetDerivsArgs<'_>,
        dydt: &mut [[Quad; NUM_RVS]],
        eps_nuc_mev: &mut [Quad; NUM_RVS],
    ) -> Result<(), NetError>;
}

/// [`eval_net_with_work_and_qs`] with an optional `other_net_derivs` hook
/// (`star/private/net.f90:85-91`, `net/private/net_derivs.f90:204-208`).
#[allow(clippy::too_many_arguments)]
pub fn eval_net_with_work_and_qs_and_hook<'s>(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    just_dxdt: bool,
    x: &[f64],
    mut temp: f64,
    mut log_t: f64,
    rho: f64,
    log_rho: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    ye: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    rate_factors: &[f64],
    weak_rate_factor: f64,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
    screening: impl Into<Screening<'s>>,
    use_3a_fl87: bool,
    use_suzuki: bool,
    other_net_derivs: Option<&dyn OtherNetDerivsHook>,
) -> Result<(f64, Option<f64>, Option<f64>, f64), NetError> {
    let screening: Screening<'s> = screening.into();
    w.reset(g);
    w.set_caller_qs(reaction_qs, reaction_neu_qs);
    let ni = g.num_isos;
    if !g.doing_approx21 {
        dydt[..ni].fill([Quad::ZERO; NUM_RVS]);
    }
    eval_net_setup(
        g,
        w,
        x,
        &mut temp,
        &mut log_t,
        rho,
        log_rho,
        abar,
        zbar,
        z2bar,
        ye,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        rate_factors,
        weak_rate_factor,
        use_suzuki,
    )?;
    if g.doing_approx21 {
        // Export directly in CGS / mass-fraction units (`net_eval.f90:232-237,
        // 308-338, 428-438`) without `aion` / `QCONV` round-trips.
        // `rates_only = .false.`, so a value is always returned.
        return eval_net_approx21_into(
            g,
            w,
            false,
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
        )?
        .ok_or_else(|| {
            NetError::UndefinedOutput(String::from(
                "approx21 eval_net_with_work: no energy outputs \
                 (net/private/net_eval.f90:204; #1993)",
            ))
        });
    }
    screen_net(
        g,
        &w.y,
        temp,
        rho,
        log_t,
        log_rho,
        &w.rate_raw[..g.num_reactions],
        &w.rate_raw_dt[..g.num_reactions],
        &w.rate_raw_drho[..g.num_reactions],
        &mut w.rate_screened[..g.num_reactions],
        &mut w.rate_screened_dt[..g.num_reactions],
        &mut w.rate_screened_drho[..g.num_reactions],
        screening,
        zbar,
        abar,
        z2bar,
    )?;
    let mut eps_nuc_mev = [Quad::ZERO; NUM_RVS];
    get_derivs_with_hook(
        g,
        w,
        &mut dydt[..ni],
        &mut eps_nuc_mev,
        eta,
        ye,
        log_t,
        temp,
        rho,
        abar,
        zbar,
        rate_factors,
        use_3a_fl87,
        false,
        just_dxdt,
        other_net_derivs,
    )?;
    let eps_nuc = (eps_nuc_mev[0] * QCONV).to_f64();
    let d_eps_nuc_dt = (eps_nuc_mev[1] * QCONV).to_f64();
    let d_eps_nuc_drho = (eps_nuc_mev[2] * QCONV).to_f64();
    let eps_neu_total = w.eps_neu_total * QCONV;
    Ok((
        eps_nuc,
        Some(d_eps_nuc_dt),
        Some(d_eps_nuc_drho),
        eps_neu_total,
    ))
}

/// Evaluates molar RHS `dydt`, `eps_nuc_mev`, and `w.d_dydt_dy` across all
/// reactions in `g` (`get_derivs` in `net/private/net_derivs.f90:53-163`).
///
/// Upstream computes `eps_nuc_cancel_factor = 1d0` unconditionally because
/// `net/private/net_derivs.f90:65-73` starts with
/// `if (.true. .or. logtemp <= g% logT_lo_eps_nuc_cancel)` (deferred `#1230`).
#[allow(clippy::too_many_arguments)]
pub fn get_derivs(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    eps_nuc_mev: &mut [Quad; NUM_RVS],
    temp: f64,
    den: f64,
    abar: f64,
    zbar: f64,
    rate_factors: &[f64],
    use_3a_fl87: bool,
    symbolic: bool,
    just_dydt: bool,
) -> Result<(), NetError> {
    get_derivs_with_hook(
        g,
        w,
        dydt,
        eps_nuc_mev,
        0.0,
        0.0,
        0.0,
        temp,
        den,
        abar,
        zbar,
        rate_factors,
        use_3a_fl87,
        symbolic,
        just_dydt,
        None,
    )
}

/// Evaluates molar RHS `dydt`, `eps_nuc_mev`, and `w.d_dydt_dy` across all
/// reactions in `g`, then calls `other_net_derivs` when supplied
/// (`net/private/net_derivs.f90:53-208`).
#[allow(clippy::too_many_arguments)]
pub fn get_derivs_with_hook(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    eps_nuc_mev: &mut [Quad; NUM_RVS],
    eta: f64,
    ye: f64,
    logtemp: f64,
    temp: f64,
    den: f64,
    abar: f64,
    zbar: f64,
    rate_factors: &[f64],
    use_3a_fl87: bool,
    symbolic: bool,
    just_dydt: bool,
    other_net_derivs: Option<&dyn OtherNetDerivsHook>,
) -> Result<(), NetError> {
    let nr = g.num_reactions;
    for i in 0..nr {
        update_special_rates(
            g,
            w,
            dydt,
            eps_nuc_mev,
            i,
            temp,
            den,
            abar,
            zbar,
            rate_factors,
            use_3a_fl87,
            symbolic,
            just_dydt,
        )?;
    }

    let mut i = 0;
    while i < nr {
        match g.reaction_reaclib_kind[i] {
            ReaclibKind::Other => {
                get1_derivs(
                    g,
                    w,
                    dydt,
                    eps_nuc_mev,
                    i,
                    temp,
                    den,
                    use_3a_fl87,
                    symbolic,
                    just_dydt,
                )?;
                i += 1;
            }
            ReaclibKind::Ng | ReaclibKind::Pg | ReaclibKind::Ag => {
                get_basic_2_to_1_derivs(
                    g,
                    w,
                    dydt,
                    eps_nuc_mev,
                    i,
                    symbolic,
                    just_dydt,
                )?;
                i += 2;
            }
            ReaclibKind::Pn | ReaclibKind::Ap | ReaclibKind::An => {
                get_basic_2_to_2_derivs(
                    g,
                    w,
                    dydt,
                    eps_nuc_mev,
                    i,
                    symbolic,
                    just_dydt,
                )?;
                i += 2;
            }
            ReaclibKind::GeneralOneOne => {
                get_general_1_to_1_derivs(
                    g,
                    w,
                    dydt,
                    eps_nuc_mev,
                    i,
                    symbolic,
                    just_dydt,
                )?;
                i += 2;
            }
            ReaclibKind::GeneralTwoOne => {
                get_general_2_to_1_derivs(
                    g,
                    w,
                    dydt,
                    eps_nuc_mev,
                    i,
                    symbolic,
                    just_dydt,
                )?;
                i += 2;
            }
            ReaclibKind::GeneralTwoTwo => {
                get_general_2_to_2_derivs(
                    g,
                    w,
                    dydt,
                    eps_nuc_mev,
                    i,
                    symbolic,
                    just_dydt,
                )?;
                i += 2;
            }
        }
    }
    if let Some(hook) = other_net_derivs {
        // `net/private/net_derivs.f90:204-208`.
        let args = OtherNetDerivsArgs {
            g,
            eta,
            ye,
            logtemp,
            temp,
            den,
            abar,
            zbar,
            num_reactions: nr,
            rate_factors,
            symbolic,
            just_dydt,
        };
        hook.call(&args, dydt, eps_nuc_mev)?;
    }
    w.set_eval_branch(false);
    Ok(())
}

/// `get1_derivs` (`net/private/net_derivs.f90:1073-1545`) for one
/// reaction of the `other_kind` path, with upstream's slot handling and
/// error stops (#661).
///
/// # Errors
///
/// Returns [`NetError::IntegrationError`] naming the reaction where upstream
/// calls `mesa_error`: `itab(outK) = 0` (`:1185-1212`),
/// `num_reaction_outputs >= 4` (`:1215-1218`), `itab(in1) = 0` for one input
/// (`:1264-1268`), an invalid coefficient pair (`:1326-1329`),
/// `itab(in3) = 0` (`:1335-1339`), an invalid input count (`:1343-1346`), an
/// output count the dispatch does not allow (`:1364-1477`), and
/// `weak_id > num_wk_reactions` (`:1489-1496`). A two- or three-input
/// reaction with `itab(in1)` or `itab(in2)` zero would read `n% y(0)`,
/// outside the array, which has no defined value (#169,
/// deferred #675).
#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn get1_derivs(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    dydt: &mut [[Quad; NUM_RVS]],
    eps_nuc_mev: &mut [Quad; NUM_RVS],
    i: usize,
    temp: f64,
    den: f64,
    use_3a_fl87: bool,
    symbolic: bool,
    just_dydt: bool,
) -> Result<(), NetError> {
    let rxn = &g.reactions[i];
    let fail = |what: &str| {
        Err(NetError::IntegrationError(format!(
            "get1_derivs: {} {what} (net/private/net_derivs.f90)",
            rxn.name
        )))
    };
    if rxn.out_num[0] == 0 {
        w.raw_rate[i] = 0.0;
        w.screened_rate[i] = 0.0;
        w.eps_nuc_rate[i] = 0.0;
        w.eps_neu_rate[i] = 0.0;
        return Ok(());
    }
    if (rxn.name == "r_he4_he4_he4_to_c12" && use_3a_fl87)
        || rxn.name == "rn14ag_lite"
    {
        return Ok(());
    }

    let n_in = rxn.num_in;
    let n_out = rxn.num_out;

    let prot = g.net_iso.get(IPROTON).copied().unwrap_or(0);
    let h1 = g.net_iso.get(IH1).copied().unwrap_or(0);

    // Outputs (`:1180-1218`): each used slot must be in the net, and at
    // most three outputs.
    let mut i_out = [0usize; 3];
    let mut c_out = [0.0; 3];
    for k in 0..n_out.min(3) {
        c_out[k] = f64::from(rxn.out_num[k]);
        let cid_out = rxn.out_iso[k] as usize;
        // Guard invalid nuclide IDs (`net/private/net_derivs.f90:1182-1211`; deferred `#169`).
        i_out[k] = *g.net_iso.get(cid_out).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!(
                "get1_derivs: unknown out nuclide id {cid_out} in '{}'",
                rxn.name
            ))
        })?;
        if i_out[k] == 0 {
            return fail(&format!("itab(out{}) = 0", k + 1));
        }
    }
    if n_out >= 4 {
        return fail("num_reaction_outputs >= 4");
    }

    // Inputs (`:1220-1236`).
    let mut i_in = [0usize; 3];
    let mut c_in = [0.0; 3];
    let mut in1 = 0usize;
    if (1..=3).contains(&n_in) {
        for k in 0..n_in {
            c_in[k] = f64::from(rxn.in_num[k]);
            let cid_in = rxn.in_iso[k] as usize;
            i_in[k] = *g.net_iso.get(cid_in).ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!(
                    "get1_derivs: unknown in nuclide id {cid_in} in '{}'",
                    rxn.name
                ))
            })?;
        }
        in1 = rxn.in_iso[0] as usize;
    }

    // `switch_to_prot` (`:1238-1259`): the first matching slot on each side
    // only, testing every slot index (unused ones are 0) against `h1`.
    let switch_to_prot =
        prot != 0 && g.reaction_max_z[i] >= MIN_Z_FOR_SWITCH_TO_PROT;
    if switch_to_prot {
        if i_in[0] == h1 {
            in1 = IPROTON;
            i_in[0] = prot;
        } else if i_in[1] == h1 {
            i_in[1] = prot;
        } else if i_in[2] == h1 {
            i_in[2] = prot;
        }
        if i_out[0] == h1 {
            i_out[0] = prot;
        } else if i_out[1] == h1 {
            i_out[1] = prot;
        } else if i_out[2] == h1 {
            i_out[2] = prot;
        }
    }

    let r;
    let mut idr = [0usize; 3];
    let mut dr = [0.0; 3];

    if n_in == 1 {
        let i1 = i_in[0];
        if i1 == 0 {
            return fail("itab(in1) = 0");
        }
        let y1 = w.y[i1 - 1];
        let cin1 = rxn.in_num[0];
        if cin1 == 1 {
            r = y1;
            idr[0] = i1;
            dr[0] = 1.0;
        } else if cin1 == 3 && in1 != IH1 {
            r = (1.0 / 6.0) * y1 * y1 * y1;
            idr[0] = i1;
            dr[0] = 0.5 * y1 * y1;
        } else {
            r = 0.5 * y1 * y1;
            idr[0] = i1;
            dr[0] = y1;
        }
    } else if n_in == 2 || n_in == 3 {
        let i1 = i_in[0];
        let i2 = i_in[1];
        if i1 == 0 || i2 == 0 {
            // Upstream reads `n% y(0)` here (#169, deferred #675).
            return fail("itab(in1) or itab(in2) = 0 reads n% y(0) (#675)");
        }
        let y1 = w.y[i1 - 1];
        let y2 = w.y[i2 - 1];
        let cin1 = rxn.in_num[0];
        let cin2 = rxn.in_num[1];
        if rxn.rho_exp == 0 {
            r = y1;
            idr[0] = i1;
            dr[0] = 1.0;
            idr[1] = i2;
            dr[1] = 0.0;
        } else if (cin1 == 1 && cin2 == 1) || rxn.rho_exp == 1 {
            r = y1 * y2;
            dr[0] = y1;
            idr[0] = i2;
            dr[1] = y2;
            idr[1] = i1;
        } else if cin1 == 2 && cin2 == 1 {
            r = 0.5 * y1 * y1 * y2;
            dr[0] = 0.5 * y1 * y1;
            idr[0] = i2;
            dr[1] = y1 * y2;
            idr[1] = i1;
        } else if cin1 == 1 && cin2 == 2 {
            r = y1 * 0.5 * y2 * y2;
            dr[0] = y1 * y2;
            idr[0] = i2;
            dr[1] = 0.5 * y2 * y2;
            idr[1] = i1;
        } else if cin1 == 2 && cin2 == 2 {
            r = 0.5 * y1 * y1 * 0.5 * y2 * y2;
            dr[0] = 0.5 * y1 * y1 * y2;
            idr[0] = i2;
            dr[1] = y1 * 0.5 * y2 * y2;
            idr[1] = i1;
        } else {
            return fail("invalid coefficient");
        }
        if n_in == 3 {
            dr[2] = 0.0;
            idr[2] = i_in[2];
            if i_in[2] == 0 {
                return fail("itab(in3) = 0");
            }
        }
    } else {
        return fail("invalid specification");
    }

    // Output counts the dispatch allows (`:1364-1476`).
    let outputs_ok = match n_in {
        1 | 2 => (1..=3).contains(&n_out),
        _ => (1..=2).contains(&n_out),
    };
    if !outputs_ok {
        return fail(&format!(
            "too many reaction_outputs for num_reaction_inputs == {n_in}"
        ));
    }

    if n_in == 1 && n_out == 1 {
        let weak_id = g.weak_reaction_index[i];
        if weak_id > g.num_wk_reactions {
            return fail(&format!(
                "weak_id {weak_id} > num_wk_reactions {}",
                g.num_wk_reactions
            ));
        }
        if weak_id > 0 && g.weaklib_ids[weak_id - 1] > 0 {
            let wk = weak_id - 1;
            w.rate_screened[i] = w.wk_lambda[wk];
            w.rate_screened_dt[i] = w.wk_dlambda_dln_t[wk] / temp;
            w.rate_screened_drho[i] = w.wk_dlambda_dln_rho[wk] / den;
            do_in_out_neu(
                g,
                w,
                dydt,
                eps_nuc_mev,
                i,
                r,
                n_in,
                i_in,
                c_in,
                n_out,
                i_out,
                c_out,
                idr,
                dr,
                w.wk_q[wk],
                w.wk_qneu[wk],
                w.wk_dqneu_dln_t[wk] / temp,
                w.wk_dqneu_dln_rho[wk] / den,
                symbolic,
                just_dydt,
            )?;
            return Ok(());
        }
    }

    do_in_out(
        g,
        w,
        dydt,
        eps_nuc_mev,
        i,
        r,
        n_in,
        i_in,
        c_in,
        n_out,
        i_out,
        c_out,
        idr,
        dr,
        symbolic,
        just_dydt,
    )
}

#[cfg(test)]
#[path = "unit_tests/inline/derivs.rs"]
mod tests;
