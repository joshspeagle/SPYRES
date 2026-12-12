// SPDX-License-Identifier: GPL-3.0-or-later
//! Weaklib rate evaluation, low-temperature blending, and per-network
//! weaklib table lookup (`rates/private/eval_weak.f90` and
//! `net/private/net_derivs_support.f90`).

use spyres_chem::{NuclideCatalog, NuclideEntry};
use spyres_const::LN2;
use spyres_rates::{
    coulomb_set_context, eval_reaclib_terms, eval_weak_reaction_pair_ierr,
    try_eval_weak_reaction_with_table_ierr, CoulombInfo, RatesCatalog,
    ReaclibTerm, SpecialWeakRates, WeakRateEval, WeakTable,
    DEFAULT_REACLIB_MIN_T9,
};

use crate::types::{NetError, NetGeneralInfo};
use crate::work_state::NetWorkState;

const ZERO_WEAK: WeakRateEval = WeakRateEval {
    lambda: 0.0,
    dlambda_dln_t: 0.0,
    dlambda_dln_rho: 0.0,
    q: 0.0,
    dq_dln_t: 0.0,
    dq_dln_rho: 0.0,
    qneu: 0.0,
    dqneu_dln_t: 0.0,
    dqneu_dln_rho: 0.0,
};

/// Output fields of [`eval1_weak_rate`], [`eval_ni56_ec_rate`], and
/// [`eval_co56_ec_rate`] (`net/private/net_derivs.f90:1548-1667`).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SingleWeakRateEval {
    /// Combined weak rate scaled by `weak_rate_factor` ($\mathrm{s}^{-1}$).
    pub rate: f64,
    /// Logarithmic temperature derivative scaled by `weak_rate_factor` ($\mathrm{s}^{-1}$).
    pub d_rate_dln_t: f64,
    /// Logarithmic density derivative scaled by `weak_rate_factor` ($\mathrm{s}^{-1}$).
    pub d_rate_dln_rho: f64,
    /// Total reaction energy $Q$ ($\mathrm{MeV}$).
    pub q: f64,
    /// Neutrino energy loss $Q_{\nu}$ ($\mathrm{MeV}$).
    pub qneu: f64,
    /// $\partial Q_{\nu} / \partial \ln T$ ($\mathrm{MeV}$).
    pub dqneu_dln_t: f64,
    /// $\partial Q_{\nu} / \partial \ln \rho$ ($\mathrm{MeV}$).
    pub dqneu_dln_rho: f64,
}

fn nuclide_pair<'a>(
    nuclides: &'a NuclideCatalog,
    rxn_name: &str,
    cid_lhs: usize,
    cid_rhs: usize,
) -> Result<(&'a NuclideEntry, &'a NuclideEntry), NetError> {
    let get = |cid: usize| {
        nuclides.get_by_id(cid).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!(
                "weak reaction '{rxn_name}': unknown nuclide id {cid}"
            ))
        })
    };
    Ok((get(cid_lhs)?, get(cid_rhs)?))
}

fn eval_weak_blended_no_special_ierr(
    rxn_name: &str,
    weak_info: [u16; 2],
    has_weaklib: bool,
    user_table: Option<&WeakTable>,
    t9: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<(WeakRateEval, bool), NetError> {
    let nuclides = NuclideCatalog::builtin_ref();
    let cat = RatesCatalog::builtin();
    let cid_lhs = weak_info[0] as usize;
    let cid_rhs = weak_info[1] as usize;
    if cid_lhs == 0 || cid_rhs == 0 {
        return Ok((ZERO_WEAK, false));
    }
    let (e_lhs, e_rhs) = nuclide_pair(nuclides, rxn_name, cid_lhs, cid_rhs)?;

    let (mut ev, wk_ierr) =
        if let (true, Some(table)) = (has_weaklib, user_table) {
            try_eval_weak_reaction_with_table_ierr(
                table,
                &e_lhs.name,
                &e_rhs.name,
                t9,
                ye_rho,
                use_suzuki,
            )
            .map_err(|e| {
                NetError::IntegrationError(format!(
                    "weak reaction '{rxn_name}' ({} -> {}): {e}",
                    e_lhs.name, e_rhs.name
                ))
            })?
        } else if has_weaklib {
            eval_weak_reaction_pair_ierr(
                &e_lhs.name,
                &e_rhs.name,
                t9,
                ye_rho,
                use_suzuki,
            )
            .map_err(|e| {
                NetError::IntegrationError(format!(
                    "weak reaction '{rxn_name}' ({} -> {}): {e}",
                    e_lhs.name, e_rhs.name
                ))
            })?
        } else {
            (ZERO_WEAK, false)
        };

    let low_t_rate =
        weak_low_t_rate(cat, rxn_name, weak_info[0], weak_info[1], has_weaklib);
    if low_t_rate > 0.0 {
        if !has_weaklib {
            ev.lambda = low_t_rate;
            ev.dlambda_dln_t = 0.0;
            ev.dlambda_dln_rho = 0.0;
        } else {
            // The `rates_def` blend settings (`rates/public/rates_def.f90:
            // 175-187`), process-wide as upstream.
            let blend = spyres_rates::weaklib_blend();
            let (t_off, t_on) = if e_lhs.z >= blend.weaklib_blend_hi_z {
                (
                    blend.t9_weaklib_full_off_hi_z,
                    blend.t9_weaklib_full_on_hi_z,
                )
            } else {
                (blend.t9_weaklib_full_off, blend.t9_weaklib_full_on)
            };
            let (alfa, d_alfa_dln_t) = if t9 >= t_on {
                (1.0, 0.0)
            } else if t9 > t_off {
                ((t9 - t_off) / (t_on - t_off), t9 / (t_on - t_off))
            } else {
                (0.0, 0.0)
            };
            let beta = 1.0 - alfa;
            let raw_lam = ev.lambda;
            ev.lambda = alfa * raw_lam + beta * low_t_rate;
            // Matches `rates/private/eval_weak.f90:110-120`: MESA updates
            // `lambda(i)` first and forms `dlambda_dlnT(i)` with post-blend
            // `lambda(i)`.
            ev.dlambda_dln_t = alfa * ev.dlambda_dln_t
                + d_alfa_dln_t * (ev.lambda - low_t_rate);
            ev.dlambda_dln_rho *= alfa;
        }
    }
    Ok((ev, wk_ierr))
}

/// The weaklib and low-$T$ part of the weak rate evaluation
/// (`do_eval_weak_reaction_info`, `rates/private/eval_weak.f90`), without the
/// special weak-rate override, for a single reaction (`n = 1`).
///
/// `user_table` is the user weak table (`weak_rate_list.txt`) that replaces
/// the built-in table of the pair (`rates/private/load_weak.f90:618`); the
/// evaluation reads whichever table sits at the pair's index
/// (`eval_weak.f90:207`).
///
/// # Errors
/// Returns [`NetError::IntegrationError`] when weak table evaluation fails
/// (non-finite `log10(ye_rho)`, non-finite `Qneu`, or weaklib final-channel
/// `ierr != 0` with `use_suzuki = false`, matching `eval_weak.f90:169,237,295`).
pub fn eval_weak_blended_no_special(
    rxn_name: &str,
    weak_info: [u16; 2],
    has_weaklib: bool,
    user_table: Option<&WeakTable>,
    t9: f64,
    ye_rho: f64,
    use_suzuki: bool,
) -> Result<WeakRateEval, NetError> {
    let (ev, wk_ierr) = eval_weak_blended_no_special_ierr(
        rxn_name,
        weak_info,
        has_weaklib,
        user_table,
        t9,
        ye_rho,
        use_suzuki,
    )?;
    if wk_ierr {
        return Err(NetError::IntegrationError(format!(
            "weak reaction '{rxn_name}' final-channel weaklib ierr!=0 \
             (eval_weak.f90:237)"
        )));
    }
    Ok(ev)
}

/// Evaluates a single weak reaction with low-$T_9$ Reaclib/halflife blending
/// (`do_eval_weak_reaction_info` in `rates/private/eval_weak.f90`), followed
/// by the special weak-rate override when `special_weak` is given
/// (`eval_weak_reaction_info`, `rates/public/rates_lib.f90:729-767`).
///
/// `special_weak` carries the network's [`SpecialWeakRates`] (upstream
/// `do_ecapture = .true.`) and the [`CoulombInfo`] that `get_weaklib_rates`
/// filled from the net's `(temp, rho, zbar, abar)`.
///
/// # Errors
/// Returns [`NetError::IntegrationError`] when the special weak-rate
/// evaluation fails where upstream stops (see
/// [`SpecialWeakRates::eval_reaction`]).
#[allow(clippy::too_many_arguments)]
pub fn eval_single_weak_blended(
    rxn_name: &str,
    weak_info: [u16; 2],
    has_weaklib: bool,
    t9: f64,
    ye_rho: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    use_suzuki: bool,
    special_weak: Option<(&SpecialWeakRates, &CoulombInfo)>,
) -> Result<WeakRateEval, NetError> {
    eval_single_weak_blended_with_table(
        rxn_name,
        weak_info,
        has_weaklib,
        None,
        t9,
        ye_rho,
        eta,
        d_eta_dln_t,
        d_eta_dln_rho,
        use_suzuki,
        special_weak,
    )
}

/// [`eval_single_weak_blended`] with an optional user weak table
/// (`weak_rate_list.txt`) that replaces the built-in table of the pair
/// (`rates/private/load_weak.f90:618`, read by `eval_weak.f90:207`).
///
/// # Errors
/// As [`eval_single_weak_blended`].
#[allow(clippy::too_many_arguments)]
pub fn eval_single_weak_blended_with_table(
    rxn_name: &str,
    weak_info: [u16; 2],
    has_weaklib: bool,
    user_table: Option<&WeakTable>,
    t9: f64,
    ye_rho: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    use_suzuki: bool,
    special_weak: Option<(&SpecialWeakRates, &CoulombInfo)>,
) -> Result<WeakRateEval, NetError> {
    let mut ev = eval_weak_blended_no_special(
        rxn_name,
        weak_info,
        has_weaklib,
        user_table,
        t9,
        ye_rho,
        use_suzuki,
    )?;
    let nuclides = NuclideCatalog::builtin_ref();
    let cid_lhs = weak_info[0] as usize;
    let cid_rhs = weak_info[1] as usize;
    if cid_lhs == 0 || cid_rhs == 0 {
        return Ok(ev);
    }
    let (e_lhs, e_rhs) = nuclide_pair(nuclides, rxn_name, cid_lhs, cid_rhs)?;

    // `rates/public/rates_lib.f90:758-767`: `if (.not. do_ecapture) return`,
    // then `do_eval_ecapture_reaction_info` (`rates/private/eval_ecapture.f90`)
    // overrides reactions that have a weaklib index (`ir > 0`,
    // `eval_ecapture.f90:121-126`) and appear in the transitions file.
    if let Some((sw, cc)) = special_weak {
        if has_weaklib {
            let ec = sw
                .eval_reaction(
                    cc,
                    &e_lhs.name,
                    &e_rhs.name,
                    t9,
                    eta,
                    d_eta_dln_t,
                    d_eta_dln_rho,
                )
                .map_err(|e| {
                    NetError::IntegrationError(format!(
                        "special weak rate '{rxn_name}' ({} -> {}): {e}",
                        e_lhs.name, e_rhs.name
                    ))
                })?;
            if let Some(ec) = ec {
                ev = ec;
            }
        }
    }

    Ok(ev)
}

/// Returns `true` when `term` is MESA's weaklib-only `reaclib_rates`
/// placeholder (`also_in_reaclib = .false.`, `chapter = 1`, `rflag = 'w'`,
/// `coefficients = [-99, 0, 0, 0, 0, 0, 0]` in
/// `rates/private/reaclib_input.f90:279-294`).
#[inline]
pub(crate) fn is_weaklib_placeholder(term: &ReaclibTerm) -> bool {
    term.chapter == 1
        && term.rflag == b'w'
        && term.coeffs == [-99.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]
}

fn weak_low_t_rate(
    cat: &RatesCatalog,
    rxn_name: &str,
    lhs_id: u16,
    rhs_id: u16,
    has_weaklib: bool,
) -> f64 {
    // In upstream `init_rates_info` (`rates/private/rates_initialize.f90:1256-1262`),
    // predefined `reactions.list` entries call `set_weak_lowT_rate` (`808`, `403-459`)
    // before `finish_rates_def_init` (`55`) extracts `reaclib_rates`. Because
    // `reaclib_rates% reaction_dict` is still null (`reaclib_eval.f90:249-252`),
    // `do_reaclib_indices_for_reaction` fails and falls back to `weak_info.list`
    // (`LN2 / half_life` when present, e.g. `r_be7_wk_li7`, else `-1.0e-99`).
    //
    // Reactions added dynamically via `add_reaction_from_reaclib` (`142-239`,
    // `325`) run after `finish_rates_def_init`: weaklib transitions always
    // resolve at `lo <= num_from_weaklib` (`reaclib_input.f90:279-294`, either
    // via a `-99` placeholder or directly from weaklib), so
    // `also_in_reaclib == .false.` sets `weak_lowT_rate = -1` without
    // evaluating `exp(-99)` or falling back to `weak_info.list`
    // (`rates_initialize.f90:448-451`).
    let is_predefined = cat.reaction_id_by_name(rxn_name).is_some();
    if !is_predefined {
        if let Ok((is_rev, terms)) = cat.reaclib_terms(rxn_name) {
            if !terms.is_empty() {
                let slice = if has_weaklib {
                    &terms[terms.len() - 1..]
                } else {
                    terms
                };
                if has_weaklib && is_weaklib_placeholder(&slice[0]) {
                    return -1.0;
                }
                let (fw, _, rv, _) = eval_reaclib_terms(
                    slice,
                    0.01,
                    DEFAULT_REACLIB_MIN_T9,
                    false,
                );
                return if is_rev { rv } else { fw };
            }
        }
        if has_weaklib {
            return -1.0;
        }
    }
    if let Some((half_life, _)) = cat.weak_info_by_ids(lhs_id, rhs_id) {
        if half_life > 0.0 {
            return LN2 / half_life;
        }
    }
    -1.0e-99
}

/// Populates `w.wk_*` arrays for all weak reactions in `g` (`get_weaklib_rates`
/// in `net/private/net_eval.f90:675-726`).
///
/// The special weak-rate override is active when `g.special_weak_rates` is
/// set (upstream `do_ecapture`).
///
/// # Errors
/// Returns [`NetError`] when a special weak-rate evaluation fails
/// (upstream `ierr /= 0` or `stop`).
#[allow(clippy::too_many_arguments)]
pub fn get_weaklib_rates(
    g: &NetGeneralInfo,
    w: &mut NetWorkState,
    temp: f64,
    log_t: f64,
    rho: f64,
    log_rho: f64,
    ye: f64,
    abar: f64,
    zbar: f64,
    z2bar: f64,
    eta: f64,
    d_eta_dln_t: f64,
    d_eta_dln_rho: f64,
    weak_rate_factor: f64,
    use_suzuki: bool,
) -> Result<(), NetError> {
    // `net_eval.f90:707`: the Coulomb context the ecapture routines read.
    let special = g.special_weak_rates.as_deref().map(|sw| {
        (
            sw,
            coulomb_set_context(temp, rho, log_t, log_rho, zbar, abar, z2bar),
        )
    });
    // `net_eval.f90:710`: `T9 = n% temp*1d-9`, `YeRho = n% ye * n% rho`.
    let t9 = temp * 1.0e-9;
    let ye_rho = ye * rho;
    // Pass 1: `do_eval_weak_reaction_info` (`eval_weak.f90:50-148, 193-310`).
    // Each `ir > 0` reaction overwrites weaklib's `ierr` (`:237`) and
    // `use_suzuki_tables` resets `ierr = 0` (`:251,267`); nothing checks `ierr`
    // until the `do i = 1, n` loop ends (though `is_bad(Qneu(i))` still fails
    // immediately per reaction at `:295`). `ir <= 0` skips via `cycle` (`:199`)
    // without touching the previous reaction's weaklib `ierr`.
    let mut last_wk_ierr_rxn: Option<usize> = None;
    for k in 0..g.num_wk_reactions {
        let rxn_idx = g.weak_reaction_num[k] - 1;
        let rxn = &g.reactions[rxn_idx];
        let has_weaklib = g.weaklib_ids[k] > 0;
        let (ev, wk_ierr) = eval_weak_blended_no_special_ierr(
            &rxn.name,
            rxn.weak_isos,
            has_weaklib,
            g.user_weak_table(rxn.weak_isos),
            t9,
            ye_rho,
            use_suzuki,
        )?;
        if has_weaklib {
            last_wk_ierr_rxn = if wk_ierr { Some(rxn_idx) } else { None };
        }
        w.wk_lambda[k] = ev.lambda;
        w.wk_dlambda_dln_t[k] = ev.dlambda_dln_t;
        w.wk_dlambda_dln_rho[k] = ev.dlambda_dln_rho;
        w.wk_q[k] = ev.q;
        w.wk_qneu[k] = ev.qneu;
        w.wk_dqneu_dln_t[k] = ev.dqneu_dln_t;
        w.wk_dqneu_dln_rho[k] = ev.dqneu_dln_rho;
    }
    if let Some(bad_rxn_idx) = last_wk_ierr_rxn {
        return Err(NetError::IntegrationError(format!(
            "weak reaction '{}' final-channel weaklib ierr!=0 \
             (eval_weak.f90:237)",
            g.reactions[bad_rxn_idx].name
        )));
    }
    // Pass 2: `eval_ecapture_reaction_info` (`rates_lib.f90:758-767`),
    // only invoked after `do_eval_weak_reaction_info` returns `ierr == 0`.
    if let Some((sw, cc)) = special.as_ref() {
        let nuclides = NuclideCatalog::builtin_ref();
        for k in 0..g.num_wk_reactions {
            if g.weaklib_ids[k] == 0 {
                continue;
            }
            let rxn_idx = g.weak_reaction_num[k] - 1;
            let rxn = &g.reactions[rxn_idx];
            let cid_lhs = rxn.weak_isos[0] as usize;
            let cid_rhs = rxn.weak_isos[1] as usize;
            if cid_lhs == 0 || cid_rhs == 0 {
                continue;
            }
            let (e_lhs, e_rhs) =
                nuclide_pair(nuclides, &rxn.name, cid_lhs, cid_rhs)?;
            if let Some(ec) = sw
                .eval_reaction(
                    cc,
                    &e_lhs.name,
                    &e_rhs.name,
                    t9,
                    eta,
                    d_eta_dln_t,
                    d_eta_dln_rho,
                )
                .map_err(|e| {
                    NetError::IntegrationError(format!(
                        "special weak rate '{}' ({} -> {}): {e}",
                        rxn.name, e_lhs.name, e_rhs.name
                    ))
                })?
            {
                w.wk_lambda[k] = ec.lambda;
                w.wk_dlambda_dln_t[k] = ec.dlambda_dln_t;
                w.wk_dlambda_dln_rho[k] = ec.dlambda_dln_rho;
                w.wk_q[k] = ec.q;
                w.wk_qneu[k] = ec.qneu;
                w.wk_dqneu_dln_t[k] = ec.dqneu_dln_t;
                w.wk_dqneu_dln_rho[k] = ec.dqneu_dln_rho;
            }
        }
    }
    if weak_rate_factor < 1.0 {
        for k in 0..g.num_wk_reactions {
            w.wk_lambda[k] *= weak_rate_factor;
            w.wk_dlambda_dln_t[k] *= weak_rate_factor;
            w.wk_dlambda_dln_rho[k] *= weak_rate_factor;
        }
    }
    Ok(())
}

/// Evaluates a single weak reaction (`eval1_weak_rate` in
/// `net/private/net_derivs.f90:1582-1667`), using weaklib tables plus the
/// special e-capture override with `d_eta_dln_t = d_eta_dln_rho = 0.0` and an
/// unset `CoulombInfo` (`#169`, deferred `#894`).
///
/// # Errors
/// Returns [`NetError`] when `id == 0` (`net/private/net_derivs.f90:1607`),
/// when the nuclide IDs are invalid, when table evaluation fails, or when
/// `special_weak` needs Coulomb screening that was never populated.
#[allow(clippy::too_many_arguments)]
pub fn eval1_weak_rate(
    id: usize,
    rxn_name: &str,
    weak_info: [u16; 2],
    temp: f64,
    ye: f64,
    rho: f64,
    eta: f64,
    _zbar: f64,
    weak_rate_factor: f64,
    use_suzuki: bool,
    user_table: Option<&WeakTable>,
    special_weak: Option<&SpecialWeakRates>,
) -> Result<SingleWeakRateEval, NetError> {
    if id == 0 {
        return Err(NetError::InvalidReactionOrIso(format!(
            "eval1_weak_rate: weak rate id == 0 for '{rxn_name}' (net/private/net_derivs.f90:1607)"
        )));
    }
    let t9 = temp * 1.0e-9;
    let ye_rho = ye * rho;
    let mut ev = eval_weak_blended_no_special(
        rxn_name, weak_info, true, user_table, t9, ye_rho, use_suzuki,
    )?;
    if let Some(sw) = special_weak {
        let cid_lhs = weak_info[0] as usize;
        let cid_rhs = weak_info[1] as usize;
        if cid_lhs != 0 && cid_rhs != 0 {
            let nuclides = NuclideCatalog::builtin_ref();
            let (e_lhs, e_rhs) =
                nuclide_pair(nuclides, rxn_name, cid_lhs, cid_rhs)?;
            if let Some(ec) = sw
                .eval_reaction_unset_coulomb(
                    &e_lhs.name,
                    &e_rhs.name,
                    t9,
                    eta,
                    0.0,
                    0.0,
                )
                .map_err(|e| {
                    NetError::IntegrationError(format!(
                        "special weak rate '{rxn_name}' ({} -> {}): {e}",
                        e_lhs.name, e_rhs.name
                    ))
                })?
            {
                ev = ec;
            }
        }
    }
    Ok(SingleWeakRateEval {
        rate: ev.lambda * weak_rate_factor,
        d_rate_dln_t: ev.dlambda_dln_t * weak_rate_factor,
        d_rate_dln_rho: ev.dlambda_dln_rho * weak_rate_factor,
        q: ev.q,
        qneu: ev.qneu,
        dqneu_dln_t: ev.dqneu_dln_t,
        dqneu_dln_rho: ev.dqneu_dln_rho,
    })
}

/// Evaluates the ${}^{56}\mathrm{Ni}$ electron-capture rate
/// (`eval_ni56_ec_rate` in `net/private/net_derivs.f90:1548-1563`).
///
/// # Errors
/// As [`eval1_weak_rate`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ni56_ec_rate(
    temp: f64,
    den: f64,
    ye: f64,
    eta: f64,
    zbar: f64,
    weak_rate_factor: f64,
    use_suzuki: bool,
    special_weak: Option<&SpecialWeakRates>,
) -> Result<SingleWeakRateEval, NetError> {
    let cat = NuclideCatalog::builtin_ref();
    let cid_ni56 = cat.get_nuclide_index("ni56").ok_or_else(|| {
        NetError::InvalidReactionOrIso("missing nuclide 'ni56'".to_string())
    })? as u16;
    let cid_co56 = cat.get_nuclide_index("co56").ok_or_else(|| {
        NetError::InvalidReactionOrIso("missing nuclide 'co56'".to_string())
    })? as u16;
    eval1_weak_rate(
        1,
        "rni56ec_to_fe56",
        [cid_ni56, cid_co56],
        temp,
        ye,
        den,
        eta,
        zbar,
        weak_rate_factor,
        use_suzuki,
        None,
        special_weak,
    )
}

/// Evaluates the ${}^{56}\mathrm{Co}$ electron-capture rate
/// (`eval_co56_ec_rate` in `net/private/net_derivs.f90:1566-1580`).
///
/// # Errors
/// As [`eval1_weak_rate`].
#[allow(clippy::too_many_arguments)]
pub fn eval_co56_ec_rate(
    temp: f64,
    den: f64,
    ye: f64,
    eta: f64,
    zbar: f64,
    weak_rate_factor: f64,
    use_suzuki: bool,
    special_weak: Option<&SpecialWeakRates>,
) -> Result<SingleWeakRateEval, NetError> {
    let cat = NuclideCatalog::builtin_ref();
    let cid_co56 = cat.get_nuclide_index("co56").ok_or_else(|| {
        NetError::InvalidReactionOrIso("missing nuclide 'co56'".to_string())
    })? as u16;
    let cid_fe56 = cat.get_nuclide_index("fe56").ok_or_else(|| {
        NetError::InvalidReactionOrIso("missing nuclide 'fe56'".to_string())
    })? as u16;
    eval1_weak_rate(
        1,
        "rco56ec_to_fe56",
        [cid_co56, cid_fe56],
        temp,
        ye,
        den,
        eta,
        zbar,
        weak_rate_factor,
        use_suzuki,
        None,
        special_weak,
    )
}

#[cfg(test)]
#[path = "unit_tests/inline/weak_eval.rs"]
mod tests;
