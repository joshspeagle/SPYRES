// SPDX-License-Identifier: GPL-3.0-or-later
//! On-the-fly Fermi-Dirac phase-space weak rates
//! (`rates/private/eval_ecapture.f90`).

use spyres_autodiff::AutoDiffReal2VarOrder1;
use spyres_chem::NuclideCatalog;
use spyres_const::{CLIGHT, FINE, KEV, LN2, ME, MEV_TO_ERGS, PI};

use crate::coulomb::{do_mui_coulomb, do_vs_coulomb};
use crate::ecapture_psi::{psi_iec_and_jec, psi_iee_and_jee};
use crate::loader::EcaptureTables;
use crate::types::{
    CoulombMuiOption, CoulombVsOption, RatesError, WeakRateEval,
};

pub use crate::coulomb::{
    coulomb_set_context, eval_mui_coulomb, eval_mui_coulomb_with_derivs,
    eval_vs_coulomb, eval_vs_coulomb_with_derivs, CoulombInfo,
};
pub use crate::ecapnuc::eval_ecapnuc_rate;

/// The special weak-rate state that upstream keeps in `rates_def` globals:
/// `do_ecapture` (set from `use_special_weak_rates`,
/// `rates/public/rates_lib.f90:74`), the transitions and states loaded by
/// `load_ecapture_data` (`rates_lib.f90:81`), and `which_mui_coulomb` /
/// `which_vs_coulomb` (`star/job/run_star_support.f90:2053-2054`). Its
/// presence on a network means `do_ecapture = .true.`.
#[derive(Debug, Clone)]
pub struct SpecialWeakRates {
    /// States and transitions from `special_weak_{states,transitions}_file`.
    pub tables: EcaptureTables,
    /// `which_mui_coulomb` (`ion_coulomb_corrections`).
    pub which_mui: CoulombMuiOption,
    /// `which_vs_coulomb` (`electron_coulomb_corrections`).
    pub which_vs: CoulombVsOption,
}

impl SpecialWeakRates {
    /// Applies `do_eval_ecapture_reaction_info`
    /// (`rates/private/eval_ecapture.f90:32-310`) to one weaklib reaction
    /// `lhs -> rhs`.
    ///
    /// Returns `Ok(None)` where upstream leaves the weaklib values of the
    /// reaction untouched: when the electrons are not degenerate enough
    /// (`if (eta < 2*beta) return`, `eval_ecapture.f90:114`) or when the pair
    /// is not in the transitions dictionary (`eval_ecapture.f90:135-140`).
    ///
    /// # Errors
    /// Returns [`RatesError`] where upstream stops: a transition pair whose
    /// nuclide has no states entry (`eval_ecapture.f90:184-205`), a state
    /// index outside the states list, a reaction whose charge change is not
    /// $\pm 1$ (upstream then reads the uninitialised `Ie_ad`), or the
    /// `eval_psi.f90` stop conditions (`#884`).
    #[allow(clippy::too_many_arguments)]
    pub fn eval_reaction(
        &self,
        cc: &CoulombInfo,
        lhs: &str,
        rhs: &str,
        t9: f64,
        etak: f64,
        d_etak_dln_t: f64,
        d_etak_dln_rho: f64,
    ) -> Result<Option<WeakRateEval>, RatesError> {
        eval_ecapture_reaction(
            &self.tables,
            self.which_mui,
            self.which_vs,
            Some(cc),
            lhs,
            rhs,
            t9,
            etak,
            d_etak_dln_t,
            d_etak_dln_rho,
        )
    }

    /// [`Self::eval_reaction`] for a caller whose `Coulomb_Info` is never
    /// filled, `eval1_weak_rate` (`net/private/net_derivs.f90:1582-1667`,
    /// used by `approx21` for the ni56 and co56 captures).
    ///
    /// # Errors
    /// As [`Self::eval_reaction`], and also when the Coulomb options would
    /// read the unset context (`#169`, `#894`).
    pub fn eval_reaction_unset_coulomb(
        &self,
        lhs: &str,
        rhs: &str,
        t9: f64,
        etak: f64,
        d_etak_dln_t: f64,
        d_etak_dln_rho: f64,
    ) -> Result<Option<WeakRateEval>, RatesError> {
        eval_ecapture_reaction(
            &self.tables,
            self.which_mui,
            self.which_vs,
            None,
            lhs,
            rhs,
            t9,
            etak,
            d_etak_dln_t,
            d_etak_dln_rho,
        )
    }
}

/// `kT`, `mec2`, `beta` and the total electron chemical potential `eta`
/// (`rates/private/eval_ecapture.f90:97-111`).
fn ecapture_kt_beta_eta(
    t9: f64,
    etak: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
) -> (
    AutoDiffReal2VarOrder1,
    f64,
    AutoDiffReal2VarOrder1,
    AutoDiffReal2VarOrder1,
) {
    let kt_val = 1.0e3 * KEV * t9; // in MeV
    let kt = AutoDiffReal2VarOrder1::new(kt_val, [kt_val, 0.0]);
    let mec2 = ME * CLIGHT * CLIGHT / MEV_TO_ERGS; // in MeV
    let beta = mec2 / kt;
    // the chemical potentials from the equation of state are kinetic,
    // so add in the rest mass terms
    let eta = AutoDiffReal2VarOrder1::new(
        etak + beta.val,
        [d_etak_dln_t + beta.d1[0], d_etak_dln_rho + beta.d1[1]],
    );
    (kt, mec2, beta, eta)
}

#[allow(clippy::too_many_arguments, clippy::too_many_lines)]
fn eval_ecapture_reaction(
    tables: &EcaptureTables,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    cc: Option<&CoulombInfo>,
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    etak: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
) -> Result<Option<WeakRateEval>, RatesError> {
    let (kt, mec2, beta, eta) =
        ecapture_kt_beta_eta(t9, etak, d_etak_dln_t, d_etak_dln_rho);

    // only evaluate this for really degenerate stuff (`eval_ecapture.f90:114`)
    if eta < 2.0 * beta {
        return Ok(None);
    }

    // `eval_ecapture.f90:135-140`: a reaction not in the ecapture module keeps
    // its weaklib values.
    let Some(trans) = tables.lookup_transitions(lhs_name, rhs_name) else {
        return Ok(None);
    };

    let nuclides = NuclideCatalog::builtin_ref();
    let nuclide = |name: &str| {
        nuclides
            .get_nuclide_index(name)
            .and_then(|id| nuclides.get_by_id(id))
            .ok_or_else(|| {
                RatesError::InvalidTableData(format!(
                    "ecapture: unknown nuclide '{name}'"
                ))
            })
    };
    let n_lhs = nuclide(lhs_name)?;
    let n_rhs = nuclide(rhs_name)?;

    // species charges (`eval_ecapture.f90:150-152`)
    #[allow(clippy::cast_precision_loss)]
    let z_lhs = n_lhs.z as f64;
    #[allow(clippy::cast_precision_loss)]
    let z_rhs = n_rhs.z as f64;

    // `eval_ecapture.f90:155-171`: `rxn_type = int(Z_lhs - Z_rhs)`; the
    // *atomic* mass excesses give the *nuclear* Q.
    #[allow(clippy::cast_possible_truncation)]
    let rxn_type = (z_lhs - z_rhs) as i64;
    let is_ecapture = match rxn_type {
        1 => true,
        -1 => false,
        _ => {
            // Upstream sets neither case and then reads `Ie_ad` / `Je_ad`
            // (`eval_ecapture.f90:243-248`): unset for the first reaction, and
            // the previous reaction's values after that (`#169`, subroutine locals).
            // No shipped transitions file reaches this, so it is an explicit error (`#169`).
            return Err(RatesError::InvalidTableData(format!(
                "ecapture: '{lhs_name} -> {rhs_name}' changes Z by \
                 {rxn_type}, not +-1; MESA 26.4.1 reads uninitialised \
                 phase-space integrals here (eval_ecapture.f90:243-248)"
            )));
        }
    };
    let (qx, g_gm) = if is_ecapture {
        (
            n_lhs.mass_excess - n_rhs.mass_excess - mec2,
            spyres_math::exp(PI * FINE * z_lhs),
        )
    } else {
        (
            n_lhs.mass_excess - n_rhs.mass_excess + mec2,
            spyres_math::exp(PI * FINE * z_rhs),
        )
    };

    // left and right state info (`eval_ecapture.f90:182-205`); upstream stops
    // when either nuclide has no states entry.
    let states_lhs = tables.lookup_states(lhs_name).ok_or_else(|| {
        RatesError::InvalidTableData(format!(
            "ERROR: ecapture_states_number_dict (lhs states): no states for \
             '{lhs_name}' (ecapture_lhs {lhs_name}, ecapture_rhs {rhs_name})"
        ))
    })?;
    let states_rhs = tables.lookup_states(rhs_name).ok_or_else(|| {
        RatesError::InvalidTableData(format!(
            "ERROR: ecapture_states_number_dict (rhs states): no states for \
             '{rhs_name}'"
        ))
    })?;

    // Boltzmann factors, partition function and occupation probabilities of
    // the left-hand states (`eval_ecapture.f90:209-222`); `Eavg` only feeds
    // debug output upstream and is not formed.
    let bf: Vec<AutoDiffReal2VarOrder1> = states_lhs
        .iter()
        .map(|&(e, j)| (2.0 * j + 1.0) * (-e / kt).exp())
        .collect();
    let mut zpart = AutoDiffReal2VarOrder1::zero();
    for &b in &bf {
        zpart = zpart + b;
    }
    let ppi: Vec<AutoDiffReal2VarOrder1> =
        bf.iter().map(|&b| b / zpart).collect();

    // ion chemical potentials (in units of kT) and screening potential
    // (`eval_ecapture.f90:237-251`). `do_mui_coulomb` and `do_Vs_coulomb`
    // read `cc` only for an option other than `None`
    // (`eval_coulomb.f90:51-61`, `:76-90`). A caller that never fills its
    // `Coulomb_Info` (`eval1_weak_rate`, `net/private/net_derivs.f90:1597,
    // 1641-1642`) passes `None`: reading it would read unset memory upstream,
    // so that path is an error (`#169`, deferred `#894`).
    let unset_cc = CoulombInfo::zero();
    let cc = match cc {
        Some(cc) => cc,
        None if which_mui == CoulombMuiOption::None
            && which_vs == CoulombVsOption::None =>
        {
            &unset_cc
        }
        None => {
            return Err(RatesError::InvalidOption(format!(
                "special weak rate {lhs_name} -> {rhs_name} would read the \
                 Coulomb_Info that eval1_weak_rate never sets \
                 (net/private/net_derivs.f90:1597-1647, \
                 rates/private/eval_ecapture.f90:242-249); MESA 26.4.1 reads \
                 unset memory here (#894)"
            )));
        }
    };
    let mui_lhs = do_mui_coulomb(which_mui, cc, z_lhs);
    let mui_rhs = do_mui_coulomb(which_mui, cc, z_rhs);
    let delta_mui = mui_lhs - mui_rhs;
    let delta_q = delta_mui * kt;
    let vs = do_vs_coulomb(which_vs, cc, z_lhs);
    let f_mue = 1.0 - vs;

    let mut lambda_ad = AutoDiffReal2VarOrder1::zero();
    let mut neutrino_ad = AutoDiffReal2VarOrder1::zero();

    // phase space integrals (`eval_ecapture.f90:258-284`)
    for &(si, sf, logft) in trans {
        let level = |states: &[(f64, f64)], idx: isize, side: &str| {
            usize::try_from(idx)
                .ok()
                .and_then(|v| v.checked_sub(1))
                .and_then(|k| states.get(k))
                .map(|&(e, _)| e)
                .ok_or_else(|| {
                    RatesError::InvalidTableData(format!(
                        "ecapture {side} state index {idx} out of range \
                         (len={}) for '{lhs_name} -> {rhs_name}' \
                         (eval_ecapture.f90:231,263-264; #1857)",
                        states.len()
                    ))
                })
        };
        let ei = level(states_lhs, si, "initial")?;
        let ef = level(states_rhs, sf, "final")?;

        // energy difference, including electron rest mass
        let zeta = (qx + delta_q - ef + ei) / kt;

        let (ie_ad, je_ad) = if is_ecapture {
            psi_iec_and_jec(beta, zeta, f_mue * eta)?
        } else {
            psi_iee_and_jee(beta, zeta, f_mue * eta)?
        };

        // fermi-function correction factor
        let ie_ad = g_gm * ie_ad;
        let je_ad = g_gm * je_ad;

        // convert to rates; protect against 0s
        let ln2ft = LN2 * spyres_math::exp10(-logft);
        if ie_ad > 0.0 && je_ad > 0.0 {
            let pj = ppi[(si as usize) - 1];
            lambda_ad = lambda_ad + ie_ad * ln2ft * pj;
            neutrino_ad = neutrino_ad + mec2 * je_ad * ln2ft * pj;
        }
    }

    let qneu_ad = if lambda_ad > 1.0e-30 {
        neutrino_ad / lambda_ad
    } else {
        AutoDiffReal2VarOrder1::zero()
    };

    // Q is the change in rest mass only (`eval_ecapture.f90:297-317`).
    let q = if is_ecapture { qx + mec2 } else { qx - mec2 };
    Ok(Some(WeakRateEval {
        lambda: lambda_ad.val,
        dlambda_dln_t: lambda_ad.d1[0],
        dlambda_dln_rho: lambda_ad.d1[1],
        q,
        dq_dln_t: 0.0,
        dq_dln_rho: 0.0,
        qneu: qneu_ad.val,
        dqneu_dln_t: qneu_ad.d1[0],
        dqneu_dln_rho: qneu_ad.d1[1],
    }))
}

/// Standalone pair evaluation used by the diagnostic wrappers below: the
/// Coulomb context is rebuilt from `temp = t9 * 1e9` and
/// `den = ye_rho / (zbar / abar)`, and a non-degenerate point returns
/// `lambda = 0` with the rest-mass `Q` instead of leaving weaklib values.
#[allow(clippy::too_many_arguments)]
fn eval_ecapture_pair_standalone(
    tables: &EcaptureTables,
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    let (_, _, _, _, _, q_tot) = tables.pair_data(lhs_name, rhs_name)?;
    let temp = t9 * 1.0e9;
    let den = ye_rho / (zbar / abar);
    let cc = coulomb_set_context(
        temp,
        den,
        spyres_math::log10(temp),
        spyres_math::log10(den),
        zbar,
        abar,
        0.0,
    );
    let ev = eval_ecapture_reaction(
        tables,
        which_mui,
        which_vs,
        Some(&cc),
        lhs_name,
        rhs_name,
        t9,
        eta_k,
        d_etak_dln_t,
        d_etak_dln_rho,
    )?;
    Ok(ev.unwrap_or(WeakRateEval {
        lambda: 0.0,
        dlambda_dln_t: 0.0,
        dlambda_dln_rho: 0.0,
        q: q_tot,
        dq_dln_t: 0.0,
        dq_dln_rho: 0.0,
        qneu: 0.0,
        dqneu_dln_t: 0.0,
        dqneu_dln_rho: 0.0,
    }))
}

/// Evaluates on-the-fly electron-capture and $\beta^-$-decay rates via exact
/// relativistic Fermi-Dirac phase-space integrals $I_{\mathrm{ec}}, J_{\mathrm{ec}},
/// I_{\mathrm{ee}}, J_{\mathrm{ee}}$ (`eval_ecapture.f90` and `eval_psi.f90`),
/// assuming zero kinetic degeneracy derivatives (`d_etak_dln_t = d_etak_dln_rho = 0`).
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not in
/// the special transitions catalog, or the errors of
/// [`SpecialWeakRates::eval_reaction`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ecapture_pair(
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    eval_ecapture_pair_with_derivs(
        lhs_name, rhs_name, t9, ye_rho, eta_k, 0.0, 0.0, which_mui, which_vs,
        zbar, abar,
    )
}

/// Evaluates on-the-fly electron-capture and $\beta^-$-decay rates with full
/// logarithmic temperature and density derivatives using custom nuclear state
/// and transition tables ([`EcaptureTables`]).
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not in
/// `tables`, [`RatesError::InvalidTableData`] if an isotope or state index is
/// invalid, or the errors of [`SpecialWeakRates::eval_reaction`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ecapture_pair_with_tables(
    tables: &EcaptureTables,
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    eval_ecapture_pair_standalone(
        tables,
        lhs_name,
        rhs_name,
        t9,
        ye_rho,
        eta_k,
        d_etak_dln_t,
        d_etak_dln_rho,
        which_mui,
        which_vs,
        zbar,
        abar,
    )
}

/// Evaluates on-the-fly electron-capture and $\beta^-$-decay rates including full
/// logarithmic temperature and density derivatives (`dlambda_dln_t`,
/// `dlambda_dln_rho`, `dqneu_dln_t`, `dqneu_dln_rho`) using upstream MESA's
/// first-order two-variable dual arithmetic (`eval_ecapture.f90` and `eval_psi.f90`)
/// and the built-in [`EcaptureTables::builtin`] tables.
///
/// # Errors
/// Returns [`RatesError::UnknownWeakPair`] if `(lhs_name, rhs_name)` is not in
/// the built-in ecapture transitions catalog, [`RatesError::InvalidTableData`]
/// if an isotope or state index is invalid, or the errors of
/// [`SpecialWeakRates::eval_reaction`].
#[allow(clippy::too_many_arguments)]
pub fn eval_ecapture_pair_with_derivs(
    lhs_name: &str,
    rhs_name: &str,
    t9: f64,
    ye_rho: f64,
    eta_k: f64,
    d_etak_dln_t: f64,
    d_etak_dln_rho: f64,
    which_mui: CoulombMuiOption,
    which_vs: CoulombVsOption,
    zbar: f64,
    abar: f64,
) -> Result<WeakRateEval, RatesError> {
    eval_ecapture_pair_standalone(
        EcaptureTables::builtin(),
        lhs_name,
        rhs_name,
        t9,
        ye_rho,
        eta_k,
        d_etak_dln_t,
        d_etak_dln_rho,
        which_mui,
        which_vs,
        zbar,
        abar,
    )
}
