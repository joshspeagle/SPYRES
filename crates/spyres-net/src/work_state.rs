// SPDX-License-Identifier: GPL-3.0-or-later
//! Per-evaluation working buffers and branch-checked outputs corresponding to
//! `type(Net_Info)` (`net/public/net_def.f90`).

use crate::approx21_qs::resolve_q_slice_or_default;
use crate::types::{NetError, NetGeneralInfo, NUM_CATEGORIES};

/// Branch-checked view of populated output buffers on [`NetWorkState`].
///
/// Network evaluation populates either `DirectCgs` (when `g.doing_approx21`
/// is true) or `Molar` otherwise. The inactive branch's buffers are not
/// written and are reachable only through this view, which never returns
/// them (#1991): on the `approx21` path upstream never writes `n% dydt` or
/// `n% d_dydt_dy` (`net/private/net_eval.f90:218-238`; in `net_eval.o`,
/// `eval_net_approx21_procs` and `get_approx21_eps_info` hold no reference
/// to their descriptors at `Net_Info` offsets `0x9b0` and `0x2c0`), and they
/// are fresh allocations (`net/private/net_initialize.f90:113, 117`) with no
/// defined contents unless `fill_arrays_with_NaNs`, which defaults to
/// `.false.` (`star/defaults/controls.defaults:11574`, passed to the net as
/// `net_rq% fill_arrays_with_nans` at `star/private/net.f90:689`).
#[derive(Debug, Clone, Copy)]
pub enum NetWorkOutputs<'a> {
    /// Direct CGS / mass-fraction outputs when `g.doing_approx21` is true.
    ///
    /// The four derivative slices are `None` after a `just_dxdt`
    /// evaluation: upstream returns at `net/private/net_eval.f90:384` before
    /// setting them and `unpack_for_export` copies unset `n%` arrays
    /// (`:324-332`), so they have no value to give (#1993). Readers return
    /// [`NetError::UndefinedOutput`] on `None`.
    DirectCgs {
        /// Category energy rates ($\mathrm{erg\,g^{-1}\,s^{-1}}$).
        eps_nuc_categories: &'a [f64; NUM_CATEGORIES],
        /// $\partial\epsilon_{\mathrm{nuc}}/\partial X_i$ (`num_isos`).
        d_eps_nuc_dx: Option<&'a [f64]>,
        /// Mass-fraction rates $dX_i/dt$ ($\mathrm{s^{-1}}$, `num_isos`).
        dxdt: &'a [f64],
        /// $\partial(dX_i/dt)/\partial T$ (`num_isos`).
        d_dxdt_dt: Option<&'a [f64]>,
        /// $\partial(dX_i/dt)/\partial\rho$ (`num_isos`).
        d_dxdt_drho: Option<&'a [f64]>,
        /// $\partial(dX_i/dt)/\partial X_j$ (`num_isos * num_isos`).
        d_dxdt_dx: Option<&'a [f64]>,
    },
    /// Molar / MeV outputs populated for non-`approx21` networks.
    Molar {
        /// Category energy rates in $\mathrm{MeV\,g^{-1}\,s^{-1}}$.
        eps_nuc_categories_mev: &'a [f64; NUM_CATEGORIES],
        /// Total neutrino loss rate in $\mathrm{MeV\,g^{-1}\,s^{-1}}$.
        eps_neu_total_mev: f64,
        /// $\partial\epsilon_{\mathrm{nuc,MeV}}/\partial Y_i$ (`num_isos`).
        d_eps_nuc_dy: &'a [f64],
        /// Molar Jacobian $\partial(dY_i/dt)/\partial Y_j$
        /// (`num_isos * num_isos`).
        d_dydt_dy: &'a [f64],
    },
}

/// Per-evaluation working buffers corresponding to `type(Net_Info)` in
/// `net/public/net_def.f90`.
#[derive(Debug, Clone)]
pub struct NetWorkState {
    /// Molar abundances $Y_i = X_i / A_i$ (`num_isos`).
    pub y: Vec<f64>,
    /// Unscreened reaction rates (`num_reactions`).
    pub rate_raw: Vec<f64>,
    /// $\partial r_{\mathrm{raw}} / \partial T$ (`num_reactions`).
    pub rate_raw_dt: Vec<f64>,
    /// $\partial r_{\mathrm{raw}} / \partial \rho$ (`num_reactions`).
    pub rate_raw_drho: Vec<f64>,
    /// Screened reaction rates (`num_reactions`).
    pub rate_screened: Vec<f64>,
    /// $\partial r_{\mathrm{screened}} / \partial T$ (`num_reactions`).
    pub rate_screened_dt: Vec<f64>,
    /// $\partial r_{\mathrm{screened}} / \partial \rho$ (`num_reactions`).
    pub rate_screened_drho: Vec<f64>,
    /// Exported unscreened rate $\times Y \times N_A$ (`num_reactions`).
    pub raw_rate: Vec<f64>,
    /// Exported screened rate $\times Y \times N_A$ (`num_reactions`).
    pub screened_rate: Vec<f64>,
    /// Nuclear energy rate per reaction in $\mathrm{erg\,g^{-1}\,s^{-1}}$ (`num_reactions`).
    pub eps_nuc_rate: Vec<f64>,
    /// Neutrino loss rate per reaction in $\mathrm{erg\,g^{-1}\,s^{-1}}$ (`num_reactions`).
    pub eps_neu_rate: Vec<f64>,
    /// Nuclear energy generation by category (`NUM_CATEGORIES = 24`).
    pub(crate) eps_nuc_categories: [f64; NUM_CATEGORIES],
    /// Total neutrino loss rate in $\mathrm{MeV\,g^{-1}\,s^{-1}}$ (scaled by
    /// `QCONV` on export); read through [`NetWorkOutputs::Molar`] (#1991).
    pub(crate) eps_neu_total: f64,
    /// $\partial \epsilon_{\mathrm{nuc,MeV}} / \partial Y_i$ (`num_isos`).
    pub(crate) d_eps_nuc_dy: Vec<f64>,
    /// Molar Jacobian $\partial (dY_i/dt) / \partial Y_j$ (`num_isos * num_isos`, row-major).
    pub(crate) d_dydt_dy: Vec<f64>,
    /// Direct CGS category energy rates ($\mathrm{erg\,g^{-1}\,s^{-1}}$)
    /// populated when `g.doing_approx21` (`net_eval.f90:232-237,308-338`).
    pub(crate) direct_eps_nuc_categories: [f64; NUM_CATEGORIES],
    /// Direct CGS $\partial\epsilon_{\mathrm{nuc}}/\partial X_i$ (`num_isos`)
    /// populated when `g.doing_approx21` (`net_eval.f90:431`).
    pub(crate) direct_d_eps_nuc_dx: Vec<f64>,
    /// Direct mass-fraction rates $dX_i/dt$ ($\mathrm{s^{-1}}$, `num_isos`)
    /// populated when `g.doing_approx21` (`net_eval.f90:381`).
    pub(crate) direct_dxdt: Vec<f64>,
    /// Direct $\partial(dX_i/dt)/\partial T$ (`num_isos`) populated when
    /// `g.doing_approx21` (`net_eval.f90:433`).
    pub(crate) direct_d_dxdt_dt: Vec<f64>,
    /// Direct $\partial(dX_i/dt)/\partial\rho$ (`num_isos`) populated when
    /// `g.doing_approx21` (`net_eval.f90:432`).
    pub(crate) direct_d_dxdt_drho: Vec<f64>,
    /// Direct mass-fraction Jacobian $\partial(dX_i/dt)/\partial X_j$
    /// (`num_isos * num_isos`, row-major) populated when `g.doing_approx21`
    /// (`net_eval.f90:435-436`).
    pub(crate) direct_d_dxdt_dx: Vec<f64>,
    last_eval_direct_cgs: Option<bool>,
    /// Whether the last `approx21` evaluation set the derivative outputs
    /// (false after `just_dxdt`, #1993).
    last_eval_has_derivs: bool,
    /// Weaklib combined rate $\lambda$ (`num_wk_reactions`).
    pub wk_lambda: Vec<f64>,
    /// $\partial \lambda / \partial \ln T$ (`num_wk_reactions`).
    pub wk_dlambda_dln_t: Vec<f64>,
    /// $\partial \lambda / \partial \ln \rho$ (`num_wk_reactions`).
    pub wk_dlambda_dln_rho: Vec<f64>,
    /// Weaklib total $Q$ in MeV (`num_wk_reactions`).
    pub wk_q: Vec<f64>,
    /// Weaklib average neutrino energy $Q_{\nu}$ in MeV (`num_wk_reactions`).
    pub wk_qneu: Vec<f64>,
    /// $\partial Q_{\nu} / \partial \ln T$ (`num_wk_reactions`).
    pub wk_dqneu_dln_t: Vec<f64>,
    /// $\partial Q_{\nu} / \partial \ln \rho$ (`num_wk_reactions`).
    pub wk_dqneu_dln_rho: Vec<f64>,
    /// Optional caller-supplied `reaction_Qs` slice indexed by `(rxn.id - 1)`.
    pub(crate) caller_reaction_qs: Vec<f64>,
    /// Optional caller-supplied `reaction_neuQs` slice indexed by `(rxn.id - 1)`.
    pub(crate) caller_reaction_neu_qs: Vec<f64>,
}

impl NetWorkState {
    /// Allocates zeroed working buffers for `g`.
    #[must_use]
    pub fn new(g: &NetGeneralInfo) -> Self {
        let ni = g.num_isos;
        let nd = if g.doing_approx21 { ni } else { 0 };
        let nr = g.num_reactions.max(120);
        let nw = g.num_wk_reactions;
        Self {
            y: vec![0.0; ni],
            rate_raw: vec![0.0; nr],
            rate_raw_dt: vec![0.0; nr],
            rate_raw_drho: vec![0.0; nr],
            rate_screened: vec![0.0; nr],
            rate_screened_dt: vec![0.0; nr],
            rate_screened_drho: vec![0.0; nr],
            raw_rate: vec![0.0; nr],
            screened_rate: vec![0.0; nr],
            eps_nuc_rate: vec![0.0; nr],
            eps_neu_rate: vec![0.0; nr],
            eps_nuc_categories: [0.0; NUM_CATEGORIES],
            eps_neu_total: 0.0,
            d_eps_nuc_dy: vec![0.0; ni],
            d_dydt_dy: vec![0.0; ni * ni],
            direct_eps_nuc_categories: [0.0; NUM_CATEGORIES],
            direct_d_eps_nuc_dx: vec![0.0; nd],
            direct_dxdt: vec![0.0; nd],
            direct_d_dxdt_dt: vec![0.0; nd],
            direct_d_dxdt_drho: vec![0.0; nd],
            direct_d_dxdt_dx: vec![0.0; nd * nd],
            last_eval_direct_cgs: None,
            last_eval_has_derivs: false,
            wk_lambda: vec![0.0; nw],
            wk_dlambda_dln_t: vec![0.0; nw],
            wk_dlambda_dln_rho: vec![0.0; nw],
            wk_q: vec![0.0; nw],
            wk_qneu: vec![0.0; nw],
            wk_dqneu_dln_t: vec![0.0; nw],
            wk_dqneu_dln_rho: vec![0.0; nw],
            caller_reaction_qs: Vec::new(),
            caller_reaction_neu_qs: Vec::new(),
        }
    }

    /// Resets per-evaluation accumulators in `self` for zero-allocation reuse.
    pub fn reset(&mut self, g: &NetGeneralInfo) {
        let ni = g.num_isos;
        let nr = g.num_reactions;
        self.last_eval_direct_cgs = None;
        self.last_eval_has_derivs = false;
        self.caller_reaction_qs.clear();
        self.caller_reaction_neu_qs.clear();
        // The inactive branch is left unwritten (#1991; see `NetWorkOutputs`).
        if g.doing_approx21 {
            self.ensure_direct_export_len(ni);
            self.direct_eps_nuc_categories = [0.0; NUM_CATEGORIES];
            self.direct_d_eps_nuc_dx[..ni].fill(0.0);
            self.direct_dxdt[..ni].fill(0.0);
            self.direct_d_dxdt_dt[..ni].fill(0.0);
            self.direct_d_dxdt_drho[..ni].fill(0.0);
            self.direct_d_dxdt_dx[..ni * ni].fill(0.0);
        } else {
            self.eps_nuc_categories = [0.0; NUM_CATEGORIES];
            self.eps_neu_total = 0.0;
            self.d_eps_nuc_dy[..ni].fill(0.0);
            self.d_dydt_dy[..ni * ni].fill(0.0);
        }
        let nr_clear = if g.doing_approx21 {
            self.raw_rate.len()
        } else {
            nr
        };
        self.raw_rate[..nr_clear].fill(0.0);
        self.screened_rate[..nr_clear].fill(0.0);
        self.eps_nuc_rate[..nr_clear].fill(0.0);
        self.eps_neu_rate[..nr_clear].fill(0.0);
    }

    /// Sets caller-supplied `reaction_Qs` and `reaction_neuQs` for the active
    /// evaluation (`net_eval.f90:128-129`).
    pub(crate) fn set_caller_qs(
        &mut self,
        reaction_qs: &[f64],
        reaction_neu_qs: &[f64],
    ) {
        self.caller_reaction_qs.clear();
        self.caller_reaction_qs.extend_from_slice(reaction_qs);
        self.caller_reaction_neu_qs.clear();
        self.caller_reaction_neu_qs
            .extend_from_slice(reaction_neu_qs);
    }

    /// Returns total $Q$ for 0-based reaction `i`, checking caller `reaction_Qs`
    /// first (`net_derivs.f90`, `#731`).
    pub(crate) fn reaction_q(
        &self,
        g: &NetGeneralInfo,
        i: usize,
    ) -> Result<f64, NetError> {
        let rxn = &g.reactions[i];
        resolve_q_slice_or_default(
            rxn.id,
            &rxn.name,
            &self.caller_reaction_qs,
            rxn.std_q,
        )
    }

    /// Returns `(Q, Qneu)` for 0-based reaction `i`, checking caller `reaction_Qs`
    /// and `reaction_neuQs` first (`net_derivs_support.f90`, `net_eval.f90:177-178`).
    pub(crate) fn reaction_q_pair(
        &self,
        g: &NetGeneralInfo,
        i: usize,
    ) -> Result<(f64, f64), NetError> {
        let rxn = &g.reactions[i];
        let q = resolve_q_slice_or_default(
            rxn.id,
            &rxn.name,
            &self.caller_reaction_qs,
            rxn.std_q,
        )?;
        let qneu = resolve_q_slice_or_default(
            rxn.id,
            &rxn.name,
            &self.caller_reaction_neu_qs,
            rxn.std_qneu * g.reaction_neuqs_factor,
        )?;
        Ok((q, qneu))
    }

    /// Returns a branch-checked view of the output buffers populated by the
    /// most recent full network evaluation.
    ///
    /// # Panics
    ///
    /// Panics if called before a full evaluation (or after a `rates_only`
    /// evaluation or [`Self::reset`]).
    #[must_use]
    pub fn outputs(&self) -> NetWorkOutputs<'_> {
        let ni = self.y.len();
        let direct = self
            .last_eval_direct_cgs
            .expect("NetWorkState::outputs called before full net evaluation");
        if direct {
            let derivs = self.last_eval_has_derivs;
            NetWorkOutputs::DirectCgs {
                eps_nuc_categories: &self.direct_eps_nuc_categories,
                d_eps_nuc_dx: derivs.then(|| &self.direct_d_eps_nuc_dx[..ni]),
                dxdt: &self.direct_dxdt[..ni],
                d_dxdt_dt: derivs.then(|| &self.direct_d_dxdt_dt[..ni]),
                d_dxdt_drho: derivs.then(|| &self.direct_d_dxdt_drho[..ni]),
                d_dxdt_dx: derivs.then(|| &self.direct_d_dxdt_dx[..ni * ni]),
            }
        } else {
            NetWorkOutputs::Molar {
                eps_nuc_categories_mev: &self.eps_nuc_categories,
                eps_neu_total_mev: self.eps_neu_total,
                d_eps_nuc_dy: &self.d_eps_nuc_dy[..ni],
                d_dydt_dy: &self.d_dydt_dy[..ni * ni],
            }
        }
    }

    /// Zeroes molar accumulation buffers and selects the molar output branch
    /// so direct callers of `get_derivs`, `do_in_out`, and `do_in_out_neu` can
    /// read [`Self::outputs`] without first running `eval_net`.
    pub fn zero_molar_scratch(&mut self) {
        self.eps_nuc_categories = [0.0; NUM_CATEGORIES];
        self.eps_neu_total = 0.0;
        self.d_eps_nuc_dy.fill(0.0);
        self.d_dydt_dy.fill(0.0);
        self.last_eval_direct_cgs = Some(false);
    }

    pub(crate) fn set_eval_branch(&mut self, direct_cgs: bool) {
        self.last_eval_direct_cgs = Some(direct_cgs);
        self.last_eval_has_derivs = true;
    }

    /// Marks an `approx21` `just_dxdt` evaluation: `DirectCgs` derivative
    /// slices are then `None` (`net/private/net_eval.f90:384`, #1993).
    pub(crate) fn set_eval_branch_dxdt_only(&mut self) {
        self.last_eval_direct_cgs = Some(true);
        self.last_eval_has_derivs = false;
    }

    /// Ensures `direct_*` export buffers match `species` isotopes.
    pub(crate) fn ensure_direct_export_len(&mut self, species: usize) {
        if self.direct_dxdt.len() != species {
            self.direct_d_eps_nuc_dx.resize(species, 0.0);
            self.direct_dxdt.resize(species, 0.0);
            self.direct_d_dxdt_dt.resize(species, 0.0);
            self.direct_d_dxdt_drho.resize(species, 0.0);
            self.direct_d_dxdt_dx.resize(species * species, 0.0);
        }
    }
}
