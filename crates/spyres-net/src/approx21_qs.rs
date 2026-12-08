// SPDX-License-Identifier: GPL-3.0-or-later
//! Cached standard reaction $Q$ and $Q_\nu$ values used by
//! `approx21_eps_info` (`net/private/net_approx21.f90`).

use std::sync::OnceLock;

use spyres_chem::NuclideCatalog;
use spyres_rates::RatesCatalog;

use crate::reaction_synth::mesa_reaction_qtotal;
use crate::types::{NetError, NetGeneralInfo};

/// Cached standard reaction $Q$ and $Q_\nu$ values used by `approx21_eps_info`.
#[derive(Debug, Clone, Copy)]
pub struct Approx21ReactionQs {
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rpp_to_he3` ($\mathrm{MeV}$).
    pub qtotal_rpp: f64,
    /// Neutrino energy loss $Q_\nu$ for `rpp_to_he3` ($\mathrm{MeV}$).
    pub qneu_rpp: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_he3_he3_to_h1_h1_he4` ($\mathrm{MeV}$).
    pub qr33: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r34_pp2` ($\mathrm{MeV}$).
    pub qtotal_rpp2: f64,
    /// Neutrino energy loss $Q_\nu$ for `r34_pp2` ($\mathrm{MeV}$).
    pub qneu_rpp2: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r34_pp3` ($\mathrm{MeV}$).
    pub qtotal_rpp3: f64,
    /// Neutrino energy loss $Q_\nu$ for `r34_pp3` ($\mathrm{MeV}$).
    pub qneu_rpp3: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rc12_to_n14` ($\mathrm{MeV}$).
    pub qtotal_rcpg: f64,
    /// Neutrino energy loss $Q_\nu$ for `rc12_to_n14` ($\mathrm{MeV}$).
    pub qneu_rcpg: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rn14_to_c12` ($\mathrm{MeV}$).
    pub qtotal_rnpg: f64,
    /// Neutrino energy loss $Q_\nu$ for `rn14_to_c12` ($\mathrm{MeV}$).
    pub qneu_rnpg: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `ro16_to_n14` ($\mathrm{MeV}$).
    pub qtotal_ropg: f64,
    /// Neutrino energy loss $Q_\nu$ for `ro16_to_n14` ($\mathrm{MeV}$).
    pub qneu_ropg: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rn14_to_o16` ($\mathrm{MeV}$).
    pub qrn14_to_o16: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rprot_to_neut` ($\mathrm{MeV}$).
    pub qtotal_rpen: f64,
    /// Neutrino energy loss $Q_\nu$ for `rprot_to_neut` ($\mathrm{MeV}$).
    pub qneu_rpen: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rneut_to_prot` ($\mathrm{MeV}$).
    pub qtotal_rnep: f64,
    /// Neutrino energy loss $Q_\nu$ for `rneut_to_prot` ($\mathrm{MeV}$).
    pub qneu_rnep: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rni56ec_to_co56` ($\mathrm{MeV}$).
    pub qtotal_rni56ec: f64,
    /// Neutrino energy loss $Q_\nu$ for `rni56ec_to_co56` ($\mathrm{MeV}$).
    pub qneu_rni56ec: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rco56ec_to_fe56` ($\mathrm{MeV}$).
    pub qtotal_rco56ec: f64,
    /// Neutrino energy loss $Q_\nu$ for `rco56ec_to_fe56` ($\mathrm{MeV}$).
    pub qneu_rco56ec: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rn14ag_lite` ($\mathrm{MeV}$).
    pub qrn14ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_he4_he4_he4_to_c12` ($\mathrm{MeV}$).
    pub qr3alf: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_c12_ag_o16` ($\mathrm{MeV}$).
    pub qrc12ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_o16_ag_ne20` ($\mathrm{MeV}$).
    pub qro16ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1212` ($\mathrm{MeV}$).
    pub qr1212: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1216_to_mg24` ($\mathrm{MeV}$).
    pub qr1216_to_mg24: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1216_to_si28` ($\mathrm{MeV}$).
    pub qr1216_to_si28: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1616a` ($\mathrm{MeV}$).
    pub qr1616a: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r1616g` ($\mathrm{MeV}$).
    pub qr1616g: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ne20_ag_mg24` ($\mathrm{MeV}$).
    pub qrne20ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_mg24_ag_si28` ($\mathrm{MeV}$).
    pub qrmg24ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_si28_ag_s32` ($\mathrm{MeV}$).
    pub qrsi28ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_s32_ag_ar36` ($\mathrm{MeV}$).
    pub qrs32ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ar36_ag_ca40` ($\mathrm{MeV}$).
    pub qrar36ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ca40_ag_ti44` ($\mathrm{MeV}$).
    pub qrca40ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_ti44_ag_cr48` ($\mathrm{MeV}$).
    pub qrti44ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_cr48_ag_fe52` ($\mathrm{MeV}$).
    pub qrcr48ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `r_fe52_ag_ni56` ($\mathrm{MeV}$).
    pub qrfe52ag: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe52neut_to_fe54` ($\mathrm{MeV}$).
    pub qrfe52neut_to_fe54: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe52aprot_to_fe54` ($\mathrm{MeV}$).
    pub qrfe52aprot_to_fe54: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe54ng_to_fe56` ($\mathrm{MeV}$).
    pub qrfe54ng_to_fe56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe54aprot_to_fe56` ($\mathrm{MeV}$).
    pub qrfe54aprot_to_fe56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe52aprot_to_ni56` ($\mathrm{MeV}$).
    pub qrfe52aprot_to_ni56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rfe54prot_to_ni56` ($\mathrm{MeV}$).
    pub qrfe54prot_to_ni56: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rhe4_breakup` ($\mathrm{MeV}$).
    pub qrhe4_breakup: f64,
    /// Total reaction energy $Q_{\mathrm{tot}}$ for `rhe4_rebuild` ($\mathrm{MeV}$).
    pub qrhe4_rebuild: f64,
}

static APPROX21_QS: OnceLock<Result<Approx21ReactionQs, NetError>> =
    OnceLock::new();

impl Approx21ReactionQs {
    /// Returns a copy with all standard reaction neutrino $Q_\nu$ entries
    /// scaled by `factor` (`star/private/net.f90:202-210`).
    #[must_use]
    pub fn with_neuqs_factor(mut self, factor: f64) -> Self {
        if factor != 1.0 {
            self.qneu_rpp *= factor;
            self.qneu_rpp2 *= factor;
            self.qneu_rpp3 *= factor;
            self.qneu_rcpg *= factor;
            self.qneu_rnpg *= factor;
            self.qneu_ropg *= factor;
            self.qneu_rpen *= factor;
            self.qneu_rnep *= factor;
            self.qneu_rni56ec *= factor;
            self.qneu_rco56ec *= factor;
        }
        self
    }

    /// Resolves `approx21` Q-tables from caller-supplied `reaction_qs` and
    /// `reaction_neu_qs` (`std_reaction_Qs` / `std_reaction_neuQs` indexed by
    /// 1-based reaction ID minus 1), falling back to standard tables and
    /// `g.reaction_neuqs_factor` when a caller slice is empty
    /// (`net/private/net_eval.f90:463-507`, `#649`, `#731`).
    ///
    /// # Errors
    /// Returns [`NetError`] if any required `approx21` reaction cannot be found
    /// in [`RatesCatalog`] or a non-empty caller table is shorter than a
    /// required reaction ID.
    pub fn from_caller_tables(
        g: &NetGeneralInfo,
        reaction_qs: &[f64],
        reaction_neu_qs: &[f64],
    ) -> Result<Self, NetError> {
        if reaction_qs.is_empty() && reaction_neu_qs.is_empty() {
            return Ok(try_global_approx21_qs()?
                .with_neuqs_factor(g.reaction_neuqs_factor));
        }
        let qp = |name: &str| {
            resolve_q_pair_by_name(g, name, reaction_qs, reaction_neu_qs)
        };
        let (qtotal_rpp, qneu_rpp) = qp("rpp_to_he3")?;
        let (qr33, _) = qp("r_he3_he3_to_h1_h1_he4")?;
        let (qtotal_rpp2, qneu_rpp2) = qp("r34_pp2")?;
        let (qtotal_rpp3, qneu_rpp3) = qp("r34_pp3")?;
        let (qtotal_rcpg, qneu_rcpg) = qp("rc12_to_n14")?;
        let (qtotal_rnpg, qneu_rnpg) = qp("rn14_to_c12")?;
        let (qtotal_ropg, qneu_ropg) = qp("ro16_to_n14")?;
        let (qrn14_to_o16, _) = qp("rn14_to_o16")?;
        let (qtotal_rpen, qneu_rpen) = qp("rprot_to_neut")?;
        let (qtotal_rnep, qneu_rnep) = qp("rneut_to_prot")?;
        let (qtotal_rni56ec, qneu_rni56ec) = qp("rni56ec_to_co56")?;
        let (qtotal_rco56ec, qneu_rco56ec) = qp("rco56ec_to_fe56")?;
        let (qrn14ag, _) = qp("rn14ag_lite")?;
        let (qr3alf, _) = qp("r_he4_he4_he4_to_c12")?;
        let (qrc12ag, _) = qp("r_c12_ag_o16")?;
        let (qro16ag, _) = qp("r_o16_ag_ne20")?;
        let (qr1212, _) = qp("r1212")?;
        let (qr1216_to_mg24, _) = qp("r1216_to_mg24")?;
        let (qr1216_to_si28, _) = qp("r1216_to_si28")?;
        let (qr1616a, _) = qp("r1616a")?;
        let (qr1616g, _) = qp("r1616g")?;
        let (qrne20ag, _) = qp("r_ne20_ag_mg24")?;
        let (qrmg24ag, _) = qp("r_mg24_ag_si28")?;
        let (qrsi28ag, _) = qp("r_si28_ag_s32")?;
        let (qrs32ag, _) = qp("r_s32_ag_ar36")?;
        let (qrar36ag, _) = qp("r_ar36_ag_ca40")?;
        let (qrca40ag, _) = qp("r_ca40_ag_ti44")?;
        let (qrti44ag, _) = qp("r_ti44_ag_cr48")?;
        let (qrcr48ag, _) = qp("r_cr48_ag_fe52")?;
        let (qrfe52ag, _) = qp("r_fe52_ag_ni56")?;
        let (qrfe52neut_to_fe54, _) = qp("rfe52neut_to_fe54")?;
        let (qrfe52aprot_to_fe54, _) = qp("rfe52aprot_to_fe54")?;
        let (qrfe54ng_to_fe56, _) = qp("rfe54ng_to_fe56")?;
        let (qrfe54aprot_to_fe56, _) = qp("rfe54aprot_to_fe56")?;
        let (qrfe52aprot_to_ni56, _) = qp("rfe52aprot_to_ni56")?;
        let (qrfe54prot_to_ni56, _) = qp("rfe54prot_to_ni56")?;
        let (qrhe4_breakup, _) = qp("rhe4_breakup")?;
        let (qrhe4_rebuild, _) = qp("rhe4_rebuild")?;
        Ok(Self {
            qtotal_rpp,
            qneu_rpp,
            qr33,
            qtotal_rpp2,
            qneu_rpp2,
            qtotal_rpp3,
            qneu_rpp3,
            qtotal_rcpg,
            qneu_rcpg,
            qtotal_rnpg,
            qneu_rnpg,
            qtotal_ropg,
            qneu_ropg,
            qrn14_to_o16,
            qtotal_rpen,
            qneu_rpen,
            qtotal_rnep,
            qneu_rnep,
            qtotal_rni56ec,
            qneu_rni56ec,
            qtotal_rco56ec,
            qneu_rco56ec,
            qrn14ag,
            qr3alf,
            qrc12ag,
            qro16ag,
            qr1212,
            qr1216_to_mg24,
            qr1216_to_si28,
            qr1616a,
            qr1616g,
            qrne20ag,
            qrmg24ag,
            qrsi28ag,
            qrs32ag,
            qrar36ag,
            qrca40ag,
            qrti44ag,
            qrcr48ag,
            qrfe52ag,
            qrfe52neut_to_fe54,
            qrfe52aprot_to_fe54,
            qrfe54ng_to_fe56,
            qrfe54aprot_to_fe56,
            qrfe52aprot_to_ni56,
            qrfe54prot_to_ni56,
            qrhe4_breakup,
            qrhe4_rebuild,
        })
    }
}

fn catalog_q_pair_with_id(name: &str) -> Result<(usize, f64, f64), NetError> {
    let cat = RatesCatalog::builtin();
    let nuclides = NuclideCatalog::builtin_ref();
    let ir = cat
        .reaction_id_by_name(name)
        .ok_or_else(|| NetError::MissingReaction(name.to_string()))?;
    let info = cat
        .reaction_by_id(ir)
        .map_err(|e| NetError::MissingReaction(format!("{name}: {e}")))?;
    let std_q = mesa_reaction_qtotal(nuclides, info).unwrap_or(info.std_q);
    Ok((ir, std_q, info.std_qneu))
}

pub(crate) fn resolve_q_slice_or_default(
    ir: usize,
    name: &str,
    table: &[f64],
    default_val: f64,
) -> Result<f64, NetError> {
    if table.is_empty() {
        return Ok(default_val);
    }
    if ir == 0 || ir > table.len() {
        return Err(NetError::IntegrationError(format!(
            "caller Q table length {} cannot index reaction '{name}' id={ir}",
            table.len()
        )));
    }
    Ok(table[ir - 1])
}

pub(crate) fn resolve_q_pair_by_name(
    g: &NetGeneralInfo,
    name: &str,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
) -> Result<(f64, f64), NetError> {
    let (ir, std_q, std_qneu) = catalog_q_pair_with_id(name)?;
    let q = resolve_q_slice_or_default(ir, name, reaction_qs, std_q)?;
    let qneu = resolve_q_slice_or_default(
        ir,
        name,
        reaction_neu_qs,
        std_qneu * g.reaction_neuqs_factor,
    )?;
    Ok((q, qneu))
}

/// Returns `(std_reaction_Qs, std_reaction_neuQs)` indexed by `(ir - 1)` for
/// every built-in reaction ID in [`RatesCatalog`].
#[must_use]
pub fn std_reaction_qs_tables() -> (Vec<f64>, Vec<f64>) {
    let cat = RatesCatalog::builtin();
    let nuclides = NuclideCatalog::builtin_ref();
    let n = cat.reactions.len();
    let mut qs = Vec::with_capacity(n);
    let mut neu_qs = Vec::with_capacity(n);
    for info in &cat.reactions {
        let std_q = mesa_reaction_qtotal(nuclides, info).unwrap_or(info.std_q);
        qs.push(std_q);
        neu_qs.push(info.std_qneu);
    }
    (qs, neu_qs)
}

fn q_pair(name: &str) -> Result<(f64, f64), NetError> {
    catalog_q_pair_with_id(name).map(|(_, q, qneu)| (q, qneu))
}

fn build_global_approx21_qs() -> Result<Approx21ReactionQs, NetError> {
    let (qtotal_rpp, qneu_rpp) = q_pair("rpp_to_he3")?;
    let (qr33, _) = q_pair("r_he3_he3_to_h1_h1_he4")?;
    let (qtotal_rpp2, qneu_rpp2) = q_pair("r34_pp2")?;
    let (qtotal_rpp3, qneu_rpp3) = q_pair("r34_pp3")?;
    let (qtotal_rcpg, qneu_rcpg) = q_pair("rc12_to_n14")?;
    let (qtotal_rnpg, qneu_rnpg) = q_pair("rn14_to_c12")?;
    let (qtotal_ropg, qneu_ropg) = q_pair("ro16_to_n14")?;
    let (qrn14_to_o16, _) = q_pair("rn14_to_o16")?;
    let (qtotal_rpen, qneu_rpen) = q_pair("rprot_to_neut")?;
    let (qtotal_rnep, qneu_rnep) = q_pair("rneut_to_prot")?;
    let (qtotal_rni56ec, qneu_rni56ec) = q_pair("rni56ec_to_co56")?;
    let (qtotal_rco56ec, qneu_rco56ec) = q_pair("rco56ec_to_fe56")?;
    let (qrn14ag, _) = q_pair("rn14ag_lite")?;
    let (qr3alf, _) = q_pair("r_he4_he4_he4_to_c12")?;
    let (qrc12ag, _) = q_pair("r_c12_ag_o16")?;
    let (qro16ag, _) = q_pair("r_o16_ag_ne20")?;
    let (qr1212, _) = q_pair("r1212")?;
    let (qr1216_to_mg24, _) = q_pair("r1216_to_mg24")?;
    let (qr1216_to_si28, _) = q_pair("r1216_to_si28")?;
    let (qr1616a, _) = q_pair("r1616a")?;
    let (qr1616g, _) = q_pair("r1616g")?;
    let (qrne20ag, _) = q_pair("r_ne20_ag_mg24")?;
    let (qrmg24ag, _) = q_pair("r_mg24_ag_si28")?;
    let (qrsi28ag, _) = q_pair("r_si28_ag_s32")?;
    let (qrs32ag, _) = q_pair("r_s32_ag_ar36")?;
    let (qrar36ag, _) = q_pair("r_ar36_ag_ca40")?;
    let (qrca40ag, _) = q_pair("r_ca40_ag_ti44")?;
    let (qrti44ag, _) = q_pair("r_ti44_ag_cr48")?;
    let (qrcr48ag, _) = q_pair("r_cr48_ag_fe52")?;
    let (qrfe52ag, _) = q_pair("r_fe52_ag_ni56")?;
    let (qrfe52neut_to_fe54, _) = q_pair("rfe52neut_to_fe54")?;
    let (qrfe52aprot_to_fe54, _) = q_pair("rfe52aprot_to_fe54")?;
    let (qrfe54ng_to_fe56, _) = q_pair("rfe54ng_to_fe56")?;
    let (qrfe54aprot_to_fe56, _) = q_pair("rfe54aprot_to_fe56")?;
    let (qrfe52aprot_to_ni56, _) = q_pair("rfe52aprot_to_ni56")?;
    let (qrfe54prot_to_ni56, _) = q_pair("rfe54prot_to_ni56")?;
    let (qrhe4_breakup, _) = q_pair("rhe4_breakup")?;
    let (qrhe4_rebuild, _) = q_pair("rhe4_rebuild")?;
    Ok(Approx21ReactionQs {
        qtotal_rpp,
        qneu_rpp,
        qr33,
        qtotal_rpp2,
        qneu_rpp2,
        qtotal_rpp3,
        qneu_rpp3,
        qtotal_rcpg,
        qneu_rcpg,
        qtotal_rnpg,
        qneu_rnpg,
        qtotal_ropg,
        qneu_ropg,
        qrn14_to_o16,
        qtotal_rpen,
        qneu_rpen,
        qtotal_rnep,
        qneu_rnep,
        qtotal_rni56ec,
        qneu_rni56ec,
        qtotal_rco56ec,
        qneu_rco56ec,
        qrn14ag,
        qr3alf,
        qrc12ag,
        qro16ag,
        qr1212,
        qr1216_to_mg24,
        qr1216_to_si28,
        qr1616a,
        qr1616g,
        qrne20ag,
        qrmg24ag,
        qrsi28ag,
        qrs32ag,
        qrar36ag,
        qrca40ag,
        qrti44ag,
        qrcr48ag,
        qrfe52ag,
        qrfe52neut_to_fe54,
        qrfe52aprot_to_fe54,
        qrfe54ng_to_fe56,
        qrfe54aprot_to_fe56,
        qrfe52aprot_to_ni56,
        qrfe54prot_to_ni56,
        qrhe4_breakup,
        qrhe4_rebuild,
    })
}

/// Returns the cached [`Approx21ReactionQs`] table, propagating any lookup error.
///
/// # Errors
/// Returns [`NetError`] if any standard `approx21` reaction cannot be resolved.
pub fn try_global_approx21_qs() -> Result<&'static Approx21ReactionQs, NetError>
{
    APPROX21_QS
        .get_or_init(build_global_approx21_qs)
        .as_ref()
        .map_err(Clone::clone)
}

/// Returns the cached [`Approx21ReactionQs`] table.
///
/// # Panics
/// Panics if any required built-in `approx21` reaction is absent from [`RatesCatalog`].
#[must_use]
pub fn global_approx21_qs() -> &'static Approx21ReactionQs {
    try_global_approx21_qs()
        .expect("standard approx21 reaction Q table must resolve cleanly")
}

/// Resolves `(Qtotal_rfe56ec, Qneu_rfe56ec)` from standard/caller reaction Q tables
/// by upstream reaction identifier, independent of net membership
/// (`get_Qs_rfe56ec` in `net/private/net_eval.f90:513-552`, `#649`).
pub(crate) fn try_get_qs_rfe56ec_with_tables(
    g: &NetGeneralInfo,
    reaction_qs: &[f64],
    reaction_neu_qs: &[f64],
) -> Result<(f64, f64), NetError> {
    let nuclides = NuclideCatalog::builtin_ref();
    let iso_name = nuclides
        .get_by_id(g.approx21_ye_iso)
        .map_or("fe56", |e| e.name.as_str());
    let rxn_name = match iso_name {
        "mn56" => "rfe56ec_fake_to_mn56",
        "mn57" => "rfe56ec_fake_to_mn57",
        "cr56" => "rfe56ec_fake_to_cr56",
        "cr57" => "rfe56ec_fake_to_cr57",
        "cr58" => "rfe56ec_fake_to_cr58",
        "cr59" => "rfe56ec_fake_to_cr59",
        "cr60" => "rfe56ec_fake_to_cr60",
        "cr61" => "rfe56ec_fake_to_cr61",
        "cr62" => "rfe56ec_fake_to_cr62",
        "cr63" => "rfe56ec_fake_to_cr63",
        "cr64" => "rfe56ec_fake_to_cr64",
        "cr65" => "rfe56ec_fake_to_cr65",
        "cr66" => "rfe56ec_fake_to_cr66",
        _ => "rco56ec_to_fe56",
    };
    resolve_q_pair_by_name(g, rxn_name, reaction_qs, reaction_neu_qs)
}

/// Resolves `(Qtotal_rfe56ec, Qneu_rfe56ec)` from the standard global
/// `std_reaction_Qs` / `std_reaction_neuQs` tables by upstream reaction
/// identifier (`get_Qs_rfe56ec` in `net/private/net_eval.f90:513-552`).
///
/// # Errors
/// Returns [`NetError::MissingReaction`] if the target EC/fake reaction cannot
/// be found in [`RatesCatalog`].
pub fn get_qs_rfe56ec(g: &NetGeneralInfo) -> Result<(f64, f64), NetError> {
    try_get_qs_rfe56ec_with_tables(g, &[], &[])
}
