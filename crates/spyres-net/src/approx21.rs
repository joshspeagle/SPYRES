// SPDX-License-Identifier: GPL-3.0-or-later
//! Hardwired `approx21` and `approx21_plus_co56` species and reaction indices
//! (`set_approx21` in `net/private/net_approx21.f90` lines 163–221).

use spyres_chem::NuclideCatalog;

use crate::types::{NetError, NetGeneralInfo};

pub use crate::approx21_rates::{
    approx21_pa_pg_fractions, approx21_weak_rates,
};

/// Cached 0-based species and reaction indices for an `approx21` network.
#[derive(Debug, Clone, Copy)]
pub struct Approx21Indices {
    /// Whether Co-56 and its reactions are active (`approx21_plus_co56`).
    pub plus_co56: bool,
    /// 0-based species index for `h1`.
    pub ih1: usize,
    /// 0-based species index for `he3`.
    pub ihe3: usize,
    /// 0-based species index for `he4`.
    pub ihe4: usize,
    /// 0-based species index for `c12`.
    pub ic12: usize,
    /// 0-based species index for `n14`.
    pub in14: usize,
    /// 0-based species index for `o16`.
    pub io16: usize,
    /// 0-based species index for `ne20`.
    pub ine20: usize,
    /// 0-based species index for `mg24`.
    pub img24: usize,
    /// 0-based species index for `si28`.
    pub isi28: usize,
    /// 0-based species index for `s32`.
    pub is32: usize,
    /// 0-based species index for `ar36`.
    pub iar36: usize,
    /// 0-based species index for `ca40`.
    pub ica40: usize,
    /// 0-based species index for `ti44`.
    pub iti44: usize,
    /// 0-based species index for `cr48`.
    pub icr48: usize,
    /// 0-based species index for `fe52`.
    pub ife52: usize,
    /// 0-based species index for `fe54`.
    pub ife54: usize,
    /// 0-based species index for `fe56`.
    pub ife56: usize,
    /// 0-based species index for `co56`.
    pub ico56: usize,
    /// 0-based species index for `ni56`.
    pub ini56: usize,
    /// 0-based species index for `neut`.
    pub ineut: usize,
    /// 0-based species index for `prot`.
    pub iprot: usize,
    /// 0-based species index for the `approx21_ye_iso` neutron-rich sink isotope.
    pub icrx: usize,
    /// 0-based reaction index for `r_he4_he4_he4_to_c12`.
    pub ir3a: usize,
    /// 0-based reaction index for `r_c12_to_he4_he4_he4`.
    pub irg3a: usize,
    /// 0-based reaction index for `r_c12_ag_o16`.
    pub ircag: usize,
    /// 0-based reaction index for `r1212`.
    pub ir1212: usize,
    /// 0-based reaction index for `r1216`.
    pub ir1216: usize,
    /// 0-based reaction index for `r1616`.
    pub ir1616: usize,
    /// 0-based reaction index for `r_o16_ga_c12`.
    pub iroga: usize,
    /// 0-based reaction index for `r_o16_ag_ne20`.
    pub iroag: usize,
    /// 0-based reaction index for `r_ne20_ga_o16`.
    pub irnega: usize,
    /// 0-based reaction index for `r_ne20_ag_mg24`.
    pub irneag: usize,
    /// 0-based reaction index for `r_mg24_ga_ne20`.
    pub irmgga: usize,
    /// 0-based reaction index for `r_mg24_ag_si28`.
    pub irmgag: usize,
    /// 0-based reaction index for `r_si28_ga_mg24`.
    pub irsiga: usize,
    /// 0-based reaction index for `r_mg24_ap_al27`.
    pub irmgap: usize,
    /// 0-based reaction index for `r_al27_pa_mg24`.
    pub iralpa: usize,
    /// 0-based reaction index for `r_al27_pg_si28`.
    pub iralpg: usize,
    /// 0-based reaction index for `r_si28_gp_al27`.
    pub irsigp: usize,
    /// 0-based reaction index for `r_si28_ag_s32`.
    pub irsiag: usize,
    /// 0-based reaction index for `r_s32_ga_si28`.
    pub irsga: usize,
    /// 0-based reaction index for `r_si28_ap_p31`.
    pub irsiap: usize,
    /// 0-based reaction index for `r_p31_pa_si28`.
    pub irppa: usize,
    /// 0-based reaction index for `r_p31_pg_s32`.
    pub irppg: usize,
    /// 0-based reaction index for `r_s32_gp_p31`.
    pub irsgp: usize,
    /// 0-based reaction index for `r_s32_ag_ar36`.
    pub irsag: usize,
    /// 0-based reaction index for `r_ar36_ga_s32`.
    pub irarga: usize,
    /// 0-based reaction index for `r_s32_ap_cl35`.
    pub irsap: usize,
    /// 0-based reaction index for `r_cl35_pa_s32`.
    pub irclpa: usize,
    /// 0-based reaction index for `r_cl35_pg_ar36`.
    pub irclpg: usize,
    /// 0-based reaction index for `r_ar36_gp_cl35`.
    pub irargp: usize,
    /// 0-based reaction index for `r_ar36_ag_ca40`.
    pub irarag: usize,
    /// 0-based reaction index for `r_ca40_ga_ar36`.
    pub ircaga: usize,
    /// 0-based reaction index for `r_ar36_ap_k39`.
    pub irarap: usize,
    /// 0-based reaction index for `r_k39_pa_ar36`.
    pub irkpa: usize,
    /// 0-based reaction index for `r_k39_pg_ca40`.
    pub irkpg: usize,
    /// 0-based reaction index for `r_ca40_gp_k39`.
    pub ircagp: usize,
    /// 0-based reaction index for `r_ca40_ag_ti44`.
    pub ircaag: usize,
    /// 0-based reaction index for `r_ti44_ga_ca40`.
    pub irtiga: usize,
    /// 0-based reaction index for `r_ca40_ap_sc43`.
    pub ircaap: usize,
    /// 0-based reaction index for `r_sc43_pa_ca40`.
    pub irscpa: usize,
    /// 0-based reaction index for `r_sc43_pg_ti44`.
    pub irscpg: usize,
    /// 0-based reaction index for `r_ti44_gp_sc43`.
    pub irtigp: usize,
    /// 0-based reaction index for `r_ti44_ag_cr48`.
    pub irtiag: usize,
    /// 0-based reaction index for `r_cr48_ga_ti44`.
    pub ircrga: usize,
    /// 0-based reaction index for `r_ti44_ap_v47`.
    pub irtiap: usize,
    /// 0-based reaction index for `r_v47_pa_ti44`.
    pub irvpa: usize,
    /// 0-based reaction index for `r_v47_pg_cr48`.
    pub irvpg: usize,
    /// 0-based reaction index for `r_cr48_gp_v47`.
    pub ircrgp: usize,
    /// 0-based reaction index for `r_cr48_ag_fe52`.
    pub ircrag: usize,
    /// 0-based reaction index for `r_fe52_ga_cr48`.
    pub irfega: usize,
    /// 0-based reaction index for `r_cr48_ap_mn51`.
    pub ircrap: usize,
    /// 0-based reaction index for `r_mn51_pa_cr48`.
    pub irmnpa: usize,
    /// 0-based reaction index for `r_mn51_pg_fe52`.
    pub irmnpg: usize,
    /// 0-based reaction index for `r_fe52_gp_mn51`.
    pub irfegp: usize,
    /// 0-based reaction index for `r_fe52_ag_ni56`.
    pub irfeag: usize,
    /// 0-based reaction index for `r_ni56_ga_fe52`.
    pub irniga: usize,
    /// 0-based reaction index for `r_fe52_ap_co55`.
    pub irfeap: usize,
    /// 0-based reaction index for `r_co55_pa_fe52`.
    pub ircopa: usize,
    /// 0-based reaction index for `r_co55_pg_ni56`.
    pub ircopg: usize,
    /// 0-based reaction index for `r_ni56_gp_co55`.
    pub irnigp: usize,
    /// 0-based reaction index for `r_fe52_ng_fe53`.
    pub ir52ng: usize,
    /// 0-based reaction index for `r_fe53_gn_fe52`.
    pub ir53gn: usize,
    /// 0-based reaction index for `r_fe53_ng_fe54`.
    pub ir53ng: usize,
    /// 0-based reaction index for `r_fe54_gn_fe53`.
    pub ir54gn: usize,
    /// 0-based reaction index for `r_fe54_pg_co55`.
    pub irfepg: usize,
    /// 0-based reaction index for `r_co55_gp_fe54`.
    pub ircogp: usize,
    /// 0-based reaction index for `r_he3_ng_he4`.
    pub irheng: usize,
    /// 0-based reaction index for `r_he4_gn_he3`.
    pub irhegn: usize,
    /// 0-based reaction index for `r_h1_ng_h2`.
    pub irhng: usize,
    /// 0-based reaction index for `r_h2_gn_h1`.
    pub irdgn: usize,
    /// 0-based reaction index for `r_h2_pg_he3`.
    pub irdpg: usize,
    /// 0-based reaction index for `r_he3_gp_h2`.
    pub irhegp: usize,
    /// 0-based reaction index for `rprot_to_neut`.
    pub irpen: usize,
    /// 0-based reaction index for `rneut_to_prot`.
    pub irnep: usize,
    /// 0-based reaction index for Ni-56 electron capture (`rni56ec_to_co56` or `rni56ec_to_fe56`).
    pub irn56ec: usize,
    /// 0-based reaction index for Co-56 electron capture (`rco56ec_to_fe56`), or `0` if inactive.
    pub irco56ec: usize,
    /// 0-based reaction index for `rpp_to_he3`.
    pub irpp: usize,
    /// 0-based reaction index for `r_he3_he3_to_h1_h1_he4`.
    pub ir33: usize,
    /// 0-based reaction index for `r_he3_ag_be7`.
    pub irhe3ag: usize,
    /// 0-based reaction index for `r_be7_wk_li7`.
    pub ir_be7_wk_li7: usize,
    /// 0-based reaction index for `r_be7_pg_b8`.
    pub ir_be7_pg_b8: usize,
    /// 0-based reaction index for `r_c12_pg_n13`.
    pub ircpg: usize,
    /// 0-based reaction index for `r_n14_pg_o15`.
    pub irnpg: usize,
    /// 0-based reaction index for `r_o16_pg_f17`.
    pub iropg: usize,
    /// 0-based reaction index for `r_n15_pg_o16`.
    pub irn15pg: usize,
    /// 0-based reaction index for `r_n15_pa_c12`.
    pub irn15pa: usize,
    /// 0-based reaction index for `r_n14_ag_f18`.
    pub irnag: usize,
    /// 0-based reaction index for `r_fe54_ng_fe55`.
    pub ir54ng: usize,
    /// 0-based reaction index for `r_fe55_gn_fe54`.
    pub ir55gn: usize,
    /// 0-based reaction index for `r_fe55_ng_fe56`.
    pub ir55ng: usize,
    /// 0-based reaction index for `r_fe56_gn_fe55`.
    pub ir56gn: usize,
    /// 0-based reaction index for `r_fe54_ap_co57`.
    pub irfe54ap: usize,
    /// 0-based reaction index for `r_co57_pa_fe54`.
    pub irco57pa: usize,
    /// 0-based reaction index for `r_fe56_pg_co57`.
    pub irfe56pg: usize,
    /// 0-based reaction index for `r_co57_gp_fe56`.
    pub irco57gp: usize,
    /// 0-based synthetic reaction slot for the CNO $(p,\alpha)$ branching fraction.
    pub ifa: usize,
    /// 0-based synthetic reaction slot for the CNO $(p,\gamma)$ branching fraction.
    pub ifg: usize,
    /// 0-based synthetic reaction slot for the Mg-24/Al-27 $(p,\alpha)/(p,\gamma)$ fraction.
    pub irr1: usize,
    /// 0-based synthetic reaction slot for the Si-28/P-31 $(p,\alpha)/(p,\gamma)$ fraction.
    pub irs1: usize,
    /// 0-based synthetic reaction slot for the S-32/Cl-35 $(p,\alpha)/(p,\gamma)$ fraction.
    pub irt1: usize,
    /// 0-based synthetic reaction slot for the Ar-36/K-39 $(p,\alpha)/(p,\gamma)$ fraction.
    pub iru1: usize,
    /// 0-based synthetic reaction slot for the Ca-40/Sc-43 $(p,\alpha)/(p,\gamma)$ fraction.
    pub irv1: usize,
    /// 0-based synthetic reaction slot for the Ti-44/V-47 $(p,\alpha)/(p,\gamma)$ fraction.
    pub irw1: usize,
    /// 0-based synthetic reaction slot for the Cr-48/Mn-51 $(p,\alpha)/(p,\gamma)$ fraction.
    pub irx1: usize,
    /// 0-based derived slot 1 for Fe-54 equilibrium link rates (`ir1f54`).
    pub ir1f54: usize,
    /// 0-based derived slot 2 for Fe-54 equilibrium link rates (`ir2f54`).
    pub ir2f54: usize,
    /// 0-based derived slot 3 for Fe-54 equilibrium link rates (`ir3f54`).
    pub ir3f54: usize,
    /// 0-based derived slot 4 for Fe-54 equilibrium link rates (`ir4f54`).
    pub ir4f54: usize,
    /// 0-based derived slot 5 for Fe-54 equilibrium link rates (`ir5f54`).
    pub ir5f54: usize,
    /// 0-based derived slot 6 for Fe-54 equilibrium link rates (`ir6f54`).
    pub ir6f54: usize,
    /// 0-based derived slot 7 for Fe-54 equilibrium link rates (`ir7f54`).
    pub ir7f54: usize,
    /// 0-based derived slot 8 for Fe-54 equilibrium link rates (`ir8f54`).
    pub ir8f54: usize,
    /// 0-based derived slot 1 for effective Fe-56 photodisintegration ($lpha$-chain link).
    pub iralf1: usize,
    /// 0-based derived slot 2 for effective Ni-56/Fe-54 $(\alpha,\mathrm{p})/(\gamma,\alpha)$ equilibrium link.
    pub iralf2: usize,
    /// 0-based auxiliary slot 1 for `approx21` Fe-56 network rates.
    pub irfe56_aux1: usize,
    /// 0-based auxiliary slot 2 for `approx21` Fe-56 network rates.
    pub irfe56_aux2: usize,
    /// 0-based auxiliary slot 3 for `approx21` Fe-56 network rates.
    pub irfe56_aux3: usize,
    /// 0-based auxiliary slot 4 for `approx21` Fe-56 network rates.
    pub irfe56_aux4: usize,
}

impl Approx21Indices {
    /// Resolves all species and reaction indices from `g`, returning an error
    /// if any required isotope or reaction is missing (`set_approx21`,
    /// `set_approx21_isos::do1`, and `set_approx21_reactions::do1` in
    /// `net/private/net_approx21.f90:2718-3162`).
    ///
    /// # Errors
    /// Returns [`NetError::InvalidReactionOrIso`] if any required `approx21`
    /// isotope, `approx21_ye_iso`, or reaction is absent from `g`.
    pub fn try_from_net(g: &NetGeneralInfo) -> Result<Self, NetError> {
        let cat = NuclideCatalog::builtin_ref();
        let iso = |name: &str| -> Result<usize, NetError> {
            let cid = cat.get_nuclide_index(name).ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!(
                    "set_approx21_isos failed for {name}"
                ))
            })?;
            let slot = g.net_iso.get(cid).copied().unwrap_or(0);
            if slot == 0 {
                return Err(NetError::InvalidReactionOrIso(format!(
                    "set_approx21_isos failed to find iso {name} in net"
                )));
            }
            Ok(slot - 1)
        };
        let rxn = |name: &str| -> Result<usize, NetError> {
            let slot = g.reaction_index_by_name(name).ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!(
                    "set_approx21_reactions failed to find rate for {name}"
                ))
            })?;
            if slot == 0 {
                return Err(NetError::InvalidReactionOrIso(format!(
                    "set_approx21_reactions zero index for {name}"
                )));
            }
            Ok(slot - 1)
        };
        let ye_slot = if g.approx21_ye_iso == 0 {
            0
        } else {
            g.net_iso.get(g.approx21_ye_iso).copied().unwrap_or(0)
        };
        if ye_slot == 0 {
            return Err(NetError::InvalidReactionOrIso(format!(
                "set_approx21_isos failed for approx21_ye_iso={} (#169)",
                g.approx21_ye_iso
            )));
        }
        let plus_co56 = g.add_co56_to_approx21;
        let (irn56ec, irco56ec) = if plus_co56 {
            (rxn("rni56ec_to_co56")?, rxn("rco56ec_to_fe56")?)
        } else {
            (rxn("rni56ec_to_fe56")?, 0)
        };
        let m = if plus_co56 { 94 } else { 93 };
        if g.num_reactions != m {
            return Err(NetError::InvalidReactionOrIso(format!(
                "set_approx21_reactions found bad num_reactions: plus_co56={plus_co56}, \
                 expected {m}, got {} (net_approx21.f90:3131-3136)",
                g.num_reactions
            )));
        }
        Ok(Self {
            plus_co56,
            ih1: iso("h1")?,
            ihe3: iso("he3")?,
            ihe4: iso("he4")?,
            ic12: iso("c12")?,
            in14: iso("n14")?,
            io16: iso("o16")?,
            ine20: iso("ne20")?,
            img24: iso("mg24")?,
            isi28: iso("si28")?,
            is32: iso("s32")?,
            iar36: iso("ar36")?,
            ica40: iso("ca40")?,
            iti44: iso("ti44")?,
            icr48: iso("cr48")?,
            ife52: iso("fe52")?,
            ife54: iso("fe54")?,
            ife56: iso("fe56")?,
            ico56: if plus_co56 { iso("co56")? } else { 0 },
            ini56: iso("ni56")?,
            ineut: iso("neut")?,
            iprot: iso("prot")?,
            icrx: ye_slot - 1,
            ir3a: rxn("r_he4_he4_he4_to_c12")?,
            irg3a: rxn("r_c12_to_he4_he4_he4")?,
            ircag: rxn("r_c12_ag_o16")?,
            ir1212: rxn("r1212")?,
            ir1216: rxn("r1216")?,
            ir1616: rxn("r1616")?,
            iroga: rxn("r_o16_ga_c12")?,
            iroag: rxn("r_o16_ag_ne20")?,
            irnega: rxn("r_ne20_ga_o16")?,
            irneag: rxn("r_ne20_ag_mg24")?,
            irmgga: rxn("r_mg24_ga_ne20")?,
            irmgag: rxn("r_mg24_ag_si28")?,
            irsiga: rxn("r_si28_ga_mg24")?,
            irmgap: rxn("r_mg24_ap_al27")?,
            iralpa: rxn("r_al27_pa_mg24")?,
            iralpg: rxn("r_al27_pg_si28")?,
            irsigp: rxn("r_si28_gp_al27")?,
            irsiag: rxn("r_si28_ag_s32")?,
            irsga: rxn("r_s32_ga_si28")?,
            irsiap: rxn("r_si28_ap_p31")?,
            irppa: rxn("r_p31_pa_si28")?,
            irppg: rxn("r_p31_pg_s32")?,
            irsgp: rxn("r_s32_gp_p31")?,
            irsag: rxn("r_s32_ag_ar36")?,
            irarga: rxn("r_ar36_ga_s32")?,
            irsap: rxn("r_s32_ap_cl35")?,
            irclpa: rxn("r_cl35_pa_s32")?,
            irclpg: rxn("r_cl35_pg_ar36")?,
            irargp: rxn("r_ar36_gp_cl35")?,
            irarag: rxn("r_ar36_ag_ca40")?,
            ircaga: rxn("r_ca40_ga_ar36")?,
            irarap: rxn("r_ar36_ap_k39")?,
            irkpa: rxn("r_k39_pa_ar36")?,
            irkpg: rxn("r_k39_pg_ca40")?,
            ircagp: rxn("r_ca40_gp_k39")?,
            ircaag: rxn("r_ca40_ag_ti44")?,
            irtiga: rxn("r_ti44_ga_ca40")?,
            ircaap: rxn("r_ca40_ap_sc43")?,
            irscpa: rxn("r_sc43_pa_ca40")?,
            irscpg: rxn("r_sc43_pg_ti44")?,
            irtigp: rxn("r_ti44_gp_sc43")?,
            irtiag: rxn("r_ti44_ag_cr48")?,
            ircrga: rxn("r_cr48_ga_ti44")?,
            irtiap: rxn("r_ti44_ap_v47")?,
            irvpa: rxn("r_v47_pa_ti44")?,
            irvpg: rxn("r_v47_pg_cr48")?,
            ircrgp: rxn("r_cr48_gp_v47")?,
            ircrag: rxn("r_cr48_ag_fe52")?,
            irfega: rxn("r_fe52_ga_cr48")?,
            ircrap: rxn("r_cr48_ap_mn51")?,
            irmnpa: rxn("r_mn51_pa_cr48")?,
            irmnpg: rxn("r_mn51_pg_fe52")?,
            irfegp: rxn("r_fe52_gp_mn51")?,
            irfeag: rxn("r_fe52_ag_ni56")?,
            irniga: rxn("r_ni56_ga_fe52")?,
            irfeap: rxn("r_fe52_ap_co55")?,
            ircopa: rxn("r_co55_pa_fe52")?,
            ircopg: rxn("r_co55_pg_ni56")?,
            irnigp: rxn("r_ni56_gp_co55")?,
            ir52ng: rxn("r_fe52_ng_fe53")?,
            ir53gn: rxn("r_fe53_gn_fe52")?,
            ir53ng: rxn("r_fe53_ng_fe54")?,
            ir54gn: rxn("r_fe54_gn_fe53")?,
            irfepg: rxn("r_fe54_pg_co55")?,
            ircogp: rxn("r_co55_gp_fe54")?,
            irheng: rxn("r_he3_ng_he4")?,
            irhegn: rxn("r_he4_gn_he3")?,
            irhng: rxn("r_h1_ng_h2")?,
            irdgn: rxn("r_h2_gn_h1")?,
            irdpg: rxn("r_h2_pg_he3")?,
            irhegp: rxn("r_he3_gp_h2")?,
            irpen: rxn("rprot_to_neut")?,
            irnep: rxn("rneut_to_prot")?,
            irn56ec,
            irco56ec,
            irpp: rxn("rpp_to_he3")?,
            ir33: rxn("r_he3_he3_to_h1_h1_he4")?,
            irhe3ag: rxn("r_he3_ag_be7")?,
            ir_be7_wk_li7: rxn("r_be7_wk_li7")?,
            ir_be7_pg_b8: rxn("r_be7_pg_b8")?,
            ircpg: rxn("r_c12_pg_n13")?,
            irnpg: rxn("r_n14_pg_o15")?,
            iropg: rxn("r_o16_pg_f17")?,
            irn15pg: rxn("r_n15_pg_o16")?,
            irn15pa: rxn("r_n15_pa_c12")?,
            irnag: rxn("r_n14_ag_f18")?,
            ir54ng: rxn("r_fe54_ng_fe55")?,
            ir55gn: rxn("r_fe55_gn_fe54")?,
            ir55ng: rxn("r_fe55_ng_fe56")?,
            ir56gn: rxn("r_fe56_gn_fe55")?,
            irfe54ap: rxn("r_fe54_ap_co57")?,
            irco57pa: rxn("r_co57_pa_fe54")?,
            irfe56pg: rxn("r_fe56_pg_co57")?,
            irco57gp: rxn("r_co57_gp_fe56")?,
            ifa: m,
            ifg: m + 1,
            irr1: m + 2,
            irs1: m + 3,
            irt1: m + 4,
            iru1: m + 5,
            irv1: m + 6,
            irw1: m + 7,
            irx1: m + 8,
            ir1f54: m + 9,
            ir2f54: m + 10,
            ir3f54: m + 11,
            ir4f54: m + 12,
            ir5f54: m + 13,
            ir6f54: m + 14,
            ir7f54: m + 15,
            ir8f54: m + 16,
            iralf1: m + 17,
            iralf2: m + 18,
            irfe56_aux1: m + 19,
            irfe56_aux2: m + 20,
            irfe56_aux3: m + 21,
            irfe56_aux4: m + 22,
        })
    }

    /// Resolves all species and reaction indices from `g`.
    ///
    /// # Panics
    /// Panics if `g` is missing any required `approx21` isotope or reaction.
    #[must_use]
    pub fn from_net(g: &NetGeneralInfo) -> Self {
        Self::try_from_net(g)
            .unwrap_or_else(|e| panic!("invalid approx21 net: {e}"))
    }
}
