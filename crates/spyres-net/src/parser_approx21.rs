// SPDX-License-Identifier: GPL-3.0-or-later
//! Hardwired `approx21` and `approx21_plus_co56` network isotope and reaction
//! expansion (`net/private/net_approx21.f90`).

use spyres_chem::NuclideCatalog;

use crate::net_tokens::NetToken;
use crate::parser::ParsedNetDef;
use crate::types::NetError;

impl ParsedNetDef {
    pub(crate) fn do_approx21(
        &mut self,
        tokens: &[NetToken],
        idx: &mut usize,
        add_co56: bool,
    ) -> Result<(), NetError> {
        if tokens.get(*idx) != Some(&NetToken::LParen) {
            return Err(NetError::ParseError("expected '('".to_string()));
        }
        *idx += 1;
        let Some(NetToken::Name(iso_name)) = tokens.get(*idx) else {
            return Err(NetError::ParseError("expected iso name".to_string()));
        };
        *idx += 1;
        if tokens.get(*idx) != Some(&NetToken::RParen) {
            return Err(NetError::ParseError("expected ')'".to_string()));
        }
        *idx += 1;
        let nuclides = NuclideCatalog::builtin_ref();
        let lookup_nuclide = |name: &str| {
            // Upstream `chem_get_iso_id` (`chem/public/chem_def.f90:2073-2085`,
            // `utils/private/utils_dict.f90:116`) matches exact lowercase dict keys
            // (trailing ASCII spaces ignored in Fortran, no leading/case folding).
            if name.trim_end_matches(' ') != name.trim()
                || name.bytes().any(|b| b.is_ascii_uppercase())
            {
                return Err(NetError::InvalidReactionOrIso(name.to_string()));
            }
            nuclides
                .get_nuclide_index(name.trim_end_matches(' '))
                .ok_or_else(|| NetError::InvalidReactionOrIso(name.to_string()))
        };
        let ye_id = lookup_nuclide(iso_name)?;
        let ife56 = lookup_nuclide("fe56")?;
        let e_ye = nuclides.get_by_id(ye_id).ok_or_else(|| {
            NetError::InvalidReactionOrIso(format!("id={ye_id}"))
        })?;
        let e_fe = nuclides.get_by_id(ife56).ok_or_else(|| {
            NetError::InvalidReactionOrIso("fe56".to_string())
        })?;
        self.approx21_ye_iso = ye_id;
        self.fe56ec_n_neut =
            (e_ye.n as i32 - e_fe.n as i32) - (e_fe.z as i32 - e_ye.z as i32);
        self.doing_approx21 = true;
        self.add_co56_to_approx21 = add_co56;
        Ok(())
    }

    /// Marks hardwired `approx21` isotopes and reactions on `self`
    /// (`mark_approx21` / `mark_approx21_isos` / `mark_approx21_reactions` in
    /// `net/private/net_approx21.f90:2698-2978`).
    ///
    /// # Errors
    /// Returns [`NetError`] if an `approx21` isotope or reaction lookup fails.
    pub fn mark_approx21(&mut self) -> Result<(), NetError> {
        let nuclides = NuclideCatalog::builtin_ref();
        let ye_name = &nuclides
            .get_by_id(self.approx21_ye_iso)
            .ok_or_else(|| {
                NetError::InvalidReactionOrIso(format!(
                    "approx21 ye iso id={}",
                    self.approx21_ye_iso
                ))
            })?
            .name;
        let mut isos = vec![
            "neut",
            "h1",
            "prot",
            "he3",
            "he4",
            "c12",
            "n14",
            "o16",
            "ne20",
            "mg24",
            "si28",
            "s32",
            "ar36",
            "ca40",
            "ti44",
            "cr48",
            ye_name.as_str(),
            "fe52",
            "fe54",
            "ni56",
        ];
        if self.add_co56_to_approx21 {
            isos.push("co56");
        }
        isos.push("fe56");
        for name in isos {
            let cid = nuclides.get_nuclide_index(name).ok_or_else(|| {
                NetError::InvalidReactionOrIso(name.to_string())
            })?;
            self.active_isos.insert(cid);
        }

        let mut rxns = vec![
            "r_he4_he4_he4_to_c12",
            "r_c12_to_he4_he4_he4",
            "r_c12_ag_o16",
            "r1212",
            "r1216",
            "r1616",
            "r_o16_ga_c12",
            "r_o16_ag_ne20",
            "r_ne20_ga_o16",
            "r_ne20_ag_mg24",
            "r_mg24_ga_ne20",
            "r_mg24_ag_si28",
            "r_si28_ga_mg24",
            "r_mg24_ap_al27",
            "r_al27_pa_mg24",
            "r_al27_pg_si28",
            "r_si28_gp_al27",
            "r_si28_ag_s32",
            "r_s32_ga_si28",
            "r_si28_ap_p31",
            "r_p31_pa_si28",
            "r_p31_pg_s32",
            "r_s32_gp_p31",
            "r_s32_ag_ar36",
            "r_ar36_ga_s32",
            "r_s32_ap_cl35",
            "r_cl35_pa_s32",
            "r_cl35_pg_ar36",
            "r_ar36_gp_cl35",
            "r_ar36_ag_ca40",
            "r_ca40_ga_ar36",
            "r_ar36_ap_k39",
            "r_k39_pa_ar36",
            "r_k39_pg_ca40",
            "r_ca40_gp_k39",
            "r_ca40_ag_ti44",
            "r_ti44_ga_ca40",
            "r_ca40_ap_sc43",
            "r_sc43_pa_ca40",
            "r_sc43_pg_ti44",
            "r_ti44_gp_sc43",
            "r_ti44_ag_cr48",
            "r_cr48_ga_ti44",
            "r_ti44_ap_v47",
            "r_v47_pa_ti44",
            "r_v47_pg_cr48",
            "r_cr48_gp_v47",
            "r_cr48_ag_fe52",
            "r_fe52_ga_cr48",
            "r_cr48_ap_mn51",
            "r_mn51_pa_cr48",
            "r_mn51_pg_fe52",
            "r_fe52_gp_mn51",
            "r_fe52_ag_ni56",
            "r_ni56_ga_fe52",
            "r_fe52_ap_co55",
            "r_co55_pa_fe52",
            "r_co55_pg_ni56",
            "r_ni56_gp_co55",
            "r_fe52_ng_fe53",
            "r_fe53_gn_fe52",
            "r_fe53_ng_fe54",
            "r_fe54_gn_fe53",
            "r_fe54_pg_co55",
            "r_co55_gp_fe54",
            "r_he3_ng_he4",
            "r_he4_gn_he3",
            "r_h1_ng_h2",
            "r_h2_gn_h1",
            "r_h2_pg_he3",
            "r_he3_gp_h2",
            "rprot_to_neut",
            "rneut_to_prot",
            "rpp_to_he3",
            "r_he3_he3_to_h1_h1_he4",
            "r_he3_ag_be7",
            "r_be7_wk_li7",
            "r_be7_pg_b8",
            "r_c12_pg_n13",
            "r_n14_pg_o15",
            "r_o16_pg_f17",
            "r_n15_pg_o16",
            "r_n15_pa_c12",
            "r_n14_ag_f18",
            "r_fe54_ng_fe55",
            "r_fe55_gn_fe54",
            "r_fe55_ng_fe56",
            "r_fe56_gn_fe55",
            "r_fe54_ap_co57",
            "r_co57_pa_fe54",
            "r_fe56_pg_co57",
            "r_co57_gp_fe56",
        ];
        if self.add_co56_to_approx21 {
            rxns.push("rni56ec_to_co56");
            rxns.push("rco56ec_to_fe56");
        } else {
            rxns.push("rni56ec_to_fe56");
        }
        for rname in rxns {
            self.add_reaction_by_name(rname)?;
        }
        Ok(())
    }
}
