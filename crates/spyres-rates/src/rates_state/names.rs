// SPDX-License-Identifier: GPL-3.0-or-later
//! `set_reaction_names` (`rates/private/rates_names.f90:29-364`) and
//! `init1_rates_info` (`rates/private/rates_initialize.f90:1272-1289`).

use super::initialize::RateTableInfo;
use super::{
    fchar, RatesInitError, RatesState, MAXLEN_REACTION_NAME,
    NUM_PREDEFINED_REACTIONS,
};

impl RatesState {
    /// `init1_rates_info` (`rates/private/rates_initialize.f90:1272-1289`):
    /// `rates_reaction_id_max = num_predefined_reactions`, fresh
    /// `raw_rates_records`, then `set_reaction_names`.
    ///
    /// # Errors
    /// As [`Self::set_reaction_names`].
    pub fn init1_rates_info(&mut self) -> Result<(), RatesInitError> {
        self.rates_reaction_id_max = NUM_PREDEFINED_REACTIONS;
        self.raw_rates_records =
            vec![RateTableInfo::default(); self.rates_reaction_id_max];
        self.reaction_name = vec![None; self.rates_reaction_id_max];
        self.set_reaction_names()
    }

    /// `set_reaction_names` (`rates/private/rates_names.f90:29-364`): every
    /// entry is blanked, the predefined names are assigned in upstream's
    /// order, and a blank entry among the predefined ones is fatal.
    ///
    /// # Errors
    /// `missing name for reaction` (`rates_names.f90:349-362`).
    pub fn set_reaction_names(&mut self) -> Result<(), RatesInitError> {
        for n in &mut self.reaction_name {
            *n = Some(String::new());
        }
        for &(ir, name, _line) in &REACTION_NAME_ASSIGNMENTS {
            if let Some(slot) = self.reaction_name.get_mut(ir - 1) {
                *slot = Some(fchar(name, MAXLEN_REACTION_NAME));
            } else {
                return Err(RatesInitError::new(
                    "set_reaction_names",
                    format!("reaction_Name({ir}) is outside the array"),
                ));
            }
        }
        let mut cnt = 0usize;
        for i in 1..=NUM_PREDEFINED_REACTIONS {
            if self.reaction_name[i - 1]
                .as_deref()
                .unwrap_or("")
                .is_empty()
            {
                cnt += 1;
            }
        }
        if cnt > 0 {
            return Err(RatesInitError::new(
                "set_reaction_names",
                format!("missing name for {cnt} reactions"),
            ));
        }
        Ok(())
    }
}

/// `set_reaction_names` assignments in upstream order
/// (`rates/private/rates_names.f90`): `(ir, name, line)`, with `ir` the value
/// of the `ir_*` parameter (`rates/public/rates_def.f90:307-624`).
pub const REACTION_NAME_ASSIGNMENTS: [(usize, &str, u32); 307] = [
    (1, "r1212", 36),                       // ir1212
    (2, "r1216", 37),                       // ir1216
    (3, "r1216_to_mg24", 38),               // ir1216_to_mg24
    (4, "r1216_to_si28", 39),               // ir1216_to_si28
    (5, "r1616", 40),                       // ir1616
    (6, "r1616a", 41),                      // ir1616a
    (7, "r1616g", 42),                      // ir1616g
    (8, "r1616p_aux", 43),                  // ir1616p_aux
    (9, "r1616ppa", 44),                    // ir1616ppa
    (10, "r1616ppg", 45),                   // ir1616ppg
    (11, "r_he3_ag_be7", 46),               // ir_he3_ag_be7
    (12, "r34_pp2", 47),                    // ir34_pp2
    (13, "r34_pp3", 48),                    // ir34_pp3
    (14, "r_al27_pa_mg24", 49),             // ir_al27_pa_mg24
    (15, "r_ar36_ag_ca40", 50),             // ir_ar36_ag_ca40
    (16, "r_ar36_ga_s32", 51),              // ir_ar36_ga_s32
    (17, "r_b8_gp_be7", 52),                // ir_b8_gp_be7
    (251, "r_be7_wk_li7", 53),              // ir_be7_wk_li7
    (18, "r_be7_pg_b8", 54),                // ir_be7_pg_b8
    (19, "r_c12_ag_o16", 55),               // ir_c12_ag_o16
    (20, "r_c12_ap_n15", 56),               // ir_c12_ap_n15
    (21, "r_c12_pg_n13", 57),               // ir_c12_pg_n13
    (22, "r_c12_to_he4_he4_he4", 58),       // ir_c12_to_he4_he4_he4
    (23, "r_c13_an_o16", 59),               // ir_c13_an_o16
    (24, "r_c13_pg_n14", 60),               // ir_c13_pg_n14
    (25, "r_ca40_ag_ti44", 61),             // ir_ca40_ag_ti44
    (26, "r_ca40_ga_ar36", 62),             // ir_ca40_ga_ar36
    (27, "r_cr48_ag_fe52", 63),             // ir_cr48_ag_fe52
    (28, "r_cr48_ga_ti44", 64),             // ir_cr48_ga_ti44
    (29, "r_f17_ap_ne20", 65),              // ir_f17_ap_ne20
    (30, "r_f17_gp_o16", 66),               // ir_f17_gp_o16
    (31, "r_f17_pa_o14", 67),               // ir_f17_pa_o14
    (32, "r_f18_gp_o17", 68),               // ir_f18_gp_o17
    (33, "r_f18_pa_o15", 69),               // ir_f18_pa_o15
    (36, "r_f19_ap_ne22", 70),              // ir_f19_ap_ne22
    (37, "r_f19_gp_o18", 71),               // ir_f19_gp_o18
    (38, "r_f19_pa_o16", 72),               // ir_f19_pa_o16
    (39, "r_f19_pg_ne20", 73),              // ir_f19_pg_ne20
    (40, "r_fe52_ag_ni56", 74),             // ir_fe52_ag_ni56
    (41, "r_fe52_ga_cr48", 75),             // ir_fe52_ga_cr48
    (42, "r_h2_be7_to_h1_he4_he4", 76),     // ir_h2_be7_to_h1_he4_he4
    (43, "r_h2_h2_to_he4", 77),             // ir_h2_h2_to_he4
    (44, "r_h2_he3_to_h1_he4", 78),         // ir_h2_he3_to_h1_he4
    (45, "r_he3_be7_to_h1_h1_he4_he4", 79), // ir_he3_be7_to_h1_h1_he4_he4
    (46, "r_he3_he3_to_h1_h1_he4", 80),     // ir_he3_he3_to_h1_h1_he4
    (47, "r_h1_h1_he4_to_he3_he3", 81),     // ir_h1_h1_he4_to_he3_he3
    (48, "r_he4_he4_he4_to_c12", 82),       // ir_he4_he4_he4_to_c12
    (49, "r_li7_pa_he4", 83),               // ir_li7_pa_he4
    (50, "r_he4_ap_li7", 84),               // ir_he4_ap_li7
    (51, "r_mg24_ag_si28", 85),             // ir_mg24_ag_si28
    (52, "r_mg24_ap_al27", 86),             // ir_mg24_ap_al27
    (53, "r_mg24_ga_ne20", 87),             // ir_mg24_ga_ne20
    (54, "r_n13_ap_o16", 88),               // ir_n13_ap_o16
    (55, "r_n13_gp_c12", 89),               // ir_n13_gp_c12
    (56, "r_n13_pg_o14", 90),               // ir_n13_pg_o14
    (57, "r_n14_ag_f18", 91),               // ir_n14_ag_f18
    (58, "r_n14_ap_o17", 92),               // ir_n14_ap_o17
    (59, "r_n14_gp_c13", 93),               // ir_n14_gp_c13
    (60, "r_n14_pg_o15", 94),               // ir_n14_pg_o15
    (61, "r_n15_ag_f19", 95),               // ir_n15_ag_f19
    (62, "r_n15_ap_o18", 96),               // ir_n15_ap_o18
    (63, "r_n15_pa_c12", 97),               // ir_n15_pa_c12
    (64, "r_n15_pg_o16", 98),               // ir_n15_pg_o16
    (65, "r_na23_pa_ne20", 99),             // ir_na23_pa_ne20
    (66, "r_ne18_gp_f17", 100),             // ir_ne18_gp_f17
    (67, "r_ne19_ga_o15", 101),             // ir_ne19_ga_o15
    (68, "r_ne19_gp_f18", 102),             // ir_ne19_gp_f18
    (69, "r_ne20_ag_mg24", 103),            // ir_ne20_ag_mg24
    (70, "r_ne20_ap_na23", 104),            // ir_ne20_ap_na23
    (71, "r_ne20_ga_o16", 105),             // ir_ne20_ga_o16
    (72, "r_ne20_gp_f19", 106),             // ir_ne20_gp_f19
    (73, "r_ne22_ag_mg26", 107),            // ir_ne22_ag_mg26
    (74, "r_ne22_pg_na23", 108),            // ir_ne22_pg_na23
    (75, "r_ni56_ga_fe52", 109),            // ir_ni56_ga_fe52
    (76, "r_o14_ag_ne18", 110),             // ir_o14_ag_ne18
    (77, "r_o14_ap_f17", 111),              // ir_o14_ap_f17
    (78, "r_o14_gp_n13", 112),              // ir_o14_gp_n13
    (79, "r_o15_ag_ne19", 113),             // ir_o15_ag_ne19
    (80, "r_o15_ap_f18", 114),              // ir_o15_ap_f18
    (81, "r_o15_gp_n14", 115),              // ir_o15_gp_n14
    (82, "r_o16_ag_ne20", 116),             // ir_o16_ag_ne20
    (83, "r_o16_ap_f19", 117),              // ir_o16_ap_f19
    (84, "r_o16_ga_c12", 118),              // ir_o16_ga_c12
    (85, "r_o16_gp_n15", 119),              // ir_o16_gp_n15
    (86, "r_o16_pg_f17", 120),              // ir_o16_pg_f17
    (87, "r_o17_pa_n14", 121),              // ir_o17_pa_n14
    (88, "r_o17_pg_f18", 122),              // ir_o17_pg_f18
    (89, "r_o18_ag_ne22", 123),             // ir_o18_ag_ne22
    (90, "r_o18_pa_n15", 124),              // ir_o18_pa_n15
    (91, "r_o18_pg_f19", 125),              // ir_o18_pg_f19
    (34, "r_f17_pg_ne18", 126),             // ir_f17_pg_ne18
    (35, "r_f18_pg_ne19", 127),             // ir_f18_pg_ne19
    (92, "r_s32_ag_ar36", 128),             // ir_s32_ag_ar36
    (93, "r_s32_ga_si28", 129),             // ir_s32_ga_si28
    (94, "r_si28_ag_s32", 130),             // ir_si28_ag_s32
    (95, "r_si28_ga_mg24", 131),            // ir_si28_ga_mg24
    (96, "r_ti44_ag_cr48", 132),            // ir_ti44_ag_cr48
    (97, "r_ti44_ga_ca40", 133),            // ir_ti44_ga_ca40
    (98, "ral27pa_aux", 134),               // iral27pa_aux
    (99, "ral27pg_aux", 135),               // iral27pg_aux
    (100, "rar36ap_aux", 136),              // irar36ap_aux
    (101, "rar36ap_to_ca40", 137),          // irar36ap_to_ca40
    (102, "rar36gp_aux", 138),              // irar36gp_aux
    (103, "rar36gp_to_s32", 139),           // irar36gp_to_s32
    (104, "rbe7ec_li7_aux", 140),           // irbe7ec_li7_aux
    (105, "rbe7pg_b8_aux", 141),            // irbe7pg_b8_aux
    (106, "rc12_to_c13", 142),              // irc12_to_c13
    (107, "rc12_to_n14", 143),              // irc12_to_n14
    (108, "rc12ap_aux", 144),               // irc12ap_aux
    (109, "rc12ap_to_o16", 145),            // irc12ap_to_o16
    (110, "rca40ap_aux", 146),              // irca40ap_aux
    (111, "rca40ap_to_ti44", 147),          // irca40ap_to_ti44
    (112, "rca40gp_aux", 148),              // irca40gp_aux
    (113, "rca40gp_to_ar36", 149),          // irca40gp_to_ar36
    (114, "rcl35pa_aux", 150),              // ircl35pa_aux
    (115, "rcl35pg_aux", 151),              // ircl35pg_aux
    (116, "rco55gprot_aux", 152),           // irco55gprot_aux
    (117, "rco55pg_aux", 153),              // irco55pg_aux
    (118, "rco55protg_aux", 154),           // irco55protg_aux
    (119, "rcr48ap_aux", 155),              // ircr48ap_aux
    (120, "rcr48ap_to_fe52", 156),          // ircr48ap_to_fe52
    (121, "rcr48gp_aux", 157),              // ircr48gp_aux
    (122, "rcr48gp_to_ti44", 158),          // ircr48gp_to_ti44
    (123, "rf19pg_aux", 159),               // irf19pg_aux
    (124, "rfe52ap_aux", 160),              // irfe52ap_aux
    (125, "rfe52ap_to_ni56", 161),          // irfe52ap_to_ni56
    (126, "rfe52aprot_aux", 162),           // irfe52aprot_aux
    (127, "rfe52aprot_to_fe54", 163),       // irfe52aprot_to_fe54
    (128, "rfe52aprot_to_ni56", 164),       // irfe52aprot_to_ni56
    (129, "rfe52gp_aux", 165),              // irfe52gp_aux
    (130, "rfe52gp_to_cr48", 166),          // irfe52gp_to_cr48
    (131, "rfe52neut_to_fe54", 167),        // irfe52neut_to_fe54
    (132, "rfe52ng_aux", 168),              // irfe52ng_aux
    (133, "rfe53gn_aux", 169),              // irfe53gn_aux
    (134, "rfe53ng_aux", 170),              // irfe53ng_aux
    (135, "rfe54a_to_ni56", 171),           // irfe54a_to_ni56
    (136, "rfe54an_aux", 172),              // irfe54an_aux
    (137, "rfe54an_to_ni56", 173),          // irfe54an_to_ni56
    (138, "rfe54aprot_to_fe56", 174),       // irfe54aprot_to_fe56
    (139, "rfe54g_to_fe52", 175),           // irfe54g_to_fe52
    (140, "rfe54ng_aux", 176),              // irfe54ng_aux
    (141, "rfe54ng_to_fe56", 177),          // irfe54ng_to_fe56
    (142, "rfe54prot_to_fe52", 178),        // irfe54prot_to_fe52
    (143, "rfe54prot_to_ni56", 179),        // irfe54prot_to_ni56
    (144, "rfe54protg_aux", 180),           // irfe54protg_aux
    (145, "rfe55gn_aux", 181),              // irfe55gn_aux
    (146, "rfe55ng_aux", 182),              // irfe55ng_aux
    (147, "rfe56ec_fake_to_mn56", 183),     // irfe56ec_fake_to_mn56
    (148, "rfe56ec_fake_to_mn57", 184),     // irfe56ec_fake_to_mn57
    (149, "rfe56ec_fake_to_cr56", 185),     // irfe56ec_fake_to_cr56
    (150, "rfe56ec_fake_to_cr57", 186),     // irfe56ec_fake_to_cr57
    (151, "rfe56ec_fake_to_cr58", 187),     // irfe56ec_fake_to_cr58
    (152, "rfe56ec_fake_to_cr59", 188),     // irfe56ec_fake_to_cr59
    (153, "rfe56ec_fake_to_cr60", 189),     // irfe56ec_fake_to_cr60
    (154, "rfe56ec_fake_to_cr61", 190),     // irfe56ec_fake_to_cr61
    (155, "rfe56ec_fake_to_cr62", 191),     // irfe56ec_fake_to_cr62
    (156, "rfe56ec_fake_to_cr63", 192),     // irfe56ec_fake_to_cr63
    (157, "rfe56ec_fake_to_cr64", 193),     // irfe56ec_fake_to_cr64
    (158, "rfe56ec_fake_to_cr65", 194),     // irfe56ec_fake_to_cr65
    (159, "rfe56ec_fake_to_cr66", 195),     // irfe56ec_fake_to_cr66
    (160, "rfe56ee_to_ni56", 196),          // irfe56ee_to_ni56
    (161, "rfe56gn_aux", 197),              // irfe56gn_aux
    (162, "rfe56gn_to_fe54", 198),          // irfe56gn_to_fe54
    (163, "rfe56prot_to_fe54", 199),        // irfe56prot_to_fe54
    (164, "rh2_protg_aux", 200),            // irh2_protg_aux
    (165, "rh2g_neut_aux", 201),            // irh2g_neut_aux
    (166, "rhe3_neutg_aux", 202),           // irhe3_neutg_aux
    (167, "rhe3gprot_aux", 203),            // irhe3gprot_aux
    (168, "rhe4_breakup", 204),             // irhe4_breakup
    (169, "rhe4_rebuild", 205),             // irhe4_rebuild
    (170, "rhe4g_neut_aux", 206),           // irhe4g_neut_aux
    (171, "rk39pa_aux", 207),               // irk39pa_aux
    (172, "rk39pg_aux", 208),               // irk39pg_aux
    (173, "rmg24ap_aux", 209),              // irmg24ap_aux
    (174, "rmg24ap_to_si28", 210),          // irmg24ap_to_si28
    (175, "rmg24gp_aux", 211),              // irmg24gp_aux
    (176, "rmg24gp_to_ne20", 212),          // irmg24gp_to_ne20
    (177, "rmn51pg_aux", 213),              // irmn51pg_aux
    (178, "rn14_to_c12", 214),              // irn14_to_c12
    (179, "rn14_to_n15", 215),              // irn14_to_n15
    (180, "rn14_to_o16", 216),              // irn14_to_o16
    (181, "rn14ag_lite", 217),              // irn14ag_lite
    (182, "rn14gc12", 218),                 // irn14gc12
    (183, "rn14pg_aux", 219),               // irn14pg_aux
    (184, "rn15pa_aux", 220),               // irn15pa_aux
    (185, "rn15pg_aux", 221),               // irn15pg_aux
    (186, "rna23pa_aux", 222),              // irna23pa_aux
    (187, "rna23pg_aux", 223),              // irna23pg_aux
    (188, "rne18ag_to_mg24", 224),          // irne18ag_to_mg24
    (189, "rne18ap_to_mg22", 225),          // irne18ap_to_mg22
    (190, "rne18ap_to_mg24", 226),          // irne18ap_to_mg24
    (191, "rne19pg_to_mg22", 227),          // irne19pg_to_mg22
    (192, "rne19pg_to_mg24", 228),          // irne19pg_to_mg24
    (193, "rne20ap_aux", 229),              // irne20ap_aux
    (194, "rne20ap_to_mg24", 230),          // irne20ap_to_mg24
    (195, "rne20gp_aux", 231),              // irne20gp_aux
    (196, "rne20gp_to_o16", 232),           // irne20gp_to_o16
    (197, "rne20pg_to_mg22", 233),          // irne20pg_to_mg22
    (198, "rne20pg_to_mg24", 234),          // irne20pg_to_mg24
    (199, "rneut_to_prot", 235),            // irneut_to_prot
    (200, "rni56ec_to_fe54", 236),          // irni56ec_to_fe54
    (201, "rni56ec_to_fe56", 237),          // irni56ec_to_fe56
    (202, "rni56ec_to_co56", 239),          // irni56ec_to_co56
    (203, "rco56ec_to_fe56", 240),          // irco56ec_to_fe56
    (204, "rni56gp_aux", 242),              // irni56gp_aux
    (205, "rni56gp_to_fe52", 243),          // irni56gp_to_fe52
    (206, "rni56gprot_aux", 244),           // irni56gprot_aux
    (207, "rni56gprot_to_fe52", 245),       // irni56gprot_to_fe52
    (208, "rni56gprot_to_fe54", 246),       // irni56gprot_to_fe54
    (209, "rni56ng_to_fe54", 247),          // irni56ng_to_fe54
    (210, "rni57na_aux", 248),              // irni57na_aux
    (211, "ro16_to_n14", 249),              // iro16_to_n14
    (212, "ro16_to_o17", 250),              // iro16_to_o17
    (213, "ro16ap_aux", 251),               // iro16ap_aux
    (214, "ro16ap_to_ne20", 252),           // iro16ap_to_ne20
    (215, "ro16gp_aux", 253),               // iro16gp_aux
    (216, "ro16gp_to_c12", 254),            // iro16gp_to_c12
    (217, "ro17_to_o18", 255),              // iro17_to_o18
    (218, "rp31pa_aux", 256),               // irp31pa_aux
    (219, "rp31pg_aux", 257),               // irp31pg_aux
    (220, "rpep_to_he3", 258),              // irpep_to_he3
    (221, "rpp_to_he3", 259),               // irpp_to_he3
    (222, "rprot_neutg_aux", 260),          // irprot_neutg_aux
    (223, "rprot_to_neut", 261),            // irprot_to_neut
    (224, "rs32ap_aux", 262),               // irs32ap_aux
    (225, "rs32ap_to_ar36", 263),           // irs32ap_to_ar36
    (226, "rs32gp_aux", 264),               // irs32gp_aux
    (227, "rs32gp_to_si28", 265),           // irs32gp_to_si28
    (228, "rsc43pa_aux", 266),              // irsc43pa_aux
    (229, "rsc43pg_aux", 267),              // irsc43pg_aux
    (230, "rsi28ap_aux", 268),              // irsi28ap_aux
    (231, "rsi28ap_to_s32", 269),           // irsi28ap_to_s32
    (232, "rsi28gp_aux", 270),              // irsi28gp_aux
    (233, "rsi28gp_to_mg24", 271),          // irsi28gp_to_mg24
    (234, "rti44ap_aux", 272),              // irti44ap_aux
    (235, "rti44ap_to_cr48", 273),          // irti44ap_to_cr48
    (236, "rti44gp_aux", 274),              // irti44gp_aux
    (237, "rti44gp_to_ca40", 275),          // irti44gp_to_ca40
    (238, "rv47pa_aux", 276),               // irv47pa_aux
    (239, "rv47pg_aux", 277),               // irv47pg_aux
    (240, "r_h1_h1_wk_h2", 278),            // ir_h1_h1_wk_h2
    (241, "r_h1_h1_ec_h2", 279),            // ir_h1_h1_ec_h2
    (242, "rn14ag_to_ne22", 280),           // irn14ag_to_ne22
    (243, "rf19pa_aux", 281),               // irf19pa_aux
    (244, "r_b8_wk_he4_he4", 282),          // ir_b8_wk_he4_he4
    (245, "rmn51pa_aux", 283),              // irmn51pa_aux
    (246, "rfe54gn_aux", 284),              // irfe54gn_aux
    (247, "rco55pa_aux", 285),              // irco55pa_aux
    (248, "rco55prota_aux", 286),           // irco55prota_aux
    (249, "rn14ag_to_o18", 287),            // irn14ag_to_o18
    (250, "r_h1_he3_wk_he4", 288),          // ir_h1_he3_wk_he4
    (252, "r_al27_pg_si28", 290),           // ir_al27_pg_si28
    (253, "r_si28_gp_al27", 291),           // ir_si28_gp_al27
    (254, "r_si28_ap_p31", 292),            // ir_si28_ap_p31
    (255, "r_p31_pa_si28", 293),            // ir_p31_pa_si28
    (256, "r_p31_pg_s32", 294),             // ir_p31_pg_s32
    (257, "r_s32_gp_p31", 295),             // ir_s32_gp_p31
    (258, "r_s32_ap_cl35", 296),            // ir_s32_ap_cl35
    (259, "r_cl35_pa_s32", 297),            // ir_cl35_pa_s32
    (260, "r_cl35_pg_ar36", 298),           // ir_cl35_pg_ar36
    (261, "r_ar36_gp_cl35", 299),           // ir_ar36_gp_cl35
    (262, "r_ar36_ap_k39", 300),            // ir_ar36_ap_k39
    (263, "r_k39_pa_ar36", 301),            // ir_k39_pa_ar36
    (264, "r_k39_pg_ca40", 302),            // ir_k39_pg_ca40
    (265, "r_ca40_gp_k39", 303),            // ir_ca40_gp_k39
    (266, "r_ca40_ap_sc43", 304),           // ir_ca40_ap_sc43
    (267, "r_sc43_pa_ca40", 305),           // ir_sc43_pa_ca40
    (268, "r_sc43_pg_ti44", 306),           // ir_sc43_pg_ti44
    (269, "r_ti44_gp_sc43", 307),           // ir_ti44_gp_sc43
    (270, "r_ti44_ap_v47", 308),            // ir_ti44_ap_v47
    (271, "r_v47_pa_ti44", 309),            // ir_v47_pa_ti44
    (272, "r_v47_pg_cr48", 310),            // ir_v47_pg_cr48
    (273, "r_cr48_gp_v47", 311),            // ir_cr48_gp_v47
    (274, "r_cr48_ap_mn51", 312),           // ir_cr48_ap_mn51
    (275, "r_mn51_pa_cr48", 313),           // ir_mn51_pa_cr48
    (276, "r_mn51_pg_fe52", 314),           // ir_mn51_pg_fe52
    (277, "r_fe52_gp_mn51", 315),           // ir_fe52_gp_mn51
    (278, "r_fe52_ap_co55", 316),           // ir_fe52_ap_co55
    (279, "r_co55_pa_fe52", 317),           // ir_co55_pa_fe52
    (280, "r_co55_pg_ni56", 318),           // ir_co55_pg_ni56
    (281, "r_ni56_gp_co55", 319),           // ir_ni56_gp_co55
    (282, "r_fe52_ng_fe53", 320),           // ir_fe52_ng_fe53
    (283, "r_fe53_gn_fe52", 321),           // ir_fe53_gn_fe52
    (284, "r_fe53_ng_fe54", 322),           // ir_fe53_ng_fe54
    (285, "r_fe54_gn_fe53", 323),           // ir_fe54_gn_fe53
    (286, "r_fe54_pg_co55", 324),           // ir_fe54_pg_co55
    (287, "r_co55_gp_fe54", 325),           // ir_co55_gp_fe54
    (288, "r_he3_ng_he4", 326),             // ir_he3_ng_he4
    (289, "r_he4_gn_he3", 327),             // ir_he4_gn_he3
    (290, "r_h1_ng_h2", 328),               // ir_h1_ng_h2
    (291, "r_h2_gn_h1", 329),               // ir_h2_gn_h1
    (292, "r_h2_pg_he3", 330),              // ir_h2_pg_he3
    (293, "r_he3_gp_h2", 331),              // ir_he3_gp_h2
    (294, "r_fe54_ng_fe55", 332),           // ir_fe54_ng_fe55
    (295, "r_fe55_gn_fe54", 333),           // ir_fe55_gn_fe54
    (296, "r_fe55_ng_fe56", 334),           // ir_fe55_ng_fe56
    (297, "r_fe56_gn_fe55", 335),           // ir_fe56_gn_fe55
    (298, "r_fe54_ap_co57", 336),           // ir_fe54_ap_co57
    (299, "r_co57_pa_fe54", 337),           // ir_co57_pa_fe54
    (300, "r_fe56_pg_co57", 338),           // ir_fe56_pg_co57
    (301, "r_co57_gp_fe56", 339),           // ir_co57_gp_fe56
    (302, "r_c12_c12_to_h1_na23", 340),     // ir_c12_c12_to_h1_na23
    (303, "r_he4_ne20_to_c12_c12", 341),    // ir_he4_ne20_to_c12_c12
    (304, "r_c12_c12_to_he4_ne20", 342),    // ir_c12_c12_to_he4_ne20
    (305, "r_he4_mg24_to_c12_o16", 343),    // ir_he4_mg24_to_c12_o16
    (306, "r_al26-1_to_al26-2", 346),       // ir_al26_1_to_al26_2
    (307, "r_al26-2_to_al26-1", 347),       // ir_al26_2_to_al26_1
];
