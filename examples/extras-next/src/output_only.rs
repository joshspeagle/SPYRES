// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases whose extras only write output (`#2225`, hooks slice 1).
//!
//! Every `x_*ctrl` entry these cases set is read by nothing or only to
//! form output; nothing the extras compute feeds a stop, a control or the
//! state. `testhub.yml`, which every case's test-suite hooks write, is
//! listed by the case intake for every case and not here. Paths starting `src/` are relative to the case directory, those
//! starting `star/` to MESA's tree at `26.4.1` (MESA's
//! `include/gyre_in_mesa_extras_finish_step.inc` is the same file as
//! `star/job/gyre_in_mesa_extras_finish_step.inc`).

use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, OtherDecl, OtherUse, StarHooks,
};

/// A hook set that only declares: no hook runs.
#[derive(Debug, Clone, Copy)]
pub struct Declared(pub &'static Declaration);

impl StarHooks for Declared {
    fn declaration(&self) -> &Declaration {
        self.0
    }
}

const fn out(
    name: &'static str,
    what: &'static str,
    reads: &'static str,
) -> ControlDecl {
    ControlDecl {
        name,
        usage: ControlUse::OutputOnly(what),
        reads,
    }
}

const fn unread(name: &'static str) -> ControlDecl {
    ControlDecl {
        name,
        usage: ControlUse::Unread,
        reads: "",
    }
}

const DYNAMO_15M: Declaration = Declaration {
    extras_sha256:
        "20d227f6f05f43eb8ea45ba9d7c08674f9e0d157e6049e2dde47f3f2d224d040",
    controls: &[out(
        "x_logical_ctrl(1)",
        "end-of-run range checks",
        "src/run_star_extras.f90:87",
    )],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run range checks of mass, rotation and mixing printed by \
         extras_after_evolve (src/run_star_extras.f90:87-115)",
    ],
};

const HIGH_ROTATION_20M: Declaration = Declaration {
    extras_sha256:
        "b1096089f4aae91a18f85fa2fe8520976de3db3f22cfb6d3ef2bbd22f7f73d8c",
    controls: &[
        unread("x_ctrl(21)"),
        unread("x_ctrl(22)"),
        unread("x_ctrl(23)"),
        unread("x_ctrl(24)"),
    ],
    redo_or_retry: &[],
    // The inlist sets use_other_alpha_mlt (inlist_to_end_core_he_burn:134)
    // but extras_controls (src/run_star_extras.f90:38-54) never points
    // other_alpha_mlt.
    other_hooks: &[OtherDecl {
        name: "use_other_alpha_mlt",
        usage: OtherUse::NotPointed(
            "the case's extras never point other_alpha_mlt, so MESA's \
             default_other_alpha_mlt runs (star/private/init.f90:617), which \
             sets alpha_mlt to mixing_length_alpha, as without the switch \
             (star/other/other_alpha_mlt.f90:30-39)",
        ),
        reads: "star/other/other_alpha_mlt.f90:30-39",
    }],
    not_written: &[
        "profile column zbar_div_abar (src/run_star_extras.f90:124-143)",
    ],
};

const ADJUST_NET: Declaration = Declaration {
    extras_sha256:
        "dc2f5da57abb3bdac33cfdb13978cface3eaa7686a929e3eb7171eb5bd55bd83",
    controls: &[out(
        "x_integer_ctrl(1)",
        "end-of-run species count and testhub value",
        "src/run_star_extras.f90:79",
    )],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run species-count message and testhub value num_isos \
         (src/run_star_extras.f90:79-88)",
    ],
};

const CONV_CORE_CPM: Declaration = Declaration {
    extras_sha256:
        "eaca8e274a87bf3e9a15b0d26a415c2544482c33f8a2b40548381facd7f14c66",
    controls: &[
        out(
            "x_ctrl(1)",
            "end-of-run range check of mass_conv_core",
            "src/run_star_extras.f90:93",
        ),
        out(
            "x_ctrl(2)",
            "end-of-run range check of mass_conv_core",
            "src/run_star_extras.f90:94",
        ),
    ],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &["end-of-run range check of mass_conv_core \
         (src/run_star_extras.f90:93-107)"],
};

const DIFFUSION_SMOOTHNESS: Declaration = Declaration {
    extras_sha256:
        "85c36c600e29097c93c739da4710ce091f5a962ad9f43c397628e08129dc9c91",
    controls: &[out(
        "x_integer_ctrl(1)",
        "end-of-run smoothness check of brunt_N2_composition_term",
        "src/run_star_extras.f90:80",
    )],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &["end-of-run smoothness check of brunt_N2_composition_term \
         (src/run_star_extras.f90:80-99)"],
};

/// The include all six GYRE cases call from `extras_finish_step`, cited
/// at `star/job/`.
macro_rules! gyre_inc {
    ($lines:literal) => {
        concat!("star/job/gyre_in_mesa_extras_finish_step.inc:", $lines)
    };
}

/// The `x_*ctrl` entries of MESA's GYRE finish-step include; `order`
/// (`x_integer_ctrl(4)`) is set by the cases and read nowhere (its use
/// is commented out at lines 90, 125 and 135).
const GYRE_CONTROLS: [ControlDecl; 8] = [
    out("x_integer_ctrl(1)", "GYRE call interval", gyre_inc!("33")),
    out(
        "x_integer_ctrl(2)",
        "GYRE modes printed per call",
        gyre_inc!("103"),
    ),
    out("x_integer_ctrl(3)", "GYRE mode degree l", gyre_inc!("34")),
    unread("x_integer_ctrl(4)"),
    out(
        "x_ctrl(1)",
        "GYRE target-frequency message",
        gyre_inc!("109"),
    ),
    out(
        "x_ctrl(2)",
        "GYRE growth-rate columns",
        gyre_inc!("35, 110"),
    ),
    out(
        "x_logical_ctrl(1)",
        "GYRE call at profile saves",
        gyre_inc!("37"),
    ),
    out(
        "x_logical_ctrl(2)",
        "GYRE eigenfunction files",
        gyre_inc!("111"),
    ),
];

const GYRE_NOT_WRITTEN: [&str; 2] = [
    "GYRE mode table and the xtra/ixtra arrays it fills, read by nothing \
     (star/job/gyre_in_mesa_extras_finish_step.inc:45-76, 139-146)",
    "MESA ends the run when star_get_pulse_data fails \
     (star/job/gyre_in_mesa_extras_finish_step.inc:29, 51-55); the run \
     never calls GYRE, so that path cannot occur",
];

/// SHA-256 of the six identical GYRE cases' `run_star_extras.f90`.
const GYRE_SHA: &str =
    "83466a517973f2a6b82003c94920769f77791954405e5848114a521f3ebb380d";

const GYRE: Declaration = Declaration {
    extras_sha256: GYRE_SHA,
    controls: &GYRE_CONTROLS,
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &GYRE_NOT_WRITTEN,
};

/// `gyre_in_mesa_rsg` also sets the `alpha_mlt` entries of a case with
/// `other_alpha_mlt` (`x_ctrl(21-24)`); its extras read none of them.
const GYRE_RSG: Declaration = Declaration {
    extras_sha256: GYRE_SHA,
    controls: &[
        GYRE_CONTROLS[0],
        GYRE_CONTROLS[1],
        GYRE_CONTROLS[2],
        GYRE_CONTROLS[3],
        GYRE_CONTROLS[4],
        GYRE_CONTROLS[5],
        GYRE_CONTROLS[6],
        GYRE_CONTROLS[7],
        unread("x_ctrl(21)"),
        unread("x_ctrl(22)"),
        unread("x_ctrl(23)"),
        unread("x_ctrl(24)"),
    ],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &GYRE_NOT_WRITTEN,
};

const HB_2M: Declaration = Declaration {
    extras_sha256:
        "2176023213d4aad34bb37e2ae938338b8facf46e4f069309ec0a880a1b067a6d",
    controls: &[
        out(
            "x_integer_ctrl(1)",
            "part number selecting the recorded core mass and its photo \
             record",
            "src/run_star_extras.f90:48, 64, 123, 232",
        ),
        out(
            "x_ctrl(1)",
            "end-of-run range check of mass_conv_core_y050",
            "src/run_star_extras.f90:135",
        ),
        out(
            "x_ctrl(2)",
            "end-of-run range check of mass_conv_core_y050",
            "src/run_star_extras.f90:136",
        ),
    ],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "history column mass_conv_core_y050 (src/run_star_extras.f90:172-186), \
         set by extras_finish_step at the first step with center_he4 < 0.5 \
         (:232-237)",
        "profile column zbar_div_abar (src/run_star_extras.f90:198-217)",
        "photo record of mass_conv_core_y050 (src/run_star_extras.f90:48-67)",
        "end-of-run range check and testhub value mass_conv_core_y050 \
         (src/run_star_extras.f90:123-147)",
    ],
};

const HOT_COOL_WIND: Declaration = Declaration {
    extras_sha256:
        "c3933ef9b055130c7265b4320146efa7931e91ee1e419ecd44c1861da7695f43",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run tolerance check of log_surface_luminosity and mass \
         printed by extras_after_evolve (src/run_star_extras.f90:78-86)",
    ],
};

const SEMICONVECTION: Declaration = Declaration {
    extras_sha256:
        "7d9f33814788dd6bdf45b8ef90d6df895e614f25ac4aafc0b8a759d9865aa468",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run mixing-type, logT and logRho checks printed by \
         extras_after_evolve (src/run_star_extras.f90:86-107)",
    ],
};

const R_CRB_STAR: Declaration = Declaration {
    extras_sha256:
        "8dcce1031bb41e09c783fff79072bad69b808a79bc4ddecc8071fd4ab73baace",
    controls: &[ControlDecl {
        name: "x_logical_ctrl(1)",
        usage: ControlUse::Refused(
            "extras_after_evolve writes inlist_nzhi, which part 2 reads",
        ),
        reads: "src/run_star_extras.f90:83",
    }],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &["inlist_nzhi written by extras_after_evolve \
         (src/run_star_extras.f90:83-93) and read by part 2 \
         (inlist_change_abundances:15)"],
};

const MS_OP_MONO_1_4M: Declaration = Declaration {
    extras_sha256:
        "0294d6e42e5f7173c7411e35ecb724ad8b7b057763a3426ebb24a6cc2c38b439",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "profile columns dlnkap_dlnd and dlnkap_dlnT \
         (src/run_star_extras.f90:167-189)",
        "end-of-run message 'successfully used OP_mono opacities' printed by \
         extras_after_evolve (src/run_star_extras.f90:91-103)",
        "skip check on op_mono_data_path/a06.140 in extras_controls \
         (src/run_star_extras.f90:51-65)",
    ],
};

const WD_DIFFUSION: Declaration = Declaration {
    extras_sha256:
        "e9005f3761401dfcc6f14446d95f1e721169c3d5c105a50e44207fddd1646ae8",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run Teff_lower_limit check and Core eE/mg electric-field \
         check (1.95..2.05 at m = 0.5 Msun) printed by extras_after_evolve \
         (src/run_star_extras.f90:73-102)",
    ],
};

const CHECK_REDO: Declaration = Declaration {
    extras_sha256:
        "e305face08eb6655118f2eff66626f5b3aa5800a7731ac7076526eb811fe7220",
    controls: &[],
    redo_or_retry: &["src/run_star_extras.f90:111"],
    other_hooks: &[],
    not_written: &[
        "per-step 'check radius' message printed by extras_finish_step \
         (src/run_star_extras.f90:173-185)",
    ],
};

const THERMOHALINE_1M: Declaration = Declaration {
    extras_sha256:
        "802f2db82b0e2ceb111df5966c5160a2a621f7847ced58a56439697f6cf19b36",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run range checks of angular momentum, rotation, and averages \
         near 0.245 Msun (logT, logRho, log j_rot, D_ST, nu_ST) printed by \
         extras_after_evolve (src/run_star_extras.f90:85-113)",
    ],
};

const CARBON_KH: Declaration = Declaration {
    extras_sha256:
        "168d2c0650a75259d37dacd9ffb1a3d609c75c29f68a024959f6345451c0b908",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "other_photo_read and other_photo_write (src/run_star_extras.f90:40-55, \
         66-67), which act only on a restart",
        "history columns rel_e_res_err_step, rel_e_res_err_run, \
         rel_e_eos_err_step, rel_e_eos_err_run, rel_e_eos_err_step_blend, and \
         rel_e_eos_err_run_blend (src/run_star_extras.f90:141-181), \
         accumulated by extras_finish_step (:236-258)",
        "profile columns eos_frac_HELM, eos_frac_FreeEOS, eps_eos, and \
         rse_eps_grav (src/run_star_extras.f90:184-223)",
    ],
};

const HIGH_ROT_DARKENING: Declaration = Declaration {
    extras_sha256:
        "9e223bc75fdecc9aea6e01f612ecd963df2762b90c87f45121547221e806b92b",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "per-step omega/omega_crit message printed by extras_finish_step \
         (src/run_star_extras.f90:153-156)",
    ],
};

const LOW_Z: Declaration = Declaration {
    extras_sha256:
        "be4a172b83840197998fb8d8f565da014226484edded65c12121f2cd7eaeb494",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "history header item mixing_length_alpha \
         (src/run_star_extras.f90:109-129)",
        "profile header item mixing_length_alpha \
         (src/run_star_extras.f90:132-152)",
    ],
};

const WD_ACC_SMALL_DM: Declaration = Declaration {
    extras_sha256:
        "ddf0f297d9177f57b00cbffb2969fd3be30e4ada3771a506ce84ca638648be89",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "other_photo_read and other_photo_write (src/run_star_extras.f90:56-57, \
         62-73), which act only on a restart",
        "history column h1_mass_added (src/run_star_extras.f90:148-183) and \
         profile column zbar_div_abar (:186-214)",
        "per-step check_initial_accretion_ok print and mesa_error on >0.5% \
         mismatch in extras_finish_step (src/run_star_extras.f90:228-231, \
         238-271)",
        "end-of-run check_accretion_profile_ok messages in \
         extras_after_evolve (src/run_star_extras.f90:123-131, 273-321)",
    ],
};

const WD_COOL_0_6M: Declaration = Declaration {
    extras_sha256:
        "73b97e9aec2a8c958cc83d26c2950ff36a2ab8ab5d2748599ad6c5c0d923b14f",
    controls: &[],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &["profile columns zbar_div_abar and eosPC_fraction \
         (src/run_star_extras.f90:118-160)"],
};

/// The declared cases, by test-suite directory name.
pub const DECLARED: &[(&str, &Declaration)] = &[
    ("1.4M_ms_op_mono", &MS_OP_MONO_1_4M),
    ("15M_dynamo", &DYNAMO_15M),
    ("1M_thermohaline", &THERMOHALINE_1M),
    ("20M_z2m2_high_rotation", &HIGH_ROTATION_20M),
    ("R_CrB_star", &R_CRB_STAR),
    ("adjust_net", &ADJUST_NET),
    ("carbon_kh", &CARBON_KH),
    ("check_redo", &CHECK_REDO),
    ("conv_core_cpm", &CONV_CORE_CPM),
    ("diffusion_smoothness", &DIFFUSION_SMOOTHNESS),
    ("gyre_in_mesa_bcep", &GYRE),
    ("gyre_in_mesa_envelope", &GYRE),
    ("gyre_in_mesa_ms", &GYRE),
    ("gyre_in_mesa_rsg", &GYRE_RSG),
    ("gyre_in_mesa_spb", &GYRE),
    ("gyre_in_mesa_wd", &GYRE),
    ("hb_2M", &HB_2M),
    ("high_rot_darkening", &HIGH_ROT_DARKENING),
    ("hot_cool_wind", &HOT_COOL_WIND),
    ("low_z", &LOW_Z),
    ("semiconvection", &SEMICONVECTION),
    ("wd_acc_small_dm", &WD_ACC_SMALL_DM),
    ("wd_cool_0.6M", &WD_COOL_0_6M),
    ("wd_diffusion", &WD_DIFFUSION),
];
