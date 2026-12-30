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
    redo: &[],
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
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "end-of-run species-count message and testhub value num_isos \
         (src/run_star_extras.f90:79-88)",
    ],
};

const CARBON_KH: Declaration = Declaration {
    extras_sha256:
        "168d2c0650a75259d37dacd9ffb1a3d609c75c29f68a024959f6345451c0b908",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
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
    redo: &[],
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
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "history header item mixing_length_alpha \
         (src/run_star_extras.f90:109-129)",
        "profile header item mixing_length_alpha \
         (src/run_star_extras.f90:132-152)",
    ],
};

const WD_COOL_0_6M: Declaration = Declaration {
    extras_sha256:
        "73b97e9aec2a8c958cc83d26c2950ff36a2ab8ab5d2748599ad6c5c0d923b14f",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &["profile columns zbar_div_abar and eosPC_fraction \
         (src/run_star_extras.f90:118-160)"],
};

const TWIN_STUDIES: Declaration = Declaration {
    extras_sha256:
        "403583c49876c3843a97cca37d7602a196bb7c133200a826a40cdafcfcf06639",
    controls: &[
        unread("x_ctrl(21)"),
        unread("x_ctrl(22)"),
        unread("x_ctrl(23)"),
        unread("x_ctrl(24)"),
        unread("x_logical_ctrl(37)"),
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:166, 167",
        },
        unread("x_integer_ctrl(2)"),
        unread("x_integer_ctrl(3)"),
        unread("x_integer_ctrl(4)"),
        unread("x_logical_ctrl(1)"),
        unread("x_logical_ctrl(2)"),
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:171",
        },
        unread("x_ctrl(2)"),
    ],
    redo_or_retry: &[],
    redo: &[],
    // `inlist_common:85` sets `use_other_alpha_mlt = .true.`, but
    // `src/run_star_extras.f90` never points `other_alpha_mlt`.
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
        "RSP period check in extras_finish_step (src/run_star_extras.f90:166-187), \
         which returns immediately when rsp_num_periods < x_integer_ctrl(1)",
    ],
};

/// The declared cases, by test-suite directory name.
pub const DECLARED: &[(&str, &Declaration)] = &[
    ("20M_z2m2_high_rotation", &HIGH_ROTATION_20M),
    ("adjust_net", &ADJUST_NET),
    ("carbon_kh", &CARBON_KH),
    ("high_rot_darkening", &HIGH_ROT_DARKENING),
    ("low_z", &LOW_Z),
    ("twin_studies", &TWIN_STUDIES),
    ("wd_cool_0.6M", &WD_COOL_0_6M),
];
