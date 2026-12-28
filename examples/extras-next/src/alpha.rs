// SPDX-License-Identifier: GPL-3.0-or-later
//! `12M_pre_ms_to_core_collapse`, `20M_pre_ms_to_core_collapse`, and
//! `split_burn_big_net`: a mixing length that follows the hydrogen abundance
//! (`#2225`).
//!
//! All three cases point MESA's `other_alpha_mlt` at `alpha_mlt_routine`
//! (`src/run_star_extras.f90:59`, `:63-93` for 12M/20M; `:62`, `:66-96` for
//! `split_burn_big_net`): every face whose cell holds hydrogen at or above
//! `x_ctrl(23)` takes `x_ctrl(21)`, the others `x_ctrl(22)`. The two
//! core-collapse extras files differ only in the part number of the
//! end-of-run iron-core check (`:125`, part 6 against part 7);
//! `split_burn_big_net` records `total_burn_solver_steps` via
//! `x_integer_ctrl(1)` (`:124-132`).

use std::sync::Arc;

use spyres_next_star::hooks::{
    AlphaRule, ControlDecl, ControlUse, Declaration, OtherDecl, OtherUse,
    StarHooks,
};

/// `alpha_mlt_routine` (`src/run_star_extras.f90:63-93`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct HydrogenAlpha {
    /// `alpha_H = x_ctrl(21)`.
    pub alpha_h: f64,
    /// `alpha_other = x_ctrl(22)`.
    pub alpha_other: f64,
    /// `H_limit = x_ctrl(23)`.
    pub h_limit: f64,
    /// Custom mass-change gate (`x_logical_ctrl(1)` in `inlist_remove`).
    pub custom_mass_change: bool,
    /// The case's declaration (12M, 20M, or `split_burn_big_net`).
    decl: &'static Declaration,
}

impl HydrogenAlpha {
    /// The rule of case `case` from its `x_ctrl(21..23)`; `None` for any
    /// other case.
    #[must_use]
    pub fn for_case(case: &str, x: [f64; 3]) -> Option<Self> {
        let decl = match case {
            "12M_pre_ms_to_core_collapse" => &CC_12M,
            "20M_pre_ms_to_core_collapse" | "zams_to_cc_80" => &CC_20M,
            "make_pre_ccsn_13bvn" => &PRE_CCSN_13BVN,
            "split_burn_big_net" => &SPLIT_BURN_BIG_NET,
            _ => return None,
        };
        Some(Self {
            alpha_h: x[0],
            alpha_other: x[1],
            h_limit: x[2],
            custom_mass_change: false,
            decl,
        })
    }

    /// Sets whether the case requests custom mass change
    /// (`x_logical_ctrl(1)`).
    #[must_use]
    pub fn with_custom_mass_change(mut self, enabled: bool) -> Self {
        self.custom_mass_change = enabled;
        self
    }

    /// The alpha of each face (surface first) from the hydrogen
    /// abundance `x_h1(k)` of its cell, `nz` cells; `None` where upstream
    /// returns early and leaves `mixing_length_alpha`
    /// (`alpha_H <= 0 .or. alpha_other <= 0`, `:83`; the engine's
    /// networks always hold `h1`, so the `h1 <= 0` test never returns).
    /// Upstream's tests as written: a NaN control does not return early.
    #[must_use]
    pub fn alpha(
        &self,
        nz: usize,
        x_h1: impl Fn(usize) -> f64,
    ) -> Option<Vec<f64>> {
        if self.alpha_h <= 0.0 || self.alpha_other <= 0.0 {
            return None;
        }
        Some(
            (0..nz)
                .map(|k| {
                    if x_h1(k) >= self.h_limit {
                        self.alpha_h
                    } else {
                        self.alpha_other
                    }
                })
                .collect(),
        )
    }
}

impl StarHooks for HydrogenAlpha {
    fn declaration(&self) -> &Declaration {
        self.decl
    }

    fn alpha_mlt(&self) -> Option<AlphaRule> {
        let rule = *self;
        Some(Arc::new(move |v| {
            let (x, h1) = (&v.state.x, v.species.h1);
            Ok(rule.alpha(v.state.n_zones(), |k| x.get(h1, k)))
        }))
    }

    fn finish_step(
        &mut self,
        _view: &spyres_next_star::hooks::FinishView<'_>,
        _stopping: bool,
    ) -> Result<spyres_next_star::hooks::StepAction, String> {
        if self.custom_mass_change {
            return Err(
                "custom mass_change (x_logical_ctrl(1) = .true.) is not \
                 implemented"
                    .to_owned(),
            );
        }
        Ok(spyres_next_star::hooks::StepAction::Continue)
    }
}

const fn decl(
    name: &'static str,
    usage: ControlUse,
    reads: &'static str,
) -> ControlDecl {
    ControlDecl { name, usage, reads }
}

/// The entries both cases set, with the same reads in both files.
const CONTROLS: &[ControlDecl] = &[
    decl(
        "x_ctrl(21)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:74",
    ),
    decl(
        "x_ctrl(22)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:75",
    ),
    decl(
        "x_ctrl(23)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:76",
    ),
    // "use other_alpha_mlt only if star_mass >= this limit"
    // (inlist_common:109), but the extras never read it.
    decl("x_ctrl(24)", ControlUse::Unread, ""),
    // Each read only returns early, with nothing after it, so the hooks'
    // doing nothing is what upstream does.
    decl(
        "x_logical_ctrl(37)",
        ControlUse::Hook("startup, after_evolve, finish_step"),
        "src/run_star_extras.f90:106, 140, 218",
    ),
    decl(
        "x_integer_ctrl(5)",
        ControlUse::OutputOnly(
            "the end-of-run iron-core check and its testhub value",
        ),
        "src/run_star_extras.f90:124",
    ),
    // GYRE settings (inlist_common), which nothing in this file reads;
    // 12M also sets x_integer_ctrl(1) as an "Inlist part number" in two
    // parts, read by nothing either.
    decl("x_integer_ctrl(1)", ControlUse::Unread, ""),
    decl("x_integer_ctrl(2)", ControlUse::Unread, ""),
    decl("x_integer_ctrl(3)", ControlUse::Unread, ""),
    decl("x_integer_ctrl(4)", ControlUse::Unread, ""),
    decl("x_logical_ctrl(1)", ControlUse::Unread, ""),
    decl("x_logical_ctrl(2)", ControlUse::Unread, ""),
    decl("x_ctrl(1)", ControlUse::Unread, ""),
    decl("x_ctrl(2)", ControlUse::Unread, ""),
];

const OTHER: &[OtherDecl] = &[OtherDecl {
    name: "use_other_alpha_mlt",
    usage: OtherUse::Hook("alpha_mlt"),
    reads: "src/run_star_extras.f90:59, 63-93",
}];

const CC_12M: Declaration = Declaration {
    extras_sha256:
        "0238d1e35645507beb4e28f17b17d627ff1b60825986230c7ba40b88cb330554",
    controls: CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: OTHER,
    not_written: &[
        "part 6's testhub value fe_core_mass and its check against 1 Msun \
         and fe_core_infall_limit (src/run_star_extras.f90:124-138)",
        "profile column zbar_div_abar (src/run_star_extras.f90:179-207)",
    ],
};

const CC_20M: Declaration = Declaration {
    extras_sha256:
        "d2d825374195637179f493a3fa3c337a1a7e0a65d32998bbcca54e9c86bc277b",
    controls: CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: OTHER,
    not_written: &[
        "part 7's testhub value fe_core_mass and its check against 1 Msun \
         and fe_core_infall_limit (src/run_star_extras.f90:124-138)",
        "profile column zbar_div_abar (src/run_star_extras.f90:179-207)",
    ],
};

const SPLIT_BURN_BIG_NET_CONTROLS: &[ControlDecl] = &[
    decl(
        "x_ctrl(21)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:77",
    ),
    decl(
        "x_ctrl(22)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:78",
    ),
    decl(
        "x_ctrl(23)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:79",
    ),
    // "use other_alpha_mlt only if star_mass >= this limit"
    // (inlist_common), but the extras never read it.
    decl("x_ctrl(24)", ControlUse::Unread, ""),
    decl(
        "x_integer_ctrl(1)",
        ControlUse::OutputOnly(
            "testhub total_burn_solver_steps = sum(burn_num_iters)",
        ),
        "src/run_star_extras.f90:124",
    ),
];

const SPLIT_BURN_BIG_NET_OTHER: &[OtherDecl] = &[OtherDecl {
    name: "use_other_alpha_mlt",
    usage: OtherUse::Hook("alpha_mlt"),
    reads: "src/run_star_extras.f90:62, 66-96",
}];

const SPLIT_BURN_BIG_NET: Declaration = Declaration {
    extras_sha256:
        "24ca3591df0f5d38997e951443273c45e19b4e3a6d5a8c773bbd644f1eb5be65",
    controls: SPLIT_BURN_BIG_NET_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: SPLIT_BURN_BIG_NET_OTHER,
    not_written: &[
        "part 1's testhub value total_burn_solver_steps = \
         sum(burn_num_iters) (src/run_star_extras.f90:126-132)",
        "profile column zbar_div_abar (src/run_star_extras.f90:175-204)",
    ],
};

const PRE_CCSN_13BVN_CONTROLS: &[ControlDecl] = &[
    decl(
        "x_ctrl(21)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:69",
    ),
    decl(
        "x_ctrl(22)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:70",
    ),
    decl(
        "x_ctrl(23)",
        ControlUse::Hook("alpha_mlt"),
        "src/run_star_extras.f90:71",
    ),
    // Used via parameter alias `I_INLIST_PART = 1` (`:31, 261, 278`) only in
    // `extras_photo_read/write` (photo checkpoints are not written).
    decl("x_integer_ctrl(1)", ControlUse::Unread, ""),
    // Custom `mass_change` for envelope removal (`inlist_remove`); inactive
    // no-op when `.false.` (e.g. `inlist_to_cc`), explicit `Err` when `.true.`.
    decl(
        "x_logical_ctrl(1)",
        ControlUse::Hook("finish_step"),
        "src/run_star_extras.f90:238",
    ),
];

const PRE_CCSN_13BVN_OTHER: &[OtherDecl] = &[OtherDecl {
    name: "use_other_alpha_mlt",
    usage: OtherUse::Hook("alpha_mlt"),
    reads: "src/run_star_extras.f90:53, 58-88",
}];

const PRE_CCSN_13BVN: Declaration = Declaration {
    extras_sha256:
        "87deec70d4a48bfce78d2d5dcff0f76bc8572778f93071227571599d27975481",
    controls: PRE_CCSN_13BVN_CONTROLS,
    redo_or_retry: &[],
    redo: &[],
    other_hooks: PRE_CCSN_13BVN_OTHER,
    not_written: &[
        "history column log_total_drag_energy \
         (src/run_star_extras.f90:136-162)",
        "profile columns zbar_div_abar, dvdt_drag, FdotV_drag_energy \
         (src/run_star_extras.f90:173-204)",
    ],
};
