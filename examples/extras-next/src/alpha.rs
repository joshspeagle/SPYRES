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

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::hooks::{
    AlphaRule, CheckVerdict, ControlDecl, ControlUse, Declaration, EndView,
    Ending, OtherDecl, OtherUse, StarHooks,
};

/// MESA's default `fe_core_infall_limit` (cm s^-1, `controls.defaults:1803`).
pub const DEFAULT_FE_CORE_INFALL_LIMIT: f64 = 3e7;

/// `alpha_mlt_routine` (`src/run_star_extras.f90:63-93`) and, for the
/// core-collapse cases, the end-of-run iron-core check (`:124-138`).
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
    /// `x_integer_ctrl(5)` part number for core-collapse end checks.
    pub part: i64,
    /// Part number where `extras_after_evolve` runs the iron-core check
    /// (`Some(6)` for 12M, `Some(7)` for 20M and `zams_to_cc_80`).
    target_part: Option<i64>,
    /// `fe_core_infall_limit` (cm s^-1) used in the iron-core check.
    pub fe_core_infall_limit: f64,
    /// `x_integer_ctrl(1)` part number for `split_burn_big_net`.
    split_part: Option<i64>,
    /// Last accepted `log_total_drag_energy` for `make_pre_ccsn_13bvn`.
    last_log_total_drag_energy: Option<f64>,
    /// The case's declaration (12M, 20M, or `split_burn_big_net`).
    decl: &'static Declaration,
}

impl HydrogenAlpha {
    /// The rule of case `case` from its `x_ctrl(21..23)`; `None` for any
    /// other case.
    #[must_use]
    pub fn for_case(case: &str, x: [f64; 3]) -> Option<Self> {
        let (decl, target_part) = match case {
            "12M_pre_ms_to_core_collapse" => (&CC_12M, Some(6)),
            "20M_pre_ms_to_core_collapse" | "zams_to_cc_80" => {
                (&CC_20M, Some(7))
            }
            "make_pre_ccsn_13bvn" => (&PRE_CCSN_13BVN, None),
            "split_burn_big_net" => (&SPLIT_BURN_BIG_NET, None),
            _ => return None,
        };
        Some(Self {
            alpha_h: x[0],
            alpha_other: x[1],
            h_limit: x[2],
            custom_mass_change: false,
            part: 0,
            target_part,
            fe_core_infall_limit: DEFAULT_FE_CORE_INFALL_LIMIT,
            split_part: None,
            last_log_total_drag_energy: None,
            decl,
        })
    }

    /// Sets `x_integer_ctrl(1)` for `split_burn_big_net`'s end-of-run
    /// `total_burn_solver_steps` output.
    #[must_use]
    pub const fn with_split_part(mut self, part: i64) -> Self {
        self.split_part = Some(part);
        self
    }

    /// Sets the `x_integer_ctrl(5)` part number and `fe_core_infall_limit`
    /// (cm s^-1) for the end-of-run iron-core check.
    #[must_use]
    pub const fn with_fe_core_check(
        mut self,
        part: i64,
        fe_core_infall_limit: f64,
    ) -> Self {
        self.part = part;
        self.fe_core_infall_limit = fe_core_infall_limit;
        self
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
    /// Evaluates the iron-core check (`src/run_star_extras.f90:124-138`) on
    /// `fe_core_mass` (Msun) and `fe_core_infall` (cm s^-1), returning
    /// explicit [`CheckVerdict::Passed`] or [`CheckVerdict::Failed`].
    #[must_use]
    pub fn check_fe_core(
        &self,
        fe_core_mass: f64,
        fe_core_infall: f64,
    ) -> Option<Ending> {
        if self.target_part != Some(self.part) {
            return None;
        }
        let values = vec![
            ("fe_core_mass", fe_core_mass),
            ("fe_core_infall", fe_core_infall),
            ("fe_core_infall_limit", self.fe_core_infall_limit),
        ];
        if !fe_core_mass.is_finite() || fe_core_mass < 1.0 {
            let line =
                format!("Bad fe_core_mass {fe_core_mass:e} (limit >= 1)");
            eprintln!("{line}");
            return Some(Ending {
                values,
                lines: vec![line],
                verdict: CheckVerdict::Failed,
            });
        }
        if fe_core_infall.is_finite()
            && self.fe_core_infall_limit.is_finite()
            && fe_core_infall > self.fe_core_infall_limit
        {
            return Some(Ending {
                values,
                lines: vec!["all values are within tolerance".to_owned()],
                verdict: CheckVerdict::Passed,
            });
        }
        let line = format!(
            "Bad fe core infall (fe_core_mass={fe_core_mass:e}, \
             fe_core_infall={fe_core_infall:e}, fe_core_infall_limit={:e})",
            self.fe_core_infall_limit
        );
        eprintln!("{line}");
        Some(Ending {
            values,
            lines: vec![line],
            verdict: CheckVerdict::Failed,
        })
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

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.decl.extras_sha256 == SPLIT_BURN_BIG_NET.extras_sha256 {
            if self.split_part != Some(1) {
                return Ok(None);
            }
            let Some(steps) =
                view.end_diags.and_then(|d| d.total_burn_solver_steps)
            else {
                return Ok(None);
            };
            #[allow(clippy::cast_precision_loss)]
            return Ok(Some(Ending {
                values: vec![("total_burn_solver_steps", steps as f64)],
                lines: vec![format!("total_burn_solver_steps = {steps}")],
                verdict: CheckVerdict::None,
            }));
        }
        if self.target_part != Some(self.part) {
            return Ok(None);
        }
        let fe_core_mass =
            view.report.fe_core_mass().map_err(|e| e.to_string())?;
        if view.stop.starts_with("max_steps") {
            return Ok(Some(Ending {
                values: vec![("fe_core_mass", fe_core_mass)],
                lines: vec![format!(
                    "fe_core_check: end check not reached ({})",
                    view.stop
                )],
                verdict: CheckVerdict::None,
            }));
        }
        let fe_core_infall =
            view.report.fe_core_infall().map_err(|e| e.to_string())?;
        Ok(self.check_fe_core(fe_core_mass, fe_core_infall))
    }

    fn finish_step(
        &mut self,
        view: &spyres_next_star::hooks::FinishView<'_>,
        _stopping: bool,
    ) -> Result<spyres_next_star::hooks::StepAction, String> {
        if self.custom_mass_change {
            return Err(
                "custom mass_change (x_logical_ctrl(1) = .true.) is not \
                 implemented"
                    .to_owned(),
            );
        }
        if self.decl.extras_sha256 == PRE_CCSN_13BVN.extras_sha256 {
            self.last_log_total_drag_energy = view
                .drag_energy_total
                .map(|e| <Exact as MathPolicy>::log10(e.abs().max(1.0e-40)));
        }
        Ok(spyres_next_star::hooks::StepAction::Continue)
    }

    fn extra_history_columns(&self) -> Vec<(&'static str, f64)> {
        if self.decl.extras_sha256 == PRE_CCSN_13BVN.extras_sha256 {
            return self
                .last_log_total_drag_energy
                .map_or_else(Vec::new, |v| vec![("log_total_drag_energy", v)]);
        }
        Vec::new()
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
        ControlUse::Hook("after_evolve"),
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
        ControlUse::Hook("after_evolve"),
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
        "profile columns zbar_div_abar, dvdt_drag, FdotV_drag_energy \
         (src/run_star_extras.f90:173-204)",
    ],
};

#[cfg(test)]
mod tests {
    use super::HydrogenAlpha;
    use spyres_next_star::hooks::CheckVerdict;

    #[test]
    fn fe_core_check_matches_mesa_boundaries_and_part_selection() {
        for (case, part, limit) in [
            ("12M_pre_ms_to_core_collapse", 6, 1e7),
            ("20M_pre_ms_to_core_collapse", 7, 1e7),
            ("zams_to_cc_80", 7, 3e7),
        ] {
            let h = HydrogenAlpha::for_case(case, [3.0, 1.5, 0.5])
                .expect("case hook")
                .with_fe_core_check(part, limit);

            let bad_mass = h
                .check_fe_core(0.999, 2.0 * limit)
                .expect("target part produces ending");
            assert_eq!(bad_mass.verdict, CheckVerdict::Failed);
            assert!(
                bad_mass.lines[0].contains("Bad fe_core_mass"),
                "{case}: {}",
                bad_mass.lines[0]
            );

            let bad_infall = h
                .check_fe_core(1.0, limit)
                .expect("target part produces ending");
            assert_eq!(bad_infall.verdict, CheckVerdict::Failed);
            assert!(
                bad_infall.lines[0].contains("Bad fe core infall"),
                "{case}: {}",
                bad_infall.lines[0]
            );

            let ok = h
                .check_fe_core(1.5, limit * 1.01)
                .expect("target part produces ending");
            assert_eq!(ok.verdict, CheckVerdict::Passed);
            assert_eq!(ok.values[0], ("fe_core_mass", 1.5));
            assert_eq!(ok.lines, vec!["all values are within tolerance"]);

            let wrong_part = HydrogenAlpha::for_case(case, [3.0, 1.5, 0.5])
                .expect("case hook")
                .with_fe_core_check(part - 1, limit);
            assert!(wrong_part.check_fe_core(0.0, 0.0).is_none());
        }
    }

    #[test]
    fn split_burn_and_13bvn_emit_outputs_only_when_present() {
        use spyres_next_engine::micro::NetOut;
        use spyres_next_engine::state::{Derived, State};
        use spyres_next_star::hooks::{
            EndDiags, EndView, FinishView, StarHooks,
        };
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::run::HistoryRow;
        use spyres_next_star::species::Species;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let st = State::default();
        let rep = Report::new(&st, &sp, &[], ReportControls::default());

        let mut sb =
            HydrogenAlpha::for_case("split_burn_big_net", [3.0, 1.5, 0.5])
                .expect("split_burn_big_net")
                .with_split_part(1);
        let ev_none = EndView {
            state: &st,
            species: &sp,
            report: &rep,
            stop: "done",
            brunt_n2_comp: None,
            end_diags: None,
        };
        assert!(sb.after_evolve(&ev_none).unwrap().is_none());
        let diags = EndDiags {
            total_burn_solver_steps: Some(42),
            ..EndDiags::default()
        };
        let ev_some = EndView {
            end_diags: Some(&diags),
            ..ev_none
        };
        let ending = sb.after_evolve(&ev_some).unwrap().expect("ending");
        assert_eq!(ending.values, vec![("total_burn_solver_steps", 42.0)]);

        let mut bvn =
            HydrogenAlpha::for_case("make_pre_ccsn_13bvn", [3.0, 1.5, 0.5])
                .expect("make_pre_ccsn_13bvn");
        let (d, n, r) =
            (Derived::default(), NetOut::default(), HistoryRow::default());
        let fv_none = FinishView {
            state: &st,
            species: &sp,
            derived: &d,
            net: &n,
            row: &r,
            report: &rep,
            pulse: None,
            gyre_aux: None,
            drag_energy_total: None,
        };
        bvn.finish_step(&fv_none, false).unwrap();
        assert!(bvn.extra_history_columns().is_empty());
        let fv_some = FinishView {
            drag_energy_total: Some(1.0e35),
            ..fv_none
        };
        bvn.finish_step(&fv_some, false).unwrap();
        let cols = bvn.extra_history_columns();
        assert_eq!(cols.len(), 1);
        assert_eq!(cols[0].0, "log_total_drag_energy");
        assert!((cols[0].1 - 35.0).abs() <= 1.0e-12);
    }
}
