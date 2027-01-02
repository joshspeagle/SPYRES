// SPDX-License-Identifier: GPL-3.0-or-later
//! Hook implementation for `star/test_suite/ccsn_IIp`
//! (`src/run_star_extras.f90:1-1067` plus `&stella` output-only namelist).

use std::path::PathBuf;
use std::sync::Arc;

use spyres_next_engine::state::State;
use spyres_next_star::consts::M_SUN;
use spyres_next_star::hooks::{
    AlphaRule, CheckVerdict, ControlDecl, ControlUse, Declaration, EndView,
    Ending, FinishView, HookTerminationCode, OtherDecl, OtherUse, StarHooks,
    StartView, StepAction,
};
use spyres_next_star::init_mod::{
    load_mod_file, read_mod_net_name, LoadedModel, StartOverrides,
};
use spyres_next_star::recipe::StarConfig;
use spyres_next_star::rti::ALPHA_FIELD;
use spyres_next_star::species::Species;

use crate::own_check::enclosed_masses;
use crate::CaseValues;

/// `INLIST_SHOCK_PART4` selector (`src/run_star_extras.f90:85`).
const INLIST_SHOCK_PART4: i64 = 4;

/// `h1_limit` threshold used by `check_rti` (`src/run_star_extras.f90:97`).
const RTI_H1_LIMIT: f64 = 0.1;

/// Declaration for `star/test_suite/ccsn_IIp/src/run_star_extras.f90` at
/// MESA `26.4.1`.
pub const CCSN_IIP_DECL: Declaration = Declaration {
    extras_sha256:
        "dee54b5e884d3877337bcfa8bd01aee0ebdc12a6dc67816aad8132a28a0f5419",
    controls: &[
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook(
                "inlist part selector in CcsnIipHooks::from_values",
            ),
            reads: "src/run_star_extras.f90:428,440,452,481,506,755",
        },
        ControlDecl {
            name: "x_integer_ctrl(3)",
            usage: ControlUse::Hook(
                "boxcar smooth iterations (shock_part5)",
            ),
            reads: "src/run_star_extras.f90:455,460",
        },
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook(
                "v_center fraction of c limit (inactive when <= 0 or x_logical_ctrl(1) = .false.)",
            ),
            reads: "src/run_star_extras.f90:932",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook(
                "stop_m slot populated at extras_startup",
            ),
            reads: "src/run_star_extras.f90:537,965,967,969",
        },
        ControlDecl {
            name: "x_ctrl(7)",
            usage: ControlUse::Hook(
                "He-layer fraction for shock_part2 stop_m",
            ),
            reads: "src/run_star_extras.f90:589",
        },
        ControlDecl {
            name: "x_ctrl(12)",
            usage: ControlUse::Hook("Ni56 target mass (Msun)"),
            reads: "src/run_star_extras.f90:465,466,990,992",
        },
        ControlDecl {
            name: "x_ctrl(16)",
            usage: ControlUse::Hook(
                "mass below surface cap for stop_m (Msun)",
            ),
            reads: "src/run_star_extras.f90:514,516,517,528,529",
        },
        ControlDecl {
            name: "x_ctrl(21)",
            usage: ControlUse::Hook(
                "alpha_mlt for H-rich layers in other_alpha_mlt",
            ),
            reads: "src/run_star_extras.f90:149",
        },
        ControlDecl {
            name: "x_ctrl(22)",
            usage: ControlUse::Hook(
                "alpha_mlt for H-poor layers in other_alpha_mlt",
            ),
            reads: "src/run_star_extras.f90:150",
        },
        ControlDecl {
            name: "x_ctrl(23)",
            usage: ControlUse::Hook("H1 threshold in other_alpha_mlt"),
            reads: "src/run_star_extras.f90:151",
        },
        ControlDecl {
            name: "x_ctrl(35)",
            usage: ControlUse::Hook(
                "Ni56 shell lower bound above M_center (Msun)",
            ),
            reads: "src/run_star_extras.f90:227",
        },
        ControlDecl {
            name: "x_ctrl(36)",
            usage: ControlUse::Hook(
                "Ni56 shell upper bound offset above He core (Msun)",
            ),
            reads: "src/run_star_extras.f90:228",
        },
        ControlDecl {
            name: "x_ctrl(37)",
            usage: ControlUse::OutputOnly(
                "minimum center velocity threshold for STELLA export",
            ),
            reads: "src/run_star_extras.f90:232",
        },
        ControlDecl {
            name: "x_ctrl(45)",
            usage: ControlUse::Hook(
                "boxcar smooth start mass above M_center (Msun)",
            ),
            reads: "src/run_star_extras.f90:456",
        },
        ControlDecl {
            name: "x_ctrl(46)",
            usage: ControlUse::Hook(
                "boxcar smooth end mass above He core (Msun)",
            ),
            reads: "src/run_star_extras.f90:457",
        },
        ControlDecl {
            name: "x_ctrl(47)",
            usage: ControlUse::Hook("boxcar smooth window mass (Msun)"),
            reads: "src/run_star_extras.f90:455,458",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[OtherDecl {
        name: "use_other_alpha_mlt",
        usage: OtherUse::Hook("alpha_mlt"),
        reads: "src/run_star_extras.f90:127,149,150,151",
    }],
    not_written: &[],
};

/// Hook implementation for `star/test_suite/ccsn_IIp`.
#[derive(Debug, Clone)]
pub struct CcsnIipHooks {
    part: i64,
    stop_m_frac_he: f64,
    mass_below_surf: f64,
    alpha_h: f64,
    alpha_other: f64,
    h_limit: f64,
    ni_mass_msun: f64,
    ni_start_msun: f64,
    ni_end_msun: f64,
    stella_min_cntr_u: f64,
    smooth1_start_msun: f64,
    smooth1_end_msun: f64,
    smooth1_boxcar_msun: f64,
    smooth1_iters: i64,
    load_model_path: Option<PathBuf>,
    force_stop_m: f64,
    default_stop_m: f64,
    stop_m: f64,
    rti_flag_override: Option<bool>,
    max_mass_h_g: Option<f64>,
}

impl Default for CcsnIipHooks {
    fn default() -> Self {
        Self {
            part: 0,
            stop_m_frac_he: 0.0,
            mass_below_surf: 0.0,
            alpha_h: 0.0,
            alpha_other: 0.0,
            h_limit: 0.0,
            ni_mass_msun: 0.0,
            ni_start_msun: 0.0,
            ni_end_msun: 0.0,
            stella_min_cntr_u: 0.0,
            smooth1_start_msun: 0.0,
            smooth1_end_msun: 0.0,
            smooth1_boxcar_msun: 0.0,
            smooth1_iters: 0,
            load_model_path: None,
            force_stop_m: 0.0,
            default_stop_m: 0.0,
            stop_m: 0.0,
            rti_flag_override: None,
            max_mass_h_g: None,
        }
    }
}

fn parse_bool_any(values: &dyn CaseValues, names: &[&str]) -> bool {
    names
        .iter()
        .find_map(|n| values.value(n))
        .is_some_and(|raw| {
            let t = raw.trim();
            t.eq_ignore_ascii_case(".true.")
                || t.eq_ignore_ascii_case("true")
                || t.eq_ignore_ascii_case(".t.")
                || t.eq_ignore_ascii_case("t")
        })
}

fn parse_f64_opt(values: &dyn CaseValues, name: &str) -> Result<f64, String> {
    let Some(raw) = values.value(name) else {
        return Ok(0.0);
    };
    let s = raw.trim().replace(['D', 'd'], "e");
    s.parse::<f64>()
        .map_err(|e| format!("ccsn_IIp: invalid {name}={raw:?}: {e}"))
}

fn parse_i64_opt(values: &dyn CaseValues, name: &str) -> Result<i64, String> {
    let Some(raw) = values.value(name) else {
        return Ok(0);
    };
    let s = raw.trim();
    s.parse::<i64>()
        .map_err(|e| format!("ccsn_IIp: invalid {name}={raw:?}: {e}"))
}

impl CcsnIipHooks {
    /// Builds `CcsnIipHooks` from the active stage's inlist values.
    ///
    /// # Errors
    /// Returns an error if any `x_ctrl` / `x_integer_ctrl` value fails to
    /// parse.
    pub fn from_values(values: &dyn CaseValues) -> Result<Self, String> {
        let load_model_path = values
            .value("load_model_filename")
            .map(|raw| raw.trim().trim_matches('\'').to_owned())
            .filter(|s| !s.is_empty())
            .map(|name| {
                let p = PathBuf::from(&name);
                if p.is_absolute() {
                    p
                } else if let Some(dir) = values.case_dir() {
                    dir.join(p)
                } else {
                    p
                }
            });
        let asked_rti =
            parse_bool_any(values, &["change_rti_flag", "change_RTI_flag"])
                || parse_bool_any(
                    values,
                    &["change_initial_rti_flag", "change_initial_RTI_flag"],
                );
        let rti_flag_override = asked_rti
            .then(|| parse_bool_any(values, &["new_rti_flag", "new_RTI_flag"]));
        Ok(Self {
            part: parse_i64_opt(values, "x_integer_ctrl(1)")?,
            stop_m_frac_he: parse_f64_opt(values, "x_ctrl(7)")?,
            mass_below_surf: parse_f64_opt(values, "x_ctrl(16)")?,
            alpha_h: parse_f64_opt(values, "x_ctrl(21)")?,
            alpha_other: parse_f64_opt(values, "x_ctrl(22)")?,
            h_limit: parse_f64_opt(values, "x_ctrl(23)")?,
            ni_mass_msun: parse_f64_opt(values, "x_ctrl(12)")?,
            ni_start_msun: parse_f64_opt(values, "x_ctrl(35)")?,
            ni_end_msun: parse_f64_opt(values, "x_ctrl(36)")?,
            stella_min_cntr_u: parse_f64_opt(values, "x_ctrl(37)")?,
            smooth1_start_msun: parse_f64_opt(values, "x_ctrl(45)")?,
            smooth1_end_msun: parse_f64_opt(values, "x_ctrl(46)")?,
            smooth1_boxcar_msun: parse_f64_opt(values, "x_ctrl(47)")?,
            smooth1_iters: parse_i64_opt(values, "x_integer_ctrl(3)")?,
            load_model_path,
            force_stop_m: parse_f64_opt(values, "x_ctrl(98)")?,
            default_stop_m: parse_f64_opt(values, "x_ctrl(99)")?,
            stop_m: 0.0,
            rti_flag_override,
            max_mass_h_g: None,
        })
    }

    fn rti_active(&self, state: &State) -> bool {
        self.rti_flag_override
            .unwrap_or_else(|| state.field(ALPHA_FIELD).is_some())
    }

    /// Evaluates MESA's `check_rti` (`src/run_star_extras.f90:755-788`):
    /// active iff `x_integer_ctrl(1) == INLIST_SHOCK_PART4 (4)` and
    /// `s% rti_flag == .true.`.
    fn evaluate_check_rti(&self, view: &EndView<'_>) -> Ending {
        let rti_active = self.rti_active(view.state);
        if self.part != INLIST_SHOCK_PART4 || !rti_active {
            return Ending {
                values: Vec::new(),
                lines: vec![format!(
                    "ccsn_IIp check_rti: inactive (x_integer_ctrl(1) = {}, \
                     rti_flag = {rti_active})",
                    self.part
                )],
                verdict: CheckVerdict::None,
            };
        }
        let Some(max_mass_h) = self.max_mass_h_g else {
            let line = "Error: Could not find h1 limit \
                        (startup: no cell with h1 < 0.1)"
                .to_owned();
            eprintln!("{line}");
            return Ending {
                values: vec![("h1_limit", RTI_H1_LIMIT)],
                lines: vec![line],
                verdict: CheckVerdict::Failed,
            };
        };
        let m_g = enclosed_masses(view.state);
        let nz = view.state.n_zones();
        // MESA `src/run_star_extras.f90:778` wrote `s% net_iso(s% net_iso(ih1))`,
        // a double-lookup typo that still resolves to `h1` in
        // `approx21_cr60_plus_co56.net` where `ih1 == 2` and `net_iso(2) == 2`.
        // Look up `view.species.h1` directly so any network ordering works.
        let h1_mass = (0..nz.saturating_sub(1))
            .find(|&k| m_g[k] >= max_mass_h && m_g[k + 1] <= max_mass_h)
            .map_or(-1.0, |k| view.state.x.get(view.species.h1, k));
        let max_mass_h_msun = max_mass_h / M_SUN;
        let values = vec![
            ("max_mass_h_msun", max_mass_h_msun),
            ("h1_mass", h1_mass),
            ("h1_limit", RTI_H1_LIMIT),
        ];
        if !h1_mass.is_finite() || h1_mass < 0.0 {
            let line = format!(
                "Error: Could not find h1 limit \
                 (max_mass_h = {max_mass_h_msun:.6} Msun, h1_mass = {h1_mass:.6})"
            );
            eprintln!("{line}");
            return Ending {
                values,
                lines: vec![line],
                verdict: CheckVerdict::Failed,
            };
        }
        let target = 2.0 * RTI_H1_LIMIT;
        if h1_mass < target {
            let lines = vec![
                format!("h1_limit {RTI_H1_LIMIT:.6}"),
                format!("max_mass_h {max_mass_h_msun:.6}"),
                format!("h1_mass {h1_mass:.6}"),
                format!(
                    "Error: RTI mixing did not seem to work \
                     (h1_mass = {h1_mass:.6} < 2 * h1_limit = {target:.6})"
                ),
            ];
            for l in &lines {
                eprintln!("{l}");
            }
            return Ending {
                values,
                lines,
                verdict: CheckVerdict::Failed,
            };
        }
        let line = format!(
            "ccsn_IIp check_rti: PASS max_mass_h={max_mass_h_msun:.6} Msun \
             h1_mass={h1_mass:.6} (limit >= {target:.6})"
        );
        eprintln!("{line}");
        Ending {
            values,
            lines: vec![line],
            verdict: CheckVerdict::Passed,
        }
    }

    fn needs_model_edit(&self) -> bool {
        (self.smooth1_boxcar_msun > 0.0 && self.smooth1_iters > 0)
            || self.ni_mass_msun > 0.0
    }

    fn he_core_mass_msun(
        dm: &[f64],
        m_inner: f64,
        xa: &[Vec<f64>],
        i_h1: usize,
        i_he4: usize,
    ) -> f64 {
        let nz = dm.len();
        let mut m = vec![0.0; nz];
        let mut acc = m_inner;
        for k in (0..nz).rev() {
            acc += dm[k];
            m[k] = acc;
        }
        // Standard MESA default core thresholds (`he_core_boundary_h1_fraction
        // = 0.01`, `min_boundary_fraction = 0.1`).
        for k in 0..nz {
            if xa[i_h1][k] < 0.01 && xa[i_he4][k] >= 0.1 {
                return m[k] / M_SUN;
            }
        }
        0.0
    }

    fn enclosed_masses_msun(view: &StartView<'_>) -> Vec<f64> {
        let nz = view.state.n_zones();
        let mut m = vec![0.0; nz];
        let mut acc = view.state.inner.m;
        for k in (0..nz).rev() {
            acc += view.state.dm[k];
            m[k] = acc / M_SUN;
        }
        m
    }
}

impl StarHooks for CcsnIipHooks {
    fn declaration(&self) -> &Declaration {
        &CCSN_IIP_DECL
    }

    fn termination_code(&self) -> HookTerminationCode {
        HookTerminationCode::Fixed("extras_finish_step")
    }

    fn extra_namelists(&self) -> &'static [&'static str] {
        &["stella"]
    }

    fn alpha_mlt(&self) -> Option<AlphaRule> {
        let (alpha_h, alpha_other, h_limit) =
            (self.alpha_h, self.alpha_other, self.h_limit);
        if alpha_h <= 0.0 || alpha_other <= 0.0 {
            return None;
        }
        Some(Arc::new(move |v| {
            let (x, h1) = (&v.state.x, v.species.h1);
            let nz = v.state.n_zones();
            Ok(Some(
                (0..nz)
                    .map(|k| {
                        if x.get(h1, k) >= h_limit {
                            alpha_h
                        } else {
                            alpha_other
                        }
                    })
                    .collect(),
            ))
        }))
    }

    fn start_model(
        &mut self,
        cfg: &StarConfig,
        overrides: &StartOverrides,
    ) -> Result<Option<LoadedModel>, String> {
        if !self.needs_model_edit() {
            return Ok(None);
        }
        let Some(path) = self.load_model_path.as_deref() else {
            return Ok(None);
        };
        let net_name = read_mod_net_name(path)
            .map_err(|e| format!("ccsn_IIp: read net from {:?}: {e}", path))?;
        let sp =
            Species::of_net_in_dir(&net_name, cfg.special_rates.dir.as_deref())
                .map_err(|e| format!("ccsn_IIp: network {net_name}: {e}"))?;
        let mut loaded = load_mod_file(path, &sp, overrides)
            .map_err(|e| format!("ccsn_IIp: load {:?}: {e}", path))?;
        let nz = loaded.state.n_zones();
        let ns = sp.n();
        let mut xa: Vec<Vec<f64>> = (0..ns)
            .map(|s| (0..nz).map(|k| loaded.state.x.get(s, k)).collect())
            .collect();
        let he_core_msun = Self::he_core_mass_msun(
            &loaded.state.dm,
            loaded.state.inner.m,
            &xa,
            sp.h1,
            sp.he4,
        );
        // `extras_startup`: first boxcar smooth pass (`run_star_extras.f90:455-462`).
        if self.smooth1_boxcar_msun > 0.0 && self.smooth1_iters > 0 {
            let sample_ms = [1.7_f64, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0];
            let sample_at = |xa_cur: &[Vec<f64>]| -> Vec<(f64, f64, f64)> {
                let mut m = vec![0.0; nz];
                let mut acc = loaded.state.inner.m;
                for k in (0..nz).rev() {
                    acc += loaded.state.dm[k];
                    m[k] = acc / M_SUN;
                }
                sample_ms
                    .iter()
                    .map(|&target| {
                        let k = (0..nz)
                            .min_by(|&a, &b| {
                                (m[a] - target)
                                    .abs()
                                    .total_cmp(&(m[b] - target).abs())
                            })
                            .unwrap_or(0);
                        (m[k], xa_cur[sp.he4][k], xa_cur[sp.h1][k])
                    })
                    .collect()
            };
            let masses_before: Vec<f64> = (0..ns)
                .map(|s| {
                    loaded
                        .state
                        .dm
                        .iter()
                        .enumerate()
                        .map(|(k, m)| m * xa[s][k])
                        .sum()
                })
                .collect();
            let before = sample_at(&xa);
            let m_start =
                self.smooth1_start_msun * M_SUN + loaded.state.inner.m;
            let m_end = (self.smooth1_end_msun + he_core_msun) * M_SUN;
            boxcar_smooth_xa(
                &loaded.state.dm,
                loaded.state.inner.m,
                &mut xa,
                (m_start, m_end),
                self.smooth1_boxcar_msun * M_SUN,
                usize::try_from(self.smooth1_iters).unwrap_or(0),
            );
            let after = sample_at(&xa);
            let mut max_rel_dm = 0.0_f64;
            for (s, &mb) in masses_before.iter().enumerate() {
                if mb > 1.0e-10 * M_SUN {
                    let ma: f64 = loaded
                        .state
                        .dm
                        .iter()
                        .enumerate()
                        .map(|(k, m)| m * xa[s][k])
                        .sum();
                    max_rel_dm = max_rel_dm.max((ma - mb).abs() / mb);
                }
            }
            for (b, a) in before.iter().zip(&after) {
                eprintln!(
                    "ccsn_IIp smooth1 m={:.4}Msun: he4 {:.6}->{:.6} h1 {:.6}->{:.6}",
                    b.0, b.1, a.1, b.2, a.2
                );
            }
            eprintln!(
                "ccsn_IIp smooth1 max_rel_species_mass_err={max_rel_dm:.3e}"
            );
        }
        // `extras_startup`: `set_nico_mass` (`run_star_extras.f90:464-470, 227-369`).
        if self.ni_mass_msun > 0.0 {
            if let (Some(i_ni56), Some(i_co56), Some(i_o16)) =
                (sp.index("ni56"), sp.index("co56"), sp.o16)
            {
                let ni_before: f64 = loaded
                    .state
                    .dm
                    .iter()
                    .enumerate()
                    .map(|(k, m)| m * (xa[i_ni56][k] + xa[i_co56][k]))
                    .sum::<f64>()
                    / M_SUN;
                let mut min_m =
                    self.ni_start_msun * M_SUN + loaded.state.inner.m;
                let max_m = (self.ni_end_msun + he_core_msun) * M_SUN;
                if let Some(u) = loaded.state.u.as_deref() {
                    let mut m = vec![0.0; nz];
                    let mut acc = loaded.state.inner.m;
                    for k in (0..nz).rev() {
                        acc += loaded.state.dm[k];
                        m[k] = acc;
                    }
                    for k in (0..nz).rev() {
                        if u[k] > self.stella_min_cntr_u && m[k] > min_m {
                            min_m = m[k];
                            break;
                        }
                    }
                }
                if max_m > 0.0 {
                    let m_lo = min_m.max(loaded.state.inner.m);
                    place_ni56_shell(
                        &loaded.state.dm,
                        loaded.state.inner.m,
                        &mut xa,
                        (i_ni56, i_co56, i_o16),
                        (m_lo, max_m),
                        self.ni_mass_msun * M_SUN,
                    );
                } else {
                    rescale_ni56_profile(
                        &loaded.state.dm,
                        &mut xa,
                        (i_ni56, i_co56, i_o16),
                        self.ni_mass_msun * M_SUN,
                    );
                }
                let ni_after: f64 = loaded
                    .state
                    .dm
                    .iter()
                    .enumerate()
                    .map(|(k, m)| m * (xa[i_ni56][k] + xa[i_co56][k]))
                    .sum::<f64>()
                    / M_SUN;
                eprintln!(
                    "ccsn_IIp set_nico_mass part={}: ni+co {:.6e} -> {:.6e} Msun (target {:.6e}, max_m={:.4}Msun)",
                    self.part,
                    ni_before,
                    ni_after,
                    self.ni_mass_msun,
                    max_m / M_SUN
                );
            }
        }
        for s in 0..ns {
            for k in 0..nz {
                loaded.state.x.set(s, k, xa[s][k]);
            }
        }
        Ok(Some(loaded))
    }

    fn startup(&mut self, view: &StartView<'_>) -> Result<(), String> {
        self.max_mass_h_g = None;
        if !(1..=5).contains(&self.part) {
            self.stop_m = 0.0;
            return Ok(());
        }
        let m_msun = Self::enclosed_masses_msun(view);
        let nz = view.state.n_zones();
        if nz == 0 {
            return Err("ccsn_IIp: empty model in startup".to_owned());
        }
        let m_star = m_msun[0];
        let m_center = view.state.inner.m / M_SUN;
        let start_m = view
            .state
            .u
            .as_deref()
            .and_then(|u| {
                u.iter()
                    .enumerate()
                    .max_by(|a, b| a.1.total_cmp(b.1))
                    .map(|(k, _)| m_msun[k])
            })
            .filter(|&m| m < 2.0 * m_center)
            .unwrap_or(m_center);
        let i_h1 = view.species.h1;
        let i_he4 = view.species.he4;
        let i_o16 = view.species.o16;
        let mut stop_m = if self.force_stop_m > 0.0 {
            self.force_stop_m
        } else {
            match self.part {
                1 => {
                    let mut s = 0.0;
                    if let Some(io16) = i_o16 {
                        for k in 0..nz {
                            if view.state.x.get(io16, k)
                                > view.state.x.get(i_he4, k)
                            {
                                let mk = m_msun[k];
                                s = 0.15 * m_center + 0.85 * mk;
                                if s <= start_m {
                                    s = 0.05 * m_center + 0.95 * mk;
                                }
                                if s <= start_m {
                                    s = 0.01 * m_center + 0.99 * mk;
                                }
                                if s <= start_m {
                                    s = 1.001 * start_m;
                                }
                                break;
                            }
                        }
                    }
                    if s == 0.0 && self.default_stop_m > 0.0 {
                        s = self.default_stop_m;
                    }
                    s
                }
                2 => {
                    let mut s = 0.0;
                    let k1 = (0..nz).find(|&k| {
                        view.state.x.get(i_he4, k) > view.state.x.get(i_h1, k)
                    });
                    if let (Some(k1), Some(io16)) = (k1, i_o16) {
                        for k in (k1 + 1)..nz {
                            if view.state.x.get(io16, k)
                                > view.state.x.get(i_he4, k)
                            {
                                let f = self.stop_m_frac_he;
                                s = (1.0 - f) * m_msun[k] + f * m_msun[k1];
                                break;
                            }
                        }
                    }
                    if s == 0.0 && self.default_stop_m > 0.0 {
                        s = self.default_stop_m;
                    }
                    s
                }
                3 => (0..nz)
                    .find(|&k| {
                        view.state.x.get(i_he4, k) > view.state.x.get(i_h1, k)
                    })
                    .map(|k| 0.95 * m_msun[k] + 0.05 * (m_star - 0.1))
                    .ok_or_else(|| {
                        "ccsn_IIp shock_part3: failed to find stop_m".to_owned()
                    })?,
                4 => m_star - self.mass_below_surf,
                5 if self.mass_below_surf > 0.0 => {
                    m_star - self.mass_below_surf
                }
                _ => 0.0,
            }
        };
        if self.mass_below_surf > 0.0 && stop_m > 0.0 {
            stop_m = stop_m.min(m_star - self.mass_below_surf);
        }
        if self.part == INLIST_SHOCK_PART4 {
            let m_g = enclosed_masses(view.state);
            self.max_mass_h_g = (0..nz)
                .find(|&k| view.state.x.get(i_h1, k) < RTI_H1_LIMIT)
                .map(|k| m_g[k]);
        }
        self.stop_m = stop_m;
        Ok(())
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.stop_m <= 0.0 {
            return Ok(StepAction::Continue);
        }
        let nz = view.state.n_zones();
        let Some(u) = view.state.u.as_deref() else {
            return Ok(StepAction::Continue);
        };
        // Match MESA's get_shock_info (star_utils.f90:1358-1403): scan
        // outward-to-inward for a u/cs = +/-1 crossing with the next inward
        // cell also supersonic, skipping single-point glitches.
        let mut m_acc = view.state.inner.m;
        let mut shock_k: Option<usize> = None;
        let mut m_msun = vec![0.0; nz];
        for k in (0..nz).rev() {
            m_acc += view.state.dm[k];
            m_msun[k] = m_acc / M_SUN;
        }
        if nz >= 3 {
            let cs_at = |k: usize| -> f64 {
                let rho = view.state.ln_rho[k].exp();
                let p = view.derived.eos.ln_p.val[k].exp();
                (view.derived.eos.gamma1.val[k] * p / rho).sqrt()
            };
            let mut v_div_cs_00 = u[0] / cs_at(0);
            for k in 1..(nz - 1) {
                let v_div_cs_m1 = v_div_cs_00;
                v_div_cs_00 = u[k] / cs_at(k);
                let v_div_cs_max = v_div_cs_00.max(v_div_cs_m1);
                let v_div_cs_min = v_div_cs_00.min(v_div_cs_m1);
                if v_div_cs_max >= 1.0
                    && v_div_cs_min < 1.0
                    && u[k + 1] > cs_at(k + 1)
                {
                    shock_k = Some(k - 1);
                    break;
                }
                if v_div_cs_min <= -1.0
                    && v_div_cs_max > -1.0
                    && u[k + 1] < -cs_at(k + 1)
                {
                    shock_k = Some(k - 1);
                    break;
                }
            }
        }
        if let Some(k) = shock_k {
            let shock_mass = m_msun[k];
            if shock_mass >= self.stop_m {
                return Ok(StepAction::Terminate(format!(
                    "shock has reached target location {shock_mass:.5} >= {:.5}",
                    self.stop_m
                )));
            }
        }
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        Ok(Some(self.evaluate_check_rti(view)))
    }
}

/// In-place boxcar mass-weighted composition smoother matching MESA `26.4.1`
/// `do_boxcar_mixing` (`star/private/star_utils.f90:1983-2026`, SNEC rule).
///
/// For each pass, sweeps from the innermost cell outward (`k_inner = nz-1..0`),
/// accumulates `dm` outward until exceeding `boxcar_dm`, skips boxes whose
/// inner face is below `m_start` or outer face exceeds `m_end`, replaces all
/// cells `k_outer..=k_inner` in place with their mass-weighted mean, and stops
/// the pass once a box falls short of `boxcar_dm`. Conserves every species mass
/// and per-cell unit sum to rounding.
pub fn boxcar_smooth_xa(
    dm: &[f64],
    m_inner: f64,
    xa: &mut [Vec<f64>],
    (m_start, m_end): (f64, f64),
    boxcar_dm: f64,
    num_iters: usize,
) {
    let nz = dm.len();
    if nz == 0 || boxcar_dm <= 0.0 || num_iters == 0 || xa.is_empty() {
        return;
    }
    let ns = xa.len();
    let mut m = vec![0.0; nz];
    let mut acc = m_inner;
    for k in (0..nz).rev() {
        acc += dm[k];
        m[k] = acc;
    }
    for _ in 0..num_iters {
        for k_inner in (0..nz).rev() {
            if m[k_inner] < m_start {
                continue;
            }
            let mut dm_sum = 0.0_f64;
            let mut k_outer = 0usize;
            for k in (0..=k_inner).rev() {
                dm_sum += dm[k];
                if dm_sum > boxcar_dm {
                    k_outer = k;
                    break;
                }
            }
            if m[k_outer] > m_end {
                continue;
            }
            let actual_mass = dm_sum;
            for s in 0..ns {
                let mut sum_x = 0.0_f64;
                for k in k_outer..=k_inner {
                    sum_x += xa[s][k] * dm[k];
                }
                let mean = sum_x / dm_sum;
                for k in k_outer..=k_inner {
                    xa[s][k] = mean;
                }
            }
            if actual_mass < boxcar_dm {
                break;
            }
        }
    }
}

/// Replaces `ni56` and `co56` with `o16` and places `new_ni_g` of `ni56`
/// uniformly in `[m_min, m_max]` (`g`), matching `set_nico_mass` in
/// `run_star_extras.f90:193-310` (`x_ctrl(12, 35, 36)`).
pub fn place_ni56_shell(
    dm: &[f64],
    m_inner: f64,
    xa: &mut [Vec<f64>],
    (i_ni56, i_co56, i_o16): (usize, usize, usize),
    (m_min, m_max): (f64, f64),
    new_ni_g: f64,
) -> f64 {
    let nz = dm.len();
    if nz == 0 || new_ni_g <= 0.0 || m_max <= m_min {
        return 0.0;
    }
    for k in 0..nz {
        xa[i_o16][k] += xa[i_ni56][k] + xa[i_co56][k];
        xa[i_ni56][k] = 0.0;
        xa[i_co56][k] = 0.0;
    }
    let mut m = vec![0.0; nz];
    let mut acc = m_inner;
    for k in (0..nz).rev() {
        acc += dm[k];
        m[k] = acc;
    }
    let mut m_avail = 0.0;
    for k in 0..nz {
        let lo = (m[k] - dm[k]).max(m_min);
        let hi = m[k].min(m_max);
        if hi > lo {
            m_avail += hi - lo;
        }
    }
    if m_avail <= 0.0 {
        return 0.0;
    }
    let frac = (new_ni_g / m_avail).min(1.0);
    let mut placed = 0.0;
    for k in 0..nz {
        let lo = (m[k] - dm[k]).max(m_min);
        let hi = m[k].min(m_max);
        if hi > lo {
            let add_ni = frac * (hi - lo) / dm[k];
            let jmax = (0..xa.len())
                .filter(|&s| s != i_ni56)
                .max_by(|&a, &b| xa[a][k].total_cmp(&xa[b][k]))
                .unwrap_or(i_o16);
            let actual = add_ni.min(xa[jmax][k]);
            xa[i_ni56][k] += actual;
            xa[jmax][k] -= actual;
            placed += actual * dm[k];
        }
    }
    placed
}

/// Rescales the existing `ni56 + co56` profile across the star to
/// `new_ni_g` (`g`), moving `co56` into `ni56` and compensating in `o16`
/// (or the dominant species in cell `k` when `dxnico > xo16`), matching
/// `set_nico_mass` when `max_m <= 0` (`run_star_extras.f90:312-369`).
pub fn rescale_ni56_profile(
    dm: &[f64],
    xa: &mut [Vec<f64>],
    (i_ni56, i_co56, i_o16): (usize, usize, usize),
    new_ni_g: f64,
) -> f64 {
    let nz = dm.len();
    if nz == 0 || new_ni_g < 0.0 {
        return 0.0;
    }
    let ns = xa.len();
    for k in 0..nz {
        for s in 0..ns {
            xa[s][k] = xa[s][k].clamp(0.0, 1.0);
        }
        let xsum: f64 = xa.iter().map(|v| v[k]).sum();
        if (xsum - 1.0).abs() > 1.0e-12 && xsum > 0.0 {
            for s in 0..ns {
                xa[s][k] /= xsum;
            }
        }
        xa[i_ni56][k] += xa[i_co56][k];
        xa[i_co56][k] = 0.0;
    }
    let old_nico: f64 =
        dm.iter().enumerate().map(|(k, m)| m * xa[i_ni56][k]).sum();
    if old_nico <= 0.0 {
        return 0.0;
    }
    let alfa = new_ni_g / old_nico;
    for k in 0..nz {
        let old_x = xa[i_ni56][k];
        let new_x = alfa * old_x;
        let dx = new_x - old_x;
        xa[i_ni56][k] = new_x;
        if dx <= xa[i_o16][k] {
            xa[i_o16][k] -= dx;
        } else {
            let j = (0..ns)
                .filter(|&s| s != i_ni56)
                .max_by(|&a, &b| xa[a][k].total_cmp(&xa[b][k]))
                .unwrap_or(i_o16);
            xa[j][k] = (xa[j][k] - dx).max(0.0);
        }
    }
    dm.iter().enumerate().map(|(k, m)| m * xa[i_ni56][k]).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn shock5_boxcar_smooth_preserves_sum_and_ni56_places_mass() {
        let dm = vec![1.0e32, 2.0e32, 1.5e32, 0.5e32];
        let mut xa = vec![
            vec![1.0, 0.8, 0.1, 0.0], // o16
            vec![0.0, 0.2, 0.9, 1.0], // h1
            vec![0.0; 4],             // ni56
            vec![0.0; 4],             // co56
        ];
        let m_before: Vec<f64> = xa
            .iter()
            .map(|v| dm.iter().zip(v).map(|(m, x)| m * x).sum())
            .collect();
        boxcar_smooth_xa(&dm, 0.0, &mut xa, (0.0, 5.0e32), 2.0e32, 3);
        for k in 0..4 {
            let s: f64 = xa.iter().map(|v| v[k]).sum();
            assert!((s - 1.0).abs() < 1.0e-14, "k={k} sum={s}");
        }
        for (s, &mb) in m_before.iter().enumerate() {
            if mb > 0.0 {
                let ma: f64 = dm.iter().zip(&xa[s]).map(|(m, x)| m * x).sum();
                assert!(
                    (ma - mb).abs() / mb <= 1.0e-12,
                    "species {s} mass drift: before={mb:.6e} after={ma:.6e}"
                );
            }
        }
        assert!(xa[0][2] > 0.0 && xa[1][1] > 0.0);

        let placed = place_ni56_shell(
            &dm,
            0.0,
            &mut xa,
            (2, 3, 0),
            (1.0e32, 3.0e32),
            1.0e30,
        );
        assert!(((placed - 1.0e30) / 1.0e30).abs() < 1.0e-12);

        let target = 1.0e28;
        let rescaled = rescale_ni56_profile(&dm, &mut xa, (2, 3, 0), target);
        assert!(((rescaled - target) / target).abs() < 1.0e-12);
        for k in 0..4 {
            let s: f64 = xa.iter().map(|v| v[k]).sum();
            assert!((s - 1.0).abs() < 1.0e-14, "rescaled k={k} sum={s}");
        }
    }

    fn find_ccsn_iip_mesa_dir() -> Option<PathBuf> {
        let mut cands = Vec::new();
        if let Some(d) = std::env::var_os("SPYRES_MESA_HISTORIES_DIR") {
            cands.push(PathBuf::from(d).join("runs/star/ccsn_IIp"));
        }
        if let Some(home) = std::env::var_os("HOME") {
            cands.push(
                PathBuf::from(home)
                    .join(".cache/spyres/mesa_histories/runs/star/ccsn_IIp"),
            );
        }
        if let Some(md) = std::env::var_os("MESA_DIR") {
            cands.push(PathBuf::from(md).join("star/test_suite/ccsn_IIp"));
        }
        cands.into_iter().find(|p| {
            p.join("shock_part4.mod").exists()
                && p.join("shock_part5.mod").exists()
        })
    }

    #[test]
    fn shock5_boxcar_smooth_matches_mesa_shock_part4_and_conserves_mass() {
        let require =
            !std::env::var("SPYRES_REQUIRE_ZERO_SKIPS").is_ok_and(|v| v == "0");
        let Some(dir) = find_ccsn_iip_mesa_dir() else {
            if require {
                panic!(
                    "ccsn_IIp shock_part4/5.mod not found; set \
                     SPYRES_MESA_HISTORIES_DIR or SPYRES_REQUIRE_ZERO_SKIPS=0"
                );
            }
            eprintln!("SKIPPED: ccsn_IIp shock_part4/5.mod not found");
            return;
        };
        let ov = StartOverrides::default();
        let net4 = read_mod_net_name(&dir.join("shock_part4.mod"))
            .expect("net name part4");
        let sp4 = Species::of_net_name(&net4).expect("species part4");
        let m4 = load_mod_file(&dir.join("shock_part4.mod"), &sp4, &ov)
            .expect("load shock_part4.mod");
        let net5 = read_mod_net_name(&dir.join("shock_part5.mod"))
            .expect("net name part5");
        let sp5 = Species::of_net_name(&net5).expect("species part5");
        let m5 = load_mod_file(&dir.join("shock_part5.mod"), &sp5, &ov)
            .expect("load shock_part5.mod");

        let nz = m4.state.n_zones();
        let ns = sp4.n();
        let mut xa: Vec<Vec<f64>> = (0..ns)
            .map(|s| (0..nz).map(|k| m4.state.x.get(s, k)).collect())
            .collect();
        let masses_before: Vec<f64> = (0..ns)
            .map(|s| {
                m4.state
                    .dm
                    .iter()
                    .enumerate()
                    .map(|(k, m)| m * xa[s][k])
                    .sum()
            })
            .collect();
        let he_core_msun = CcsnIipHooks::he_core_mass_msun(
            &m4.state.dm,
            m4.state.inner.m,
            &xa,
            sp4.h1,
            sp4.he4,
        );
        boxcar_smooth_xa(
            &m4.state.dm,
            m4.state.inner.m,
            &mut xa,
            (m4.state.inner.m, (90.0 + he_core_msun) * M_SUN),
            0.8 * M_SUN,
            3,
        );
        for (s, &mb) in masses_before.iter().enumerate() {
            if mb > 1.0e-10 * M_SUN {
                let ma: f64 = m4
                    .state
                    .dm
                    .iter()
                    .enumerate()
                    .map(|(k, m)| m * xa[s][k])
                    .sum();
                assert!(
                    (ma - mb).abs() / mb <= 1.0e-12,
                    "species {s} mass drift {:.3e}",
                    (ma - mb).abs() / mb
                );
            }
        }
        let enc_mass = |dm: &[f64], m_in: f64| -> Vec<f64> {
            let mut m = vec![0.0; dm.len()];
            let mut acc = m_in;
            for k in (0..dm.len()).rev() {
                acc += dm[k];
                m[k] = acc / M_SUN;
            }
            m
        };
        let m4_arr = enc_mass(&m4.state.dm, m4.state.inner.m);
        let m5_arr = enc_mass(&m5.state.dm, m5.state.inner.m);
        let targets = [1.7_f64, 2.0, 2.5, 3.0, 4.0, 5.0, 6.0];
        for &tgt in &targets {
            let k4 = (0..nz)
                .min_by(|&a, &b| {
                    (m4_arr[a] - tgt).abs().total_cmp(&(m4_arr[b] - tgt).abs())
                })
                .unwrap();
            let k5 = (0..m5.state.n_zones())
                .min_by(|&a, &b| {
                    (m5_arr[a] - tgt).abs().total_cmp(&(m5_arr[b] - tgt).abs())
                })
                .unwrap();
            let got_h1 = xa[sp4.h1][k4];
            let mesa_h1 = m5.state.x.get(sp5.h1, k5);
            let got_he4 = xa[sp4.he4][k4];
            let mesa_he4 = m5.state.x.get(sp5.he4, k5);
            assert!(
                (got_h1 - mesa_h1).abs() <= 0.003,
                "m={tgt}: h1 got={got_h1:.4} mesa_part5={mesa_h1:.4}"
            );
            assert!(
                (got_he4 - mesa_he4).abs() <= 0.003,
                "m={tgt}: he4 got={got_he4:.4} mesa_part5={mesa_he4:.4}"
            );
        }
    }

    struct MapVals<'a>(&'a [(&'a str, &'a str)]);
    impl CaseValues for MapVals<'_> {
        fn value(&self, name: &str) -> Option<String> {
            self.0
                .iter()
                .find(|(k, _)| *k == name)
                .map(|(_, v)| (*v).to_owned())
        }
    }

    fn make_rti_state(
        sp: &Species,
        h1_profile: &[f64],
        m_inner_msun: f64,
        with_alpha_field: bool,
    ) -> State {
        use spyres_next_engine::state::{
            InnerBoundary, RemapPolicy, SpeciesMajor, ZoneField,
        };

        let nz = h1_profile.len();
        let dm = vec![M_SUN; nz];
        let mut x = SpeciesMajor::zeros(sp.names().len(), nz);
        for (k, &h1) in h1_profile.iter().enumerate() {
            x.set(sp.h1, k, h1);
            x.set(sp.he4, k, (1.0 - h1).max(0.0));
        }
        let fields = if with_alpha_field {
            vec![ZoneField {
                name: ALPHA_FIELD,
                owner: "star-rti",
                policy: RemapPolicy::Conserved,
                values: vec![0.1; nz],
            }]
        } else {
            Vec::new()
        };
        State {
            dm,
            ln_rho: vec![0.0; nz],
            ln_t: vec![16.0; nz],
            ln_r: vec![24.0; nz],
            lum: vec![1.0e38; nz],
            x,
            inner: InnerBoundary {
                m: m_inner_msun * M_SUN,
                r: 1.0e10,
                l: 0.0,
            },
            fields,
            ..State::default()
        }
    }

    fn ending_val(ending: &Ending, key: &str) -> f64 {
        ending
            .values
            .iter()
            .find(|(k, _)| *k == key)
            .unwrap_or_else(|| panic!("missing ending value {key}"))
            .1
    }

    #[test]
    fn check_rti_passes_and_fails_on_shock_part4() {
        use spyres_next_star::report::{Report, ReportControls};

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        // Startup enclosed masses (inner=1.34 Msun, 5 cells of 1 Msun):
        // k=0: 6.34, k=1: 5.34, k=2: 4.34, k=3: 3.34 (first h1 < 0.1), k=4: 2.34.
        // End states use inner=1.50 Msun -> m_g = [6.50, 5.50, 4.50, 3.50, 2.50],
        // placing max_mass_h = 3.34 strictly inside cell k=3 (3.50 >= 3.34 >= 2.50).
        let s_start =
            make_rti_state(&sp, &[0.65, 0.65, 0.50, 0.05, 0.00], 1.34, true);

        let run_case = |vals: &[(&str, &str)],
                        s_init: &State,
                        s_end: &State|
         -> Ending {
            let mut hook = CcsnIipHooks::from_values(&MapVals(vals)).unwrap();
            let r_i = Report::new(s_init, &sp, &[], ReportControls::default());
            hook.startup(&StartView {
                state: s_init,
                species: &sp,
                report: &r_i,
            })
            .unwrap();
            let r_e = Report::new(s_end, &sp, &[], ReportControls::default());
            hook.after_evolve(&EndView {
                state: s_end,
                species: &sp,
                report: &r_e,
                stop: "case hook: shock has reached target location",
                brunt_n2_comp: None,
                end_diags: None,
            })
            .unwrap()
            .expect("ending")
        };

        let p7_vals = [
            ("x_integer_ctrl(1)", "4"),
            ("change_initial_rti_flag", ".true."),
            ("new_rti_flag", ".true."),
        ];
        // (a) Active & passing: RTI raises h1 at k=3 (3.34 Msun) to 0.33 >= 0.20.
        let s_pass =
            make_rti_state(&sp, &[0.65, 0.60, 0.48, 0.33, 0.10], 1.50, true);
        let pass = run_case(&p7_vals, &s_start, &s_pass);
        assert_eq!(pass.verdict, CheckVerdict::Passed);
        assert!((ending_val(&pass, "max_mass_h_msun") - 3.34).abs() < 1.0e-12);
        assert!((ending_val(&pass, "h1_mass") - 0.33).abs() < 1.0e-12);
        assert!(pass.lines[0].contains("PASS"));

        // Also active when rti_flag is inherited from state's alpha_RTI field.
        let pass_field =
            run_case(&[("x_integer_ctrl(1)", "4")], &s_start, &s_pass);
        assert_eq!(pass_field.verdict, CheckVerdict::Passed);
        assert!((ending_val(&pass_field, "h1_mass") - 0.33).abs() < 1.0e-12);

        // (b1) Active & failing: k=3 has h1 = 0.15 < 0.20.
        let s_low =
            make_rti_state(&sp, &[0.65, 0.60, 0.48, 0.15, 0.05], 1.50, true);
        let fail_low = run_case(&p7_vals, &s_start, &s_low);
        assert_eq!(fail_low.verdict, CheckVerdict::Failed);
        assert!((ending_val(&fail_low, "h1_mass") - 0.15).abs() < 1.0e-12);
        assert!(fail_low.lines.iter().any(|l| l.contains("h1_limit")));
        assert!(fail_low.lines.iter().any(|l| l.contains("max_mass_h")));
        assert!(fail_low.lines.iter().any(|l| l.contains("h1_mass")));
        assert!(fail_low
            .lines
            .iter()
            .any(|l| l.contains("Error: RTI mixing did not seem to work")));

        // (b2) Active & failing: k=3 has negative h1 = -0.05 (< 0).
        let s_neg =
            make_rti_state(&sp, &[0.65, 0.60, 0.48, -0.05, 0.05], 1.50, true);
        let fail_neg = run_case(&p7_vals, &s_start, &s_neg);
        assert_eq!(fail_neg.verdict, CheckVerdict::Failed);
        assert!((ending_val(&fail_neg, "h1_mass") - (-0.05)).abs() < 1.0e-12);
        assert!(fail_neg.lines[0].contains("Error: Could not find h1 limit"));

        // (b3) Active & failing: max_mass_h not found at end (star mass < 3.34).
        let s_short = make_rti_state(&sp, &[0.50, 0.50], 0.5, true);
        let fail_oob = run_case(&p7_vals, &s_start, &s_short);
        assert_eq!(fail_oob.verdict, CheckVerdict::Failed);
        assert!((ending_val(&fail_oob, "h1_mass") - (-1.0)).abs() < 1.0e-12);
        assert!(fail_oob.lines[0].contains("Error: Could not find h1 limit"));

        // (b4) Active & failing: startup never found h1 < 0.1.
        let s_no_core =
            make_rti_state(&sp, &[0.70, 0.70, 0.70, 0.70, 0.70], 1.34, true);
        let fail_start = run_case(&p7_vals, &s_no_core, &s_pass);
        assert_eq!(fail_start.verdict, CheckVerdict::Failed);
        assert!(fail_start.lines[0].contains("Error: Could not find h1 limit"));
    }

    #[test]
    fn check_rti_inactive_when_rti_off_or_other_part_via_hooks_for() {
        use spyres_next_star::report::{Report, ReportControls};

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let s_start =
            make_rti_state(&sp, &[0.65, 0.65, 0.50, 0.05, 0.00], 1.34, false);
        // End states shifted to inner=1.50 Msun so k=3 brackets max_mass_h=3.34;
        // k=3 has h1=0.05 < 0.20 so any accidental activation would fail.
        let s_low_no_rti =
            make_rti_state(&sp, &[0.65, 0.60, 0.48, 0.05, 0.00], 1.50, false);
        let s_low_with_rti =
            make_rti_state(&sp, &[0.65, 0.60, 0.48, 0.05, 0.00], 1.50, true);

        let eval = |vals: &[(&str, &str)], s_end: &State| -> Ending {
            let mut hook = crate::hooks_for("ccsn_IIp", &MapVals(vals))
                .unwrap()
                .expect("ccsn_IIp registered");
            let r_s =
                Report::new(&s_start, &sp, &[], ReportControls::default());
            hook.startup(&StartView {
                state: &s_start,
                species: &sp,
                report: &r_s,
            })
            .unwrap();
            let r_e = Report::new(s_end, &sp, &[], ReportControls::default());
            hook.after_evolve(&EndView {
                state: s_end,
                species: &sp,
                report: &r_e,
                stop: "case hook: shock has reached target location",
                brunt_n2_comp: None,
                end_diags: None,
            })
            .unwrap()
            .expect("ending")
        };

        // `p7` with `new_rti_flag = .false.` -> inactive (`CheckVerdict::None`).
        assert_eq!(
            eval(
                &[
                    ("x_integer_ctrl(1)", "4"),
                    ("change_initial_rti_flag", ".true."),
                    ("new_rti_flag", ".false."),
                ],
                &s_low_with_rti,
            )
            .verdict,
            CheckVerdict::None
        );
        // `p7` without star_job RTI flag and without alpha_RTI field -> inactive.
        assert_eq!(
            eval(&[("x_integer_ctrl(1)", "4")], &s_low_no_rti).verdict,
            CheckVerdict::None
        );
        // `p8` (`inlist_shock_part5`, `x_integer_ctrl(1) = 5`) -> inactive.
        assert_eq!(
            eval(
                &[
                    ("x_integer_ctrl(1)", "5"),
                    ("change_initial_rti_flag", ".true."),
                    ("new_rti_flag", ".true."),
                ],
                &s_low_with_rti,
            )
            .verdict,
            CheckVerdict::None
        );
        // `p6` (`inlist_shock_part3`, `x_integer_ctrl(1) = 3`) -> inactive.
        assert_eq!(
            eval(
                &[
                    ("x_integer_ctrl(1)", "3"),
                    ("change_initial_rti_flag", ".true."),
                    ("new_rti_flag", ".true."),
                ],
                &s_low_with_rti,
            )
            .verdict,
            CheckVerdict::None
        );
        // `p7` active via `hooks_for` -> fails on k=3 h1=0.05, passes on 0.33.
        let p7_vals = [
            ("x_integer_ctrl(1)", "4"),
            ("change_initial_rti_flag", ".true."),
            ("new_rti_flag", ".true."),
        ];
        let fail = eval(&p7_vals, &s_low_with_rti);
        assert_eq!(fail.verdict, CheckVerdict::Failed);
        assert!((ending_val(&fail, "h1_mass") - 0.05).abs() < 1.0e-12);
        let s_pass =
            make_rti_state(&sp, &[0.65, 0.60, 0.48, 0.33, 0.10], 1.50, true);
        let pass = eval(&p7_vals, &s_pass);
        assert_eq!(pass.verdict, CheckVerdict::Passed);
        assert!((ending_val(&pass, "h1_mass") - 0.33).abs() < 1.0e-12);
    }
}
