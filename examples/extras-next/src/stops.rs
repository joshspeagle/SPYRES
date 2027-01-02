// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases whose extras stop the run (`#2225`, hooks slices 1 and 2).

use spyres_next_star::hooks::{
    CheckVerdict, ControlDecl, ControlUse, Declaration, EndView, Ending,
    FinishView, HookTerminationCode, StarHooks, StepAction,
};

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::{L_SUN, M_SUN, R_SUN, YEAR};
use spyres_next_star::physics::face_masses;

use crate::CaseValues;

/// `hse_riemann`'s `extras_finish_step` and `extras_after_evolve`
/// (`src/run_star_extras.f90:78-89, 197-215`): stop once a supersonic face
/// lies outside `x_ctrl(9)` Rsun (when `x_ctrl(9) > 0`), and at the end of
/// the `1e5 s` HSE-hold part (`max_age_in_seconds >= 0.99e5` and
/// `x_ctrl(9) <= 0`) check `max_abs_v_div_cs <= 0.1` and `time >= 0.99e5 s`.
#[derive(Debug, Clone, Copy)]
pub struct ShockStop {
    /// `x_ctrl(9)`, the target radius (Rsun).
    pub r_target: f64,
    /// `&controls` `max_age_in_seconds` (`<= 0` when unset; `inlist_finish`
    /// sets `1d5`).
    pub max_age_in_seconds: f64,
}

impl ShockStop {
    /// Whether this part runs `hse_riemann`'s `1e5 s` static HSE-hold test
    /// (`inlist_finish:49` sets `max_age_in_seconds = 1d5` with
    /// `x_ctrl(9) <= 0`).
    #[must_use]
    pub fn hse_hold_active(&self) -> bool {
        self.r_target <= 0.0
            && self.max_age_in_seconds.is_finite()
            && self.max_age_in_seconds >= 0.99e5
    }
}

const HSE_RIEMANN: Declaration = Declaration {
    extras_sha256:
        "1f84430d519b51f152e66b0b42335adce984b0ef22005925b8262c5cd316dc22",
    controls: &[
        ControlDecl {
            name: "x_logical_ctrl(1)",
            usage: ControlUse::Unread,
            reads: "",
        },
        ControlDecl {
            name: "x_ctrl(9)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:207, 209",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

impl StarHooks for ShockStop {
    fn declaration(&self) -> &Declaration {
        &HSE_RIEMANN
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.r_target <= 0.0 {
            return Ok(StepAction::Continue);
        }
        let Some(vel) = view.state.u.as_ref().or(view.state.vel.as_ref())
        else {
            return Err(format!(
                "x_ctrl(9) = {}: supersonic-shock stop requires velocity \
                 state (src/run_star_extras.f90:208-214)",
                self.r_target
            ));
        };
        let eos = &view.derived.eos;
        for (k, &v_k) in vel.iter().enumerate() {
            let cs2 = eos.gamma1.val[k]
                * Exact::exp(eos.ln_p.val[k] - view.state.ln_rho[k]);
            if cs2 <= 0.0 || !cs2.is_finite() {
                continue;
            }
            let r_k = Exact::exp(view.state.ln_r[k]);
            if v_k > cs2.sqrt() && r_k > self.r_target * R_SUN {
                return Ok(StepAction::Terminate(format!(
                    "shock has reached target location {:.6}",
                    r_k / R_SUN
                )));
            }
        }
        Ok(StepAction::Continue)
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let Some(max_abs_v) = view.end_diags.and_then(|d| d.max_abs_v_div_cs)
        else {
            return Ok(Some(Ending {
                values: vec![("age_s", view.state.age)],
                lines: vec![
                    "max_abs_v_div_cs unavailable at end of run".to_owned()
                ],
                verdict: CheckVerdict::None,
            }));
        };
        let (raw_verdict, msg) = if !max_abs_v.is_finite() || max_abs_v > 0.1 {
            (
                CheckVerdict::Failed,
                format!("max_abs_v_div_cs is too large {max_abs_v:.6e}"),
            )
        } else if view.state.age < 0.99e5 {
            (
                CheckVerdict::Failed,
                format!(
                    "stop time should be 1d5 seconds {:.6e}",
                    view.state.age
                ),
            )
        } else {
            (
                CheckVerdict::Passed,
                format!("max_abs_v_div_cs is small enough {max_abs_v:.6e}"),
            )
        };
        let (verdict, lines) = if self.hse_hold_active() {
            (raw_verdict, vec![msg])
        } else {
            (
                CheckVerdict::None,
                vec![
                    msg,
                    "hse_riemann: max_age_in_seconds < 0.99e5 or \
                     x_ctrl(9) > 0; 1e5 s HSE hold check not judged"
                        .to_owned(),
                ],
            )
        };
        Ok(Some(Ending {
            values: vec![
                ("max_abs_v_div_cs", max_abs_v),
                ("age_s", view.state.age),
            ],
            lines,
            verdict,
        }))
    }
}

/// `wd_aic`'s `extras_check_model` (`src/run_star_extras.f90:104-176`):
/// in the test part (`x_integer_ctrl(1) > 0`, `:132`), stop on the central
/// A=24 and A=20 abundances, the central temperature, and the central
/// density, with the case's own `center_avg_x` (`:38-57`, MESA's
/// `star_utils` routine without its absent-species test) and MESA's
/// `log_center_density` and `log_center_temperature`.
#[derive(Debug, Clone, Copy)]
pub struct WdAic {
    /// `x_integer_ctrl(1)`, the part number.
    pub part: i64,
    /// Structured verdict recorded when `check_model` triggers a `PASS`/`FAIL`
    /// stop (`src/run_star_extras.f90:149-170`).
    pub verdict: Option<(CheckVerdict, &'static str)>,
}

const WD_AIC: Declaration = Declaration {
    extras_sha256:
        "46fe5aaf459a2b1599e28861a1473432d150ff6b7eef5586eae9ac85ee435fdf",
    controls: &[ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("check_model"),
        reads: "src/run_star_extras.f90:132",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "profile column zbar_div_abar (src/run_star_extras.f90:202-230)",
        "termination codes t_xtra1-4 (src/run_star_extras.f90:149-170); the \
         run record carries the same text as its stop",
    ],
};

/// The central quantities `wd_aic` tests.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct WdAicCentre {
    /// Central mean `X(mg24)`.
    pub mg24: f64,
    /// Central mean `X(na24)`.
    pub na24: f64,
    /// Central mean `X(ne20)`.
    pub ne20: f64,
    /// `log_center_density` (`log10` g cm^-3).
    pub log_rho_c: f64,
    /// `log_center_temperature` (`log10` K).
    pub log_t_c: f64,
}

/// `wd_aic`'s test (`src/run_star_extras.f90:146-172`), in upstream's
/// order: `Some(text)` is the termination text.
#[must_use]
pub fn wd_aic_test(c: &WdAicCentre) -> Option<&'static str> {
    // test parameters (:116-120)
    let (x24_limit, x20_limit) = (0.01, 0.02);
    let (log_rho_mg, log_rho_upper, log_t_limit) = (9.7, 10.0, 8.8);
    if c.log_rho_c >= log_rho_mg && (c.mg24 + c.na24) > x24_limit {
        return Some(
            "FAIL: A=24 electron captures should have occurred by now",
        );
    }
    if c.log_t_c > log_t_limit {
        return Some(if (0.45 - c.ne20) < x20_limit {
            "FAIL: A=20 electron captures should have occurred by now"
        } else {
            "PASS: A=20 electron captures have started a thermal runaway in \
             the core"
        });
    }
    if c.log_rho_c >= log_rho_upper {
        return Some("FAIL: electron captures should have occurred by now");
    }
    None
}

impl WdAic {
    /// Creates a new `wd_aic` hook for `part`.
    #[must_use]
    pub const fn new(part: i64) -> Self {
        Self {
            part,
            verdict: None,
        }
    }

    /// The central quantities of the step `view`.
    ///
    /// # Errors
    /// When the net lacks mg24, na24 or ne20: upstream's own
    /// `center_avg_x` would read `xa(0, k)`, which is not defined.
    pub fn centre(view: &FinishView<'_>) -> Result<WdAicCentre, String> {
        let r = view.report;
        let x = |name: &str| {
            view.species
                .index(name)
                .map(|j| r.center_avg_x(Some(j)))
                .ok_or_else(|| format!("wd_aic: {name} is not in the net"))
        };
        Ok(WdAicCentre {
            mg24: x("mg24")?,
            na24: x("na24")?,
            ne20: x("ne20")?,
            log_rho_c: r.log_center_density(),
            log_t_c: r.log_center_temperature(),
        })
    }
}

impl StarHooks for WdAic {
    fn declaration(&self) -> &Declaration {
        &WD_AIC
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        if self.part <= 0 {
            return Ok(StepAction::Continue);
        }
        Ok(wd_aic_test(&Self::centre(view)?).map_or(
            StepAction::Continue,
            |t| {
                let v = if t.starts_with("PASS:") {
                    CheckVerdict::Passed
                } else {
                    CheckVerdict::Failed
                };
                self.verdict = Some((v, t));
                StepAction::Terminate(t.into())
            },
        ))
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.part <= 0 {
            return Ok(None);
        }
        let values = vec![
            ("log_center_density", view.report.log_center_density()),
            (
                "log_center_temperature",
                view.report.log_center_temperature(),
            ),
        ];
        if let Some((verdict, msg)) = self.verdict {
            return Ok(Some(Ending {
                values,
                lines: vec![msg.to_owned()],
                verdict,
            }));
        }
        if view.stop.starts_with("max_steps") {
            return Ok(Some(Ending {
                values,
                lines: vec![format!(
                    "wd_aic: end check not reached ({})",
                    view.stop
                )],
                verdict: CheckVerdict::None,
            }));
        }
        Ok(Some(Ending {
            values,
            lines: vec![format!(
                "wd_aic: no PASS/FAIL stop triggered before {}",
                view.stop
            )],
            verdict: CheckVerdict::Failed,
        }))
    }
}

/// `5M_cepheid_blue_loop`'s `extras_check_model`
/// (`src/run_star_extras.f90:89-152`): the run stops when the star
/// re-enters the instability strip on its third crossing, judged against
/// straight edges in the HR diagram set by `x_ctrl(2:9)`; the two crossing
/// flags persist between steps (`:31`, set at `:115-123`).
///
/// Upstream sets the flags on every converged try, before the timestep
/// limits judge it; here they are set on accepted steps
/// ([`StarHooks::check_model`]). `log_T` is the engine's surface
/// `Teff` (the history row's `log_teff`), not MESA's photosphere `Teff`.
#[derive(Debug, Clone, Copy)]
pub struct CepheidBlueLoop {
    /// `x_ctrl(2:9)`: `logT1, logL1, logT2, logL2` (blue edge),
    /// `logT3, logL3, logT4, logL4` (red edge).
    pub edges: [f64; 8],
    /// `have_crossed_red_edge`.
    pub crossed_red: bool,
    /// `have_crossed_blue_edge`.
    pub crossed_blue: bool,
}

const CEPHEID: Declaration = Declaration {
    extras_sha256:
        "2f8565ac6655066bada9dc57fe9ac828f54adb0e53f0db100a770f5b3a683e3c",
    controls: &[
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:101",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:102",
        },
        ControlDecl {
            name: "x_ctrl(4)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:103",
        },
        ControlDecl {
            name: "x_ctrl(5)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:104",
        },
        ControlDecl {
            name: "x_ctrl(6)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:105",
        },
        ControlDecl {
            name: "x_ctrl(7)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:106",
        },
        ControlDecl {
            name: "x_ctrl(8)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:107",
        },
        ControlDecl {
            name: "x_ctrl(9)",
            usage: ControlUse::Hook("check_model"),
            reads: "src/run_star_extras.f90:108",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "the crossing flags in the photo's extra_iwork, for a restart \
         (src/run_star_extras.f90:66-72, 214, 226-318)",
        "crossing messages (src/run_star_extras.f90:116, 121, 126)",
    ],
};

impl CepheidBlueLoop {
    /// The test at (`log_T`, `log_L`) (`src/run_star_extras.f90:110-150`):
    /// updates the flags; true stops the run.
    pub fn test(&mut self, log_t: f64, log_l: f64) -> bool {
        let [t1, l1, t2, l2, t3, l3, t4, l4] = self.edges;
        let red = if l3 - l4 > 0.0 {
            t4 + (log_l - l4) * (t3 - t4) / (l3 - l4)
        } else {
            -1e99
        };
        let blue = if (l1 - l2).abs() > 1e-10 {
            t2 + (log_l - l2) * (t1 - t2) / (l1 - l2)
        } else {
            1e-99
        };
        if log_t > red && !self.crossed_red {
            self.crossed_red = true;
        }
        if log_t > blue && !self.crossed_blue {
            self.crossed_blue = true;
        }
        log_t < blue && self.crossed_blue
    }
}

impl StarHooks for CepheidBlueLoop {
    fn declaration(&self) -> &Declaration {
        &CEPHEID
    }

    fn termination_code(&self) -> HookTerminationCode {
        // `src/run_star_extras.f90:126-127` leaves `s% termination_code == 0`,
        // so `run_star_support.f90:831` accepts `required_termination_code_string`.
        HookTerminationCode::Unset
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        let log_l = <Exact as MathPolicy>::log10(view.report.l_surf());
        Ok(if self.test(view.row.log_teff, log_l) {
            // Upstream leaves the termination code unset (:126-127).
            StepAction::Terminate(
                "crossed blue edge to start 3rd crossing".into(),
            )
        } else {
            StepAction::Continue
        })
    }
}

/// `cburn_inward`'s `extras_finish_step` (`src/run_star_extras.f90:181-226`):
/// in part 2 (`x_integer_ctrl(1) == 2`, `:194`), find the innermost
/// ignited cell (`has_ignited`, `:229-255`), keep the first one found as
/// the ignition point, and stop once the flame has moved inside half the
/// ignition mass (`:217-221`).
#[derive(Debug, Clone, Copy)]
pub struct CburnInward {
    /// `x_integer_ctrl(1)`, the part number.
    pub part: i64,
    /// `ign_mass` (g; -1 before ignition, `:72`).
    pub ign_mass: f64,
    /// `ign_density` (g cm^-3).
    pub ign_density: f64,
    /// `ign_co_core_mass` (Msun).
    pub ign_co_core_mass: f64,
    /// `flame_mass` (g).
    pub flame_mass: f64,
    /// Age (`yr`) at first carbon ignition (`-1.0` before ignition).
    pub ign_age_yr: f64,
    /// Age (`yr`) when flame reached `< 0.5 * ign_mass` (`-1.0` before stop).
    pub half_age_yr: f64,
}

/// Domain-safe base-10 log matching `math_lib_crmath.f90:146-161`
/// (`log10(max(1e-99, x))`, `-99.0` for non-finite inputs).
fn safe_log10(x: f64) -> f64 {
    if !x.is_finite() {
        return -99.0;
    }
    <Exact as MathPolicy>::log10(x.max(1.0e-99))
}

const CBURN_INWARD: Declaration = Declaration {
    extras_sha256:
        "f6e6a02db96374ca6c723f84c48240b7a6d374a2ab95f913399863d81e64f664",
    controls: &[ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook(
            "finish_step, extra_history_columns, after_evolve",
        ),
        reads: "src/run_star_extras.f90:90, 194, 266, 282",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &["the ignition record in the photo, for a restart \
         (src/run_star_extras.f90:257-287)"],
};

impl CburnInward {
    /// A tracker for part `part`, before ignition (`:72-75`).
    #[must_use]
    pub const fn new(part: i64) -> Self {
        Self {
            part,
            ign_mass: -1.0,
            ign_density: -1.0,
            ign_co_core_mass: -1.0,
            flame_mass: -1.0,
            ign_age_yr: -1.0,
            half_age_yr: -1.0,
        }
    }

    /// The flame step at cell masses `m` (g, outer faces, surface first),
    /// densities `rho` and the ignition test `ignited(k)` (0-based):
    /// updates the record; true stops the run (`:196-222`).
    ///
    /// # Errors
    /// As `ignited`.
    pub fn step(
        &mut self,
        m: &[f64],
        rho: &[f64],
        co_core_mass: f64,
        mut ignited: impl FnMut(usize) -> Result<bool, String>,
    ) -> Result<bool, String> {
        let mut flame = None;
        for k in (0..m.len()).rev() {
            if ignited(k)? {
                flame = Some(k);
                break;
            }
        }
        let Some(k) = flame else { return Ok(false) };
        if self.ign_mass < 0.0 {
            self.ign_mass = m[k];
            self.ign_density = rho[k];
            self.ign_co_core_mass = co_core_mass;
        }
        self.flame_mass = m[k];
        Ok(self.ign_mass > 0.0 && m[k] < 0.5 * self.ign_mass)
    }
}

/// `sign(1d0, v)*log10(max(1d0, abs(v)))`, the profile column
/// `net_nuclear_energy` (`star/private/profile_getval.f90:470-473`).
#[must_use]
pub fn signed_log(v: f64) -> f64 {
    let sign = if v.is_sign_negative() { -1.0 } else { 1.0 };
    sign * <Exact as MathPolicy>::log10(v.abs().max(1.0))
}

/// `has_ignited` (`src/run_star_extras.f90:229-255`) at cell `k`
/// (0-based) of mass `m_k` (g), net nuclear energy `eps_nuc - non_nuc_neu`
/// (erg g^-1 s^-1) and mass fractions `x(name)`.
///
/// # Errors
/// When the net lacks one of the four species: upstream would read
/// `xa(0, k)`, which is not defined.
pub fn has_ignited(
    co_core_mass: f64,
    m_k: f64,
    net_energy: f64,
    x: impl Fn(&str) -> Option<f64>,
) -> Result<bool, String> {
    // Upstream's tests as written, so a NaN fails each as it does there.
    let inside = co_core_mass > 0.0 && m_k / M_SUN < co_core_mass;
    if !(inside && signed_log(net_energy) >= 0.0) {
        return Ok(false);
    }
    let get = |n: &str| {
        x(n).ok_or_else(|| format!("cburn_inward: {n} is not in the net"))
    };
    let (ne, na, mg, he) =
        (get("ne20")?, get("na23")?, get("mg24")?, get("he4")?);
    Ok(ne > na && na > mg && he < 1e-8)
}

impl StarHooks for CburnInward {
    fn declaration(&self) -> &Declaration {
        &CBURN_INWARD
    }

    fn termination_code(&self) -> HookTerminationCode {
        // `src/run_star_extras.f90:220` sets `t_extras_finish_step`.
        HookTerminationCode::Fixed("extras_finish_step")
    }

    fn finish_step(
        &mut self,
        view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.part != 2 {
            return Ok(StepAction::Continue);
        }
        let s = view.state;
        let co = view.report.co_core_mass().map_err(|e| e.to_string())?;
        let m: Vec<f64> =
            face_masses(&s.dm).iter().map(|v| v + s.inner.m).collect();
        let rho: Vec<f64> = s
            .ln_rho
            .iter()
            .map(|v| <Exact as MathPolicy>::exp(*v))
            .collect();
        let eps_nuc = &view.net.eps_nuc.val;
        let neu = &view.derived.neu.eps_neu.val;
        let sp = view.species;
        let was_unignited = self.ign_mass < 0.0;
        let stop = self.step(&m, &rho, co, |k| {
            has_ignited(co, m[k], eps_nuc[k] - neu[k], |n| {
                sp.index(n).map(|j| s.x.get(j, k))
            })
        })?;
        let age_yr = s.age / YEAR;
        if was_unignited && self.ign_mass >= 0.0 {
            self.ign_age_yr = age_yr;
        }
        if stop && self.half_age_yr < 0.0 {
            self.half_age_yr = age_yr;
        }
        Ok(if stop {
            StepAction::Terminate("flame reached half way".into())
        } else {
            StepAction::Continue
        })
    }

    fn extra_history_columns(&self) -> Vec<(&'static str, f64)> {
        if self.part != 2 {
            return Vec::new();
        }
        vec![
            ("ign_mass", self.ign_mass / M_SUN),
            ("log(ign_den)", safe_log10(self.ign_density)),
            ("ign_co_core_mass", self.ign_co_core_mass),
            ("flame_mass", self.flame_mass / M_SUN),
        ]
    }

    fn after_evolve(
        &mut self,
        _view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        if self.part != 2 {
            return Ok(None);
        }
        let mut values = vec![
            ("ign_mass", self.ign_mass / M_SUN),
            ("ign_log_density", safe_log10(self.ign_density)),
            ("ign_co_core_mass", self.ign_co_core_mass),
            ("flame_mass", self.flame_mass / M_SUN),
        ];
        if self.ign_age_yr >= 0.0 && self.half_age_yr >= self.ign_age_yr {
            values.push((
                "ign_to_half_flame_yr",
                self.half_age_yr - self.ign_age_yr,
            ));
        }
        Ok(Some(Ending {
            values,
            lines: Vec::new(),
            verdict: CheckVerdict::None,
        }))
    }
}

/// `make_o_ne_wd`'s `extras_finish_step` (`src/run_star_extras.f90:160-180`):
/// in part 2 (`x_integer_ctrl(1) == 2`, `:169`) the run stops once
/// `L/Lsun`, `Teff` and `log10(power_he_burn)` pass `x_ctrl(1:3)`
/// (`:170-179`). No inlist of the case sets any `x_*ctrl` entry, so
/// `x_integer_ctrl(1)` holds MESA's default 0
/// (`star/defaults/controls.defaults:11922`) and the stop never acts; a
/// part 2 is refused at the first step, because the stop is not ported.
#[derive(Debug, Clone, Copy)]
pub struct InertPartStop {
    /// `x_integer_ctrl(1)`, the part number.
    pub part: i64,
}

const MAKE_O_NE_WD: Declaration = Declaration {
    extras_sha256:
        "c7111d0a4f485e41a2b50e088182f334884ed86e59d5c0b9cded1b6dc4025cee",
    controls: &[
        ControlDecl {
            name: "x_integer_ctrl(1)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:169",
        },
        ControlDecl {
            name: "x_ctrl(1)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:170, 173",
        },
        ControlDecl {
            name: "x_ctrl(2)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:171, 174",
        },
        ControlDecl {
            name: "x_ctrl(3)",
            usage: ControlUse::Hook("finish_step"),
            reads: "src/run_star_extras.f90:172, 176",
        },
    ],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

impl StarHooks for InertPartStop {
    fn declaration(&self) -> &Declaration {
        &MAKE_O_NE_WD
    }

    fn termination_code(&self) -> HookTerminationCode {
        // `src/run_star_extras.f90:104` leaves `s% termination_code == 0`.
        HookTerminationCode::Unset
    }

    fn finish_step(
        &mut self,
        _view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.part == 2 {
            return Err("x_integer_ctrl(1) = 2: the part-2 stop of \
                 src/run_star_extras.f90:170-179 is not ported"
                .to_owned());
        }
        Ok(StepAction::Continue)
    }
}

/// Parses an integer namelist value as the intake shows it; unset is
/// MESA's default 0.
pub(crate) fn int(values: &dyn CaseValues, name: &str) -> Result<i64, String> {
    match values.value(name) {
        None => Ok(0),
        Some(v) if v == "(default)" || v == "(unset)" => Ok(0),
        Some(v) => v
            .trim()
            .parse::<i64>()
            .map_err(|e| format!("{name} = {v}: {e}")),
    }
}

/// Parses a real namelist value as the intake shows it (`0.0`, `1e0`,
/// `(default)` for an unset entry, which is MESA's 0).
pub(crate) fn real(values: &dyn CaseValues, name: &str) -> Result<f64, String> {
    match values.value(name) {
        None => Ok(0.0),
        Some(v) if v == "(default)" || v == "(unset)" => Ok(0.0),
        Some(v) => v
            .replace(['d', 'D'], "e")
            .parse::<f64>()
            .map_err(|e| format!("{name} = {v}: {e}")),
    }
}

/// Parses a logical namelist value as the intake shows it; unset is
/// MESA's default `.false.`.
pub(crate) fn logical(
    values: &dyn CaseValues,
    name: &str,
) -> Result<bool, String> {
    match values.value(name) {
        None => Ok(false),
        Some(v) if v == "(default)" || v == "(unset)" => Ok(false),
        Some(v) => match v.trim().to_ascii_lowercase().as_str() {
            ".true." | "true" | "t" => Ok(true),
            ".false." | "false" | "f" => Ok(false),
            _ => Err(format!("{name} = {v}: expected logical")),
        },
    }
}

/// First 1-based cell `k` (surface first) with `T(k) > 1e8` K, matching
/// `R_CrB_star`'s loop (`src/run_star_extras.f90:84-86`); returns
/// `ln_t.len() + 1` if no cell exceeds `1e8` K.
#[must_use]
pub fn rcrb_nzhi(ln_t: &[f64]) -> usize {
    ln_t.iter()
        .position(|&lt| <Exact as MathPolicy>::exp(lt) > 1e8)
        .map_or(ln_t.len() + 1, |i| i + 1)
}

/// `R_CrB_star`'s `extras_after_evolve` (`src/run_star_extras.f90:83-93`):
/// when `x_logical_ctrl(1)` is `.true.` (set in `inlist_He_star:30`), writes
/// `inlist_nzhi` setting `set_nzhi` to the first cell with `T > 1e8` K for
/// `inlist_change_abundances:15`. No-op when `.false.` or unset.
#[derive(Debug, Clone)]
pub struct RcrbStar {
    /// `x_logical_ctrl(1)`.
    pub write_nzhi: bool,
    /// Directory receiving `inlist_nzhi`; current directory when `None`.
    pub out_dir: Option<std::path::PathBuf>,
}

const R_CRB_STAR: Declaration = Declaration {
    extras_sha256:
        "8dcce1031bb41e09c783fff79072bad69b808a79bc4ddecc8071fd4ab73baace",
    controls: &[ControlDecl {
        name: "x_logical_ctrl(1)",
        usage: ControlUse::Hook("after_evolve"),
        reads: "src/run_star_extras.f90:83",
    }],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[],
};

impl RcrbStar {
    /// Hook state for `x_logical_ctrl(1) = write_nzhi`.
    #[must_use]
    pub const fn new(write_nzhi: bool) -> Self {
        Self {
            write_nzhi,
            out_dir: None,
        }
    }

    /// Overrides the directory receiving `inlist_nzhi`.
    #[must_use]
    pub fn with_out_dir(mut self, dir: std::path::PathBuf) -> Self {
        self.out_dir = Some(dir);
        self
    }

    /// Writes `inlist_nzhi` when [`Self::write_nzhi`] is true and returns the
    /// 1-based `set_nzhi` index written, or `Ok(None)` when disabled.
    ///
    /// # Errors
    /// When writing `inlist_nzhi` fails.
    pub fn write_inlist_nzhi(
        &self,
        ln_t: &[f64],
    ) -> Result<Option<usize>, String> {
        if !self.write_nzhi {
            return Ok(None);
        }
        let k = rcrb_nzhi(ln_t);
        let path = self.out_dir.as_deref().map_or_else(
            || std::path::PathBuf::from("inlist_nzhi"),
            |d| d.join("inlist_nzhi"),
        );
        let content = format!("&star_job\n  set_nzhi = {k:4}\n/\n");
        std::fs::write(&path, content)
            .map_err(|e| format!("write {}: {e}", path.display()))?;
        Ok(Some(k))
    }
}

impl StarHooks for RcrbStar {
    fn declaration(&self) -> &Declaration {
        &R_CRB_STAR
    }

    fn after_evolve(
        &mut self,
        view: &EndView<'_>,
    ) -> Result<Option<Ending>, String> {
        let Some(k) = self.write_inlist_nzhi(&view.state.ln_t)? else {
            return Ok(None);
        };
        #[allow(clippy::cast_precision_loss)]
        let k_f64 = k as f64;
        Ok(Some(Ending {
            values: vec![("set_nzhi", k_f64)],
            lines: vec![format!("wrote inlist_nzhi with set_nzhi = {k}")],
            verdict: CheckVerdict::None,
        }))
    }
}

/// `wd_nova_burst`'s `extras_check_model` (`src/run_star_extras.f90:
/// 104-128`): count a burst when `L_phot` rises above `L_burst = 1d4` Lsun
/// while waiting for one, and stop once `L_phot` falls below `L_between =
/// 1d3` Lsun after at least one burst (`:34`, `:114-127`). Both parts of
/// the case run the same extras; `extras_startup` starts each with no
/// burst, waiting (`:85-88`).
///
/// `L_phot` is MESA's `max(1d0, L(1))/Lsun` with `tau_factor >= 1`
/// (`star_utils.f90:1150, 1155-1157, 1109-1110`): both parts set
/// `tau_factor = 30` (`inlist_setup:24`, `inlist_wd_nova_burst:27`), so the
/// photosphere is the surface; the hook does not see `tau_factor` and
/// assumes it. Upstream
/// runs the test on every converged try, before the timestep limits judge
/// it; here it runs on accepted steps ([`StarHooks::check_model`]), as for
/// [`CepheidBlueLoop`].
#[derive(Debug, Clone, Copy)]
pub struct NovaBurst {
    /// `num_bursts`.
    pub num_bursts: u32,
    /// `waiting_for_burst`.
    pub waiting_for_burst: bool,
}

/// `L_burst` and `L_between` (Lsun, `src/run_star_extras.f90:34`).
const L_BURST: f64 = 1e4;
const L_BETWEEN: f64 = 1e3;

const WD_NOVA_BURST: Declaration = Declaration {
    extras_sha256:
        "36ca2ae62d43f2e08826a717e50de0e48e03c49534949cdff80e4c68b432cdd7",
    controls: &[],
    redo_or_retry: &[],
    redo: &[],
    other_hooks: &[],
    not_written: &[
        "num_bursts and waiting_for_burst in the photos, for a restart \
         (src/run_star_extras.f90:40-51, 62-63)",
        "the num_bursts and finished-burst messages \
         (src/run_star_extras.f90:117, 122)",
        "profile column zbar_div_abar (src/run_star_extras.f90:154-182)",
    ],
};

impl NovaBurst {
    /// The run's start (`src/run_star_extras.f90:85-88`).
    #[must_use]
    pub const fn new() -> Self {
        Self {
            num_bursts: 0,
            waiting_for_burst: true,
        }
    }

    /// The test at `l_phot` (Lsun) (`src/run_star_extras.f90:114-127`):
    /// updates the count and the flag; true stops the run.
    pub fn test(&mut self, l_phot: f64) -> bool {
        if l_phot > L_BURST {
            if self.waiting_for_burst {
                self.num_bursts += 1;
                self.waiting_for_burst = false;
            }
        } else if l_phot < L_BETWEEN {
            if self.num_bursts >= 1 {
                return true;
            }
            self.waiting_for_burst = true;
        }
        false
    }
}

impl Default for NovaBurst {
    fn default() -> Self {
        Self::new()
    }
}

impl StarHooks for NovaBurst {
    fn declaration(&self) -> &Declaration {
        &WD_NOVA_BURST
    }

    fn termination_code(&self) -> HookTerminationCode {
        // `src/run_star_extras.f90:124` sets `t_extras_check_model`.
        HookTerminationCode::Fixed("extras_check_model")
    }

    fn check_model(
        &mut self,
        view: &FinishView<'_>,
    ) -> Result<StepAction, String> {
        // `get_phot_info` with `tau_factor >= 1` (`star_utils.f90:1150,
        // 1155-1157`): the surface values, `L = max(1d0, L(1))`.
        let l_phot = view.state.lum[0].max(1.0) / L_SUN;
        Ok(if self.test(l_phot) {
            // `t_extras_check_model` (:123).
            StepAction::Terminate("extras_check_model".into())
        } else {
            StepAction::Continue
        })
    }
}

/// The hook sets that run, of case `case`, if it has one here.
pub(crate) fn for_case(
    case: &str,
    values: &dyn CaseValues,
) -> Result<Option<Box<dyn StarHooks>>, String> {
    Ok(match case {
        "hse_riemann" => Some(Box::new(ShockStop {
            r_target: real(values, "x_ctrl(9)")?,
            max_age_in_seconds: real(values, "max_age_in_seconds")?,
        })),
        "5M_cepheid_blue_loop" => {
            let mut edges = [0.0; 8];
            for (i, e) in edges.iter_mut().enumerate() {
                *e = real(values, &format!("x_ctrl({})", i + 2))?;
            }
            Some(Box::new(CepheidBlueLoop {
                edges,
                crossed_red: false,
                crossed_blue: false,
            }))
        }
        "cburn_inward" => Some(Box::new(CburnInward::new(int(
            values,
            "x_integer_ctrl(1)",
        )?))),
        "c13_pocket" => Some(Box::new(
            crate::pulses::C13Pocket::new(int(values, "x_integer_ctrl(1)")?)
                .with_expected([
                    real(values, "x_ctrl(1)")?,
                    real(values, "x_ctrl(2)")?,
                    real(values, "x_ctrl(3)")?,
                    real(values, "x_ctrl(4)")?,
                ]),
        )),
        "12M_pre_ms_to_core_collapse"
        | "20M_pre_ms_to_core_collapse"
        | "zams_to_cc_80"
        | "make_pre_ccsn_13bvn"
        | "split_burn_big_net" => {
            let custom_mdot = if case == "make_pre_ccsn_13bvn" {
                match values.value("x_logical_ctrl(1)") {
                    Some(_) => logical(values, "x_logical_ctrl(1)")?,
                    None => false,
                }
            } else {
                false
            };
            let part = if matches!(
                case,
                "12M_pre_ms_to_core_collapse"
                    | "20M_pre_ms_to_core_collapse"
                    | "zams_to_cc_80"
            ) {
                int(values, "x_integer_ctrl(5)")?
            } else {
                0
            };
            let fe_core_infall_limit =
                match values.value("fe_core_infall_limit") {
                    None => crate::alpha::DEFAULT_FE_CORE_INFALL_LIMIT,
                    Some(v) if v == "(default)" || v == "(unset)" => {
                        crate::alpha::DEFAULT_FE_CORE_INFALL_LIMIT
                    }
                    Some(_) => real(values, "fe_core_infall_limit")?,
                };
            let split_part = (case == "split_burn_big_net")
                .then(|| int(values, "x_integer_ctrl(1)"))
                .transpose()?;
            crate::alpha::HydrogenAlpha::for_case(
                case,
                [
                    real(values, "x_ctrl(21)")?,
                    real(values, "x_ctrl(22)")?,
                    real(values, "x_ctrl(23)")?,
                ],
            )
            .map(|h| {
                let mut h = h
                    .with_custom_mass_change(custom_mdot)
                    .with_fe_core_check(part, fe_core_infall_limit);
                if let Some(sp) = split_part {
                    h = h.with_split_part(sp);
                }
                Box::new(h) as Box<dyn StarHooks>
            })
        }
        "make_o_ne_wd" => Some(Box::new(InertPartStop {
            part: int(values, "x_integer_ctrl(1)")?,
        })),
        "wd_aic" => {
            Some(Box::new(WdAic::new(int(values, "x_integer_ctrl(1)")?)))
        }
        "wd_nova_burst" => Some(Box::new(NovaBurst::new())),
        "R_CrB_star" => Some(Box::new(RcrbStar::new(logical(
            values,
            "x_logical_ctrl(1)",
        )?))),
        _ => None,
    })
}

#[cfg(test)]
mod rcrb_tests {
    use super::{for_case, rcrb_nzhi, RcrbStar};
    use crate::CaseValues;

    struct One(&'static str, &'static str);
    impl CaseValues for One {
        fn value(&self, name: &str) -> Option<String> {
            (name == self.0).then(|| self.1.to_owned())
        }
    }

    #[test]
    fn rcrb_nzhi_matches_fortran_one_based_strict_gt_loop() {
        use spyres_next_num::{Exact, MathPolicy};
        let mut at_or_below = 1e8_f64.ln();
        while Exact::exp(at_or_below) > 1e8 {
            at_or_below = f64::from_bits(at_or_below.to_bits() - 1);
        }
        assert!(Exact::exp(at_or_below) <= 1e8);
        let below = 5e7_f64.ln();
        let above = 2e8_f64.ln();
        assert_eq!(rcrb_nzhi(&[below, at_or_below, above]), 3);
        assert_eq!(rcrb_nzhi(&[above, below]), 1);
        assert_eq!(rcrb_nzhi(&[below, at_or_below]), 3);
    }

    #[test]
    fn wd_aic_after_evolve_reports_pass_fail_and_none() {
        use super::WdAic;
        use spyres_next_engine::state::State;
        use spyres_next_star::hooks::{CheckVerdict, EndView, StarHooks};
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::species::Species;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let s = State {
            dm: vec![1.0],
            ln_r: vec![1.0],
            ln_t: vec![1.0],
            ln_rho: vec![1.0],
            lum: vec![1.0],
            ..State::default()
        };
        let r = Report::new(&s, &sp, &[], ReportControls::default());
        let view = EndView {
            state: &s,
            species: &sp,
            report: &r,
            stop: "max_age",
            brunt_n2_comp: None,
            end_diags: None,
        };

        let mut pass = WdAic::new(2);
        pass.verdict = Some((
            CheckVerdict::Passed,
            "PASS: A=20 electron captures have started a thermal runaway in the core",
        ));
        let ok = pass.after_evolve(&view).unwrap().expect("ending");
        assert_eq!(ok.verdict, CheckVerdict::Passed);

        let mut fail = WdAic::new(2);
        fail.verdict = Some((
            CheckVerdict::Failed,
            "FAIL: A=24 electron captures should have occurred by now",
        ));
        let bad = fail.after_evolve(&view).unwrap().expect("ending");
        assert_eq!(bad.verdict, CheckVerdict::Failed);

        let mut early = WdAic::new(2);
        let early_end = early
            .after_evolve(&EndView {
                stop: "max_steps 10",
                ..view
            })
            .unwrap()
            .expect("ending");
        assert_eq!(early_end.verdict, CheckVerdict::None);

        let mut prep = WdAic::new(0);
        assert!(prep.after_evolve(&view).unwrap().is_none());
    }

    #[test]
    fn rcrb_writes_inlist_nzhi_only_when_enabled() {
        let dir = std::env::temp_dir()
            .join(format!("spyres-rcrb-test-{}", std::process::id()));
        let _ = std::fs::remove_dir_all(&dir);
        std::fs::create_dir_all(&dir).expect("mkdir");
        let ln_t = [5e7_f64.ln(), 2e8_f64.ln(), 5e8_f64.ln()];

        let off = RcrbStar::new(false).with_out_dir(dir.clone());
        assert_eq!(off.write_inlist_nzhi(&ln_t).expect("disabled"), None);
        assert!(!dir.join("inlist_nzhi").exists());

        let on = RcrbStar::new(true).with_out_dir(dir.clone());
        assert_eq!(on.write_inlist_nzhi(&ln_t).expect("enabled"), Some(2));
        let text =
            std::fs::read_to_string(dir.join("inlist_nzhi")).expect("read");
        assert_eq!(text, "&star_job\n  set_nzhi =    2\n/\n");
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn rcrb_for_case_parses_logical_control() {
        assert!(for_case("R_CrB_star", &One("x_logical_ctrl(1)", ".true."))
            .expect("true")
            .is_some());
        assert!(for_case("R_CrB_star", &One("x_logical_ctrl(1)", ".false."))
            .expect("false")
            .is_some());
        assert!(for_case("R_CrB_star", &One("other", ".true."))
            .expect("absent")
            .is_some());
        assert!(
            for_case("R_CrB_star", &One("x_logical_ctrl(1)", "maybe")).is_err()
        );
    }

    #[test]
    fn shock_stop_after_evolve_checks_mach_and_age() {
        use super::ShockStop;
        use spyres_next_engine::state::State;
        use spyres_next_star::hooks::{
            CheckVerdict, EndDiags, EndView, StarHooks,
        };
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::species::Species;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let run = |r_target: f64,
                   max_age_in_seconds: f64,
                   age: f64,
                   mach: Option<f64>| {
            let s = State {
                dm: vec![1.0],
                ln_r: vec![1.0],
                ln_t: vec![1.0],
                ln_rho: vec![1.0],
                lum: vec![1.0],
                age,
                ..State::default()
            };
            let r = Report::new(&s, &sp, &[], ReportControls::default());
            let diags = EndDiags {
                max_abs_v_div_cs: mach,
                ..EndDiags::default()
            };
            let mut hook = ShockStop {
                r_target,
                max_age_in_seconds,
            };
            hook.after_evolve(&EndView {
                state: &s,
                species: &sp,
                report: &r,
                stop: "max_age",
                brunt_n2_comp: None,
                end_diags: Some(&diags),
            })
            .expect("after_evolve")
            .expect("ending")
        };

        // Active `1e5 s` HSE-hold test (`inlist_finish:49`).
        let ok = run(0.0, 1.0e5, 1.0e5, Some(0.05));
        assert_eq!(ok.verdict, CheckVerdict::Passed);
        let high_mach = run(0.0, 1.0e5, 1.0e5, Some(0.15));
        assert_eq!(high_mach.verdict, CheckVerdict::Failed);
        let early = run(0.0, 1.0e5, 5.0e4, Some(0.01));
        assert_eq!(early.verdict, CheckVerdict::Failed);
        let missing = run(0.0, 1.0e5, 1.0e5, None);
        assert_eq!(missing.verdict, CheckVerdict::None);
    }

    #[test]
    fn shock_stop_guards_on_max_age_in_seconds_and_r_target() {
        use super::ShockStop;
        use spyres_next_engine::state::State;
        use spyres_next_star::hooks::{
            CheckVerdict, EndDiags, EndView, StarHooks,
        };
        use spyres_next_star::report::{Report, ReportControls};
        use spyres_next_star::species::Species;

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let s = State {
            dm: vec![1.0],
            ln_r: vec![1.0],
            ln_t: vec![1.0],
            ln_rho: vec![1.0],
            lum: vec![1.0],
            age: 1.0e3,
            ..State::default()
        };
        let r = Report::new(&s, &sp, &[], ReportControls::default());
        let ev_with = |mach: f64| EndDiags {
            max_abs_v_div_cs: Some(mach),
            ..EndDiags::default()
        };

        // Inactive: `max_age_in_seconds` unset (`-1` / `0`) or `< 0.99e5`.
        let diags_low = ev_with(0.01);
        let ev_low = EndView {
            state: &s,
            species: &sp,
            report: &r,
            stop: "max_age",
            brunt_n2_comp: None,
            end_diags: Some(&diags_low),
        };
        for max_age_s in [-1.0, 0.0, 5.0e4] {
            let mut hook = ShockStop {
                r_target: 0.0,
                max_age_in_seconds: max_age_s,
            };
            let end = hook.after_evolve(&ev_low).unwrap().expect("ending");
            assert_eq!(end.verdict, CheckVerdict::None);
            assert!(end.lines[0].contains("stop time should be 1d5"));
            assert!(end.lines[1].contains("not judged"));
        }

        // Inactive: shock-stop part (`x_ctrl(9) > 0`). MESA's line stays printed.
        let diags_hi = ev_with(1.5);
        let mut shock_hook = ShockStop {
            r_target: 10.0,
            max_age_in_seconds: 1.0e5,
        };
        let shock_end = shock_hook
            .after_evolve(&EndView {
                state: &s,
                species: &sp,
                report: &r,
                stop: "case hook",
                brunt_n2_comp: None,
                end_diags: Some(&diags_hi),
            })
            .unwrap()
            .expect("ending");
        assert_eq!(shock_end.verdict, CheckVerdict::None);
        assert!(shock_end.lines[0].contains("max_abs_v_div_cs is too large"));
        assert!(shock_end.lines[1].contains("not judged"));

        // `for_case` reads `max_age_in_seconds` from `&controls`.
        let mut h_on =
            for_case("hse_riemann", &One("max_age_in_seconds", "1d5"))
                .unwrap()
                .expect("hse_riemann hook");
        assert_eq!(
            h_on.after_evolve(&ev_low).unwrap().unwrap().verdict,
            CheckVerdict::Failed
        );
        let mut h_off =
            for_case("hse_riemann", &One("max_age_in_seconds", "-1"))
                .unwrap()
                .expect("hse_riemann hook");
        assert_eq!(
            h_off.after_evolve(&ev_low).unwrap().unwrap().verdict,
            CheckVerdict::None
        );
    }
}

#[cfg(test)]
mod nova_tests {
    use super::NovaBurst;

    #[test]
    fn nova_burst_stops_on_the_first_fall_below_l_between_after_a_burst() {
        let mut h = NovaBurst::new();
        // Below L_between before any burst: wait, no stop (:120-126).
        assert!(!h.test(10.0));
        // Between the two levels: nothing changes.
        assert!(!h.test(5e3));
        assert_eq!(h.num_bursts, 0);
        // Above L_burst: one burst, counted once (:114-119).
        assert!(!h.test(2e4));
        assert!(!h.test(3e4));
        assert_eq!(h.num_bursts, 1);
        assert!(!h.waiting_for_burst);
        // Back between the levels: no stop; then below L_between: stop.
        assert!(!h.test(5e3));
        assert!(h.test(999.0));
        // The levels themselves are strict (`>` and `<`).
        let mut e = NovaBurst::new();
        assert!(!e.test(1e4));
        assert_eq!(e.num_bursts, 0);
        assert!(!e.test(1e3));
    }
}

#[cfg(test)]
mod cburn_inward_output_tests {
    use super::CburnInward;
    use spyres_next_engine::state::State;
    use spyres_next_star::consts::M_SUN;
    use spyres_next_star::hooks::{EndView, StarHooks};
    use spyres_next_star::report::{Report, ReportControls};
    use spyres_next_star::species::Species;

    #[test]
    fn cburn_inward_emits_exact_history_and_ending_names() {
        let mut h = CburnInward::new(2);
        let pre = h.extra_history_columns();
        let names: Vec<&str> = pre.iter().map(|(k, _)| *k).collect();
        assert_eq!(
            names,
            vec!["ign_mass", "log(ign_den)", "ign_co_core_mass", "flame_mass"]
        );
        assert!((pre[1].1 - (-99.0)).abs() <= 1.0e-12);
        assert!(CburnInward::new(1).extra_history_columns().is_empty());

        let stop1 =
            h.step(&[1.0 * M_SUN, 0.8 * M_SUN], &[1e6, 1e7], 1.2, |k| {
                Ok(k == 1)
            });
        assert!(!stop1.unwrap());
        h.ign_age_yr = 100.0;
        let stop2 =
            h.step(&[1.0 * M_SUN, 0.3 * M_SUN], &[1e6, 1e7], 1.2, |k| {
                Ok(k == 1)
            });
        assert!(stop2.unwrap());
        h.half_age_yr = 250.0;

        let cols = h.extra_history_columns();
        assert!((cols[0].1 - 0.8).abs() <= 1.0e-15);
        assert!((cols[1].1 - 7.0).abs() <= 1.0e-12);
        assert!((cols[2].1 - 1.2).abs() <= 1.0e-15);
        assert!((cols[3].1 - 0.3).abs() <= 1.0e-15);

        let sp = Species::of_net_name("basic.net").expect("basic.net");
        let st = State::default();
        let rep = Report::new(&st, &sp, &[], ReportControls::default());
        let ev = EndView {
            state: &st,
            species: &sp,
            report: &rep,
            stop: "case hook: flame reached half way",
            brunt_n2_comp: None,
            end_diags: None,
        };
        let ending = h.after_evolve(&ev).unwrap().expect("part 2 ending");
        assert_eq!(
            ending.values.iter().map(|(k, _)| *k).collect::<Vec<_>>(),
            vec![
                "ign_mass",
                "ign_log_density",
                "ign_co_core_mass",
                "flame_mass",
                "ign_to_half_flame_yr",
            ]
        );
        assert!((ending.values[1].1 - 7.0).abs() <= 1.0e-12);
        assert!((ending.values[4].1 - 150.0).abs() <= 1.0e-15);
    }
}
