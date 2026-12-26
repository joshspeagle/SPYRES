// SPDX-License-Identifier: GPL-3.0-or-later
//! Cases whose extras stop the run (`#2225`, hooks slices 1 and 2).

use spyres_next_star::hooks::{
    ControlDecl, ControlUse, Declaration, FinishView, StarHooks, StepAction,
};

use spyres_next_num::{Exact, MathPolicy};
use spyres_next_star::consts::M_SUN;
use spyres_next_star::physics::face_masses;

use crate::CaseValues;

/// `hse_riemann`'s `extras_finish_step` (`src/run_star_extras.f90:197-215`):
/// stop once a supersonic face lies outside `x_ctrl(9)` Rsun, and nothing
/// when `x_ctrl(9) <= 0` (`:207`). No inlist of the case sets `x_ctrl(9)`,
/// so it holds MESA's default 0 (`star/defaults/controls.defaults:11921`)
/// and the stop never acts; a positive value is refused at the first step,
/// because the supersonic test is not ported.
#[derive(Debug, Clone, Copy)]
pub struct ShockStop {
    /// `x_ctrl(9)`, the target radius (Rsun).
    pub r_target: f64,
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
    other_hooks: &[],
    not_written: &["end-of-run Mach-number and stop-time check \
         (src/run_star_extras.f90:78-89)"],
};

impl StarHooks for ShockStop {
    fn declaration(&self) -> &Declaration {
        &HSE_RIEMANN
    }

    fn finish_step(
        &mut self,
        _view: &FinishView<'_>,
        _stopping: bool,
    ) -> Result<StepAction, String> {
        if self.r_target <= 0.0 {
            return Ok(StepAction::Continue);
        }
        Err(format!(
            "x_ctrl(9) = {}: the supersonic-shock stop of \
             src/run_star_extras.f90:208-214 is not ported",
            self.r_target
        ))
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
        Ok(wd_aic_test(&Self::centre(view)?)
            .map_or(StepAction::Continue, |t| StepAction::Terminate(t.into())))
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
}

const CBURN_INWARD: Declaration = Declaration {
    extras_sha256:
        "f6e6a02db96374ca6c723f84c48240b7a6d374a2ab95f913399863d81e64f664",
    controls: &[ControlDecl {
        name: "x_integer_ctrl(1)",
        usage: ControlUse::Hook("finish_step"),
        reads: "src/run_star_extras.f90:90, 194, 266, 282",
    }],
    redo_or_retry: &[],
    other_hooks: &[],
    not_written: &[
        "history columns ign_mass, log(ign_den), ign_co_core_mass, \
         flame_mass (src/run_star_extras.f90:122-150)",
        "the ignition record in the photo, for a restart \
         (src/run_star_extras.f90:257-287)",
        "end-of-run testhub values ign_mass, log(ign_den), ign_co_core_mass \
         (src/run_star_extras.f90:80-107)",
    ],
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
        let stop = self.step(&m, &rho, co, |k| {
            has_ignited(co, m[k], eps_nuc[k] - neu[k], |n| {
                sp.index(n).map(|j| s.x.get(j, k))
            })
        })?;
        Ok(if stop {
            StepAction::Terminate("flame reached half way".into())
        } else {
            StepAction::Continue
        })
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
    other_hooks: &[],
    not_written: &[],
};

impl StarHooks for InertPartStop {
    fn declaration(&self) -> &Declaration {
        &MAKE_O_NE_WD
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
fn int(values: &dyn CaseValues, name: &str) -> Result<i64, String> {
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
fn real(values: &dyn CaseValues, name: &str) -> Result<f64, String> {
    match values.value(name) {
        None => Ok(0.0),
        Some(v) if v == "(default)" || v == "(unset)" => Ok(0.0),
        Some(v) => v
            .replace(['d', 'D'], "e")
            .parse::<f64>()
            .map_err(|e| format!("{name} = {v}: {e}")),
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
        "12M_pre_ms_to_core_collapse" | "20M_pre_ms_to_core_collapse" => {
            crate::alpha::HydrogenAlpha::for_case(
                case,
                [
                    real(values, "x_ctrl(21)")?,
                    real(values, "x_ctrl(22)")?,
                    real(values, "x_ctrl(23)")?,
                ],
            )
            .map(|h| Box::new(h) as Box<dyn StarHooks>)
        }
        "make_o_ne_wd" => Some(Box::new(InertPartStop {
            part: int(values, "x_integer_ctrl(1)")?,
        })),
        "wd_aic" => Some(Box::new(WdAic {
            part: int(values, "x_integer_ctrl(1)")?,
        })),
        _ => None,
    })
}
