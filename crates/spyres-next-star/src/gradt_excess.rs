// SPDX-License-Identifier: GPL-3.0-or-later
//! MESA's reduction of the superadiabatic excess, `okay_to_reduce_gradT_excess`
//! ("MLT++", `star/private/turb_info.f90:358-517`, `#2225`).
//!
//! Near the Eddington limit the radiative envelopes of massive stars carry
//! a large superadiabatic gradient that the mixing-length theory cannot
//! remove, and MESA's steps become tiny there. MLT++ pulls the temperature
//! gradient back toward the adiabatic one by a factor held over the step:
//!
//! 1. At the start of each try ([`StartMeasure::of`]) the smallest gas
//!    pressure fraction `beta = min Pgas / P` and the largest radiative
//!    Eddington ratio `lambda = max Lrad / Ledd` above the cell of that
//!    minimum fix a boost fraction `alpha` in `[0, 1]` ([`plane_alpha`]),
//!    which is smoothed in time against the previous one ([`smoothed`]).
//! 2. In every evaluation of the solve, at each face whose excess
//!    `gradT - grad_ad` exceeds `f1` and whose cell is not hotter than
//!    `max_logT`, the excess is multiplied by
//!    `alfa = f2 + (1 - f2)(1 - alpha)` ([`Held::reduce`]).
//!
//! Only the temperature gradient changes; the convective speed, the mixing
//! coefficient and the face's mixing class do not.
//!
//! Departure from MESA (#2389): MESA multiplies `beta` by
//! `1 + xa(1, nz)`, the central abundance of whichever species its network
//! lists first (`turb_info.f90:453`); here the central hydrogen fraction is
//! taken by name, which is what that factor is for in networks that start
//! with `h1` and differs only in networks that do not.
//!
//! Departure from MESA (#2389): MESA forms the reduced gradient as
//! `alfa gradT + (1 - alfa) grad_ad` (`turb_info.f90:383`); here it is
//! `grad_ad + alfa (gradT - grad_ad)`, built on the excess, which is the
//! small number the engine trusts. The two round differently in the last
//! bit at about a quarter of the faces a MESA probe printed. Where the
//! criterion is Schwarzschild (`grad_L = grad_ad`) the excess is the
//! kernel's own `Y` ([`crate::mlt::FaceOut::y`], #2387), not `gradT -
//! grad_ad` formed again.
//!
//! MESA smooths the boost fraction twice in a step, before and after the
//! remesh ([`ExcessState::try_alpha`]); here both smoothings read the
//! try's start model, after the remesh, since the model before it has no
//! equation of state at hand (`#2225`). Against MESA's alpha over 60 steps
//! of a 40 Msun model this engine stays within 1.8e-3.

/// MESA's MLT++ controls (`star/defaults/controls.defaults:2525-2646`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct GradTExcessControls {
    /// `gradT_excess_f1`: the excess `gradT - grad_ad` above which a face
    /// is reduced (default `1e-4`).
    pub f1: f64,
    /// `gradT_excess_f2`: the fraction of the excess kept at full boost
    /// (default `1e-3`).
    pub f2: f64,
    /// `gradT_excess_age_fraction`: the weight of the previous `alpha` in
    /// the time smoothing (default `0.9`).
    pub age_fraction: f64,
    /// `gradT_excess_max_change`: the largest change of `alpha` per
    /// smoothing, off when not positive (default `-1`).
    pub max_change: f64,
    /// `gradT_excess_lambda1` (default `1`); negative: full boost always,
    /// without smoothing.
    pub lambda1: f64,
    /// `gradT_excess_beta1` (default `0.35`).
    pub beta1: f64,
    /// `gradT_excess_lambda2` (default `0.5`).
    pub lambda2: f64,
    /// `gradT_excess_beta2` (default `0.25`).
    pub beta2: f64,
    /// `gradT_excess_dlambda` (default `0.1`).
    pub dlambda: f64,
    /// `gradT_excess_dbeta` (default `0.1`).
    pub dbeta: f64,
    /// `gradT_excess_max_center_h1`: no boost while the central hydrogen
    /// fraction is above it (default `1`).
    pub max_center_h1: f64,
    /// `gradT_excess_min_center_he4`: no boost while the central helium
    /// fraction is below it (default `0`).
    pub min_center_he4: f64,
    /// `gradT_excess_max_logT`: no reduction in a cell with
    /// `log10 T` above it (default `8`).
    pub max_log_t: f64,
}

impl Default for GradTExcessControls {
    fn default() -> Self {
        Self {
            f1: 1e-4,
            f2: 1e-3,
            age_fraction: 0.9,
            max_change: -1.0,
            lambda1: 1.0,
            beta1: 0.35,
            lambda2: 0.5,
            beta2: 0.25,
            dlambda: 0.1,
            dbeta: 0.1,
            max_center_h1: 1.0,
            min_center_he4: 0.0,
            max_log_t: 8.0,
        }
    }
}

/// The boost fraction for the point (`beta`, `lambda`) of the plane, as
/// MESA's `set_gradT_excess_alpha` forms it before the time smoothing
/// (`turb_info.f90:468-506`), and whether the point lies in the strip
/// `lambda2 - dlambda < lambda < lambda2` (`:495-502`), whose branch is
/// ported as written although it reads as unfinished: at `beta <= beta2`
/// the fraction jumps from 0 to 1 at the strip's lower edge, and above
/// `beta2` its ramp runs in `lambda`, not `beta`.
#[must_use]
pub fn plane_alpha(
    beta: f64,
    lambda: f64,
    c: &GradTExcessControls,
) -> (f64, bool) {
    let (lambda1, beta1, lambda2, beta2) =
        (c.lambda1, c.beta1, c.lambda2, c.beta2);
    let (dlambda, dbeta) = (c.dlambda, c.dbeta);
    if lambda1 < 0.0 {
        return (1.0, false);
    }
    let alpha = if lambda >= lambda1 {
        if beta <= beta1 {
            1.0
        } else if beta < beta1 + dbeta {
            (beta1 + dbeta - beta) / dbeta
        } else {
            0.0
        }
    } else if lambda >= lambda2 {
        let beta_limit =
            beta2 + (lambda - lambda2) * (beta1 - beta2) / (lambda1 - lambda2);
        if beta <= beta_limit {
            1.0
        } else if beta < beta_limit + dbeta {
            (beta_limit + dbeta - beta) / dbeta
        } else {
            0.0
        }
    } else if lambda > lambda2 - dlambda {
        let a = if beta <= beta2 {
            1.0
        } else if beta < beta2 + dbeta {
            (lambda - (lambda2 - dlambda)) / dlambda
        } else {
            0.0
        };
        return (a, true);
    } else {
        0.0
    };
    (alpha, false)
}

/// The try's boost fraction from the plane's `raw` value and the previous
/// fraction `alpha_old` (`turb_info.f90:507-523`): smoothed in time with
/// `age_fraction` and limited to `max_change` when that is positive, both
/// only while `lambda1 >= 0` (MESA's `generations > 1` holds at every
/// try, `evolve.f90:1897`); then below `1e-4` taken as 0 and above
/// `0.9999` as 1.
#[must_use]
pub fn smoothed(raw: f64, alpha_old: f64, c: &GradTExcessControls) -> f64 {
    let mut a = if c.lambda1 >= 0.0 {
        let mut a = (1.0 - c.age_fraction) * raw + c.age_fraction * alpha_old;
        if c.max_change > 0.0 {
            a = if a > alpha_old {
                a.min(alpha_old + c.max_change)
            } else {
                a.max(alpha_old - c.max_change)
            };
        }
        a
    } else {
        raw
    };
    if a < 1e-4 {
        a = 0.0;
    }
    if a > 0.9999 {
        a = 1.0;
    }
    a
}

/// The start-of-try measures of MESA's `set_gradT_excess_alpha`
/// (`turb_info.f90:439-457`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StartMeasure {
    /// `min Pgas / P` over the cells, times `1 +` the central hydrogen
    /// fraction (MESA's `gradT_excess_min_beta`; see the module
    /// documentation for the departure).
    pub beta: f64,
    /// `min(1, max Lrad / Ledd)` over the faces from the second down to
    /// the cell of the smallest `Pgas / P` (MESA's
    /// `gradT_excess_max_lambda`).
    pub lambda: f64,
}

impl StartMeasure {
    /// The measures of a model of `nz` cells (index 0 at the surface) with
    /// `ln T` (`ln_t`, ln K) and total pressure `ln P` (`ln_p`, ln dyn
    /// cm^-2) per cell, `ln r` (`ln_r`, ln cm) at each cell's outer face,
    /// cell masses `dm` (g), the mass inside each cell's outer face
    /// `m_face` (g, a central mass included) and central hydrogen fraction
    /// `x_h1_center`.
    ///
    /// The gas pressure is `P - a T^4 / 3`, as the equation of state forms
    /// `P` from it (MESA reads its own `Pgas`, so the ratio can differ from
    /// MESA's in the last bits). `Lrad / Ledd` is MESA's
    /// `get_Lrad_div_Ledd` (`star_utils.f90:2118-2137`): the radiative
    /// flux from the temperature difference across the face over its mass
    /// `dm_bar` (`star_utils.f90:651-666`), with the standard
    /// gravitational constant.
    #[must_use]
    pub fn of(
        ln_t: &[f64],
        ln_p: &[f64],
        ln_r: &[f64],
        dm: &[f64],
        m_face: &[f64],
        x_h1_center: f64,
    ) -> Self {
        use crate::consts::{A_RAD, G};
        use spyres_next_num::{Exact, MathPolicy};
        let nz = ln_t.len();
        let t_of = |k: usize| Exact::exp(ln_t[k]);
        let mut beta = 1.0_f64;
        // MESA's `k_beta` less one: the cell of the smallest ratio, `None`
        // when no ratio is below 1.
        let mut k_beta = None;
        for (k, &lnp) in ln_p.iter().enumerate().take(nz) {
            let t = t_of(k);
            let t2 = t * t;
            let prad = A_RAD * t2 * t2 / 3.0;
            let p = Exact::exp(lnp);
            let ratio = (p - prad) / p;
            if ratio < beta {
                k_beta = Some(k);
                beta = ratio;
            }
        }
        beta *= 1.0 + x_h1_center;
        let mut lambda = 0.0_f64;
        if let Some(kb) = k_beta {
            // MESA's k = 2..k_beta is cells 1..=kb here.
            for j in 1..=kb {
                let del_m = if j + 1 == nz {
                    0.5 * dm[j - 1] + dm[j]
                } else {
                    0.5 * (dm[j - 1] + dm[j])
                };
                let ratio = lrad_div_ledd(
                    t_of(j - 1),
                    t_of(j),
                    Exact::exp(ln_r[j]),
                    del_m,
                    m_face[j],
                    G,
                );
                if ratio > lambda {
                    lambda = ratio;
                }
            }
        }
        Self {
            beta,
            lambda: lambda.min(1.0),
        }
    }
}

/// MESA's `get_Lrad_div_Ledd` at a face (`star_utils.f90:2118-2137`): the
/// radiative luminosity from the temperatures `t_out` and `t_in` (K) of
/// the cells above and below the face, across the face's mass `dm_bar`
/// (g) at radius `r` (cm), over the Eddington luminosity of the mass
/// `m_grav` (g) inside it with gravitational constant `cgrav`.
#[must_use]
pub fn lrad_div_ledd(
    t_out: f64,
    t_in: f64,
    r: f64,
    dm_bar: f64,
    m_grav: f64,
    cgrav: f64,
) -> f64 {
    use crate::consts::{A_RAD, FOUR_PI};
    let pow4 = |x: f64| x * x * x * x;
    let del_t4 = pow4(t_out) - pow4(t_in);
    let area = FOUR_PI * r * r;
    -(area * area * A_RAD * (del_t4 / dm_bar) / 3.0)
        / (FOUR_PI * cgrav * m_grav)
}

/// The reduction held over one try: the boost fraction and the per-face
/// controls (`turb_info.f90:358-386`). `Copy`, carried in each zone's
/// constants.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Held {
    /// The try's boost fraction, in `[0, 1]`.
    pub alpha: f64,
    /// `gradT_excess_f1`.
    pub f1: f64,
    /// `gradT_excess_f2`.
    pub f2: f64,
    /// `gradT_excess_max_logT`.
    pub max_log_t: f64,
}

/// Which side of MESA's gates a face is on (`turb_info.f90:369-371`).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Gate {
    /// The excess is at most `f1`: not reduced.
    Small,
    /// The cell is hotter than `max_logT`: not reduced.
    Hot,
    /// Reduced.
    Reduced,
}

impl Held {
    /// The fraction of the excess kept, `alfa = f2 + (1 - f2)(1 - alpha)`
    /// below full boost and `f2` at it (`turb_info.f90:378-382`).
    #[must_use]
    pub fn alfa(&self) -> f64 {
        let mut alfa = self.f2;
        if self.alpha < 1.0 {
            alfa += (1.0 - alfa) * (1.0 - self.alpha);
        }
        alfa
    }

    /// The gate of a face with excess `excess = gradT - grad_ad` (its
    /// value) whose cell below has `ln T = ln_t_cell`, with `alpha > 0`
    /// (MESA returns first on `alpha <= 0`).
    #[must_use]
    pub fn gate(&self, excess: f64, ln_t_cell: f64) -> Gate {
        if excess <= self.f1 {
            Gate::Small
        } else if ln_t_cell / crate::consts::LN10 > self.max_log_t {
            Gate::Hot
        } else {
            Gate::Reduced
        }
    }

    /// The temperature gradient of a face with gradient `grad_t`, face
    /// adiabatic gradient `grad_ad` and excess `excess = grad_t - grad_ad`
    /// (the kernel's `Y` where `grad_L = grad_ad`), whose cell below has
    /// `ln T = ln_t_cell`: `grad_ad + alfa excess` where the gates pass,
    /// `grad_t` elsewhere (`turb_info.f90:366-385`). Departure from MESA
    /// (#2389): MESA forms `alfa grad_t + (1 - alfa) grad_ad`; the excess
    /// form keeps the digits of the small difference that `alfa = f2`
    /// multiplies. `alfa` is a
    /// constant of the derivatives and the gates are not differentiated,
    /// as in MESA. Lane types take the gates per lane.
    #[must_use]
    pub fn reduce<R: spyres_next_num::Real>(
        &self,
        grad_t: R,
        grad_ad: R,
        excess: R,
        ln_t_cell: R,
    ) -> R {
        if self.alpha <= 0.0 {
            return grad_t;
        }
        let c = R::cst;
        let reduced = grad_ad + c(self.alfa()) * excess;
        // Reduced where f1 < excess, and kept where log10 T > max_logT.
        let big = R::select(c(self.f1).lt(excess), reduced, grad_t);
        let hot = c(self.max_log_t).lt(ln_t_cell / c(crate::consts::LN10));
        R::select(hot, grad_t, big)
    }
}

/// The run-level state of MLT++ in the structure component: the boost
/// fraction carried between steps and what the current try uses.
#[derive(Debug, Clone, Default)]
pub struct ExcessState {
    /// MESA's `gradT_excess_alpha_old` for the current step.
    pub alpha_old: f64,
    /// MESA's `gradT_excess_alpha` of the last try.
    pub alpha: f64,
    /// The next prepared try starts a new step.
    pub new_step: bool,
    /// No step has been accepted in this run yet.
    pub first_step: bool,
    /// The last try's measures, for the run record.
    pub last: Option<StartMeasure>,
    /// The last try's plane point lay in the odd strip ([`plane_alpha`]).
    pub in_strip: bool,
}

impl ExcessState {
    /// The state at the start of a run (MESA's `init.f90:701-702`).
    #[must_use]
    pub fn new() -> Self {
        Self {
            new_step: true,
            first_step: true,
            ..Self::default()
        }
    }

    /// The boost fraction of a try whose start model has measures `m`,
    /// central hydrogen and helium fractions `x_h1` and `x_he4` (`None`
    /// when the network lacks the species), following MESA's two calls of
    /// `set_gradT_excess_alpha` in a step (`evolve.f90:1882-1897`,
    /// `:401-409`). The first, before the remesh (skipped at the first
    /// model of a run), smooths against `alpha_old`, and `new_generation`
    /// then makes its result the step's `alpha_old`
    /// (`evolve_support.f90:104`); the second, after
    /// `set_current_to_old`, smooths against that and sets the fraction
    /// the step uses. So the carried `alpha_old` takes one smoothing per
    /// step and the fraction used one more. A probe of MESA `26.4.1`
    /// confirms the order: each call after the remesh reads the
    /// `alpha_old` that the call before it in the same step produced. The
    /// step's `alpha_old` is fixed at its first try, so a retry gets the
    /// same fraction from the same start. Departure from MESA (`#2225`, see
    /// the module documentation):
    /// both calls take the measures of the try's start model, which here
    /// is after the remesh, while MESA's first call reads the model before
    /// it.
    pub fn try_alpha(
        &mut self,
        m: StartMeasure,
        x_h1: Option<f64>,
        x_he4: Option<f64>,
        c: &GradTExcessControls,
    ) -> f64 {
        let gated = x_h1.is_some_and(|x| x > c.max_center_h1)
            || x_he4.is_some_and(|x| x < c.min_center_he4);
        let (raw, strip) = plane_alpha(m.beta, m.lambda, c);
        let call = |old: f64| if gated { 0.0 } else { smoothed(raw, old, c) };
        if self.new_step {
            if !self.first_step {
                self.alpha_old = call(self.alpha_old);
            }
            self.new_step = false;
        }
        self.alpha = call(self.alpha_old);
        self.last = Some(m);
        self.in_strip = strip && !gated;
        self.alpha
    }

    /// An accepted step: the next try starts a new one.
    pub fn accept(&mut self) {
        self.new_step = true;
        self.first_step = false;
    }

    /// The state carried between steps as four numbers, for a checkpoint:
    /// `[alpha_old, alpha, new_step, first_step]` (flags as 0 or 1).
    #[must_use]
    pub fn numbers(&self) -> [f64; 4] {
        [
            self.alpha_old,
            self.alpha,
            f64::from(u8::from(self.new_step)),
            f64::from(u8::from(self.first_step)),
        ]
    }

    /// Restores what [`ExcessState::numbers`] returned.
    ///
    /// # Errors
    ///
    /// When `v` is not four numbers with flags of 0 or 1.
    pub fn set_numbers(&mut self, v: &[f64]) -> Result<(), String> {
        let flag = |x: f64| match x {
            0.0 => Ok(false),
            1.0 => Ok(true),
            _ => Err(format!("excess reduction flag {x} is not 0 or 1")),
        };
        let [alpha_old, alpha, new_step, first_step] = v else {
            return Err(format!(
                "excess reduction state of {} numbers, not 4",
                v.len()
            ));
        };
        self.alpha_old = *alpha_old;
        self.alpha = *alpha;
        self.new_step = flag(*new_step)?;
        self.first_step = flag(*first_step)?;
        Ok(())
    }
}

/// Counts, for the run record, of faces that change sides of the
/// reduction's gates ([`Gate`]) between the evaluations of a solve, of the
/// tries that saw such a change, and of the tries whose plane point lay in
/// the odd strip ([`plane_alpha`]). Measurement only: nothing reads it
/// back.
#[derive(Debug, Default)]
pub struct GateTrack {
    /// Each face's gate in the last evaluation of the try (0: none yet).
    sides: Vec<std::sync::atomic::AtomicU8>,
    /// Faces that changed sides in the try.
    changed: Vec<std::sync::atomic::AtomicBool>,
    /// Changes in the try.
    try_changes: std::sync::atomic::AtomicU64,
    tries: u64,
    strip_tries: u64,
    changes: u64,
    faces: u64,
    accepted_with_changes: u64,
    retries_with_changes: u64,
}

impl Clone for GateTrack {
    fn clone(&self) -> Self {
        use std::sync::atomic::{AtomicBool, AtomicU64, AtomicU8, Ordering};
        Self {
            sides: self
                .sides
                .iter()
                .map(|v| AtomicU8::new(v.load(Ordering::Relaxed)))
                .collect(),
            changed: self
                .changed
                .iter()
                .map(|v| AtomicBool::new(v.load(Ordering::Relaxed)))
                .collect(),
            try_changes: AtomicU64::new(
                self.try_changes.load(Ordering::Relaxed),
            ),
            ..*self
        }
    }
}

impl GateTrack {
    /// Starts a try over `nz` faces; `strip`: its plane point lies in the
    /// odd strip.
    pub fn start_try(&mut self, nz: usize, strip: bool) {
        use std::sync::atomic::{AtomicBool, AtomicU8};
        self.sides.clear();
        self.sides.resize_with(nz, || AtomicU8::new(0));
        self.changed.clear();
        self.changed.resize_with(nz, || AtomicBool::new(false));
        *self.try_changes.get_mut() = 0;
        self.tries += 1;
        self.strip_tries += u64::from(strip);
    }

    /// Records face `k`'s gate in the current evaluation.
    pub fn record(&self, k: usize, gate: Gate) {
        use std::sync::atomic::Ordering;
        let code = match gate {
            Gate::Small => 1,
            Gate::Hot => 2,
            Gate::Reduced => 3,
        };
        let Some(side) = self.sides.get(k) else {
            return;
        };
        let before = side.swap(code, Ordering::Relaxed);
        if before != 0 && before != code {
            self.try_changes.fetch_add(1, Ordering::Relaxed);
            if let Some(c) = self.changed.get(k) {
                c.store(true, Ordering::Relaxed);
            }
        }
    }

    /// Ends the try, `accepted` or not, adding its counts to the run's.
    pub fn end_try(&mut self, accepted: bool) {
        let n = *self.try_changes.get_mut();
        let faces = self
            .changed
            .iter()
            .filter(|c| c.load(std::sync::atomic::Ordering::Relaxed))
            .count();
        self.changes += n;
        self.faces += faces as u64;
        if n > 0 {
            if accepted {
                self.accepted_with_changes += 1;
            } else {
                self.retries_with_changes += 1;
            }
        }
        *self.try_changes.get_mut() = 0;
        for c in &mut self.changed {
            *c.get_mut() = false;
        }
    }

    /// The run's counts as text.
    #[must_use]
    pub fn summary(&self) -> String {
        format!(
            "tries {} strip {} gate changes {} on {} faces, accepted tries with changes {}, rejected tries with changes {}",
            self.tries,
            self.strip_tries,
            self.changes,
            self.faces,
            self.accepted_with_changes,
            self.retries_with_changes
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_negative_lambda1_gives_full_boost_without_smoothing() {
        let c = GradTExcessControls {
            lambda1: -1.0,
            ..GradTExcessControls::default()
        };
        assert_eq!(plane_alpha(0.9, 0.0, &c), (1.0, false));
        assert_eq!(smoothed(1.0, 0.0, &c), 1.0);
    }

    #[test]
    fn the_smoothing_weights_the_previous_fraction_by_age_fraction() {
        let c = GradTExcessControls::default();
        assert_eq!(smoothed(1.0, 0.0, &c), (1.0 - 0.9) * 1.0 + 0.9 * 0.0);
        assert_eq!(smoothed(0.0, 0.00005, &c), 0.0);
        assert_eq!(smoothed(1.0, 0.99995, &c), 1.0);
    }

    #[test]
    fn the_strip_jumps_from_zero_to_one_at_low_beta() {
        let c = GradTExcessControls::default();
        // lambda2 - dlambda = 0.4: just above it at beta <= beta2.
        assert_eq!(plane_alpha(0.2, 0.41, &c), (1.0, true));
        assert_eq!(plane_alpha(0.2, 0.39, &c), (0.0, false));
        // The ramp above beta2 runs in lambda.
        let (a, s) = plane_alpha(0.3, 0.45, &c);
        assert!(s);
        assert_eq!(a, (0.45 - (0.5 - 0.1)) / 0.1);
    }

    #[test]
    fn full_boost_keeps_f2_of_the_excess_and_the_gates_keep_the_gradient() {
        type P = spyres_next_num::Plain<spyres_next_num::Exact>;
        let h = Held {
            alpha: 1.0,
            f1: 1e-4,
            f2: 1e-2,
            max_log_t: 8.0,
        };
        let x = |v: f64| <P as spyres_next_num::Real>::cst(v);
        let red = |g: f64, a: f64, t: f64| {
            spyres_next_num::Real::val(h.reduce(x(g), x(a), x(g - a), x(t)))
        };
        let ln_t = 5.0 * crate::consts::LN10;
        assert_eq!(red(0.5, 0.4, ln_t), 0.4 + 1e-2 * (0.5_f64 - 0.4));
        assert_eq!(red(0.40005, 0.4, ln_t), 0.40005);
        assert_eq!(red(0.5, 0.4, 8.5 * crate::consts::LN10), 0.5);
        assert_eq!(h.gate(0.1, ln_t), Gate::Reduced);
    }

    /// Values printed in hexadecimal by a probe of MESA `26.4.1` in
    /// `set_gradT_excess_alpha` and `adjust_gradT_excess` (an 80 Msun
    /// main-sequence model with `gradT_excess_f2 = 1d-2`, model 10).
    fn hex(x: u64) -> f64 {
        f64::from_bits(x)
    }

    #[test]
    fn eddington_ratio_matches_the_mesa_probe_bit_for_bit() {
        let got = lrad_div_ledd(
            hex(0x4102_8082_43A7_89E3),
            hex(0x4102_9D63_1A0C_89F1),
            hex(0x4269_A296_0C5F_9559),
            hex(0x4533_7B72_CDC8_8DF4),
            hex(0x473E_A2E4_DCFC_C9B1),
            hex(0x3E71_EA8B_45ED_F98C),
        );
        assert_eq!(got.to_bits(), 0x3FEF_B52F_11E0_7B3A);
    }

    #[test]
    fn plane_and_smoothing_match_the_mesa_probe_bit_for_bit() {
        let c = GradTExcessControls {
            f2: 1e-2,
            ..GradTExcessControls::default()
        };
        let (beta, lambda) =
            (hex(0x3FBF_FDB0_D698_885C), hex(0x3FEF_B52F_11E0_7B3A));
        let (raw, strip) = plane_alpha(beta, lambda, &c);
        assert_eq!((raw, strip), (1.0, false));
        let got = smoothed(raw, hex(0x3FE3_9A40_58BE_3AC0), &c);
        assert_eq!(got.to_bits(), 0x3FE4_D7A0_4FDE_6813);
    }

    #[test]
    fn the_beta_ramp_matches_the_mesa_probe_bit_for_bit() {
        // A 40 Msun model (model 20) in the band lambda2 <= lambda < lambda1,
        // on the ramp in beta.
        let c = GradTExcessControls {
            f2: 1e-2,
            ..GradTExcessControls::default()
        };
        let (beta, lambda) =
            (hex(0x3FD7_9879_D525_D813), hex(0x3FEB_D022_8D40_38A8));
        let (raw, strip) = plane_alpha(beta, lambda, &c);
        assert_eq!((raw.to_bits(), strip), (0x3FE1_A5E3_F0C3_38EB, false));
        let got = smoothed(raw, hex(0x3FE1_910E_0D8B_A3B7), &c);
        assert_eq!(got.to_bits(), 0x3FE1_9323_7111_32A2);
    }

    #[test]
    fn a_step_smooths_twice_as_the_mesa_probe_shows() {
        // 40 Msun, the step after model 5: MESA's call before the remesh
        // turns alpha_old 0x3FD6.. into the step's alpha_old 0x3FD9..,
        // and the call after it, on a model with the same beta and
        // lambda, turns that into the fraction the step uses.
        let c = GradTExcessControls {
            f2: 1e-2,
            ..GradTExcessControls::default()
        };
        let m = StartMeasure {
            beta: hex(0x3FD5_CC1C_7D60_E65C),
            lambda: hex(0x3FEC_DA8A_32C3_9EB4),
        };
        let mut s = ExcessState::new();
        s.alpha_old = hex(0x3FD6_0275_2546_0AA4);
        s.first_step = false;
        let a = s.try_alpha(m, Some(0.0), Some(0.98), &c);
        assert_eq!(s.alpha_old.to_bits(), 0x3FD9_8D84_3879_2F7F);
        assert_eq!(a.to_bits(), 0x3FDC_BDDE_968D_9D77);
    }

    #[test]
    fn reduction_factor_matches_the_mesa_probe_and_the_gradient_is_within_one_ulp(
    ) {
        // MESA forms alfa gradT + (1 - alfa) grada (turb_info.f90:383);
        // the engine forms grada + alfa (gradT - grada), from the excess
        // it trusts (#2389), which rounds differently in the last place.
        type P = spyres_next_num::Plain<spyres_next_num::Exact>;
        let h = Held {
            alpha: hex(0x3FE3_9A40_58BE_3AC0),
            f1: 1e-4,
            f2: 1e-2,
            max_log_t: 8.0,
        };
        assert_eq!(h.alfa().to_bits(), 0x3FD9_2FDC_C0ED_BEE0);
        let x = |v: f64| <P as spyres_next_num::Real>::cst(v);
        let (g, a) = (hex(0x3FD0_5D2F_05E0_D590), hex(0x3FD0_203F_C386_FA77));
        let got = spyres_next_num::Real::val(h.reduce(
            x(g),
            x(a),
            x(g - a),
            x(hex(0x4026_F0D2_15FD_A6AF)),
        ));
        let mesa = 0x3FD0_383A_CB54_F241_u64;
        assert!(got.to_bits().abs_diff(mesa) <= 1, "{:X}", got.to_bits());
    }

    #[test]
    fn a_retry_gets_the_same_fraction_and_a_new_step_smooths_twice() {
        let c = GradTExcessControls::default();
        let m = StartMeasure {
            beta: 0.2,
            lambda: 0.9,
        };
        let mut s = ExcessState::new();
        // First step of a run: alpha_old is the run's starting 0.
        let a1 = s.try_alpha(m, None, None, &c);
        assert_eq!(a1, smoothed(1.0, 0.0, &c));
        assert_eq!(s.try_alpha(m, None, None, &c), a1);
        s.accept();
        // The next step smooths the carried alpha_old (0 after the first
        // step, whose own call before the remesh MESA skips) twice with
        // its plane value.
        let m2 = StartMeasure {
            beta: 0.42,
            lambda: 0.9,
        };
        let raw = plane_alpha(0.42, 0.9, &c).0;
        let a2 = s.try_alpha(m2, None, None, &c);
        assert_eq!(a2, smoothed(raw, smoothed(raw, 0.0, &c), &c));
        assert_eq!(s.try_alpha(m2, None, None, &c), a2);
        // A restored checkpoint continues the same way.
        let mut t = ExcessState::new();
        t.set_numbers(&s.numbers()).unwrap();
        s.accept();
        t.accept();
        assert_eq!(
            t.try_alpha(m, None, None, &c),
            s.try_alpha(m, None, None, &c)
        );
    }
}
