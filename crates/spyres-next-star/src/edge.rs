// SPDX-License-Identifier: GPL-3.0-or-later
//! Prototype (lab): the edge of a central mixed core as an unknown of the
//! step, at any mass inside a layer.
//!
//! The edge mass `M1` at the end of the step is where `gradr - grad_ad`
//! falls to zero on the convective side: mass, luminosity, pressure and
//! temperature of the face itself, opacity and `grad_ad` of the core. In the
//! first pass it is predicted from the last two accepted edges; the second
//! pass reads it from the structure the first one solved.
//!
//! Between the start edge `M0` and `M1` each cell gets a target hydrogen:
//! that of the core at the end of the step below `min(M0, M1)` and in
//! ground the core gains; in ground it leaves, that of the core when the
//! edge passed (linear in time and in mass); its own above. Conservation
//! turns the targets into one coefficient per face,
//! `a dt = sum_outer dm (X_old - T) / (T_out - T_in)`,
//! used for every species.
//!
//! With exponential overshooting ([`OverInputs`]) hydrogen is continuous at
//! the convective edge and there are no targets: diffusion itself decides
//! where mixing ends. `D` at a face follows from its distance to the edge at
//! the edge's own mass, with the edge at the middle of the step.

use spyres_next_engine::state::State;

use crate::mlt::MixClass;
use crate::overshoot::{OvershootSet, Scheme};
use crate::snap::{Reader, Writer};

/// Spread of hydrogen inside the mixed core over the largest in the star.
const FLAT: f64 = 1e-6;
/// Below this central hydrogen the plain scheme runs.
pub(crate) const X_MIN: f64 = 1e-6;

/// Whether the innermost cell of the hydrogen mass fractions `x` (surface
/// first) holds at least [`X_MIN`]; false without a cell or for NaN.
pub(crate) fn centre_has_hydrogen(x: &[f64]) -> bool {
    x.last().is_some_and(|v| *v >= X_MIN)
}
/// Smallest `overshoot_f` accepted for the core. A tail much thinner than a
/// cell does not tend to no overshooting, the cell holding the edge being
/// mixed whole: on a 7 Msun star the hydrogen phase is 0.07 % off that on a
/// mesh four times finer at `1e-3`, and 0.6 % too long at `1e-4`.
pub const MIN_OVERSHOOT_F: f64 = 1e-3;
/// Minimum `Δln T` span across the outer-core stencil before forming slopes.
/// Largest `alpha_semiconvection` accepted. At 12 Msun the hydrogen phase
/// settles in the step at 0.001 and 0.01 (within 0.05 % of none, the core
/// within 0.02 %); at 0.1 step sizes 1 to 5 % apart give ages 0.3 to 1.0 %
/// off none at central hydrogen 0.6.
pub(crate) const MAX_SEMICONVECTION: f64 = 0.01;
const EDGE_SLOPE_DLNT_MIN: f64 = 1e-6;
/// `ln T` interval inside the core over which the slopes of the opacity and
/// of `grad_ad` are taken. The mesh is fine at the edge: three cells can span
/// 1e-5, while the engine keeps a cell's opacity from the last Newton
/// iterate when the cell moved by less than the cache tolerance. One cell
/// kept from 7e-5 away in `ln rho` had an opacity off by 2.5e-5: the slope
/// over three cells was -3.7 instead of -1.15, and the continued opacity
/// made the whole star convective (1.5 solar masses, quarter steps).
const EDGE_SLOPE_DLNT: f64 = 0.01;
/// Relative tolerance matching the accepted edge's end age to the next start.
const EDGE_AGE_MATCH_REL: f64 = 1e-9;
/// Caps step ratio `dt / dt_prev` in the linear edge predictor after a jump.
const EDGE_EXTRAP_RATIO_CAP: f64 = 2.0;
/// Falls back from trend extrapolation when the core moves more than 20%.
const EDGE_PREDICT_REL_GATE: f64 = 0.2;
/// Floors predicted end-of-step central hydrogen at 5% of its start value.
const EDGE_XC_FLOOR_FRAC: f64 = 0.05;
/// Initial fractional central-hydrogen drop guess with no accepted history.
const EDGE_INITIAL_DXC_FRAC: f64 = 1e-3;
/// Dimensionless inverse mixing timescale enforcing homogenization in the core.
const EDGE_FULL_MIX_RATE: f64 = 1e10;
/// Relative mass floor below which cumulative flux is treated as zero.
const EDGE_ZERO_FLUX_REL: f64 = 1e-14;
/// Relative target-gradient threshold above which opposite-sign fallback is counted.
const EDGE_FALLBACK_GRAD_REL: f64 = 1e-12;

/// An edge at the end of an accepted step.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Past {
    age: f64,
    dt: f64,
    m: f64,
    m_prev: f64,
    /// Change of central hydrogen over the step.
    dxc: f64,
}

/// The first pass's record within a try.
#[derive(Debug, Clone, PartialEq)]
struct Try {
    age: f64,
    dt: f64,
    x0: Vec<f64>,
    m0: f64,
    passes: usize,
    m1: f64,
    xc1: f64,
    /// Per face: radiative with its own composition in the structure of
    /// every pass so far (the first is the step's start).
    radiative: Vec<bool>,
    /// Per face: own-composition `gradr - grad_ad` at the start of the try.
    own_ex_start: Vec<f64>,
}

/// Why [`EdgeMem::apply`] gives no edge.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum EdgeError {
    /// The inputs are not valid.
    Invalid(String),
    /// The edge would cross matter that is radiative with its own
    /// composition at the start of the step and in the structure of every
    /// pass so far. The matter outside a growing core holds more hydrogen
    /// and is more opaque than the core's, so what the core's composition
    /// makes convective is convective with its own: such an edge is not on
    /// the border of the core. The try fails, and a shorter step follows.
    NotConnected {
        /// The face crossed (surface first).
        face: usize,
        /// What the log says.
        detail: String,
    },
}

impl From<String> for EdgeError {
    fn from(m: String) -> Self {
        Self::Invalid(m)
    }
}

/// Memory of the edge between steps and passes.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct EdgeMem {
    past: Option<Past>,
    now: Option<Try>,
    /// Opposite-sign fallback faces counted in the most recent `apply` call.
    last_fallback_faces: usize,
    /// Opposite-sign fallback faces summed across all calls since start.
    fallback_faces_total: usize,
    /// `gradr / grad_ad - 1` at which the core stops growing (a setting, not
    /// part of the snapshot): MESA's `predictive_superad_thresh`, which ends
    /// the search that extends the core
    /// (`star/private/predictive_mix.f90:465-480`).
    superad: f64,
    /// Optional receipt handle for `predictive_superad_thresh` when a
    /// predictive-mixing set targets the hydrogen core (not part of the
    /// snapshot).
    receipts: Option<crate::receipts::ReceiptHandle>,
}

/// What the edge law reads: per face the radiative gradient, per cell the
/// opacity, `grad_ad` and `ln T`.
#[derive(Debug, Clone, Copy)]
pub struct EdgeInputs<'a> {
    /// `gradr` at each face (dimensionless).
    pub grad_rad: &'a [f64],
    /// Opacity of each cell (cm^2/g).
    pub kap: &'a [f64],
    /// `grad_ad` of each cell (dimensionless).
    pub grad_ad: &'a [f64],
    /// `ln T` of each cell (T in K).
    pub ln_t: &'a [f64],
    /// Overshooting of the core, where the case has it.
    pub over: Option<OverInputs<'a>>,
}

/// What exponential overshooting of the core reads.
#[derive(Debug, Clone, Copy)]
pub struct OverInputs<'a> {
    /// Its parameters.
    pub set: OvershootSet,
    /// `overshoot_D_min` (cm^2/s).
    pub d_min: f64,
    /// The scale height is at most the core's radius over this (0: no limit).
    pub alpha: f64,
    /// Mixing-length coefficient at each face (cm^2/s).
    pub d: &'a [f64],
    /// Radius of each face (cm).
    pub r: &'a [f64],
    /// `a` per unit coefficient at each face.
    pub per_d: &'a [f64],
    /// `ln P` of each cell (P in dyn/cm^2).
    pub ln_p: &'a [f64],
    /// Per-face gravitational constant (cm^3 g^-1 s^-2; empty:
    /// [`crate::consts::G`]).
    pub cgrav: &'a [f64],
}

/// Refuses overshooting the edge inside a cell does not do.
///
/// # Errors
/// Names the scheme or the value refused, and why.
pub fn check_overshoot(s: &OvershootSet) -> Result<(), String> {
    match s.scheme {
        Scheme::Step => {
            Err("cannot be used with step overshooting of a hydrogen core"
                .into())
        }
        Scheme::Other => Err(
            "cannot be used with 'other' overshooting of a hydrogen core"
                .into(),
        ),
        Scheme::Exponential if !(s.f.is_finite() && s.f >= MIN_OVERSHOOT_F) => {
            Err(format!(
                "overshoot_f = {} of a hydrogen core must be finite and >= \
                 {MIN_OVERSHOOT_F}: its tail is much thinner than a cell and \
                 would mix too much",
                s.f
            ))
        }
        Scheme::Exponential if !(s.f0.is_finite() && s.f0 > 0.0) => {
            Err(format!(
                "overshoot_f0 = {} of a hydrogen core must be finite and > 0",
                s.f0
            ))
        }
        Scheme::None | Scheme::Exponential => Ok(()),
    }
}

/// Mean of `exp((r' - r) / scale)` between `r + u` and `r + v`: the mean
/// resistance between two cell centres over that at the face `r`, for a
/// coefficient falling as `exp(-r' / scale)`.
///
/// # Errors
/// Returns an error if `scale` is non-finite or `<= 0`, or if `u`/`v` are
/// non-finite or `v <= u`.
fn mean_resistance(u: f64, v: f64, scale: f64) -> Result<f64, String> {
    if !(scale.is_finite() && scale > 0.0) {
        return Err(format!(
            "core_edge overshoot: scale must be finite and > 0, got {scale}"
        ));
    }
    if !(u.is_finite() && v.is_finite() && v > u) {
        return Err(format!(
            "core_edge overshoot: invalid resistance interval [{u}, {v}]"
        ));
    }
    Ok(
        scale * (spyres_math::exp(v / scale) - spyres_math::exp(u / scale))
            / (v - u),
    )
}

fn cbrt(v: f64) -> f64 {
    spyres_math::pow(v, 1.0 / 3.0)
}

impl OverInputs<'_> {
    /// Sets the coefficients `a` (g/s, `nz + 1`) of a core whose convective
    /// edge lies at mass `edge` (g), anywhere inside a cell; `m` are the face
    /// masses (g, `nz + 1`). A core of less than a cell and a fully
    /// convective star keep the plain coefficients.
    fn apply(
        &self,
        state: &State,
        m: &[f64],
        edge: f64,
        classes: &[MixClass],
        a: &mut [f64],
    ) -> Result<(), String> {
        let nz = state.dm.len();
        if edge <= m[nz - 1] || edge >= m[1] {
            return Ok(());
        }
        // Radius cubed is linear in mass inside a cell.
        let cube = |k: usize| {
            if k < nz {
                self.r[k] * self.r[k] * self.r[k]
            } else {
                0.0
            }
        };
        let c = (0..nz).rev().find(|&k| m[k] > edge).unwrap_or(0);
        let w = (edge - m[c + 1]) / (m[c] - m[c + 1]);
        let r_edge = cbrt(cube(c + 1) + w * (cube(c) - cube(c + 1)));
        // Pressure and density at the edge, linear in mass between centres.
        let mid = |k: usize| 0.5 * (m[k] + m[k + 1]);
        let i = if edge > mid(c) { c - 1 } else { c }.min(nz - 2);
        let w = (edge - mid(i + 1)) / (mid(i) - mid(i + 1));
        let at = |v: &[f64]| spyres_math::exp(v[i + 1] + w * (v[i] - v[i + 1]));
        let g = crate::cgrav::at(self.cgrav, c) * edge / (r_edge * r_edge);
        let mut hp = at(self.ln_p) / (at(&state.ln_rho) * g);
        if self.alpha > 0.0 {
            hp = hp.min(r_edge / self.alpha);
        }
        let r_ob = (r_edge - self.set.f0 * hp).max(self.r[nz - 1]);
        // `v^3` goes as the excess in efficient convection, so `D^3` is linear
        // between faces and falls to zero at the edge itself.
        let Some(mut j) = (c + 1..nz).find(|&k| self.d[k] > 0.0) else {
            return Ok(());
        };
        let third = |d: f64| d * d * d;
        let (mut r_out, mut d_out) = (r_edge, 0.0);
        while j + 1 < nz && self.r[j] > r_ob {
            (r_out, d_out) = (self.r[j], self.d[j]);
            j += 1;
        }
        let s = if r_out > self.r[j] {
            ((r_out - r_ob) / (r_out - self.r[j])).clamp(0.0, 1.0)
        } else {
            1.0
        };
        let d_ob = cbrt(third(d_out) + s * (third(self.d[j]) - third(d_out)));
        let start = self.set.d0 + self.set.delta0 * d_ob;
        let scale = 0.5 * self.set.f * hp;
        clear_outside(a, classes, c);
        let centre = |k: usize| cbrt(0.5 * (cube(k) + cube(k + 1)));
        for k in (1..nz).rev() {
            let r = self.r[k];
            if r <= r_ob {
                if a[k] <= 0.0 {
                    a[k] = start * self.per_d[k];
                }
                continue;
            }
            let (u, v) = (centre(k).max(r_ob) - r, centre(k - 1) - r);
            let d = start * spyres_math::exp((r_ob - r) / scale)
                / mean_resistance(u, v, scale)?;
            let own = if d > self.d_min {
                d * self.per_d[k]
            } else {
                0.0
            };
            if k > c {
                a[k] = own;
            } else if own > 0.0 {
                a[k] = own.max(a[k]);
            } else {
                break;
            }
        }
        Ok(())
    }
}

/// Removes the coefficients of the faces from `k` outward, which the plain
/// scheme mixed with the core; stops at any rotational mixing face and at a
/// semiconvective layer, which mix on their own.
fn clear_outside(a: &mut [f64], classes: &[MixClass], mut k: usize) {
    let own_mixing = |c: MixClass| {
        matches!(c, MixClass::Rotation | MixClass::Semiconvective)
    };
    while k > 0 && !own_mixing(classes[k]) && a[k] > 0.0 {
        a[k] = 0.0;
        k -= 1;
    }
}

/// Removes the coefficients of faces from `k_out` outward that the plain
/// scheme mixed with the core, stopping at rotational, semiconvective, or
/// thermohaline layers and at genuinely convective exterior faces
/// (`!rad_now[k] && classes[k] == MixClass::Convective` for `k < k_out`) so
/// cells outside `m1` continue mixing with their own neighbours.
fn clear_outside_of_core(
    a: &mut [f64],
    classes: &[MixClass],
    rad_now: &[bool],
    k_out: usize,
) {
    let own_mixing = |c: MixClass| {
        matches!(
            c,
            MixClass::Rotation
                | MixClass::Semiconvective
                | MixClass::Thermohaline
        )
    };
    let mut k = k_out;
    while k > 0 && !own_mixing(classes[k]) && a[k] > 0.0 {
        if k < k_out && !rad_now[k] && classes[k] == MixClass::Convective {
            break;
        }
        a[k] = 0.0;
        k -= 1;
    }
}

impl EdgeInputs<'_> {
    /// Mass (g) of the edge by the law, for hydrogen `x` per cell.
    fn law(&self, dm: &[f64], x: &[f64]) -> f64 {
        let nz = dm.len();
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + dm[k];
        }
        edge_law(&m, &self.excess(dm, flat_from(x)))
    }

    /// Per face: radiative (`gradr <= grad_ad`) with the composition the
    /// matter has.
    fn radiative(&self, dm: &[f64]) -> Vec<bool> {
        let mut out = vec![false; dm.len()];
        for k in 1..dm.len() {
            let w = dm[k] / (dm[k - 1] + dm[k]);
            out[k] = self.grad_rad[k]
                <= w * self.grad_ad[k - 1] + (1.0 - w) * self.grad_ad[k];
        }
        out
    }

    /// Own-composition `gradr - grad_ad` at each face (`NaN` at face 0).
    fn own_excess(&self, dm: &[f64]) -> Vec<f64> {
        let mut out = vec![f64::NAN; dm.len()];
        for k in 1..dm.len() {
            let w = dm[k] / (dm[k - 1] + dm[k]);
            out[k] = self.grad_rad[k]
                - (w * self.grad_ad[k - 1] + (1.0 - w) * self.grad_ad[k]);
        }
        out
    }

    /// `gradr - grad_ad` at each face with the core's composition on both
    /// sides. Mass, luminosity, pressure and temperature are continuous at
    /// the edge and are the face's own; a cell outside `flat..` takes the
    /// opacity and `grad_ad` of the core, continued in `ln T` from its
    /// outermost cells.
    fn excess(&self, dm: &[f64], flat: usize) -> Vec<f64> {
        let nz = dm.len();
        let p = flat.min(nz - 1);
        let q = (p..nz)
            .find(|&k| self.ln_t[k] - self.ln_t[p] >= EDGE_SLOPE_DLNT)
            .unwrap_or(nz - 1);
        let dt = self.ln_t[q] - self.ln_t[p];
        let slope = |u: f64, v: f64| {
            if dt > EDGE_SLOPE_DLNT_MIN {
                (v - u) / dt
            } else {
                0.0
            }
        };
        let sk =
            slope(spyres_math::log(self.kap[p]), spyres_math::log(self.kap[q]));
        let sg = slope(self.grad_ad[p], self.grad_ad[q]);
        let core = |k: usize| {
            if k >= flat {
                return (self.kap[k], self.grad_ad[k]);
            }
            let d = self.ln_t[k] - self.ln_t[p];
            (
                self.kap[p] * spyres_math::exp(sk * d),
                self.grad_ad[p] + sg * d,
            )
        };
        let mut y = vec![-1.0; nz];
        for k in 1..nz {
            let w = dm[k] / (dm[k - 1] + dm[k]);
            let own = w * self.kap[k - 1] + (1.0 - w) * self.kap[k];
            let ((k0, g0), (k1, g1)) = (core(k - 1), core(k));
            y[k] = self.grad_rad[k] * (w * k0 + (1.0 - w) * k1) / own
                - (w * g0 + (1.0 - w) * g1);
        }
        y
    }
}

impl EdgeMem {
    /// No edge yet, with growth stopping where `gradr / grad_ad - 1` falls to
    /// `superad` (negative values act as 0, `predictive_mix.f90:252`).
    #[must_use]
    pub fn new(superad: f64) -> Self {
        Self {
            superad: superad.max(0.0),
            ..Self::default()
        }
    }

    /// Attaches a receipt handle so [`Self::apply`] records the clamped
    /// `predictive_superad_thresh` actually used at the hydrogen core edge.
    #[must_use]
    pub fn with_receipts(
        mut self,
        receipts: Option<crate::receipts::ReceiptHandle>,
    ) -> Self {
        self.receipts = receipts;
        self
    }

    /// The accepted step's edge becomes the start of the next; a step
    /// accepted without the edge leaves none.
    pub fn accept(&mut self) {
        self.past = self.now.take().map(|t| Past {
            age: t.age + t.dt,
            dt: t.dt,
            m: t.m1,
            m_prev: t.m0,
            dxc: t.xc1 - t.x0[t.x0.len() - 1],
        });
    }

    /// Whether the last call was a second or later pass of its try.
    #[must_use]
    pub fn later_pass(&self) -> bool {
        self.now.as_ref().is_some_and(|t| t.passes > 1)
    }

    /// Mid-step core-edge mass coordinate (g): midpoint `0.5 * (m0 + m1)` of
    /// the active try, or the last accepted step's `m`; `None` before any edge
    /// has been recorded.
    #[must_use]
    pub fn core_mass_mid(&self) -> Option<f64> {
        self.now
            .as_ref()
            .map(|t| 0.5 * (t.m0 + t.m1))
            .or_else(|| self.past.as_ref().map(|p| p.m))
    }

    /// Opposite-sign fallback faces counted in the most recent `apply` call.
    #[must_use]
    pub const fn last_fallback_faces(&self) -> usize {
        self.last_fallback_faces
    }

    /// Opposite-sign fallback faces summed across all calls.
    #[must_use]
    pub const fn fallback_faces_total(&self) -> usize {
        self.fallback_faces_total
    }

    /// Whether the star has a convective core of hydrogen: at the start of
    /// the step, or by the law read in the first pass. Fixed for the try.
    #[must_use]
    pub fn has_core(
        &self,
        state: &State,
        x: &[f64],
        inputs: &EdgeInputs<'_>,
    ) -> bool {
        let nz = x.len();
        if nz < 2 || x[nz - 1] < X_MIN {
            return false;
        }
        let from = self.past.as_ref().is_some_and(|p| {
            p.m > 0.0
                && (p.age - state.age).abs()
                    <= EDGE_AGE_MATCH_REL * (state.age.abs() + p.dt)
        });
        from || inputs.law(&state.dm, x) > 0.0
    }

    /// A rejected try leaves the start as it was.
    pub fn reject(&mut self) {
        self.now = None;
        self.last_fallback_faces = 0;
    }

    /// Appends this edge memory to a restart snapshot.
    pub fn snapshot(&self, w: &mut Writer) {
        w.tag(self.past.is_some());
        if let Some(p) = &self.past {
            w.num(p.age).num(p.dt).num(p.m).num(p.m_prev).num(p.dxc);
        }
        w.tag(self.now.is_some());
        if let Some(t) = &self.now {
            w.num(t.age)
                .num(t.dt)
                .vec(&t.x0)
                .num(t.m0)
                .count(t.passes)
                .num(t.m1)
                .num(t.xc1)
                .vec(
                    &t.radiative
                        .iter()
                        .map(|v| f64::from(u8::from(*v)))
                        .collect::<Vec<f64>>(),
                )
                .vec(&t.own_ex_start);
        }
        w.count(self.last_fallback_faces)
            .count(self.fallback_faces_total);
    }

    /// Restores this edge memory from a restart snapshot.
    ///
    /// # Errors
    /// When the snapshot does not match [`EdgeMem::snapshot`].
    pub fn restore(&mut self, r: &mut Reader<'_>) -> Result<(), String> {
        let past = if r.tag()? {
            Some(Past {
                age: r.num()?,
                dt: r.num()?,
                m: r.num()?,
                m_prev: r.num()?,
                dxc: r.num()?,
            })
        } else {
            None
        };
        let now = if r.tag()? {
            Some(Try {
                age: r.num()?,
                dt: r.num()?,
                x0: r.vec()?,
                m0: r.num()?,
                passes: r.count()?,
                m1: r.num()?,
                xc1: r.num()?,
                radiative: r.vec()?.iter().map(|v| *v != 0.0).collect(),
                own_ex_start: r.vec()?,
            })
        } else {
            None
        };
        let last_fallback_faces = r.count()?;
        let fallback_faces_total = r.count()?;
        self.past = past;
        self.now = now;
        self.last_fallback_faces = last_fallback_faces;
        self.fallback_faces_total = fallback_faces_total;
        Ok(())
    }

    /// Replaces the convective coefficients `a` (g/s, `nz + 1`) in the core's
    /// edge zone; `x` is hydrogen of `state`, `classes` is each face's
    /// [`MixClass`], and `inputs` is what the edge law reads. Non-convective
    /// faces outside the core are never cleared. Returns the edge (g), or
    /// `None` where the plain scheme stays.
    /// # Errors
    /// Returns an error if exponential overshooting fails numerical
    /// validation, or if the edge is not on the core's border
    /// ([`EdgeError::NotConnected`]).
    #[allow(clippy::too_many_lines)]
    pub fn apply(
        &mut self,
        state: &State,
        x: &[f64],
        classes: &[MixClass],
        inputs: EdgeInputs<'_>,
        dt: f64,
        a: &mut [f64],
    ) -> Result<Option<f64>, EdgeError> {
        self.last_fallback_faces = 0;
        let nz = x.len();
        if nz < 2 || classes.len() != nz {
            return Ok(None);
        }
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + state.dm[k];
        }
        #[allow(clippy::float_cmp)]
        let later = self
            .now
            .as_ref()
            .is_some_and(|t| t.age == state.age && t.dt == dt);
        let xc = x[nz - 1];
        if xc < X_MIN {
            self.past = None;
            self.now = None;
            return Ok(None);
        }
        let x_max = x.iter().fold(0.0_f64, |u, v| u.max(*v));
        let flat = flat_from(x);
        let excess = inputs.excess(&state.dm, flat);
        // The neutral point, and where a growing core stops.
        let neutral = edge_law(&m, &excess);
        let stop = if self.superad > 0.0 {
            let raised: Vec<f64> = inputs
                .grad_ad
                .iter()
                .map(|g| g * (1.0 + self.superad))
                .collect();
            let raised = EdgeInputs {
                grad_ad: &raised,
                ..inputs
            };
            edge_law(&m, &raised.excess(&state.dm, flat))
        } else {
            neutral
        };
        if crate::diag::edge_probe() {
            let law = neutral;
            let k_edge = (1..nz).rev().find(|&k| m[k] >= law).unwrap_or(nz - 1);
            let k_lo = k_edge.saturating_sub(10).max(1);
            let k_hi = (k_edge + 10).min(nz - 1);
            let rad_now = inputs.radiative(&state.dm);
            // Going outward means decreasing k (k + 1 -> k): count an outer
            // core-edge zero only when excess FALLS across zero going outward
            // and the face just outside (k) is stable ('R').
            let mut zeros = 0_usize;
            let mut crossings = Vec::new();
            for k in (k_lo..k_hi).rev() {
                let falling = excess[k + 1] > 0.0 && excess[k] <= 0.0;
                let rising = excess[k + 1] <= 0.0 && excess[k] > 0.0;
                if falling || rising {
                    let dir = if falling { "FALLING" } else { "RISING" };
                    let out_state = if rad_now[k] { 'R' } else { 'C' };
                    if falling && rad_now[k] {
                        zeros += 1;
                    }
                    crossings.push(format!("{}->{k}:{dir}:{out_state}", k + 1));
                }
            }
            let zlabel = match zeros {
                0 => "NONE".to_owned(),
                1 => "ONE".to_owned(),
                n => format!("SEVERAL({n})"),
            };
            let k0 =
                if k_edge + 1 < nz && (m[k_edge] - m[k_edge + 1]).abs() > 0.0 {
                    (excess[k_edge] - excess[k_edge + 1])
                        / (m[k_edge] - m[k_edge + 1])
                } else {
                    f64::NAN
                };
            let vals: Vec<String> = (k_lo..=k_hi)
                .map(|k| {
                    let r = if rad_now[k] { 'R' } else { 'C' };
                    format!("{k}:{r}:{:+.3e}", excess[k])
                })
                .collect();
            crate::diag::set(
                "edge_probe",
                format!(
                    "model={} law={law:.6e} k_edge={k_edge} k0={k0:+.3e} \
                     zeros={zlabel} crossings=[{}] d_b=[{}]",
                    state.model_number,
                    crossings.join(","),
                    vals.join(",")
                ),
            );
        }
        if !later {
            let m0 = match &self.past {
                Some(p)
                    if (p.age - state.age).abs()
                        <= EDGE_AGE_MATCH_REL * (state.age.abs() + dt) =>
                {
                    p.m
                }
                _ => {
                    self.past = None;
                    stop
                }
            };
            self.now = Some(Try {
                age: state.age,
                dt,
                x0: x.to_vec(),
                m0,
                passes: 0,
                m1: m0,
                xc1: xc,
                radiative: vec![true; nz],
                own_ex_start: inputs.own_excess(&state.dm),
            });
        }
        let past = self.past;
        let Some(t) = self.now.as_mut() else {
            return Ok(None);
        };
        // The threshold stops growth; it never moves the edge inward.
        if let Some(rc) = &self.receipts {
            rc.take(
                "predictive_superad_thresh",
                crate::receipts::ReceiptValue::Float(self.superad),
                "EdgeMem::apply",
                "crates/spyres-next-star/src/edge.rs:748",
            );
        }
        let law = neutral.min(stop.max(t.m0));
        t.passes += 1;
        let rad_now = inputs.radiative(&state.dm);
        let own_ex_now = inputs.own_excess(&state.dm);
        for (was, &now) in t.radiative.iter_mut().zip(&rad_now) {
            *was &= now;
        }
        let xc0 = t.x0[nz - 1];
        let (m1, xc1) = if later {
            (law, xc)
        } else if let Some(p) = past {
            let w = (dt / p.dt).min(EDGE_EXTRAP_RATIO_CAP);
            let m1 = if law > 0.0
                && (law - p.m).abs() < EDGE_PREDICT_REL_GATE * p.m
            {
                p.m + w * (p.m - p.m_prev)
            } else {
                law
            };
            (m1, (xc + w * p.dxc).max(EDGE_XC_FLOOR_FRAC * xc))
        } else {
            (law, xc * (1.0 - EDGE_INITIAL_DXC_FRAC))
        };
        let m1 = m1.clamp(0.0, m[0]);
        t.m1 = m1;
        t.xc1 = xc1;
        #[allow(clippy::float_cmp)]
        let crossed_face = (m1 == law)
            .then(|| {
                // A face without excess is not crossed: `edge_law` stops at the
                // first outward zero where `excess <= 0.0`. Where
                // `excess[face] > 0.0` with core composition even though
                // `t.radiative[face]` was true on unmixed composition (e.g. a
                // thin radiative shell outside a growing core), allow the edge
                // to cross and mix that cell into the core, recording a
                // diagnostic with all three safety checks instead of failing.
                (1..nz).rev().find(|&k| {
                    m[k] > t.m0
                        && m[k] <= m1
                        && excess[k] > 0.0
                        && t.radiative[k]
                })
            })
            .flatten();
        let emit_crossed = |face: usize,
                            mode: &str,
                            fuel_ok: bool,
                            fuel_detail: String,
                            a_now: &[f64]| {
            let ex_in = (face + 1 < nz).then_some(excess[face + 1]);
            let ex_out = (face > 0).then(|| excess[face - 1]);
            let falls_outward = ex_in.is_none_or(|e| excess[face] < e)
                && ex_out.is_none_or(|e| e < excess[face]);
            let k_outside = (0..nz).rev().find(|&k| m[k] > m1);
            let m_kout = k_outside.map(|ko| m[ko]);
            let out_rad = k_outside.map(|ko| rad_now[ko]);
            let out_ex = k_outside.map(|ko| excess[ko]);
            let out_own_pre =
                k_outside.and_then(|ko| t.own_ex_start.get(ko).copied());
            let out_own_post = k_outside.map(|ko| own_ex_now[ko]);
            let a_out_nbr =
                k_outside.filter(|&ko| ko > 0).map(|ko| a_now[ko - 1]);
            let outside_stable =
                k_outside.is_none_or(|ko| excess[ko] <= 0.0 && rad_now[ko]);
            let tag = |ok: bool| if ok { "PASS" } else { "FAIL" };
            let fmt_opt = |v: Option<f64>| {
                v.map_or_else(|| "none".to_string(), |x| format!("{x:+.3e}"))
            };
            let fmt_mass = |v: Option<f64>| {
                v.map_or_else(|| "none".to_string(), |x| format!("{x:.6e}"))
            };
            let fmt_a = |v: Option<f64>| {
                v.map_or_else(|| "none".to_string(), |x| format!("{x:.3e}"))
            };
            let detail = format!(
                "core edge crossed radiative face: pass {} from {:.6e} g to {:.6e} g \
                 crosses face {face} at {:.6e} g (excess {:+.3e} > 0, mode={mode}); \
                 (1) excess_falls_outward={} (in={} face={:+.3e} out={}); \
                 (2) outside_stable={} (k_out={} m_kout={} out_rad={} out_ex={} own_ex_pre={} own_ex_post={} a_out_nbr={}); \
                 (3) no_upgradient_fuel={} ({fuel_detail})",
                t.passes,
                t.m0,
                m1,
                m[face],
                excess[face],
                tag(falls_outward),
                fmt_opt(ex_in),
                excess[face],
                fmt_opt(ex_out),
                tag(outside_stable),
                k_outside
                    .map_or_else(|| "none".to_string(), |ko| ko.to_string()),
                fmt_mass(m_kout),
                out_rad.map_or_else(|| "none".to_string(), |r| r.to_string()),
                fmt_opt(out_ex),
                fmt_opt(out_own_pre),
                fmt_opt(out_own_post),
                fmt_a(a_out_nbr),
                tag(fuel_ok),
            );
            crate::diag::set("edge_crossed_radiative", detail);
        };
        if let Some(o) = &inputs.over {
            // The strip left behind (or taken in) over the step is mixed for
            // half of it on average: the edge at the middle of the step.
            o.apply(state, &m, 0.5 * (t.m0 + m1), classes, a)?;
            if let Some(face) = crossed_face {
                let x_out = t.x0[face - 1];
                let x_in = t.x0[face];
                let dx = x_out - x_in;
                let a_face = a[face];
                let fuel_ok = a_face >= 0.0 && dx >= -1.0e-12;
                emit_crossed(
                    face,
                    "overshoot",
                    fuel_ok,
                    format!(
                        "X_out={x_out:.6e} X_in={x_in:.6e} dX={dx:+.3e} a={a_face:.3e}"
                    ),
                    a,
                );
            }
            crate::diag::set(
                "edge",
                format!(
                    "pass {} M0 {:.6e} M1 {:.6e} law {:.6e} flat {flat} \
                     overshoot f {}",
                    t.passes, t.m0, m1, law, o.set.f
                ),
            );
            return Ok(Some(m1));
        }
        let top = m1.max(t.m0);
        // Outermost cell of the zone: the one holding `top`.
        let k_out = (0..nz).rev().find(|&k| m[k] >= top).unwrap_or(0);
        let (lo, retreat) = (m1.min(t.m0), t.m0 > m1);
        let mut target = vec![0.0; nz];
        for k in k_out..nz {
            let (i, o) = (m[k + 1], m[k]);
            let seg = |a: f64, b: f64| (b.min(o) - a.max(i)).max(0.0);
            // Hydrogen the cell held outside the start edge.
            let held = seg(0.0, t.m0);
            let own = (t.x0[k] * state.dm[k] - held * xc0).max(0.0);
            let out0 = seg(t.m0, f64::INFINITY);
            let out1 = seg(top, f64::INFINITY);
            let mut h = seg(0.0, lo) * xc1;
            if retreat {
                let (u, v) = (m1.max(i), t.m0.min(o));
                if v > u {
                    let s = (0.5 * (u + v) - m1) / (t.m0 - m1);
                    h += (v - u) * (xc1 + (xc0 - xc1) * s);
                }
            } else {
                h += seg(t.m0, m1) * xc1;
            }
            if out0 > 0.0 {
                h += own * out1 / out0;
            }
            target[k] = h / state.dm[k];
        }
        // Largest coefficient outside the core edge: skip rotational mixing
        // faces so external rotational diffusion is preserved, matching the
        // prototype on all non-rotating stars.
        let mut big: f64 = 0.0;
        for k in k_out + 1..nz {
            let conv_a = if classes[k] != MixClass::Rotation {
                a[k]
            } else {
                0.0
            };
            big = big.max(conv_a).max(EDGE_FULL_MIX_RATE * state.dm[k] / dt);
        }
        clear_outside_of_core(a, classes, &rad_now, k_out);
        let mut flux = 0.0;
        let mut fallback_faces = 0_usize;
        let mut face_capture: Option<(f64, f64)> = None;
        for k in k_out..nz - 1 {
            flux += state.dm[k] * (t.x0[k] - target[k]);
            let d = target[k] - target[k + 1];
            if crossed_face == Some(k + 1) {
                face_capture = Some((flux, d));
            }
            if m[k + 1] <= lo && m[k] <= lo {
                // Both sides fully mixed.
                a[k + 1] =
                    a[k + 1].max(EDGE_FULL_MIX_RATE * state.dm[k + 1] / dt);
                continue;
            }
            a[k + 1] = if flux.abs() <= EDGE_ZERO_FLUX_REL * state.dm[k] {
                0.0
            } else if d * flux > 0.0 && (flux / d).is_finite() {
                (flux / d / dt).min(big)
            } else {
                if d.abs() > EDGE_FALLBACK_GRAD_REL * x_max {
                    fallback_faces += 1;
                }
                big
            };
        }
        if let Some(face) = crossed_face {
            let (flux_face, d_face) = face_capture.unwrap_or((0.0, 0.0));
            let x_out = t.x0[face - 1];
            let x_in = t.x0[face];
            let dx = x_out - x_in;
            // Both flanking cells of `face` lie inside the new core `m1` when
            // `m[face - 1] <= m1`, so `d = 0` by construction whether growing
            // or retreating; check `flux * dX >= 0` against the start of the
            // step. On the outermost partly-mixed face (`m[face] <= m1 < m[face - 1]`),
            // require `d * flux > 0` (or zero flux).
            let interior = m[face - 1] <= m1;
            let fuel_ok = if interior {
                flux_face * dx >= 0.0
            } else {
                flux_face.abs() <= EDGE_ZERO_FLUX_REL * state.dm[face - 1]
                    || d_face * flux_face > 0.0
            };
            emit_crossed(
                face,
                "edge",
                fuel_ok,
                format!(
                    "interior={interior} X_out={x_out:.6e} X_in={x_in:.6e} dX={dx:+.3e} \
                     flux={flux_face:+.3e} d={d_face:+.3e} a={:.3e}",
                    a[face]
                ),
                a,
            );
        }
        self.last_fallback_faces = fallback_faces;
        self.fallback_faces_total += fallback_faces;
        crate::diag::set(
            "edge",
            format!(
                "pass {} M0 {:.6e} M1 {:.6e} law {:.6e} k {k_out} \
                 flat {flat} fallback {fallback_faces}",
                t.passes, t.m0, m1, law
            ),
        );
        Ok(Some(m1))
    }
}

/// Outermost cell of the central run with the core's hydrogen.
fn flat_from(x: &[f64]) -> usize {
    let nz = x.len();
    let xc = x[nz - 1];
    let x_max = x.iter().fold(0.0_f64, |u, v| u.max(*v));
    (0..nz)
        .rev()
        .find(|&k| (x[k] - xc).abs() > FLAT * x_max)
        .map_or(0, |k| k + 1)
}

/// Mass (g) where the excess `y` first reaches zero going outward; `0`
/// without a convective centre.
fn edge_law(m: &[f64], y: &[f64]) -> f64 {
    let mut k = y.len() - 1;
    if y[k] <= 0.0 {
        return 0.0;
    }
    while k > 1 && y[k - 1] > 0.0 {
        k -= 1;
    }
    if k == 1 {
        return m[1];
    }
    m[k] + (m[k - 1] - m[k]) * y[k] / (y[k] - y[k - 1])
}

#[cfg(test)]
mod tests {
    use spyres_next_engine::state::SpeciesMajor;

    use super::*;

    fn state_of(dm: &[f64], x: &[f64], age: f64, dt: f64) -> State {
        let nz = dm.len();
        let mut comp = SpeciesMajor::zeros(1, nz);
        for (k, &v) in x.iter().enumerate() {
            comp.set(0, k, v);
        }
        State {
            dm: dm.to_vec(),
            ln_rho: vec![0.0; nz],
            ln_t: vec![16.0; nz],
            ln_r: vec![10.0; nz],
            lum: vec![1.0; nz],
            x: comp,
            age,
            dt,
            ..State::default()
        }
    }

    /// Implicit-diffusion solve `x - a*dt/dm * delta_x = x0` (tridiagonal).
    fn solve_implicit(dm: &[f64], a: &[f64], dt: f64, x0: &[f64]) -> Vec<f64> {
        let nz = dm.len();
        let mut lo = vec![0.0; nz];
        let mut up = vec![0.0; nz];
        for k in 1..nz {
            lo[k] = a[k] * dt / dm[k];
            up[k - 1] = a[k] * dt / dm[k - 1];
        }
        let mut c = vec![0.0; nz];
        let mut d = vec![0.0; nz];
        let mut ex_prev = 0.0;
        let mut piv_prev = 1.0;
        for k in 0..nz {
            let ex = 1.0 + lo[k] * (ex_prev / piv_prev);
            let piv = up[k] + ex;
            c[k] = up[k] / piv;
            let num = if k > 0 {
                x0[k] + lo[k] * d[k - 1]
            } else {
                x0[k]
            };
            d[k] = num / piv;
            ex_prev = ex;
            piv_prev = piv;
        }
        let mut x = vec![0.0; nz];
        x[nz - 1] = d[nz - 1];
        for k in (0..nz - 1).rev() {
            x[k] = d[k] + c[k] * x[k + 1];
        }
        x
    }

    fn linear_inputs(
        nz: usize,
        dm: &[f64],
        m_zero: f64,
    ) -> (Vec<f64>, Vec<f64>, Vec<f64>, Vec<f64>) {
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + dm[k];
        }
        let grad_ad = vec![0.4; nz];
        let kap = vec![1.0; nz];
        let ln_t: Vec<f64> = (0..nz).map(|k| 15.0 + 0.1 * k as f64).collect();
        // `grad_rad = 0.4 + (m_zero - m[k]) / m[0]` crosses `grad_ad` at `m_zero`.
        let grad_rad: Vec<f64> =
            (0..nz).map(|k| 0.4 + (m_zero - m[k]) / m[0]).collect();
        (grad_rad, kap, grad_ad, ln_t)
    }

    /// `gradr / grad_ad = 1.03 - 0.01 m`: neutral at `m = 3`, at a threshold
    /// of 0.005 at `m = 2.5` (closed form), both inside cells. The threshold
    /// stops a growing core, holds one that is past it and leaves the
    /// retreat to the neutral point; a negative one acts as none.
    #[test]
    fn the_centre_has_hydrogen_from_the_floor_up_and_only_there() {
        let below = f64::from_bits(X_MIN.to_bits() - 1);
        assert!(centre_has_hydrogen(&[0.0, X_MIN]));
        assert!(!centre_has_hydrogen(&[0.7, below]), "just below");
        assert!(!centre_has_hydrogen(&[0.7, 0.0]), "a shell only");
        assert!(!centre_has_hydrogen(&[f64::NAN]) && !centre_has_hydrogen(&[]));
    }

    #[test]
    fn the_threshold_stops_growth_and_never_shrinks_the_core() {
        let dm = vec![0.7; 8];
        let nz = dm.len();
        let (kap, grad_ad) = (vec![1.0; nz], vec![0.4; nz]);
        let ln_t: Vec<f64> = (0..nz).map(|k| 15.0 + 0.1 * k as f64).collect();
        let grad_rad: Vec<f64> = (0..nz)
            .map(|k| 0.4 * (1.03 - 0.01 * 0.7 * (nz - k) as f64))
            .collect();
        let inputs = EdgeInputs {
            grad_rad: &grad_rad,
            kap: &kap,
            grad_ad: &grad_ad,
            ln_t: &ln_t,
            over: None,
        };
        let x = vec![0.5; nz];
        let s = state_of(&dm, &x, 2.0, 1.0);
        let classes = vec![MixClass::Convective; nz];
        for (thresh, m0, exact) in [
            (0.005, 2.0, 2.5),
            (0.005, 2.8, 2.8),
            (0.005, 3.4, 3.0),
            (0.0, 2.0, 3.0),
            (0.0, 3.4, 3.0),
            (-0.1, 2.0, 3.0),
        ] {
            let mut edge = EdgeMem::new(thresh);
            edge.past = Some(Past {
                age: 2.0,
                dt: 1.0,
                m: m0,
                m_prev: m0,
                dxc: 0.0,
            });
            // The second pass reads the edge from the structure.
            let mut m1 = None;
            for _ in 0..2 {
                let mut a = vec![1.0e2; nz + 1];
                m1 = edge
                    .apply(&s, &x, &classes, inputs, 1.0, &mut a)
                    .expect("edge apply");
            }
            let m1 = m1.expect("an edge");
            assert!(
                (m1 - exact).abs() <= 1e-10,
                "threshold {thresh} from {m0}: {m1} vs {exact}"
            );
        }
    }

    #[test]
    fn core_edge_records_superad_thresh_receipt_clamped_at_zero() {
        use crate::receipts::{
            Claim, Expectation, ReceiptHandle, ReceiptValue,
        };
        let dm = vec![0.7; 8];
        let nz = dm.len();
        let (kap, grad_ad) = (vec![1.0; nz], vec![0.4; nz]);
        let ln_t: Vec<f64> = (0..nz).map(|k| 15.0 + 0.1 * k as f64).collect();
        let grad_rad: Vec<f64> = (0..nz)
            .map(|k| 0.4 * (1.03 - 0.01 * 0.7 * (nz - k) as f64))
            .collect();
        let inputs = EdgeInputs {
            grad_rad: &grad_rad,
            kap: &kap,
            grad_ad: &grad_ad,
            ln_t: &ln_t,
            over: None,
        };
        let x = vec![0.5; nz];
        let s = state_of(&dm, &x, 2.0, 1.0);
        let classes = vec![MixClass::Convective; nz];
        for (raw, want) in [(0.005, 0.005), (-0.1, 0.0)] {
            let rc = ReceiptHandle::new(vec![Expectation {
                group: "controls",
                name: "predictive_superad_thresh".to_owned(),
                value: ReceiptValue::Float(want),
                source: "test:1".to_owned(),
                waiting_on: None,
            }]);
            let mut edge = EdgeMem::new(raw).with_receipts(Some(rc.clone()));
            let mut a = vec![1.0e2; nz + 1];
            edge.apply(&s, &x, &classes, inputs, 1.0, &mut a)
                .expect("edge apply");
            assert!(matches!(
                rc.claim("predictive_superad_thresh"),
                Some(Claim::Taken {
                    routine: "EdgeMem::apply",
                    value: ReceiptValue::Float(v),
                    ..
                }) if (v - want).abs() <= 1e-15
            ));
            assert!(rc.verify_after_step1().expect("verified").is_some());
        }
    }

    /// Cells of `1e-5` in `ln T` at the edge, the core's outermost cell with
    /// an opacity off by 3e-5, as one kept from the last Newton iterate can
    /// be: the edge stays where `gradr = grad_ad` with the core's opacity.
    #[test]
    fn an_opacity_offset_of_one_cell_on_a_fine_mesh_does_not_move_the_edge() {
        let (n_out, n_fine, n_in) = (200_usize, 20, 200);
        let nz = n_out + n_fine + n_in;
        let mut dm = vec![1.0; nz];
        let mut ln_t = vec![0.0; nz];
        for k in 0..nz {
            // Zero at the outermost cell of the core, rising inward.
            let j = k as f64 - n_out as f64;
            ln_t[k] = if j <= 0.0 {
                0.02 * j
            } else if j < n_fine as f64 {
                dm[k] = 1e-3;
                3e-6 * j
            } else {
                3e-6 * n_fine as f64 + 2e-3 * (j - n_fine as f64)
            };
        }
        let kap_core = |t: f64| spyres_math::exp(-1.15 * t);
        let mut kap: Vec<f64> = ln_t.iter().map(|&t| kap_core(t)).collect();
        for v in &mut kap[..n_out] {
            *v *= 0.98;
        }
        kap[n_out] *= 1.0 + 3e-5;
        let grad_ad = vec![0.4; nz];
        // `gradr - grad_ad` with the core's opacity: 1e-5 at the core's
        // outermost cell, falling outward by 0.03 per unit `ln T`.
        let grad_rad: Vec<f64> = (0..nz)
            .map(|k| {
                let core = 0.4 + 1e-5 + 0.03 * ln_t[k];
                core * kap[k] / kap_core(ln_t[k])
            })
            .collect();
        let mut x = vec![0.7; nz];
        for v in &mut x[n_out..] {
            *v = 0.4;
        }
        let inputs = EdgeInputs {
            grad_rad: &grad_rad,
            kap: &kap,
            grad_ad: &grad_ad,
            ln_t: &ln_t,
            over: None,
        };
        let m = inputs.law(&dm, &x);
        let core: f64 = dm[n_out..].iter().sum();
        assert!(
            (m - core).abs() <= 2.0,
            "edge at {m}, core of {core}, star of {}",
            dm.iter().sum::<f64>()
        );
    }

    /// A second pass whose law reaches far outside the start edge: refused
    /// where the matter crossed was radiative throughout, taken where it is
    /// convective with its own composition.
    #[test]
    fn an_edge_across_matter_radiative_since_the_start_is_refused() {
        let nz = 40;
        let mut x = vec![0.7; nz];
        for v in &mut x[20..] {
            *v = 0.4;
        }
        let s = state_of(&vec![1.0; nz], &x, 10.0, 1.0);
        let (kap, grad_ad) = (vec![1.0; nz], vec![0.4; nz]);
        let ln_t: Vec<f64> = (0..nz).map(|k| 0.1 * k as f64).collect();
        let classes = vec![MixClass::Convective; nz];
        // First pass: core of 20 cells. Second: core of 30 cells by the
        // core's composition, from an opacity outside that is lower.
        let first: Vec<f64> =
            (0..nz).map(|k| if k < 20 { 0.3 } else { 0.5 }).collect();
        let run = |own_unstable: bool| {
            let mut e = EdgeMem::default();
            let mut a = vec![1.0; nz + 1];
            let i1 = EdgeInputs {
                grad_rad: &first,
                kap: &kap,
                grad_ad: &grad_ad,
                ln_t: &ln_t,
                over: None,
            };
            e.apply(&s, &x, &classes, i1, 1.0, &mut a).expect("first");
            let mut kap2 = kap.clone();
            let mut second = first.clone();
            for k in 10..20 {
                if own_unstable {
                    second[k] = 0.5;
                } else if k == 19 {
                    // Radiative as it is; excess = 0.29/0.6 - 0.4 = +0.0833
                    // (< excess[20] = +0.10), falling outward.
                    (second[k], kap2[k]) = (0.29, 0.6);
                } else {
                    // Strictly stable outside the crossed face (excess < 0);
                    // linear zero sits at m = 21.5, strictly between faces
                    // 19 (m = 21) and 18 (m = 22).
                    (second[k], kap2[k]) = (0.19, 0.6);
                }
            }
            let i2 = EdgeInputs {
                grad_rad: &second,
                kap: &kap2,
                ..i1
            };
            e.apply(&s, &x, &classes, i2, 1.0, &mut a)
        };
        assert!(run(true).is_ok());
        // A radiative face with excess > 0 under core composition is now
        // crossed and mixed into the core cleanly (no NotConnected error),
        // while a face with excess <= 0 still stops `edge_law` cleanly.
        crate::diag::enable(true);
        let _ = crate::diag::take();
        let crossed =
            run(false).expect("radiative face with excess > 0 allowed");
        assert!(crossed.is_some());
        let diags = crate::diag::take();
        crate::diag::enable(false);
        let msg = diags
            .iter()
            .find(|(k, _)| *k == "edge_crossed_radiative")
            .map(|(_, v)| v.as_str())
            .expect("edge_crossed_radiative diagnostic must be recorded");
        assert!(
            msg.contains("crosses face 19"),
            "expected face 19 in diagnostic, got: {msg}"
        );
        assert!(
            msg.contains("(1) excess_falls_outward=PASS")
                && msg.contains("(2) outside_stable=PASS")
                && msg.contains("(3) no_upgradient_fuel=PASS"),
            "expected all 3 checks PASS in diagnostic, got: {msg}"
        );
        assert!(
            msg.contains("m_kout=")
                && msg.contains("own_ex_pre=")
                && msg.contains("own_ex_post=")
                && msg.contains("interior="),
            "expected v3 fields in diagnostic, got: {msg}"
        );
    }

    /// An excess of 1e11 inside the edge and of -1e-3 outside puts the law's
    /// edge on the outer face to rounding, while the start of the step had it
    /// a little further in: nothing is crossed.
    #[test]
    fn an_edge_that_rests_on_a_radiative_face_is_not_refused() {
        let nz = 40;
        let x = vec![0.7; nz];
        let s = state_of(&vec![1.0; nz], &x, 10.0, 1.0);
        let (kap, grad_ad) = (vec![1.0; nz], vec![0.4; nz]);
        let ln_t: Vec<f64> = (0..nz).map(|k| 0.1 * k as f64).collect();
        let classes = vec![MixClass::Convective; nz];
        let grad = |inside: f64| -> Vec<f64> {
            (0..nz)
                .map(|k| if k < 20 { 0.399 } else { inside })
                .collect()
        };
        let (first, second) = (grad(1.0e9), grad(1.0e20));
        let mut e = EdgeMem::default();
        let mut a = vec![1.0; nz + 1];
        for g in [&first, &second] {
            let i = EdgeInputs {
                grad_rad: g,
                kap: &kap,
                grad_ad: &grad_ad,
                ln_t: &ln_t,
                over: None,
            };
            let m = e.apply(&s, &x, &classes, i, 1.0, &mut a);
            let m = m.expect("a resting edge").expect("a core");
            assert!((m - 21.0).abs() < 1e-9, "edge at {m}");
        }
    }

    #[test]
    fn edge_law_finds_exact_zero_of_synthetic_profile() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let mut m = vec![0.0; nz + 1];
        for k in (0..nz).rev() {
            m[k] = m[k + 1] + dm[k];
        }
        let m_star = 4.37;
        let y: Vec<f64> = (0..nz).map(|k| m_star - m[k]).collect();
        let got = edge_law(&m, &y);
        assert!(
            (got - m_star).abs() <= 1e-12 * m_star,
            "got {got} vs {m_star}"
        );
    }

    #[test]
    fn hydrogen_mass_is_conserved_to_rounding_over_step() {
        let nz = 10;
        let dm = vec![1.0e32; nz];
        let x_old = vec![0.7, 0.7, 0.65, 0.55, 0.45, 0.3, 0.3, 0.3, 0.3, 0.3];
        let dt = 1.0e13;
        let total = 1.0e33;

        for m_zero in [6.3e32, 3.4e32] {
            let s = state_of(&dm, &x_old, 0.0, dt);
            let (gr, kap, gad, lt) = linear_inputs(nz, &dm, m_zero);
            let inputs = EdgeInputs {
                grad_rad: &gr,
                kap: &kap,
                grad_ad: &gad,
                ln_t: &lt,
                over: None,
            };
            let classes = vec![MixClass::Convective; nz];
            let mut a = vec![1.0e30; nz + 1];
            let mut edge = EdgeMem::default();
            let got = edge
                .apply(&s, &x_old, &classes, inputs, dt, &mut a)
                .expect("edge apply");
            assert!(got.is_some());
            let x_new = solve_implicit(&dm, &a, dt, &x_old);
            let h0: f64 = dm.iter().zip(&x_old).map(|(m, x)| m * x).sum();
            let h1: f64 = dm.iter().zip(&x_new).map(|(m, x)| m * x).sum();
            assert!(
                (h1 - h0).abs() <= 1e-14 * h0,
                "m_zero={m_zero}: h0={h0:.16e} h1={h1:.16e}"
            );
            assert!(m_zero <= total);
        }
    }

    #[test]
    fn a_step_accepted_without_the_edge_leaves_no_edge_memory_behind() {
        let nz = 10;
        let (dm, x) = (vec![1.0; nz], vec![0.7; nz]);
        // Steps far below the age's matching tolerance: only clearing the
        // memory, not its age, can tell the old core from a new one.
        let (age, dt) = (1.0e16, 1.0);
        let classes = vec![MixClass::Convective; nz];
        let mut a = vec![1.0; nz + 1];
        let mut edge = EdgeMem::default();
        let (gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.3);
        let core = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
            over: None,
        };
        // The same star with a radiative centre.
        let low = vec![0.3; nz];
        let none = EdgeInputs {
            grad_rad: &low,
            ..core
        };
        let s = state_of(&dm, &x, age, dt);
        let m = edge
            .apply(&s, &x, &classes, core, dt, &mut a)
            .expect("edge");
        assert!(m.expect("a core") > 0.0);
        edge.accept();
        let s = state_of(&dm, &x, age + dt, dt);
        // The core just accepted counts as one at the start of the step,
        // also after a rejected try.
        assert!(edge.has_core(&s, &x, &none));
        edge.reject();
        assert!(edge.has_core(&s, &x, &none));
        // A step accepted without the edge.
        edge.accept();
        let s = state_of(&dm, &x, age + 2.0 * dt, dt);
        assert!(!edge.has_core(&s, &x, &none), "the old core is remembered");
        assert_eq!(edge.past, None);
        assert_eq!(edge.now, None);
    }

    #[test]
    fn growing_and_shrinking_core_match_fine_substepped_reference() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.6, 0.5, 0.35, 0.3, 0.3, 0.3, 0.3, 0.3];
        let classes = vec![MixClass::Convective; nz];

        for (m_start, m_end) in [(4.2, 6.2), (6.2, 4.2)] {
            let dt = 16.0;
            // Coarse single step using `m_start` as accepted start edge.
            let mut edge_c = EdgeMem::default();
            let s0 = state_of(&dm, &x0, 0.0, 1.0);
            let (gr0, kap0, gad0, lt0) = linear_inputs(nz, &dm, m_start);
            let mut a0 = vec![1.0e2; nz + 1];
            edge_c
                .apply(
                    &s0,
                    &x0,
                    &classes,
                    EdgeInputs {
                        grad_rad: &gr0,
                        kap: &kap0,
                        grad_ad: &gad0,
                        ln_t: &lt0,
                        over: None,
                    },
                    1.0,
                    &mut a0,
                )
                .expect("edge apply");
            edge_c.accept();
            let sc = state_of(&dm, &x0, 1.0, dt);
            let (grc, kapc, gadc, ltc) = linear_inputs(nz, &dm, m_end);
            let inputs_c = EdgeInputs {
                grad_rad: &grc,
                kap: &kapc,
                grad_ad: &gadc,
                ln_t: &ltc,
                over: None,
            };
            // Match the coupled engine's 2-pass step (pass 1 predicts from
            // `past.dxc`, pass 2 evaluates at `law = m_end` with `xc1 = xc`).
            let mut ac1 = vec![1.0e2; nz + 1];
            edge_c
                .apply(&sc, &x0, &classes, inputs_c, dt, &mut ac1)
                .expect("edge apply");
            let mut ac = vec![1.0e2; nz + 1];
            let mc = edge_c
                .apply(&sc, &x0, &classes, inputs_c, dt, &mut ac)
                .expect("edge apply")
                .expect("edge mass");
            let xc = solve_implicit(&dm, &ac, dt, &x0);

            // 16x fine substepped reference with linear edge motion.
            let n_sub = 16_usize;
            let h = dt / n_sub as f64;
            let mut edge_f = edge_c.clone();
            edge_f.past = Some(Past {
                age: 1.0,
                dt: h,
                m: m_start,
                m_prev: m_start,
                dxc: 0.0,
            });
            edge_f.now = None;
            let mut xf = x0.clone();
            let mut mf = m_start;
            for j in 0..n_sub {
                let frac = (j + 1) as f64 / n_sub as f64;
                let mj = m_start + frac * (m_end - m_start);
                let sj = state_of(&dm, &xf, 1.0 + j as f64 * h, h);
                let (grj, kapj, gadj, ltj) = linear_inputs(nz, &dm, mj);
                let inputs_j = EdgeInputs {
                    grad_rad: &grj,
                    kap: &kapj,
                    grad_ad: &gadj,
                    ln_t: &ltj,
                    over: None,
                };
                // Run both passes of the substep (pass 1 predicts, pass 2 uses
                // `law = mj`), matching the coupled engine; a single pass per
                // substep gets pinned inside EDGE_PREDICT_REL_GATE and then
                // extrapolates past `m_end`.
                let mut aj = vec![1.0e2; nz + 1];
                edge_f
                    .apply(&sj, &xf, &classes, inputs_j, h, &mut aj)
                    .expect("edge apply");
                let mut aj2 = vec![1.0e2; nz + 1];
                mf = edge_f
                    .apply(&sj, &xf, &classes, inputs_j, h, &mut aj2)
                    .expect("edge apply")
                    .expect("substep edge mass");
                xf = solve_implicit(&dm, &aj2, h, &xf);
                edge_f.accept();
            }

            assert!((mc - m_end).abs() <= 1e-12);
            assert!((mf - m_end).abs() <= 1e-12);
            let h_c: f64 = dm.iter().zip(&xc).map(|(m, x)| m * x).sum();
            let h_f: f64 = dm.iter().zip(&xf).map(|(m, x)| m * x).sum();
            assert!((h_c - h_f).abs() <= 1e-12 * h_f);

            // Derived cell-by-cell, central-X, and fuel-intake bounds:
            // - Shrinking (6.2 -> 4.2): both coarse and fine leave the same
            //   core composition (`1.85 / 6.0 = 0.30833333`), so diffs come
            //   only from finite `EDGE_FULL_MIX_RATE` (`1e10`) relaxation.
            // - Growing (4.2 -> 6.2): exact end state has `xc = (1.85 + 0.1)/6.2`
            //   and `x[3] = 0.8*0.5 + 0.2*xc`. On the substepped run, `target`
            //   in the partially swept edge cell `k=3` lags by at most the
            //   change in `xc` across `k=3` (`m=6.0 -> 6.2`), bounding every
            //   cell error by `dm_swept * (xc_end - xc_base) = 0.2 * 0.006183
            //   = 1.24e-3` (measured max `2.42e-4` at `k=3`, `4.04e-5` in core).
            let cell_bound = if m_end > m_start {
                let xc_base = 1.85 / 6.0;
                let xc_end = (1.85 + 0.2 * 0.5) / 6.2;
                0.2 * (xc_end - xc_base)
            } else {
                1.0e-7
            };
            for k in 0..nz {
                assert!(
                    (xc[k] - xf[k]).abs() <= cell_bound,
                    "m {m_start}->{m_end} cell {k}: xc={} xf={} bound={cell_bound:.3e}",
                    xc[k],
                    xf[k]
                );
            }
            assert!(
                (xc[nz - 1] - xf[nz - 1]).abs() <= cell_bound,
                "m {m_start}->{m_end} center X: {} vs {}",
                xc[nz - 1],
                xf[nz - 1]
            );
            // Fuel taken into the fully mixed inner core (`k=6..10`, mass 0..4).
            let fuel_c: f64 = (6..nz).map(|k| dm[k] * (xc[k] - x0[k])).sum();
            let fuel_f: f64 = (6..nz).map(|k| dm[k] * (xf[k] - x0[k])).sum();
            let core_inner_mass: f64 = (6..nz).map(|k| dm[k]).sum();
            assert!(
                (fuel_c - fuel_f).abs() <= core_inner_mass * cell_bound,
                "m {m_start}->{m_end} fuel: {fuel_c} vs {fuel_f}"
            );
            if m_end > m_start {
                let xc_exact = (1.85 + 0.2 * 0.5) / 6.2;
                let x3_exact = 0.8 * 0.5 + 0.2 * xc_exact;
                assert!((xc[nz - 1] - xc_exact).abs() <= 1.0e-6);
                assert!((xc[3] - x3_exact).abs() <= 1.0e-6);
            }
        }
    }

    #[test]
    fn snapshot_and_restore_repeat_edge_mem_bit_for_bit() {
        let nz = 8;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.6, 0.4, 0.3, 0.3, 0.3, 0.3];
        let classes = vec![MixClass::Convective; nz];
        let (gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.6);
        let inputs = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
            over: None,
        };
        let s = state_of(&dm, &x0, 2.0, 1.0);

        let mut edge = EdgeMem::default();
        let mut a1 = vec![1.0e2; nz + 1];
        edge.apply(&s, &x0, &classes, inputs, 1.0, &mut a1)
            .expect("edge apply");
        edge.accept();
        let mut w = Writer::default();
        edge.snapshot(&mut w);

        let s2 = state_of(&dm, &x0, 3.0, 1.0);
        let mut a_ref = vec![1.0e2; nz + 1];
        let m_ref = edge
            .apply(&s2, &x0, &classes, inputs, 1.0, &mut a_ref)
            .expect("edge apply");
        let fb_ref = edge.last_fallback_faces();

        // Advance and mutate, then restore and repeat.
        edge.accept();
        let mut restored = EdgeMem::default();
        let mut r = Reader::new(&w.0);
        restored.restore(&mut r).expect("restore");
        r.finish().expect("finish");

        let mut a_got = vec![1.0e2; nz + 1];
        let m_got = restored
            .apply(&s2, &x0, &classes, inputs, 1.0, &mut a_got)
            .expect("edge apply");
        assert_eq!(m_got.map(f64::to_bits), m_ref.map(f64::to_bits));
        assert_eq!(restored.last_fallback_faces(), fb_ref);
        assert_eq!(
            a_got.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),
            a_ref.iter().map(|v| v.to_bits()).collect::<Vec<_>>()
        );
    }

    /// Exponential overshooting with a start coefficient of 1e12 cm^2/s that
    /// does not depend on the convection.
    const OVER: OvershootSet = OvershootSet {
        scheme: Scheme::Exponential,
        zone_type: crate::overshoot::ZoneType::Any,
        zone_loc: crate::overshoot::ZoneLoc::Any,
        bdy_loc: crate::overshoot::BdyLoc::Any,
        f: 0.1,
        f0: 0.02,
        d0: 1.0e12,
        delta0: 0.0,
    };

    /// Radius (cm) at mass `m` (g) of a sphere of density 1 g/cm^3.
    fn sphere(m: f64) -> f64 {
        cbrt(3.0 * m / crate::consts::FOUR_PI)
    }

    #[test]
    fn overshoot_coefficient_is_the_exact_mean_over_the_exponential() {
        let nz = 40_u32;
        let m: Vec<f64> =
            (0..=nz).map(|k| 1.0e31 * f64::from(nz - k)).collect();
        let nz = nz as usize;
        let dm = vec![1.0e31; nz];
        let r: Vec<f64> = m[..nz].iter().map(|v| sphere(*v)).collect();
        let edge = 20.3e31;
        let d: Vec<f64> = (0..nz)
            .map(|k| if m[k] < edge { 1.0e13 } else { 0.0 })
            .collect();
        // A pressure so high that the limit sets the scale height.
        let (per_d, ln_p) = (vec![1.0; nz], vec![200.0; nz]);
        let o = OverInputs {
            set: OVER,
            d_min: 1.0e-2,
            alpha: 2.0,
            d: &d,
            r: &r,
            per_d: &per_d,
            ln_p: &ln_p,
            cgrav: &[],
        };
        let s = state_of(&dm, &vec![0.7; nz], 0.0, 1.0);
        let classes = vec![MixClass::Convective; nz];
        let mut a = d.clone();
        a.push(0.0);
        o.apply(&s, &m, edge, &classes, &mut a)
            .expect("overshoot apply");
        let hp = sphere(edge) / 2.0;
        let r_ob = sphere(edge) - OVER.f0 * hp;
        let at = |x: f64| {
            OVER.d0
                * spyres_math::exp(-2.0 * (x - r_ob).max(0.0) / (OVER.f * hp))
        };
        let centre = |k: usize| sphere(0.5 * (m[k] + m[k + 1]));
        let mut checked = 0;
        for k in (1..nz).filter(|&k| r[k] > r_ob && a[k] > 0.0) {
            // Distance over resistance between the centres, by Simpson's rule.
            let (lo, hi) = (centre(k).max(r_ob), centre(k - 1));
            let n = 2000;
            let h = (hi - lo) / f64::from(n);
            let sum: f64 = (0..=n)
                .map(|i| {
                    let w = match i {
                        0 => 1.0,
                        i if i == n => 1.0,
                        i if i % 2 == 1 => 4.0,
                        _ => 2.0,
                    };
                    w / at(lo + h * f64::from(i))
                })
                .sum();
            let exact = (hi - lo) / (sum * h / 3.0);
            // Simpson's own error: (h / scale)^4 / 180, below 1e-12 here.
            assert!(
                (a[k] / exact - 1.0).abs() < 1.0e-10,
                "face {k}: {} against {exact}",
                a[k]
            );
            checked += 1;
        }
        assert!(checked >= 10, "{checked} faces");
    }

    #[test]
    fn mixing_is_continuous_as_the_overshooting_edge_crosses_a_face() {
        let nz = 40_u32;
        let m: Vec<f64> =
            (0..=nz).map(|k| 1.0e31 * f64::from(nz - k)).collect();
        let nz = nz as usize;
        let dm = vec![1.0e31; nz];
        let r: Vec<f64> = m[..nz].iter().map(|v| sphere(*v)).collect();
        let per_d = vec![1.0e18; nz];
        let ln_p = vec![200.0; nz];
        let classes = vec![MixClass::Convective; nz];
        let x0: Vec<f64> = m[..nz].iter().map(|v| 0.3 + v / 1.0e33).collect();
        let s = state_of(&dm, &x0, 0.0, 1.0);
        let set = OvershootSet {
            d0: 0.0,
            delta0: 1.0,
            ..OVER
        };
        // Central hydrogen after a step of 1e6 s, for an edge at `edge`; the
        // convective coefficient falls to zero there as in the engine.
        let mixed = |edge: f64| {
            let d: Vec<f64> = (0..nz)
                .map(|k| 1.0e13 * cbrt((1.0 - m[k] / edge).max(0.0)))
                .collect();
            let o = OverInputs {
                set,
                d_min: 1.0e-2,
                alpha: 2.0,
                d: &d,
                r: &r,
                per_d: &per_d,
                ln_p: &ln_p,
                cgrav: &[],
            };
            let mut a: Vec<f64> =
                d.iter().zip(&per_d).map(|(u, v)| u * v).collect();
            a.push(0.0);
            o.apply(&s, &m, edge, &classes, &mut a)
                .expect("overshoot apply");
            solve_implicit(&dm, &a, 1.0e6, &x0)[nz - 1]
        };
        let face = 20.0e31;
        let step = |h: f64| mixed(face * (1.0 + h)) - mixed(face * (1.0 - h));
        let (wide, narrow) = (step(1.0e-2), step(1.0e-8));
        assert!(wide > 1.0e-4, "the edge does not matter: {wide:e}");
        assert!(
            narrow.abs() < 1.0e-3 * wide,
            "jump at the face: {narrow:e} against {wide:e}"
        );
    }

    #[test]
    fn semiconvective_layer_touching_the_edge_keeps_its_coefficients() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.65, 0.55, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3];
        // Edge at mass 4.4, inside cell 5; face 5 is its outer face.
        let (gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.4);
        let inputs = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
            over: None,
        };
        let s = state_of(&dm, &x0, 0.0, 1.0);
        let run = |classes: &[MixClass]| {
            let mut a = vec![5.0e3; nz + 1];
            let m = EdgeMem::default()
                .apply(&s, &x0, classes, inputs, 1.0, &mut a)
                .expect("edge apply")
                .expect("edge mass");
            assert!((m - 4.4).abs() <= 1e-12);
            a
        };
        // Faces 5, 4 and 3 semiconvective, touching the edge: all stay, and
        // so does the convective face 2 beyond them.
        let mut classes = vec![MixClass::Convective; nz];
        classes[3..=5].fill(MixClass::Semiconvective);
        assert_eq!(run(&classes)[2..=5], [5.0e3; 4]);
        // The same faces convective: cleared up to the surface.
        let a = run(&vec![MixClass::Convective; nz]);
        assert_eq!(a[1..=5], [0.0; 5]);
        // One convective face first: it is cleared, the layer stays.
        classes[5] = MixClass::Convective;
        assert_eq!(run(&classes)[2..=5], [5.0e3, 5.0e3, 5.0e3, 0.0]);
    }

    #[test]
    fn apply_stops_at_non_convective_face_and_counts_fallbacks() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.65, 0.55, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3];
        let (gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.4);
        let inputs = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
            over: None,
        };
        // Adjacent non-rotation faces (e.g. Overshoot/None) are cleared,
        // while the Rotation face and anything beyond it stay untouched.
        let mut classes = vec![MixClass::Convective; nz];
        classes[4] = MixClass::Overshoot;
        classes[3] = MixClass::Rotation;
        classes[2] = MixClass::Convective;
        let mut a = vec![5.0e3; nz + 1];
        let s = state_of(&dm, &x0, 0.0, 1.0);
        let mut edge = EdgeMem::default();
        edge.apply(&s, &x0, &classes, inputs, 1.0, &mut a)
            .expect("edge apply");
        assert_eq!(a[4], 0.0);
        assert_eq!(a[3], 5.0e3);
        assert_eq!(a[2], 5.0e3);

        // Real opposite-sign flux vs target gradient (|d| > 1e-12 * x_max)
        // triggers fallback and counts it: at k_out=5 (m in [4.0, 5.0],
        // law=4.4), target[5] < target[6] gives d < 0 while x0[5] > target[5]
        // gives flux > 0.
        let x_inv = vec![0.1, 0.2, 0.3, 0.4, 0.6, 0.75, 0.8, 0.8, 0.8, 0.8];
        let s_inv = state_of(&dm, &x_inv, 0.0, 1.0);
        let mut a_inv = vec![1.0; nz + 1];
        let mut edge_inv = EdgeMem::default();
        edge_inv
            .apply(&s_inv, &x_inv, &classes, inputs, 1.0, &mut a_inv)
            .expect("edge apply");
        assert!(edge_inv.last_fallback_faces() > 0);
        assert_eq!(
            edge_inv.fallback_faces_total(),
            edge_inv.last_fallback_faces()
        );

        // A flat core profile (|d| <= 1e-12 * x_max) does not count fallback.
        let x_flat = vec![0.7, 0.7, 0.7, 0.7, 0.7, 0.5, 0.5, 0.5, 0.5, 0.5];
        let s_flat = state_of(&dm, &x_flat, 0.0, 1.0);
        let mut a_flat = vec![1.0; nz + 1];
        let mut edge_flat = EdgeMem::default();
        edge_flat
            .apply(&s_flat, &x_flat, &classes, inputs, 1.0, &mut a_flat)
            .expect("edge apply");
        assert_eq!(edge_flat.last_fallback_faces(), 0);
    }

    #[test]
    fn check_overshoot_and_mean_resistance_reject_nan_and_degenerate_inputs() {
        assert!(check_overshoot(&OvershootSet {
            f: f64::NAN,
            ..OVER
        })
        .is_err());
        assert!(check_overshoot(&OvershootSet {
            f0: f64::NAN,
            ..OVER
        })
        .is_err());
        assert!(check_overshoot(&OvershootSet { f0: 0.0, ..OVER }).is_err());
        assert!(mean_resistance(1.0, 1.0, 1.0).is_err());
        assert!(mean_resistance(1.0, 2.0, 0.0).is_err());
        assert!(mean_resistance(1.0, 2.0, -1.0).is_err());
        assert!(mean_resistance(f64::NAN, 2.0, 1.0).is_err());
        assert!(mean_resistance(1.0, f64::NAN, 1.0).is_err());
        assert!(mean_resistance(1.0, 2.0, f64::NAN).is_err());
    }

    #[test]
    fn overshoot_exact_convergence_and_real_tail_sizes() {
        // Exercises our own `mean_resistance` (harmonic face conductance for
        // D(z) = D0 exp(-z / scale), scale = f H_P / 2 = w / 2) together with
        // `solve_implicit` across N = 200, 400, 800, 1600 vs N_ref = 16000 and
        // real-star tail cell sizes dr/w from a 7 Msun AGB envelope (2.66)
        // and a 16 Msun MS core (0.09..0.76, 1.16..2.30).
        let run_step = |n: usize, len: f64, w: f64, ratio: f64| -> (f64, f64) {
            let scale = 0.5 * w;
            let d0_h = ratio * w * w;
            let dz = len / n as f64;
            let mut dm = vec![dz; n + 1];
            dm[0] = 1.0e20;
            let mut x0 = vec![0.0; n + 1];
            x0[0] = 1.0;
            let mut a = vec![0.0; n + 2];
            let r0 = mean_resistance(0.0, 0.5 * dz, scale).expect("r0");
            a[1] = (d0_h / (0.5 * dz)) / r0;
            for k in 2..=n {
                let za = (k - 2) as f64 * dz + 0.5 * dz;
                let zb = za + dz;
                let rk = mean_resistance(za, zb, scale).expect("rk");
                a[k] = (d0_h / dz) / rk;
            }
            let x = solve_implicit(&dm, &a, 1.0, &x0);
            let mixed_mass: f64 = x[1..].iter().map(|xi| xi * dz).sum();
            if ratio <= 100.0 {
                // `a[1] * (x[0] - x[1])` cancels ~log10(a[1]) digits against
                // x[0] = 1.0 when `a[1]` is huge (e.g. ratio = 5.745e7), so
                // cross-check boundary flux directly only up to ratio = 100.
                let flux = a[1] * (x[0] - x[1]);
                assert!(
                    (mixed_mass - flux).abs() <= 1.0e-10 * mixed_mass.max(1.0)
                );
            }
            (mixed_mass, x[0])
        };

        let w = 1.0;
        for ratio in [0.1_f64, 1.0, 100.0] {
            let s0 = w / (ratio * w * w).sqrt();
            let zm = w * (1.0 / s0).ln();
            let len = (zm + 12.0).max(8.0) * w;
            let (f_ref, x0_ref) = run_step(16_000, len, w, ratio);
            assert!((x0_ref - 1.0).abs() <= 1.0e-10);
            let mut rel_errs = Vec::new();
            for n in [200_usize, 400, 800, 1600] {
                let (f_n, x0_n) = run_step(n, len, w, ratio);
                assert!((x0_n - 1.0).abs() <= 1.0e-10);
                rel_errs.push((f_n - f_ref).abs() / f_ref);
            }
            // Harmonic FV converges at 2nd order (~4x error drop per doubling).
            for pair in rel_errs.windows(2) {
                let order_ratio = pair[0] / pair[1];
                assert!(
                    (3.5..=4.5).contains(&order_ratio),
                    "ratio={ratio} errs={rel_errs:?} order_ratio={order_ratio}"
                );
            }
        }

        // Real-star tail dr/w sizes including a 7 Msun AGB envelope (dr/w=2.66,
        // dt/tau_mix=5.745e7) and a 16 Msun MS core (0.09..2.30).
        for ratio in [1.0_f64, 100.0, 5.745e7] {
            let s0 = w / (ratio * w * w).sqrt();
            let zm = w * (1.0 / s0).ln();
            let len = (zm + 18.0).max(12.0) * w;
            let (f_ref, _) = run_step(16_000, len, w, ratio);
            for dr_w in
                [0.09_f64, 0.25, 0.50, 0.76, 1.00, 1.16, 2.30, 2.60, 2.66]
            {
                let n = ((len / (dr_w * w)).round() as usize).max(10);
                let len_eff = n as f64 * dr_w * w;
                let (f_n, _) = run_step(n, len_eff, w, ratio);
                let rel = (f_n - f_ref).abs() / f_ref;
                eprintln!(
                    "OVERSHOOT_REAL_TAIL ratio={ratio:.3e} dr_w={dr_w:.2} n={n} flux_rel_err={rel:.3e}"
                );
                if dr_w <= 0.25 {
                    assert!(
                        rel < 2.0e-2,
                        "expected <2% flux error at dr/w={dr_w}, ratio={ratio}: {rel}"
                    );
                }
            }
        }
    }

    #[test]
    fn exterior_convective_zone_keeps_ordinary_mixing_outside_core() {
        let nz = 10;
        let dm = vec![1.0; nz];
        let x0 = vec![0.7, 0.7, 0.65, 0.55, 0.4, 0.3, 0.3, 0.3, 0.3, 0.3];
        // Edge at mass 4.4 inside cell 5 (`k_out = 5`, radiative face 5);
        // exterior faces 4 and 3 are genuinely convective (`grad_rad > grad_ad`).
        let (mut gr, kap, gad, lt) = linear_inputs(nz, &dm, 4.4);
        gr[4] = 0.55;
        gr[3] = 0.55;
        let inputs = EdgeInputs {
            grad_rad: &gr,
            kap: &kap,
            grad_ad: &gad,
            ln_t: &lt,
            over: None,
        };
        let s = state_of(&dm, &x0, 0.0, 1.0);
        let classes = vec![MixClass::Convective; nz];
        let mut a = vec![5.0e3; nz + 1];
        let m = EdgeMem::default()
            .apply(&s, &x0, &classes, inputs, 1.0, &mut a)
            .expect("edge apply")
            .expect("edge mass");
        assert!((m - 4.4).abs() <= 1e-12);
        assert_eq!(a[5], 0.0);
        assert_eq!(a[4], 5.0e3);
        assert_eq!(a[3], 5.0e3);
    }

    #[test]
    fn over_inputs_cgrav_matches_empty_and_scales_hp() {
        let nz = 40_u32;
        let m: Vec<f64> =
            (0..=nz).map(|k| 1.0e31 * f64::from(nz - k)).collect();
        let nz = nz as usize;
        let dm = vec![1.0e31; nz];
        let r: Vec<f64> = m[..nz].iter().map(|v| sphere(*v)).collect();
        let edge = 20.3e31;
        let d: Vec<f64> = (0..nz)
            .map(|k| if m[k] < edge { 1.0e13 } else { 0.0 })
            .collect();
        let per_d = vec![1.0; nz];
        let ln_p = vec![35.0; nz];
        let s = state_of(&dm, &vec![0.7; nz], 0.0, 1.0);
        let classes = vec![MixClass::Convective; nz];
        let run_case = |cgrav: &[f64], ln_p: &[f64]| {
            let o = OverInputs {
                set: OVER,
                d_min: 1.0e-2,
                alpha: 0.0,
                d: &d,
                r: &r,
                per_d: &per_d,
                ln_p,
                cgrav,
            };
            let mut a = d.clone();
            a.push(0.0);
            o.apply(&s, &m, edge, &classes, &mut a)
                .expect("overshoot apply");
            a
        };
        let g = crate::consts::G;
        let a_empty = run_case(&[], &ln_p);
        let a_g = run_case(&vec![g; nz], &ln_p);
        for (x, y) in a_empty.iter().zip(&a_g) {
            assert_eq!(x.to_bits(), y.to_bits());
        }
        // Doubling `cgrav` halves `Hp = P / (rho * g)`, matching halving `P`.
        let ln_p_half: Vec<f64> =
            ln_p.iter().map(|v| v - 2.0_f64.ln()).collect();
        let a_2g = run_case(&vec![2.0 * g; nz], &ln_p);
        let a_half_p = run_case(&[], &ln_p_half);
        assert_ne!(a_2g, a_empty, "cgrav scaling must affect overshoot");
        for (k, (x, y)) in a_2g.iter().zip(&a_half_p).enumerate() {
            let scale = x.abs().max(y.abs()).max(1.0);
            assert!(
                (x - y).abs() <= 1.0e-12 * scale,
                "face {k}: a_2g={x:e} a_half_p={y:e}"
            );
        }
    }
}
