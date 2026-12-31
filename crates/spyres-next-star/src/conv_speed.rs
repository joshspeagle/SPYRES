// SPDX-License-Identifier: GPL-3.0-or-later
//! The convective speed carried from one step to the next for
//! time-dependent convection (`#2225`, P4): MESA's `mlt_vc`.
//!
//! TDC relaxes each face's convective speed from its value at the start of
//! the step ([`crate::tdc`]), so the speed is state: a face field of the
//! [`State`] named [`MLT_VC`] (cm s^-1, entry `k` at the outer face of cell
//! `k`). During a try the trial's field holds the start speeds, which the
//! structure rows and the mixing read (MESA's `mlt_vc_old`,
//! `star/private/turb_support.f90:314-318`); at the end of the try the
//! structure writes the speeds of the solved trial
//! ([`crate::physics::StarStructure`]), so an accepted step carries them
//! and a retry starts again from the start state's. A state without the
//! field (a start model without speeds) runs `'Cox'` at every face for one
//! step and gains the field at its end, as MESA sets `have_mlt_vc` after
//! its first step (`star/private/evolve.f90:697-700`).
//!
//! The remesher moves the field as MESA's `do_interp_pt_val` moves
//! `mlt_vc` (`star/private/mesh_adjust.f90:245-248`, `:812-871`): a point
//! value at faces, a piecewise monotone cubic in the mass coordinate from
//! the surface with `0` at the centre, never negative ([`remap_faces`]).

use spyres_next_engine::error::{MicroError, SolveError};
use spyres_next_engine::state::{RemapPolicy, State, ZoneField};
use spyres_next_num::Real;

use crate::tdc::{TdcError, TdcKernel, TdcStep};

/// Name of the speed field (MESA's `mlt_vc`).
pub const MLT_VC: &str = "mlt_vc";

/// The component that writes the field.
pub const OWNER: &str = "star-structure";

/// No speed cap: MESA's default `max_conv_vel_div_csound = 1d99`
/// (`star/defaults/controls.defaults:3479`).
pub const NO_SPEED_CAP: f64 = 1e99;

/// The kernel the structure and the mixing take TDC through (the one place
/// it is chosen).
#[must_use]
pub fn kernel<R: Real>() -> TdcKernel<R> {
    crate::tdc::tdc::<R>
}

/// A TDC failure at face `zone` as a solve failure: recoverable, so the
/// step is retried shorter, as MESA fails the solver iteration
/// (`star/private/turb_support.f90:337-340`). The provider name says why.
#[must_use]
pub const fn failure(e: TdcError, zone: usize) -> SolveError {
    let provider = match e {
        TdcError::BadCall => "tdc (bad call)",
        TdcError::NoBracket => "tdc (no root bracket)",
        TdcError::NotConverged => "tdc (root not converged)",
        TdcError::AfZeroInSlopeSearch => "tdc (Af = 0 in the slope search)",
        TdcError::NonFinite => "tdc (non-finite input or result)",
    };
    SolveError::Micro(MicroError::OutOfDomain { provider, zone })
}

/// The field holding `values` (one per face, surface first).
#[must_use]
pub fn field(values: Vec<f64>) -> ZoneField {
    ZoneField {
        name: MLT_VC,
        owner: OWNER,
        policy: RemapPolicy::FacePoint,
        values,
    }
}

/// Writes `values` into the field of `state`, adding the field where the
/// state has none.
pub fn store(state: &mut State, values: Vec<f64>) {
    match state.fields.iter_mut().find(|f| f.name == MLT_VC) {
        Some(f) => f.values = values,
        None => state.fields.push(field(values)),
    }
}

/// A step's start speeds and residual scales, per face.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct TdcStart {
    vc: Vec<f64>,
    scale: Vec<f64>,
    dm: Vec<f64>,
    max_vel: Vec<f64>,
    moved: usize,
    /// The radiative-root hold ([`crate::tdc_hold`]); `None`: off.
    pub hold: Option<crate::tdc_hold::TdcHold>,
}

impl TdcStart {
    /// From the start state: its speeds and MESA's residual scale
    /// `max(|L_k|, 1e-3 max_j L_j)` (`turb_support.f90:320-327`, the
    /// start-of-step luminosities); `None` when the state carries no
    /// speeds.
    #[must_use]
    pub fn of(state: &State) -> Option<Self> {
        let vc = state.field(MLT_VC)?.values.clone();
        let l_max = state.lum.iter().fold(f64::NEG_INFINITY, |a, &l| a.max(l));
        let scale = state
            .lum
            .iter()
            .map(|l| l.abs().max(1e-3 * l_max))
            .collect();
        Some(Self {
            vc,
            scale,
            dm: state.dm.clone(),
            max_vel: Vec::new(),
            moved: 0,
            hold: None,
        })
    }

    /// Applies MESA's `max_conv_vel_div_csound` and
    /// `max_conv_vel_div_csound_maxq` (`micro.f90:96-100`,
    /// `turb_support.f90:271-278`) using cell sound speeds `cs` (cm s^-1)
    /// interpolated to each interior face `k`.
    ///
    /// # Errors
    /// Returns an error when the cap is active and `cs`/`dm` lengths differ
    /// from `nz`, or a cell sound speed or mass under `max_q` is non-finite
    /// or non-positive.
    pub fn with_vel_cap(
        mut self,
        cs: &[f64],
        max_div_cs: f64,
        max_q: f64,
    ) -> Result<Self, String> {
        if !(max_div_cs.is_finite() && max_div_cs < 1.0e90 && max_q >= 0.0) {
            return Ok(self);
        }
        let m_tot: f64 = self.dm.iter().sum();
        if !(m_tot.is_finite() && m_tot > 0.0) {
            return Ok(self);
        }
        let nz = self.vc.len();
        if cs.len() != nz || self.dm.len() != nz {
            return Err(format!(
                "max_conv_vel_div_csound: got cs.len()={} dm.len()={} \
                 for nz={nz}",
                cs.len(),
                self.dm.len()
            ));
        }
        let mut max_vel = vec![NO_SPEED_CAP; nz];
        let mut above = 0.0;
        for k in 0..nz {
            if k > 0 {
                let q_k = (m_tot - above) / m_tot;
                if q_k <= max_q {
                    let (dm_out, dm_in) = (self.dm[k - 1], self.dm[k]);
                    let (cs_out, cs_in) = (cs[k - 1], cs[k]);
                    if !(dm_out.is_finite()
                        && dm_out > 0.0
                        && dm_in.is_finite()
                        && dm_in > 0.0
                        && cs_out.is_finite()
                        && cs_out > 0.0
                        && cs_in.is_finite()
                        && cs_in > 0.0)
                    {
                        return Err(format!(
                            "max_conv_vel_div_csound: invalid face {k} \
                             (dm=({dm_out:e},{dm_in:e}), \
                             cs=({cs_out:e},{cs_in:e}))"
                        ));
                    }
                    let alfa = dm_out / (dm_out + dm_in);
                    let cs_face = alfa * cs_in + (1.0 - alfa) * cs_out;
                    max_vel[k] = cs_face * max_div_cs;
                }
            }
            above += self.dm[k];
        }
        self.max_vel = max_vel;
        Ok(self)
    }

    /// Returns the velocity cap (cm s^-1) at face `k`.
    #[must_use]
    pub fn vel_cap_at(&self, k: usize) -> f64 {
        self.max_vel.get(k).copied().unwrap_or(NO_SPEED_CAP)
    }

    /// Returns the count of faces where `vc_start > max_vel` (diagnostic).
    #[must_use]
    pub fn capped_start_faces(&self) -> usize {
        if self.max_vel.is_empty() {
            return 0;
        }
        self.vc
            .iter()
            .zip(self.max_vel.iter())
            .filter(|(&v, &cap)| v > cap)
            .count()
    }

    /// A step that runs `'Cox'` at every face: no face has a TDC context
    /// ([`TdcStart::step`] is `None` throughout). Published to the mixing
    /// in place of "nothing shared", so it does not fall back to the
    /// state's speeds ([`steps_from`]); MESA's `'Cox'` steps before
    /// `steps_before_use_TDC` (`star/private/evolve.f90:390-396`).
    #[must_use]
    pub fn cox() -> Self {
        Self::default()
    }

    /// Marks the faces a mass change moved: the outer cells whose mass
    /// differs between the start state and `trial_dm`. MESA falls back to
    /// `'Cox'` there (`check_if_must_fall_back_to_MLT`,
    /// `turb_support.f90:46-55`: faces above `k_const_mass` while the mass
    /// changes).
    pub fn set_moved(&mut self, trial_dm: &[f64]) {
        #[allow(clippy::float_cmp)]
        let last = self.dm.iter().zip(trial_dm).rposition(|(a, b)| a != b);
        self.moved = last.map_or(0, |k| k + 1);
    }

    /// The TDC context of face `k` over a step `dt` (s); `None` where MESA
    /// falls back to `'Cox'`: `dt <= 0` or a face the mass change moved
    /// (`turb_support.f90:229-234`). The surface face (MESA's `k = 1`)
    /// takes TDC: MESA's `k <= 0` there is the call that builds a model
    /// (`get_gradT`), not a face of the star.
    #[must_use]
    pub fn step(&self, k: usize, dt: f64) -> Option<TdcStep> {
        if dt <= 0.0 || k < self.moved || k >= self.vc.len() {
            return None;
        }
        Some(TdcStep {
            dt,
            vc_start: self.vc[k],
            scale: self.scale[k],
            max_conv_vel: self.vel_cap_at(k),
            prefer_rad: self.hold.as_ref().is_some_and(|h| h.is_held(k)),
        })
    }
}

/// The step's [`TdcStart`] as the structure computed it at the start of the
/// step, shared with the mixing so both evaluate a face with the same
/// start speeds, residual scales and moved faces (`#2225`).
pub type SharedStart = std::sync::Arc<std::sync::Mutex<Option<TdcStart>>>;

/// The context of every face of `state` over a step `dt` from the shared
/// start `shared` (the structure's, [`SharedStart`]), with the faces whose
/// mass moved found from `state`'s masses; from `state` itself
/// ([`steps_of`]) when nothing is shared yet.
#[must_use]
pub fn steps_from(
    shared: Option<&SharedStart>,
    state: &State,
    dt: f64,
) -> Vec<Option<TdcStep>> {
    let start = shared.and_then(|s| {
        s.lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .clone()
    });
    let Some(mut t) = start else {
        return steps_of(state, dt);
    };
    t.set_moved(&state.dm);
    (0..state.n_zones()).map(|k| t.step(k, dt)).collect()
}

/// The context of every face of `state` over a step `dt`, from the speeds
/// the state carries (the mixing's view, `crate::mixing`): `None` per face
/// as [`TdcStart::step`], and `None` throughout without speeds.
#[must_use]
pub fn steps_of(state: &State, dt: f64) -> Vec<Option<TdcStep>> {
    let nz = state.n_zones();
    TdcStart::of(state).map_or_else(
        || vec![None; nz],
        |t| (0..nz).map(|k| t.step(k, dt)).collect(),
    )
}

/// MESA's `interp_pm` slopes (`interp_1d/private/interp_1d_pm.f90`,
/// `mk_pmcub`, `nx >= 5`) at nodes `x` (strictly increasing) of values
/// `f`; also MESA's `mk_pmcub4` at four nodes.
pub(crate) fn pm_slopes(x: &[f64], f: &[f64]) -> Vec<f64> {
    let n = x.len();
    let h: Vec<f64> = (0..n - 1).map(|i| x[i + 1] - x[i]).collect();
    let s: Vec<f64> = (0..n - 1).map(|i| (f[i + 1] - f[i]) / h[i]).collect();
    let mut d = vec![0.0; n];
    for i in 1..n - 1 {
        let p = (s[i - 1] * h[i] + s[i] * h[i - 1]) / (h[i - 1] + h[i]);
        d[i] = (1.0_f64.copysign(s[i - 1]) + 1.0_f64.copysign(s[i]))
            * s[i - 1].abs().min(s[i].abs()).min(0.5 * p.abs());
    }
    let end = |s0: f64, s1: f64, h0: f64, h1: f64| {
        let p = s0 * (1.0 + h0 / (h0 + h1)) - s1 * h0 / (h0 + h1);
        if p * s0 <= 0.0 {
            0.0
        } else if p.abs() > 2.0 * s0.abs() {
            2.0 * s0
        } else {
            p
        }
    };
    d[0] = end(s[0], s[1], h[0], h[1]);
    d[n - 1] = end(s[n - 2], s[n - 3], h[n - 2], h[n - 3]);
    d
}

/// The face values `old` (entry `k` at the outer face of old cell `k`) of a
/// mesh of cell masses `old_dm` moved to the faces of a mesh of cell masses
/// `new_dm` with the same total: MESA's `do_interp_pt_val` with
/// `interp_pm` in the mass coordinate from the surface, the value `0` at
/// the centre, and negative results set to `0`. New face `j` with
/// `same[j] = Some(k)` is old face `k` (a kept face) and takes its value
/// unchanged.
///
/// # Errors
///
/// When the old mesh has fewer than four cells (MESA's small-mesh
/// variants are not transcribed) or the lengths disagree.
pub fn remap_faces(
    old_dm: &[f64],
    old: &[f64],
    new_dm: &[f64],
    same: &[Option<usize>],
) -> Result<Vec<f64>, String> {
    let n = old_dm.len();
    if old.len() != n || n < 4 || same.len() != new_dm.len() {
        return Err(format!(
            "face remap needs at least 4 cells and one value per face ({n} cells, {} values)",
            old.len()
        ));
    }
    // Nodes: the old faces and the centre, by mass from the surface.
    let mut x = Vec::with_capacity(n + 1);
    let mut acc = 0.0;
    for &dm in old_dm {
        x.push(acc);
        acc += dm;
    }
    x.push(acc);
    let mut f = old.to_vec();
    f.push(0.0);
    let d = pm_slopes(&x, &f);
    let mut out = Vec::with_capacity(new_dm.len());
    let mut m = 0.0;
    let mut i = 0;
    for (&dm, kept) in new_dm.iter().zip(same) {
        while i + 1 < n && x[i + 1] <= m {
            i += 1;
        }
        let v = if let Some(k) = *kept {
            old[k]
        } else {
            let (h, dx) = (x[i + 1] - x[i], m - x[i]);
            let s = (f[i + 1] - f[i]) / h;
            let c3 = (3.0 * s - 2.0 * d[i] - d[i + 1]) / h;
            let c4 = (d[i] + d[i + 1] - 2.0 * s) / (h * h);
            f[i] + dx * (d[i] + dx * (c3 + dx * c4))
        };
        out.push(v.max(0.0));
        m += dm;
    }
    Ok(out)
}

#[cfg(test)]
mod tests {
    use super::{pm_slopes, remap_faces, TdcStart};

    #[test]
    fn the_surface_face_takes_tdc_and_falls_back_only_without_a_step_or_where_mass_moved(
    ) {
        let t = TdcStart {
            vc: vec![3.0, 2.0, 1.0],
            scale: vec![1.0; 3],
            dm: vec![1.0; 3],
            max_vel: Vec::new(),
            moved: 0,
            hold: None,
        };
        assert_eq!(t.step(0, 1.0).map(|s| s.vc_start), Some(3.0));
        assert!(t.step(0, 0.0).is_none());
        let mut m = t.clone();
        m.set_moved(&[1.5, 1.0, 1.0]);
        assert!(m.step(0, 1.0).is_none());
        assert_eq!(m.step(1, 1.0).map(|s| s.vc_start), Some(2.0));
    }

    #[test]
    fn kept_faces_keep_their_value_and_new_faces_stay_within_their_neighbours()
    {
        let old_dm = [1.0, 2.0, 1.0, 3.0, 1.0];
        let old = [5.0, 4.0, 1.0, 1.0, 0.5];
        // Split cell 1 in two and merge cells 3 and 4.
        let new_dm = [1.0, 1.0, 1.0, 1.0, 4.0];
        let same = [Some(0), Some(1), None, Some(2), Some(3)];
        let v = remap_faces(&old_dm, &old, &new_dm, &same).unwrap();
        assert_eq!(v[0], 5.0);
        assert_eq!(v[1], 4.0);
        assert_eq!(v[3], 1.0);
        assert_eq!(v[4], 1.0);
        assert!(v[2] < 4.0 && v[2] > 1.0, "{}", v[2]);
    }

    #[test]
    fn the_cubic_reproduces_a_straight_line_and_never_goes_negative() {
        let x: Vec<f64> = (0..7).map(f64::from).collect();
        let f: Vec<f64> = x.iter().map(|v| 2.0 * v + 1.0).collect();
        assert!(pm_slopes(&x, &f).iter().all(|d| (d - 2.0).abs() < 1e-15));
        let old_dm = [1.0; 6];
        let old = [3.0, 0.0, 0.0, 2.0, 0.0, 0.0];
        let new_dm = [0.5; 12];
        let v = remap_faces(&old_dm, &old, &new_dm, &[None; 12]).unwrap();
        assert!(v.iter().all(|x| *x >= 0.0));
        assert_eq!(v[2], 0.0);
    }

    #[test]
    fn vel_cap_interpolates_csound_face_and_rejects_bad_inputs() {
        let mk = || TdcStart {
            vc: vec![1.0, 2.0, 3.0],
            scale: vec![1.0; 3],
            dm: vec![1.0, 3.0, 4.0],
            max_vel: Vec::new(),
            moved: 0,
            hold: None,
        };
        // Inactive cap accepts empty `cs`.
        let off = mk().with_vel_cap(&[], 1.0e99, 1.0).expect("cap off");
        assert!(off.max_vel.is_empty());
        // Active cap interpolates `csound_face(k)`: alfa = dm[k-1]/(dm[k-1]+dm[k]).
        let on = mk()
            .with_vel_cap(&[100.0, 200.0, 300.0], 0.5, 1.0)
            .expect("cap on");
        let want_1 = 0.5 * (0.25 * 200.0 + 0.75 * 100.0);
        let want_2 = 0.5 * ((3.0 / 7.0) * 300.0 + (4.0 / 7.0) * 200.0);
        assert!((on.vel_cap_at(1) - want_1).abs() <= 1e-12);
        assert!((on.vel_cap_at(2) - want_2).abs() <= 1e-12);
        // Short or non-positive `cs` errors loudly when active.
        assert!(mk().with_vel_cap(&[], 0.5, 1.0).is_err());
        assert!(mk().with_vel_cap(&[100.0, 200.0], 0.5, 1.0).is_err());
        assert!(mk().with_vel_cap(&[100.0, 0.0, 300.0], 0.5, 1.0).is_err());
        assert!(mk().with_vel_cap(&[100.0, -1.0, 300.0], 0.5, 1.0).is_err());
    }
}
