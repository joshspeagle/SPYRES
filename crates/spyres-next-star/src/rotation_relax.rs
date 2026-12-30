// SPDX-License-Identifier: GPL-3.0-or-later
//! Turning rotation on and relaxing it to a uniform rate (`#2225`,
//! rotation slice S2 step 6a): `set_rotation_flag`
//! (`star/private/set_flags.f90:748-804`), `set_uniform_omega`
//! (`hydro_rotation.f90:492-535`) and the per-model target of
//! `relax_omega_check_model` (`relax.f90:1309-1371`), with the surface
//! averages read on the current state (`set_i_rot(s, .false.)` then
//! `set_surf_avg_rotation_info`, `relax.f90:1338-1340`).
//!
//! The relaxation's own evolve loop (`do_internal_evolve`, `relax.f90:
//! 3905-4286`) and the near-ZAMS trigger are the run's (step 6b).

use spyres_next_engine::state::State;
use spyres_next_num::MathPolicy;

use crate::rotation::{
    enclosed_masses, i_rot, w_of_omega, RotationControls, RotationInfo,
};
use crate::rotation_surface::{
    surf_avg_rotation, SurfAvgRotation, SurfAvgWindow, SurfaceProfile,
};

/// `set_rotation_flag(id, .true.)` on a state without rotation
/// (`set_flags.f90:761-765`): `j_rot` (and so `omega`) zero on every face.
/// MESA also zeroes `D_omega`, `am_nu_rot` and the rotational mixing
/// arrays, which this engine does not hold.
pub fn set_rotation_flag(state: &mut State) {
    if state.j_rot.is_none() {
        state.j_rot = Some(vec![0.0; state.n_zones()]);
    }
}

/// `j_rot` (cm^2 s^-1) of `set_uniform_omega(omega)` on `state`
/// (`hydro_rotation.f90:503-508`), on the state's face radii and enclosed
/// masses ([`uniform_j_rot_on`]).
#[must_use]
pub fn uniform_j_rot<P: MathPolicy>(
    state: &State,
    omega: f64,
    cgrav: f64,
    c: &RotationControls,
) -> Vec<f64> {
    let r: Vec<f64> = state.ln_r.iter().map(|&v| P::exp(v)).collect();
    uniform_j_rot_on::<P>(&r, &enclosed_masses(state), omega, cgrav, c)
}

/// `set_uniform_omega(omega)` on faces of radius `r` (cm) and enclosed
/// mass `m` (g): per face, `w` from `omega` (`w_div_w_roche_omega`),
/// `i_rot` at that `w`, and `j_rot = i_rot omega`
/// (`use_xh_to_update_i_rot_and_j_rot`, `hydro_rotation.f90:382-397`).
/// MESA then zeroes `w` and forms the rotation information again from
/// `j_rot` (`:509, 532`), which this engine does wherever it reads it.
#[must_use]
pub fn uniform_j_rot_on<P: MathPolicy>(
    r: &[f64],
    m: &[f64],
    omega: f64,
    cgrav: f64,
    c: &RotationControls,
) -> Vec<f64> {
    r.iter()
        .zip(m)
        .map(|(&rk, &mk)| {
            let w = w_of_omega::<P>(rk, mk, omega, cgrav, c);
            i_rot::<P>(rk, w, c.simple_i_rot) * omega
        })
        .collect()
}

/// The surface averages of a rotating `state` as the relaxation reads
/// them, with `kap` the cells' opacities (cm^2 g^-1) and `tau_surface`
/// the optical depth at the surface face (`tau_factor * tau_base`):
/// `w`, `i_rot`, `omega` and `r_equatorial` formed from `j_rot` on the
/// state's radii (`set_i_rot(s, .false.)`, then `set_rotation_info(s,
/// .true.)` inside `set_surf_avg_rotation_info`), `T = exp(ln T)`, and
/// `rmid` by volume (`set_rmid`, `star_utils.f90:1052-1062`).
///
/// # Errors
///
/// A state without `j_rot`, `kap` of another length, and
/// [`surf_avg_rotation`]'s errors.
pub fn relax_surface_averages<P: MathPolicy>(
    state: &State,
    kap: &[f64],
    tau_surface: f64,
    cgrav: f64,
    c: &RotationControls,
    win: SurfAvgWindow,
) -> Result<(SurfAvgRotation, RotationInfo), String> {
    let r: Vec<f64> = state.ln_r.iter().map(|&v| P::exp(v)).collect();
    let t: Vec<f64> = state.ln_t.iter().map(|&v| P::exp(v)).collect();
    let faces = RelaxFaces {
        r: &r,
        m: &enclosed_masses(state),
        t: &t,
    };
    relax_surface_averages_on::<P>(
        state,
        faces,
        kap,
        tau_surface,
        cgrav,
        c,
        win,
    )
}

/// The face radii (cm), enclosed masses (g) and cell temperatures (K) that
/// [`relax_surface_averages_on`] reads in place of the state's own.
#[derive(Debug, Clone, Copy)]
pub struct RelaxFaces<'a> {
    /// Face radius `r` (cm).
    pub r: &'a [f64],
    /// Mass inside the face, `M_center` included (g).
    pub m: &'a [f64],
    /// Cell temperature `T` (K).
    pub t: &'a [f64],
}

/// [`relax_surface_averages`] with the face radii, enclosed masses and
/// cell temperatures of `faces`, and the rest from `state`.
///
/// # Errors
///
/// As [`relax_surface_averages`], and `faces` of another length.
pub fn relax_surface_averages_on<P: MathPolicy>(
    state: &State,
    faces: RelaxFaces<'_>,
    kap: &[f64],
    tau_surface: f64,
    cgrav: f64,
    c: &RotationControls,
    win: SurfAvgWindow,
) -> Result<(SurfAvgRotation, RotationInfo), String> {
    let j = state
        .j_rot
        .as_deref()
        .ok_or("relaxation of rotation: the state carries no j_rot")?;
    let nz = state.n_zones();
    let lens = [kap.len(), faces.r.len(), faces.m.len(), faces.t.len()];
    if lens.iter().any(|&n| n != nz) {
        return Err(format!(
            "relaxation of rotation: {lens:?} opacities, radii, masses and \
             temperatures for {nz} cells"
        ));
    }
    let RelaxFaces { r, m, t } = faces;
    let info = RotationInfo::form::<P>(r, m, j, cgrav, c);
    let rc3 = state.inner.r * state.inner.r * state.inner.r;
    let rmid: Vec<f64> = (0..nz)
        .map(|k| {
            let outer = r[k] * r[k] * r[k];
            let inner = if k + 1 < nz {
                r[k + 1] * r[k + 1] * r[k + 1]
            } else {
                rc3
            };
            P::pow(0.5 * (outer + inner), 1.0 / 3.0)
        })
        .collect();
    let p = SurfaceProfile {
        r,
        m,
        omega: &info.omega,
        j_rot: j,
        r_equatorial: &info.r_equatorial,
        dm: &state.dm,
        t,
        ln_t: &state.ln_t,
        ln_rho: &state.ln_rho,
        opacity: kap,
        rmid: &rmid,
        cgrav,
        tau_surface,
    };
    Ok((surf_avg_rotation::<P>(&p, win)?, info))
}

/// Temporary `#4802b` probe: computes `i_rot` and `r_equatorial` from the
/// What `relax_uniform_omega` relaxes to (`relax.f90:1342-1351`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum RelaxOmegaKind {
    /// `relax_to_new_omega`: `omega = target` (rad s^-1).
    Omega,
    /// `relax_to_new_omega_div_omega_crit`: `omega = target *
    /// omega_crit_avg_surf`.
    OmegaDivOmegaCrit,
}

/// One relaxation of `relax_uniform_omega` (`relax.f90:1233-1371`).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxOmega {
    /// What is relaxed.
    pub kind: RelaxOmegaKind,
    /// `target_value` (`rpar(1)`).
    pub target: f64,
    /// `num_steps_to_relax_rotation` (`ipar(2)`, at least 1).
    pub num_steps: i64,
    /// Model number when the relaxation started (`ipar(1)`).
    pub start_model: i64,
    /// `omega(1)` when it started (`rpar(2)`, rad s^-1).
    pub start_omega: f64,
}

/// What `relax_omega_check_model` decides after a relaxation step.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct RelaxOmegaStep {
    /// `new_omega`: the rate relaxed to (rad s^-1).
    pub new_omega: f64,
    /// `this_step_omega`: the uniform rate set on the model (rad s^-1).
    pub this_step_omega: f64,
    /// The relaxation ends after this model (`terminate`,
    /// `t_relax_finished_okay`); the rate is set all the same
    /// (`relax.f90:1355-1370`).
    pub last: bool,
}

impl RelaxOmega {
    /// `relax_omega_check_model` after the step to model `model`, whose
    /// surface `omega(1)` is `omega_surf` and surface average
    /// `omega_crit_avg_surf` is `omega_crit` (rad s^-1; read only for
    /// [`RelaxOmegaKind::OmegaDivOmegaCrit`]).
    #[must_use]
    pub fn check(
        &self,
        model: i64,
        omega_surf: f64,
        omega_crit: f64,
    ) -> RelaxOmegaStep {
        #[allow(clippy::cast_precision_loss)]
        let x = (model - self.start_model) as f64 / self.num_steps as f64;
        // `max(0d0, min(1d0, x))`.
        let frac = 0.0_f64.max(if x < 1.0 { x } else { 1.0 });
        let new_omega = match self.kind {
            RelaxOmegaKind::Omega => self.target,
            RelaxOmegaKind::OmegaDivOmegaCrit => self.target * omega_crit,
        };
        let this_step_omega =
            frac * new_omega + (1.0 - frac) * self.start_omega;
        let floor = if new_omega.abs() > 1e-10 {
            new_omega.abs()
        } else {
            1e-10
        };
        let last = model > self.start_model + self.num_steps + 50
            || (omega_surf - new_omega).abs() < 1e-4 * floor;
        RelaxOmegaStep {
            new_omega,
            this_step_omega,
            last,
        }
    }
}
