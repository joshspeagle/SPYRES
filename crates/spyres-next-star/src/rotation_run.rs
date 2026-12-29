// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation evolved by the run (`#2225`, rotation wiring): the settings
//! the case's intake hands the run, and the start's uniform rotation.
//!
//! MESA turns rotation on in `star_job` with `change_rotation_flag` (or
//! `change_initial_rotation_flag`) and `new_rotation_flag`, then sets a
//! uniform `omega` with `set_omega`, `set_initial_omega`,
//! `set_surface_rotation_v` or `set_initial_surface_rotation_v`
//! (`star/job/run_star_support.f90:2131-2165`), in that order, each
//! `set_uniform_omega` replacing the last.

use spyres_next_engine::state::State;
use spyres_next_num::{Exact, MathPolicy};

use crate::rotation::RotationControls;
use crate::rotation_coeffs::RotMixControls;

/// The uniform rotation a case gives its start.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum UniformOmega {
    /// `new_omega` (rad s^-1), from `set_omega` or `set_initial_omega`.
    Omega(f64),
    /// `new_surface_rotation_v` (km s^-1), from `set_surface_rotation_v`
    /// or `set_initial_surface_rotation_v`: `omega = v 1e5 / r(1)`
    /// (`run_star_support.f90:2150-2165`).
    SurfaceV(f64),
}

/// What the run reads to evolve rotation.
#[derive(Debug, Clone, PartialEq)]
pub struct RotationRun {
    /// The controls of the rotational mixing coefficients
    /// ([`crate::rotation_coeffs`]).
    pub mix: RotMixControls,
    /// The start's uniform rotation; `None`: `omega = 0` on every face
    /// (`set_rotation_flag`, `set_flags.f90:761-765`).
    pub start: Option<UniformOmega>,
    /// `premix_omega` (default on): half the step's angular-momentum
    /// transport before the structure solve, half after
    /// (`evolve.f90:648-650`, `struct_burn_mix.f90:241-245`).
    pub premix_omega: bool,
    /// `angular_momentum_error_warn` (default `5e-6`,
    /// `solve_omega_mix.f90:296-313`).
    pub j_error_warn: f64,
    /// `angular_momentum_error_retry` (default `1e-6`).
    pub j_error_retry: f64,
    /// `omega_function_weight` (default `0`): the mesh function
    /// `weight log10(max(1e-99, |omega|))` (`mesh_functions.f90:168,
    /// 257-260`).
    pub omega_function_weight: f64,
    /// Lab fault injection (`#2225`): the first `retry_fault` second
    /// halves of the angular-momentum transport fail after transporting,
    /// as a conservation retry does (`0`, none, by default), for the test
    /// that a retried try leaves nothing behind.
    pub retry_fault: u32,
    /// Whether the rotational coefficients follow `omega` within the
    /// transport of a step when the Spruit-Tayler mixing is on
    /// (`D_ST_factor > 0`; default on, [`crate::rotation_follow`],
    /// `#2394`). Off reproduces MESA's coefficients of the start of the
    /// try (lab setting `STAR_ST_FOLLOW=0`).
    ///
    /// Departure from MESA (#2394): MESA holds the coefficients of the
    /// start of the try over the whole transport.
    pub st_follow: bool,
    /// A near-ZAMS rotation start (`near_zams_relax_omega`,
    /// `near_zams_relax_omega_div_omega_crit`,
    /// `near_zams_relax_initial_surface_rotation_v`;
    /// `run_star_support.f90:1029-1064`): the run starts without rotation
    /// and turns it on after the first step on which `L_nuc / L` reaches
    /// `Lnuc_div_L_zams_limit` ([`crate::run::StopKind::NearZamsRotation`]),
    /// then relaxes it ([`crate::relax_omega::RelaxUniformOmega`]). `None`
    /// (default): rotation from the start.
    pub near_zams: Option<NearZams>,
}

/// A near-ZAMS rotation start ([`RotationRun::near_zams`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct NearZams {
    /// `Lnuc_div_L_zams_limit` (`controls.defaults`, `0.9`).
    pub lnuc_div_l_zams_limit: f64,
    /// What the rotation is relaxed to.
    pub target: crate::relax_omega::OmegaTarget,
    /// `num_steps_to_relax_rotation`.
    pub num_steps: i64,
    /// `relax_omega_max_yrs_dt`.
    pub max_yrs_dt: f64,
    /// `new_cumulative_energy_error` (erg), which the cumulative energy
    /// error is set to after the relax when
    /// `set_cumulative_energy_error_each_relax` (`relax.f90:4153-4154`);
    /// `None` when that is off, which the intake refuses.
    pub cumulative_energy_error: Option<f64>,
}

impl Default for RotationRun {
    /// MESA `26.4.1`'s defaults (`controls.defaults:4138-4153`).
    fn default() -> Self {
        Self {
            mix: RotMixControls::default(),
            start: None,
            premix_omega: true,
            j_error_warn: 5e-6,
            j_error_retry: 1e-6,
            omega_function_weight: 0.0,
            retry_fault: 0,
            st_follow: true,
            near_zams: None,
        }
    }
}

impl RotationRun {
    /// Turns rotation on in `state` (`set_rotation_flag`) and gives it the
    /// start's uniform rotation (`set_uniform_omega`,
    /// `hydro_rotation.f90:492-535`), with `w`, `i_rot` and `j_rot` formed
    /// under `c` on the state's radii and enclosed masses.
    ///
    /// # Errors
    /// A state that already carries `j_rot` (MESA's `set_rotation_flag`
    /// returns at once when the flag is already on, `set_flags.f90:759`;
    /// such a start is refused at intake), or a target that is not finite.
    pub fn start_rotation(
        &self,
        state: &mut State,
        c: &RotationControls,
    ) -> Result<(), String> {
        self.start_rotation_with_receipts(state, c, None)
    }

    /// As [`Self::start_rotation`], recording active uniform-rotation
    /// settings directly on `receipts` when supplied.
    ///
    /// # Errors
    /// As [`Self::start_rotation`].
    pub fn start_rotation_with_receipts(
        &self,
        state: &mut State,
        c: &RotationControls,
        receipts: Option<&crate::receipts::ReceiptHandle>,
    ) -> Result<(), String> {
        if self.near_zams.is_some() {
            // Rotation comes on after the step that reaches the limit.
            return Ok(());
        }
        if state.j_rot.is_some() {
            // A rotating start keeps its own `j_rot` (`read_model.f90:107-116`);
            // a uniform omega on top of it is not one of MESA's paths here.
            return match self.start {
                None => Ok(()),
                Some(_) => {
                    Err("rotation: the start already carries j_rot".into())
                }
            };
        }
        crate::rotation_relax::set_rotation_flag(state);
        let Some(start) = self.start else {
            return Ok(());
        };
        let omega = match start {
            UniformOmega::Omega(w) => w,
            UniformOmega::SurfaceV(v) => v * 1e5 / Exact::exp(state.ln_r[0]),
        };
        if !omega.is_finite() {
            return Err(format!("rotation: start omega {omega:e} not finite"));
        }
        state.j_rot = Some(crate::rotation_relax::uniform_j_rot::<Exact>(
            state,
            omega,
            crate::consts::G,
            c,
        ));
        if let Some(rc) = receipts {
            use crate::receipts::ReceiptValue;
            let at = "crates/spyres-next-star/src/rotation_run.rs:148";
            match start {
                UniformOmega::Omega(w) => {
                    rc.take(
                        "new_omega",
                        ReceiptValue::Float(w),
                        "start_rotation_with_receipts",
                        at,
                    );
                    rc.take(
                        "set_initial_omega",
                        ReceiptValue::Bool(true),
                        "start_rotation_with_receipts",
                        at,
                    );
                }
                UniformOmega::SurfaceV(v) => {
                    rc.take(
                        "new_surface_rotation_v",
                        ReceiptValue::Float(v),
                        "start_rotation_with_receipts",
                        at,
                    );
                    rc.take(
                        "set_initial_surface_rotation_v",
                        ReceiptValue::Bool(true),
                        "start_rotation_with_receipts",
                        at,
                    );
                }
            }
        }
        Ok(())
    }
}
