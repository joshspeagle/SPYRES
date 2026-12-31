// SPDX-License-Identifier: GPL-3.0-or-later
//! Rotation evolved by the run (`#2225`, rotation wiring): the settings
//! the case's intake hands the run, and the start's uniform rotation.
//!
//! MESA turns rotation on in `star_job` with `change_rotation_flag` (or
//! `change_initial_rotation_flag`) and `new_rotation_flag`, then sets a
//! uniform `omega` with `set_omega`, `set_initial_omega`,
//! `set_surface_rotation_v`, `set_initial_surface_rotation_v`,
//! `set_omega_div_omega_crit` or `set_initial_omega_div_omega_crit`
//! (`star/job/run_star_support.f90:2131-2188`), in that order, each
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
    /// `new_omega_div_omega_crit`, from `set_omega_div_omega_crit` or
    /// `set_initial_omega_div_omega_crit`: `omega = frac *
    /// omega_crit_avg_surf` (`run_star_support.f90:2167-2188`,
    /// `star_lib.f90:2349`).
    OmegaDivOmegaCrit(f64),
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
    /// When `st_follow` is on, whether species mixing in `split_step` uses
    /// the substep-duration-weighted mean `D_mix` accumulated during the
    /// premix `omega_first_half` (`STAR_SPECIES_D=follow`). Default `true`
    /// (`follow`); `false` (`start`) keeps the start-of-try `D_mix`.
    pub species_d_follow: bool,
    /// A near-ZAMS rotation start (`near_zams_relax_omega`,
    /// `near_zams_relax_omega_div_omega_crit`,
    /// `near_zams_relax_initial_surface_rotation_v`;
    /// `run_star_support.f90:1029-1064`): the run starts without rotation
    /// and turns it on after the first step on which `L_nuc / L` reaches
    /// `Lnuc_div_L_zams_limit` ([`crate::run::StopKind::NearZamsRotation`]),
    /// then relaxes it ([`crate::relax_omega::RelaxUniformOmega`]). `None`
    /// (default): rotation from the start.
    pub near_zams: Option<NearZams>,
    /// Start-time uniform-omega relaxation
    /// (`relax_initial_omega_div_omega_crit`;
    /// `run_star_support.f90:2624-2634`), run once right after
    /// `set_rotation_flag` on non-restart runs.
    pub relax_start: Option<StartRelaxOmega>,
}

/// Start-time uniform-omega relaxation ([`RotationRun::relax_start`]).
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct StartRelaxOmega {
    /// What the rotation is relaxed to.
    pub target: crate::relax_omega::OmegaTarget,
    /// `num_steps_to_relax_rotation`.
    pub num_steps: i64,
    /// `relax_omega_max_yrs_dt`.
    pub max_yrs_dt: f64,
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
            species_d_follow: true,
            near_zams: None,
            relax_start: None,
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
    /// As [`Self::start_rotation`], and when `start` is
    /// [`UniformOmega::OmegaDivOmegaCrit`] (call
    /// [`Self::start_rotation_with_omega_crit`] with the surface
    /// `omega_crit_avg_surf`).
    pub fn start_rotation_with_receipts(
        &self,
        state: &mut State,
        c: &RotationControls,
        receipts: Option<&crate::receipts::ReceiptHandle>,
    ) -> Result<(), String> {
        self.start_rotation_with_omega_crit(state, c, None, receipts)
    }

    /// As [`Self::start_rotation_with_receipts`], using `omega_crit_surf`
    /// (`s% omega_crit_avg_surf`, [`eval_start_omega_crit`]) when `start` is
    /// [`UniformOmega::OmegaDivOmegaCrit`].
    ///
    /// # Errors
    /// As [`Self::start_rotation`], and when `start` is
    /// [`UniformOmega::OmegaDivOmegaCrit`] with `omega_crit_surf == None`.
    pub fn start_rotation_with_omega_crit(
        &self,
        state: &mut State,
        c: &RotationControls,
        omega_crit_surf: Option<f64>,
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
            UniformOmega::OmegaDivOmegaCrit(frac) => {
                let oc = omega_crit_surf.ok_or_else(|| {
                    "rotation: set_omega_div_omega_crit / \
                     set_initial_omega_div_omega_crit requires surface \
                     omega_crit_avg_surf"
                        .to_owned()
                })?;
                frac * oc
            }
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
                UniformOmega::OmegaDivOmegaCrit(frac) => {
                    rc.take(
                        "new_omega_div_omega_crit",
                        ReceiptValue::Float(frac),
                        "start_rotation_with_receipts",
                        at,
                    );
                    rc.take(
                        "set_initial_omega_div_omega_crit",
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

/// Evaluates MESA's `s% omega_crit_avg_surf` (`star_surface_omega_crit`,
/// `star_lib.f90:2349`) on `state` with zero rotation (`set_rotation_flag`
/// applied to a temporary copy when `state.j_rot` is `None`), using `kap`
/// for the cell opacities.
///
/// # Errors
/// Returns an error if `cfg.surface` is not [`crate::surface::Surface::TTau`],
/// if opacity evaluation fails, or if
/// [`crate::rotation_relax::relax_surface_averages`] fails.
pub fn eval_start_omega_crit(
    cfg: &crate::recipe::StarConfig,
    state: &State,
    species: &crate::species::Species,
    kap: &spyres_next_micro::OracleKap,
    c: &RotationControls,
) -> Result<f64, String> {
    use spyres_next_micro::chunked::{eval_chunked, DEFAULT_CHUNK};
    let crate::surface::Surface::TTau(t) = &cfg.surface else {
        return Err(format!(
            "omega_crit_avg_surf is formed for the T_tau boundary only; \
             this run has {}",
            cfg.surface.describe()
        ));
    };
    let b = crate::physics::thermo_batch(species, state);
    let mut kap_out = spyres_next_engine::micro::KapOut::default();
    eval_chunked::<Exact, _>(
        &std::sync::Arc::new(kap.clone()),
        spyres_next_engine::micro::BatchKey::new(state.model_number, 7),
        &b,
        &mut kap_out,
        &mut Vec::new(),
        &mut spyres_next_num::CostCounters::default(),
        DEFAULT_CHUNK,
    )
    .map_err(|e| format!("omega_crit_avg_surf opacity: {e}"))?;
    let mut tmp;
    let s_ref = if state.j_rot.is_some() {
        state
    } else {
        tmp = state.clone();
        crate::rotation_relax::set_rotation_flag(&mut tmp);
        &tmp
    };
    let nz = s_ref.n_zones();
    let kap_vals = kap_out.kap.val.get(..nz).ok_or_else(|| {
        "omega_crit_avg_surf: fewer opacities than cells".to_owned()
    })?;
    let (avg, _) = crate::rotation_relax::relax_surface_averages::<Exact>(
        s_ref,
        kap_vals,
        t.tau_surf(),
        crate::consts::G,
        c,
        crate::rotation_surface::SurfAvgWindow::default(),
    )?;
    Ok(avg.omega_crit)
}

#[cfg(test)]
mod tests {
    use spyres_next_engine::state::{InnerBoundary, SpeciesMajor, State};
    use spyres_next_num::Exact;

    use super::{RotationRun, UniformOmega};
    use crate::rotation::RotationControls;

    fn sample_state() -> State {
        let mut x = SpeciesMajor::zeros(1, 2);
        x.set(0, 0, 1.0);
        x.set(0, 1, 1.0);
        State {
            model_number: 1,
            age: 0.0,
            dt: 1.0,
            ln_r: vec![11.0, 10.5],
            lum: vec![1.0e33, 0.5e33],
            ln_t: vec![13.0, 14.0],
            ln_rho: vec![-10.0, -5.0],
            x,
            dm: vec![1.0e30, 1.0e31],
            inner: InnerBoundary {
                m: 1.0e33,
                r: 1.0e9,
                l: 0.0,
            },
            j_rot: None,
            vel: None,
            u: None,
            fields: Vec::new(),
        }
    }

    #[test]
    fn start_rotation_omega_div_omega_crit_requires_and_applies_surface_value()
    {
        let run = RotationRun {
            start: Some(UniformOmega::OmegaDivOmegaCrit(0.2)),
            ..RotationRun::default()
        };
        let c = RotationControls::default();
        let mut s = sample_state();
        let err = run
            .start_rotation_with_omega_crit(&mut s, &c, None, None)
            .expect_err("must require surface omega_crit");
        assert!(err.contains("omega_crit"), "{err}");

        let mut s = sample_state();
        let oc = 5.0e-4;
        run.start_rotation_with_omega_crit(&mut s, &c, Some(oc), None)
            .expect("start rotation with omega_crit");
        let want = crate::rotation_relax::uniform_j_rot::<Exact>(
            &s,
            0.2 * oc,
            crate::consts::G,
            &c,
        );
        assert_eq!(s.j_rot.as_deref(), Some(want.as_slice()));
    }
}
