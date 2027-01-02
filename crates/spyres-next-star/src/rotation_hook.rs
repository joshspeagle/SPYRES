// SPDX-License-Identifier: GPL-3.0-or-later
//! The rotational part of MESA's `set_mixing_info` (`#2225`, rotation
//! wiring): after the `min_D_mix` floors, `D_mix_non_rotation = D_mix`,
//! the rotational coefficients ([`crate::rotation_coeffs`]) and the
//! hand-over of their `D_mix` to the mixing table
//! (`star/private/mix_info.f90:281-299`).
//!
//! The inputs MESA's `s%` arrays hold at that call are formed here from
//! the state, its microphysics and the table: `grad_density` and
//! `grad_temperature` as `set_grads` forms them
//! (`star/private/hydro_vars.f90:1033-1076`), the optical depth as
//! `get_tau` (`star/private/star_utils.f90:846-895`), `csound` as
//! `eval_csound` (`star_utils.f90:370-384`), `Cv` from the EOS and
//! `eps_nuc` with the reaction neutrinos from the network at the state.
//! MESA's `smoothed_brunt_B` is its `gradL_composition_term` under the
//! Ledoux criterion (`hydro_vars.f90:1078-1094`), which the mixing
//! already forms; without the Ledoux criterion the hook refuses.

// Local names follow MESA's (`dlnP`, `dlnd`, `dlnT`).
#![allow(clippy::similar_names)]

use std::sync::{Arc, Mutex};

use spyres_const::{MixingType, ONE_THIRD, PI4};
use spyres_next_engine::error::EngineError;
use spyres_next_engine::state::{Derived, State};
use spyres_next_num::MathPolicy;

use crate::mixinfo::MixTable;
use crate::mlt::MixClass;
use crate::rotation::{enclosed_masses, RotationInfo, StructureRotation};
use crate::rotation_coeffs::{
    rotation_mixing, RotMix, RotMixControls, RotMixInput, StPrevious,
};
use crate::species::StarNetwork;

/// What the omega transport of a try reads of the coefficients: MESA's
/// `am_nu_omega`, `am_nu_j` (cm^2 s^-1, per face, surface first) and the
/// Spruit-Tayler `D_ST`, `nu_ST` (for the next step's time smoothing),
/// with the try's `(age, dt)` bits they were formed for.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct RotationProducts {
    /// `(age, dt)` of the try, as bits.
    pub key: (u64, u64),
    /// `am_nu_omega` per face.
    pub am_nu_omega: Vec<f64>,
    /// `am_nu_j` per face.
    pub am_nu_j: Vec<f64>,
    /// `D_ES` per face.
    pub d_es: Vec<f64>,
    /// `D_ST` per face.
    pub d_st: Vec<f64>,
    /// `nu_ST` per face.
    pub nu_st: Vec<f64>,
    /// Start-of-try total `D_mix` (`cm^2 s^-1`, per face) for
    /// `STAR_SPECIES_D=follow`.
    pub d_mix: Vec<f64>,
    /// Start-of-try rotational `D_mix_rotation` (`cm^2 s^-1`, per face) for
    /// `STAR_SPECIES_D=follow`.
    pub d_mix_rotation: Vec<f64>,
    /// Cell opacities (`cm^2 g^-1`) cached only when `other_torque` is active
    /// so surface rotation averages (`omega_avg_surf`, `v_rot_avg_surf`) can
    /// be evaluated without recomputing opacity.
    pub opacity: Option<Vec<f64>>,
}

/// The rotational stage of the mixing table.
#[derive(Debug, Clone)]
pub struct RotationHook {
    /// The coefficients' controls.
    pub controls: RotMixControls,
    /// The EOS, whose cascade gives `Cv`.
    pub eos: Arc<spyres_next_eos::FastEos>,
    /// The network, for `eps_nuc` and its neutrinos.
    pub net: Arc<StarNetwork>,
    /// The opacity settings, for the conduction opacity.
    pub kap: spyres_next_micro::KapConfig,
    /// `tau(1) = tau_factor * tau_base` (`star_utils.f90:882`).
    pub tau_surf: f64,
    /// The first pass's products of the current try.
    pub products: Arc<Mutex<Option<RotationProducts>>>,
    /// MESA's `premix_omega`: half the step's transport of angular
    /// momentum before the structure solve ([`crate::omega_step`]).
    pub premix_omega: bool,
    /// The conservation limits of each transport call.
    pub j_limits: crate::omega_step::JLimits,
    /// The try's first half ([`FirstHalf`]).
    pub first_half: Arc<Mutex<Option<FirstHalf>>>,
    /// Second halves left to fail on purpose
    /// ([`crate::rotation_run::RotationRun::retry_fault`]).
    pub retry_fault: Arc<std::sync::atomic::AtomicU32>,
    /// The last cell microphysics with the state inputs it was formed
    /// from, reused while those are bit for bit the same (the tries of a
    /// step).
    cells: Arc<Mutex<Option<(CellInputs, CellMicro)>>>,
    /// Whether the `Cv` identity check has been logged.
    cv_logged: Arc<std::sync::atomic::AtomicBool>,
    /// MESA's `doing_relax`: no ST time smoothing while relaxing
    /// (`rotation_mix_info.f90:192`).
    pub doing_relax: bool,
    /// The ST start information for the time smoothing ([`StStart`]).
    st_start: Arc<Mutex<StStart>>,
    /// Whether the coefficients follow `omega` within the transport
    /// ([`crate::rotation_follow`], `#2394`): on when
    /// [`crate::rotation_run::RotationRun::st_follow`] and the
    /// Spruit-Tayler mixing (`D_ST_factor > 0`) are.
    pub follow: bool,
    /// When [`Self::follow`] is on, whether species mixing uses the
    /// substep-duration-weighted mean `D_mix` from `first_half`
    /// (`STAR_SPECIES_D=follow`).
    pub species_d_follow: bool,
    /// The try's held inputs, when [`Self::follow`] is on.
    kit: Arc<Mutex<Option<Arc<crate::rotation_follow::FollowKit>>>>,
    /// Optional explicit torque hook (`other_torque`, `cm^2 s^-2`).
    pub other_torque: Option<crate::hooks::OtherTorqueSlot>,
    /// `T_tau` surface parameters `(relation, tau_factor, tau_base)` used to
    /// form `r_phot_cm` when `other_torque` is active.
    pub phot_surface: Option<(crate::surface::TTauRelation, f64, f64)>,
    /// Live mass-change rate `mstar_dot` (`g s^-1`, stored as `f64::to_bits`).
    pub mstar_dot: Arc<std::sync::atomic::AtomicU64>,
    /// Smoothing controls for `smoothed_brunt_B` when computed under
    /// Schwarzschild (`calculate_Brunt_B = .true.`, `hydro_vars.f90:1079-1094`).
    pub brunt_b_smoothing: crate::ledoux::Smoothing,
}

/// One step's ST start information: `D_ST` and `nu_ST` of its last try
/// whose structure converged (MESA's `D_ST_start`, `nu_ST_start`, set
/// after `struct_burn_mix` converges, `struct_burn_mix.f90:191-199`), on
/// that try's mesh (`dq`), with the start age bits of its step.
#[derive(Debug, Clone)]
struct StInfo {
    step_age: u64,
    dq: Vec<f64>,
    d_st: Vec<f64>,
    nu_st: Vec<f64>,
}

/// The ST start information of the current and the previous step. A new
/// step moves the last step's information to `prev_mesh` (MESA's
/// `prev_mesh_D_ST_start` and `prev_mesh_dq`, copied at the start of a
/// step before the remesh, `evolve.f90:1859-1879`); a retry of the same
/// step keeps `prev_mesh`, and its converged try replaces `last`. The
/// hook is made new for each run, so the first step of a run has none
/// (`doing_first_model_of_run`).
#[derive(Debug, Default)]
struct StStart {
    last: Option<StInfo>,
    prev_mesh: Option<StInfo>,
}

impl StStart {
    /// A try of the step that starts at `age_bits` begins: the first try
    /// of a new step moves the last step's information to `prev_mesh`.
    /// Returns what the try's time smoothing reads.
    fn begin_try(&mut self, age_bits: u64) -> Option<StInfo> {
        if self.last.as_ref().is_some_and(|l| l.step_age != age_bits) {
            self.prev_mesh = self.last.take();
        }
        self.prev_mesh.clone()
    }

    /// A try's structure converged: its `D_ST`, `nu_ST` on its mesh
    /// become the step's start information.
    fn converged(&mut self, info: StInfo) {
        self.last = Some(info);
    }
}

/// What the time smoothing reads: the previous step's start information,
/// off without it (the first model of a run) and while relaxing
/// (`rotation_mix_info.f90:192-193`).
fn st_previous(pm: Option<&StInfo>, doing_relax: bool) -> StPrevious<'_> {
    pm.map_or(
        StPrevious {
            dq: &[],
            d_st_start: &[],
            nu_st_start: &[],
            active: false,
        },
        |pm| StPrevious {
            dq: &pm.dq,
            d_st_start: &pm.d_st,
            nu_st_start: &pm.nu_st,
            active: !doing_relax,
        },
    )
}

/// What a try's first half saw: the try's `(age, dt)` bits and the `j_rot`
/// bits before and after it. A later pass of the same try finds the
/// trial's `j_rot` as the first half left it and takes no second one; a
/// trial reset to the start (a retry at the same step) takes it again.
#[derive(Debug, Clone, PartialEq)]
pub struct FirstHalf {
    key: (u64, u64),
    before: Vec<u64>,
    after: Vec<u64>,
    species_d: Option<crate::omega_step::MeanSpeciesD>,
}

/// The bits of `ln rho`, `ln T` and the mass fractions a cell
/// microphysics evaluation reads.
type CellInputs = Vec<u64>;

fn cell_inputs(state: &State) -> CellInputs {
    let ns = state.x.n_species();
    let mut v = Vec::with_capacity(state.n_zones() * (2 + ns));
    for k in 0..state.n_zones() {
        v.push(state.ln_rho[k].to_bits());
        v.push(state.ln_t[k].to_bits());
        for sp in 0..ns {
            v.push(state.x.get(sp, k).to_bits());
        }
    }
    v
}

/// MESA's `smooth` (`star_utils.f90:1969-1980`), in place: each entry
/// reads the already smoothed entry before it.
fn smooth(dc: &mut [f64]) {
    let sz = dc.len();
    if sz < 2 {
        return;
    }
    dc[0] = (3.0 * dc[0] + dc[1]) / 4.0;
    for k in 1..sz - 1 {
        dc[k] = (dc[k - 1] + 2.0 * dc[k] + dc[k + 1]) / 4.0;
    }
    dc[sz - 1] = (dc[sz - 2] + 3.0 * dc[sz - 1]) / 4.0;
}

/// `grad_density` and `grad_temperature` of `set_grads`
/// (`hydro_vars.f90:1050-1076`) from the cell `ln Peos`, `ln rho` and
/// `ln T` (surface first, at least two cells).
#[must_use]
pub fn set_grads(
    ln_peos: &[f64],
    ln_d: &[f64],
    ln_t: &[f64],
) -> (Vec<f64>, Vec<f64>) {
    let nz = ln_peos.len();
    let diff = |v: &[f64]| -> Vec<f64> {
        let mut d = vec![0.0; nz];
        for k in 1..nz {
            d[k] = v[k - 1] - v[k];
        }
        d[0] = d[1];
        smooth(&mut d);
        d
    };
    let (dlnp, dlnd, dlnt) = (diff(ln_peos), diff(ln_d), diff(ln_t));
    // `safe_div_val` with its default limit (`star_utils.f90:4074-4089`).
    let safe = |x: f64, y: f64| if y.abs() < 1e-20 { 0.0 } else { x / y };
    let (mut gd, mut gt) = (vec![0.0; nz], vec![0.0; nz]);
    for k in 1..nz {
        if dlnp[k] < 0.0 {
            gd[k] = safe(dlnd[k], dlnp[k]);
            gt[k] = safe(dlnt[k], dlnp[k]);
        }
    }
    smooth(&mut gd);
    smooth(&mut gt);
    (gd, gt)
}

/// MESA's `rmid`, the middle of each cell by volume (`set_rmid`,
/// `star_utils.f90:1050-1062`), from the face radii `r` (cm) and the
/// inner boundary's `r_center`.
#[must_use]
pub fn rmid<P: MathPolicy>(r: &[f64], r_center: f64) -> Vec<f64> {
    let nz = r.len();
    let rc3 = r_center * r_center * r_center;
    (0..nz)
        .map(|k| {
            let r003 = r[k] * r[k] * r[k];
            let rp13 = if k + 1 < nz {
                r[k + 1] * r[k + 1] * r[k + 1]
            } else {
                rc3
            };
            P::pow(0.5 * (r003 + rp13), ONE_THIRD)
        })
        .collect()
}

/// MESA's `tau` at each cell's outer face (`get_tau`,
/// `star_utils.f90:846-895`): `tau_surf` at the surface, then the sum of
/// `dm kap / (4 pi rmid^2)` over the cells above, with `rmid` of
/// [`rmid`].
///
/// # Errors
/// A non-finite `dtau` (MESA's `ierr`).
pub fn tau_faces(
    rmid: &[f64],
    dm: &[f64],
    kap: &[f64],
    tau_surf: f64,
) -> Result<Vec<f64>, String> {
    let nz = rmid.len();
    if nz == 0 {
        return Ok(Vec::new());
    }
    let mut tau = vec![0.0; nz];
    tau[0] = tau_surf;
    for k in 1..nz {
        let dtau = dm[k - 1] * kap[k - 1] / (PI4 * rmid[k - 1] * rmid[k - 1]);
        if !dtau.is_finite() {
            return Err(format!("tau: dtau {dtau} at cell {k}"));
        }
        tau[k] = tau[k - 1] + dtau;
    }
    // MESA also forms and checks the innermost cell's `dtau` (`:888-889`).
    let k = nz - 1;
    let dtau = dm[k] * kap[k] / (PI4 * rmid[k] * rmid[k]);
    if !dtau.is_finite() {
        return Err(format!("tau: dtau {dtau} at cell {nz}"));
    }
    Ok(tau)
}

/// Per cell: `eps_nuc`, `eps_nuc_neu_total` (erg g^-1 s^-1) and `Cv`
/// (erg g^-1 K^-1).
type CellMicro = (Vec<f64>, Vec<f64>, Vec<f64>);

fn hook_error(message: String) -> EngineError {
    EngineError::Component {
        component: "star-rotation-mixing",
        message,
    }
}

/// Maps an error from [`crate::omega_step::solve_omega_mix_with_torque`] or
/// [`crate::omega_step::solve_omega_mix_with_torque_and_species`] into an
/// [`EngineError`].
///
/// Convergence and matrix-solve failures marked `"(retry)"` by
/// [`crate::omega_mix`] (`solve_omega_mix.f90:194-198, 219-224, 248-252`:
/// iteration caps and zero tridiagonal pivots) return recoverable
/// [`spyres_next_engine::error::SolveError::Diverged`] so the engine retries at
/// a shorter timestep, matching [`crate::omega_step::check_j`] and lab fault
/// injection. All other errors (structural mismatches, missing `j_rot`,
/// non-finite `omega`, invalid torque inputs) remain fatal
/// [`EngineError::Component`].
fn omega_mix_error(message: String) -> EngineError {
    if message.contains("(retry)") {
        crate::diag::set("omega_mix", format!("retry: {message}"));
        EngineError::Solve(spyres_next_engine::error::SolveError::Diverged {
            iteration: 0,
            detail: Some(message),
        })
    } else {
        hook_error(message)
    }
}

fn mixing_type(c: MixClass) -> MixingType {
    match c {
        MixClass::None => MixingType::NoMixing,
        MixClass::Convective => MixingType::ConvectiveMixing,
        MixClass::Overshoot => MixingType::OvershootMixing,
        MixClass::Semiconvective => MixingType::SemiconvectiveMixing,
        MixClass::Thermohaline => MixingType::ThermohalineMixing,
        MixClass::Rotation => MixingType::RotationMixing,
        MixClass::Minimum => MixingType::MinimumMixing,
        MixClass::Crystallized => MixingType::Crystallized,
        MixClass::PhaseSeparation => MixingType::PhaseSeparationMixing,
    }
}

impl RotationHook {
    /// A hook with no products yet.
    #[must_use]
    pub fn new(
        run: &crate::rotation_run::RotationRun,
        eos: Arc<spyres_next_eos::FastEos>,
        net: Arc<StarNetwork>,
        kap: spyres_next_micro::KapConfig,
        tau_surf: f64,
    ) -> Self {
        Self {
            controls: run.mix.clone(),
            eos,
            net,
            kap,
            tau_surf,
            products: Arc::default(),
            premix_omega: run.premix_omega,
            j_limits: crate::omega_step::JLimits {
                warn: run.j_error_warn,
                retry: run.j_error_retry,
            },
            first_half: Arc::default(),
            retry_fault: Arc::new(std::sync::atomic::AtomicU32::new(
                run.retry_fault,
            )),
            cells: Arc::default(),
            cv_logged: Arc::default(),
            doing_relax: false,
            st_start: Arc::default(),
            follow: run.st_follow && run.mix.d_st_factor > 0.0,
            species_d_follow: run.species_d_follow,
            kit: Arc::default(),
            other_torque: None,
            phot_surface: None,
            mstar_dot: Arc::new(std::sync::atomic::AtomicU64::new(
                0.0_f64.to_bits(),
            )),
            brunt_b_smoothing: crate::ledoux::Smoothing::default(),
        }
    }

    /// Computes MESA's `omega_avg_surf`, `v_rot_avg_surf`, and `r_phot_cm`
    /// (`set_surf_avg_rotation_info`, `hydro_rotation.f90:588-739`) when
    /// `other_torque` is active.
    fn torque_surface<P: MathPolicy>(
        &self,
        state: &State,
        rot: &StructureRotation,
        p: &RotationProducts,
    ) -> Result<Option<crate::omega_step::TorqueSurface>, EngineError> {
        if self.other_torque.is_none() {
            return Ok(None);
        }
        let kap = p.opacity.as_deref().ok_or_else(|| {
            hook_error(
                "omega mix: missing cached opacity for other_torque surface \
                 averages"
                    .into(),
            )
        })?;
        let (avg, _) = crate::rotation_relax::relax_surface_averages::<P>(
            state,
            kap,
            self.tau_surf,
            spyres_next_micro::consts::STANDARD_CGRAV,
            &rot.controls,
            crate::rotation_surface::SurfAvgWindow::default(),
        )
        .map_err(hook_error)?;
        let r_surf = P::exp(state.ln_r[0]);
        let r_phot_cm = match self.phot_surface {
            Some((rel, tau_factor, tau_base)) if tau_factor < 1.0 => {
                crate::photosphere::phot_profile::<P>(
                    state,
                    kap,
                    rel,
                    (tau_factor, tau_base),
                    false,
                )
                .map_err(hook_error)?
                .ratio
                    * r_surf
            }
            _ => r_surf,
        };
        Ok(Some(crate::omega_step::TorqueSurface {
            omega_avg_surf: avg.omega,
            v_rot_avg_surf: avg.v_rot,
            r_phot_cm,
        }))
    }

    /// Clears try-local caches (`products`, `first_half`, `kit`) when a try
    /// is abandoned, the engine is restored to a saved state (such as an
    /// implicit-RLOF redo at the same `(age, dt)` with a new mesh or
    /// mass-transfer rate), or the star is remeshed. `st_start` and cell
    /// microphysics are kept: `st_start` preserves `prev_mesh` across retries
    /// of the same step, and `cells` is keyed by the full cell state bits.
    pub fn clear_try(&self) {
        *self
            .products
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .first_half
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
        *self
            .kit
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) = None;
    }

    /// The products formed for `state` over `dt`.
    fn products_for(
        &self,
        state: &State,
        dt: f64,
    ) -> Result<RotationProducts, EngineError> {
        let key = (state.age.to_bits(), dt.to_bits());
        let held = self
            .products
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        match held.as_ref() {
            Some(p) if p.key == key => Ok(p.clone()),
            _ => Err(hook_error(
                "omega mix: no mixing information formed for this try".into(),
            )),
        }
    }

    /// The held inputs of the try `(age, dt)`, when following.
    fn kit_for(
        &self,
        state: &State,
        dt: f64,
    ) -> Option<Arc<crate::rotation_follow::FollowKit>> {
        if !self.follow {
            return None;
        }
        let key = (state.age.to_bits(), dt.to_bits());
        self.kit
            .lock()
            .ok()
            .and_then(|k| k.as_ref().filter(|k| k.key == key).cloned())
    }

    /// The first half of the try's angular-momentum transport, over
    /// `dt / 2` (`evolve.f90:648-654`), once per try and only with
    /// `premix_omega`; after the try's mixing information.
    ///
    /// # Errors
    /// As [`crate::omega_step::solve_omega_mix`] (with `"(retry)"` convergence
    /// failures returned as recoverable
    /// [`spyres_next_engine::error::SolveError::Diverged`]), and the
    /// conservation retry ([`crate::omega_step::check_j`]).
    pub fn first_half<P: MathPolicy>(
        &self,
        state: &mut State,
        rot: &StructureRotation,
        dt: f64,
    ) -> Result<Option<crate::omega_step::MeanSpeciesD>, EngineError> {
        if !self.premix_omega {
            return Ok(None);
        }
        let bits = |s: &State| -> Vec<u64> {
            s.j_rot
                .as_deref()
                .unwrap_or_default()
                .iter()
                .map(|v| v.to_bits())
                .collect()
        };
        let key = (state.age.to_bits(), dt.to_bits());
        let mut done = self
            .first_half
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        let now = bits(state);
        if let Some(f) = done.as_ref().filter(|f| f.key == key) {
            if f.after == now {
                return Ok(f.species_d.clone()); // a later pass of the try
            }
            // A pass of the same try whose `j_rot` is neither the start's
            // nor the first half's would take the first half twice.
            if f.before != now {
                return Err(hook_error(
                    "omega mix: a later pass of the try reached the first \
                     half with j_rot changed since it ran"
                        .into(),
                ));
            }
        }
        let p = self.products_for(state, dt)?;
        let kit = self.kit_for(state, dt);
        let mstar_dot = f64::from_bits(
            self.mstar_dot.load(std::sync::atomic::Ordering::Acquire),
        );
        let surf = self.torque_surface::<P>(state, rot, &p)?;
        let record_d = self.species_d_follow && kit.is_some();
        let (totals, _, mean_d) =
            crate::omega_step::solve_omega_mix_with_torque_and_species::<P>(
                state,
                rot,
                &p,
                0.5 * dt,
                kit.as_deref(),
                self.other_torque.as_ref().map(|s| &s.0),
                mstar_dot,
                surf,
                record_d,
            )
            .map_err(omega_mix_error)?;
        // Matches MESA `solve_omega_mix.f90:293-305`: external torques
        // intentionally change `J_tot`.
        if self.other_torque.is_none() {
            crate::omega_step::check_j(totals, self.j_limits)?;
        }
        *done = Some(FirstHalf {
            key,
            before: now,
            after: bits(state),
            species_d: mean_d.clone(),
        });
        Ok(mean_d)
    }

    /// The second half after the try's last structure solve
    /// (`do_mix_omega`, `struct_burn_mix.f90:228-249`): over `dt / 2` with
    /// `premix_omega`, else over `dt`.
    ///
    /// # Errors
    /// As [`Self::first_half`].
    pub fn second_half<P: MathPolicy>(
        &self,
        state: &mut State,
        rot: &StructureRotation,
        dt: f64,
    ) -> Result<(), EngineError> {
        let p = self.products_for(state, dt)?;
        let kit = self.kit_for(state, dt);
        let h = if self.premix_omega { 0.5 * dt } else { dt };
        let mstar_dot = f64::from_bits(
            self.mstar_dot.load(std::sync::atomic::Ordering::Acquire),
        );
        let surf = self.torque_surface::<P>(state, rot, &p)?;
        let (totals, end) =
            crate::omega_step::solve_omega_mix_with_torque::<P>(
                state,
                rot,
                &p,
                h,
                kit.as_deref(),
                self.other_torque.as_ref().map(|s| &s.0),
                mstar_dot,
                surf,
            )
            .map_err(omega_mix_error)?;
        if self.other_torque.is_none() {
            crate::omega_step::check_j(totals, self.j_limits)?;
        }
        let fault = self.retry_fault.try_update(
            std::sync::atomic::Ordering::Relaxed,
            std::sync::atomic::Ordering::Relaxed,
            |n| n.checked_sub(1),
        );
        if fault.is_ok() {
            crate::diag::set("omega_mix", "retry: lab fault injection".into());
            return Err(EngineError::Solve(
                spyres_next_engine::error::SolveError::Diverged {
                    iteration: 0,
                    detail: None,
                },
            ));
        }
        if let Ok(mut done) = self.first_half.lock() {
            *done = None;
        }
        // The try converged and angular-momentum transport succeeded: this
        // try's `D_ST`, `nu_ST` (or the last substep's when following,
        // `#2394`) become the step's start information (`struct_burn_mix.f90:
        // 191-202`). Committed only after `solve_omega_mix`, `check_j`, and
        // fault injection all succeed so a failed or retried try leaves
        // `st_start` and `first_half` untouched.
        let (d_st, nu_st) = end.unwrap_or((p.d_st, p.nu_st));
        {
            let xm: f64 = state.dm.iter().sum();
            let mut st = self
                .st_start
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            st.converged(StInfo {
                step_age: p.key.0,
                dq: state.dm.iter().map(|d| d / xm).collect(),
                d_st,
                nu_st,
            });
        }
        Ok(())
    }

    /// Logs once how far `Cv` from the identity `cp - P chi_T^2 / (rho T
    /// chi_rho)` is from the EOS's `Cv` over the star (lab check, whether
    /// the extra EOS call can go).
    fn log_cv(
        cv: &[f64],
        derived: &Derived,
        peos: &[f64],
        rho: &[f64],
        temp: &[f64],
    ) {
        let (cp, chi_t, chi_rho) = (
            &derived.eos.cp.val,
            &derived.eos.chi_t.val,
            &derived.eos.chi_rho.val,
        );
        let (mut worst, mut at, mut unset) = (0.0_f64, 0, 0);
        for k in 0..cv.len() {
            if cv[k] == 0.0 || !cv[k].is_finite() {
                unset += 1;
                continue;
            }
            let id = cp[k]
                - peos[k] * chi_t[k] * chi_t[k]
                    / (rho[k] * temp[k] * chi_rho[k]);
            let rel = ((id - cv[k]) / cv[k]).abs();
            if rel.is_nan() || rel > worst {
                worst = rel;
                at = k;
            }
        }
        eprintln!(
            "rotation mixing: Cv identity vs EOS Cv, worst relative \
             difference {worst:e} at cell {at} of {}, {unset} cells with \
             EOS Cv zero or not finite",
            cv.len()
        );
    }

    /// `eps_nuc`, the reaction neutrinos and `Cv` of each cell of `state`,
    /// reused while its inputs are the same.
    fn cell_micro<P: MathPolicy>(
        &self,
        state: &State,
    ) -> Result<CellMicro, String> {
        let inputs = cell_inputs(state);
        if let Some((i, c)) = self
            .cells
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .as_ref()
        {
            if *i == inputs {
                return Ok(c.clone());
            }
        }
        let out = self.eval_cells::<P>(state)?;
        *self
            .cells
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner) =
            Some((inputs, out.clone()));
        Ok(out)
    }

    /// [`Self::cell_micro`] evaluated.
    fn eval_cells<P: MathPolicy>(
        &self,
        state: &State,
    ) -> Result<CellMicro, String> {
        let nz = state.n_zones();
        let ns = state.x.n_species();
        let eta = self.net.eta_of(state)?;
        let net = self.net.network();
        let mut ws = net.workspace();
        let mut zn = spyres_next_net::provider::ZoneNet::default();
        let (mut eps, mut neu, mut cv) =
            (vec![0.0; nz], vec![0.0; nz], vec![0.0; nz]);
        let mut xa = vec![0.0; ns];
        let ht = spyres_next_eos::FastEos::ht()
            .map_err(|e| format!("rotation mixing: EOS table: {e}"))?;
        for k in 0..nz {
            for (s, v) in xa.iter_mut().enumerate() {
                *v = state.x.get(s, k);
            }
            let (abar, zbar) = self.net.species.abar_zbar(&state.x, k);
            net.eval_zone::<P>(
                &mut ws,
                &xa,
                state.ln_rho[k],
                state.ln_t[k],
                abar,
                zbar,
                eta[k],
                &mut zn,
            )
            .map_err(|e| format!("rotation mixing: network at {k}: {e}"))?;
            eps[k] = zn.eps_nuc;
            neu[k] = zn.eps_neu_total;
            // The combined table route fills no `Cv`; MESA's `eosDT_get`
            // at the cell's `rho`, `logRho = lnd/ln10`, `T`, `logT`
            // (`micro.f90:349`) gives it.
            let r = spyres_eos::eos_dt_get_with_logs(
                ht,
                P::exp(state.ln_rho[k]),
                state.ln_rho[k] / spyres_const::LN10,
                P::exp(state.ln_t[k]),
                state.ln_t[k] / spyres_const::LN10,
                self.eos.chem_id(),
                &xa,
                self.eos.cfg(),
            )
            .map_err(|e| format!("rotation mixing: EOS at {k}: {e}"))?;
            cv[k] = r.res[spyres_eos::I_CV];
        }
        Ok((eps, neu, cv))
    }

    /// The rotational coefficients of `state` and their hand-over to the
    /// table `t` (`mix_info.f90:281-299`): `D_mix` becomes the
    /// coefficients' `D_mix`, zeroed below `1e-10`, `cdc = D_mix (4 pi r^2
    /// rho_face)^2` with MESA's face density by `dq` (`:116-121`), the class
    /// [`MixClass::Rotation`] where the rotational part exceeds the rest,
    /// and `cdc(1) = cdc(2)`. `glc` is the smoothed `brunt_B`; `dt` the
    /// try's step (s). The products are kept for the try's first pass.
    ///
    /// # Errors
    /// No `j_rot`, an empty `glc`, a refused setting, or MESA's error
    /// paths in the coefficients.
    #[allow(clippy::too_many_lines)]
    pub fn apply<P: MathPolicy>(
        &self,
        t: &mut MixTable,
        state: &State,
        derived: &Derived,
        rot: &StructureRotation,
        glc: &[f64],
        dt: f64,
    ) -> Result<RotMix, String> {
        let nz = state.n_zones();
        let j_rot = state.j_rot.as_deref().ok_or_else(|| {
            "rotation mixing: rotation is on but the state carries no j_rot"
                .to_owned()
        })?;
        let glc = resolve_brunt_b(glc, nz, || {
            crate::ledoux_term::composition_term::<P>(
                state,
                derived,
                &self.eos,
                self.brunt_b_smoothing,
            )
        })?;
        self.controls.check(&[])?;
        let m = enclosed_masses(state);
        let info = RotationInfo::form::<P>(
            &t.r,
            &m,
            j_rot,
            crate::consts::G,
            &rot.controls,
        );
        let (gd, gt) = set_grads(&t.ln_peos, &t.ln_d, &t.ln_t);
        let kap = &derived.kap.kap.val;
        let tau = tau_faces(
            &rmid::<P>(&t.r, state.inner.r),
            &state.dm,
            kap,
            self.tau_surf,
        )?;
        let temp: Vec<f64> = t.ln_t.iter().map(|v| P::exp(*v)).collect();
        let gamma1 = &derived.eos.gamma1.val;
        let csound: Vec<f64> = (0..nz)
            .map(|k| {
                let cs2 = gamma1[k] * t.peos[k] / t.rho[k];
                if cs2 < 0.0 {
                    Err(format!("rotation mixing: csound^2 {cs2} at {k}"))
                } else {
                    Ok(cs2.sqrt())
                }
            })
            .collect::<Result<_, _>>()?;
        let (abar, zbar): (Vec<f64>, Vec<f64>) = (0..nz)
            .map(|k| self.net.species.abar_zbar(&state.x, k))
            .unzip();
        let (eps_nuc, eps_neu, cv) = self.cell_micro::<P>(state)?;
        if !self
            .cv_logged
            .swap(true, std::sync::atomic::Ordering::Relaxed)
        {
            Self::log_cv(&cv, derived, &t.peos, &t.rho, &temp);
        }
        let types: Vec<MixingType> =
            t.class.iter().map(|c| mixing_type(*c)).collect();
        let d_non_rot = t.d.clone();
        let cgrav = vec![crate::consts::G; nz];
        let x = RotMixInput {
            r: &t.r,
            m: &m,
            q: &t.q,
            lum: &state.lum,
            j_rot,
            omega: &info.omega,
            grad_t: &t.grad_t,
            grada_face: &t.grada,
            grav: &t.grav,
            cgrav: &cgrav,
            grad_density: &gd,
            grad_temperature: &gt,
            smoothed_brunt_b: &glc,
            mixing_type: &types,
            tau: &tau,
            ln_t: &t.ln_t,
            rho: &t.rho,
            t: &temp,
            peos: &t.peos,
            csound: &csound,
            cp: &derived.eos.cp.val,
            cv: &cv,
            chi_rho: &derived.eos.chi_rho.val,
            chi_t: &derived.eos.chi_t.val,
            abar: &abar,
            zbar: &zbar,
            opacity: kap,
            gamma1,
            eps_nuc: &eps_nuc,
            eps_nuc_neu_total: &eps_neu,
            non_nuc_neu: &derived.neu.eps_neu.val,
            dm: &state.dm,
            dq: &t.dq,
            d_mix_non_rotation: &d_non_rot,
            r_center: state.inner.r,
            dt,
            mstar_old: m[0],
        };
        // The previous step's start information: moved there when this
        // try is the first of a new step (`evolve.f90:1859-1879`).
        let prev_mesh = self
            .st_start
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner)
            .begin_try(state.age.to_bits());
        let prev = st_previous(prev_mesh.as_ref(), self.doing_relax);
        let cfg = &self.kap;
        let kap_cond = |zbar: f64, lg_rho: f64, lg_t: f64| {
            spyres_kap::conduction::do_electron_conduction(
                cfg, zbar, lg_rho, lg_t,
            )
            .map(|v| v.0)
            .map_err(|e| e.to_string())
        };
        let out = rotation_mixing(&x, &self.controls, &prev, &kap_cond)?;
        if self.follow {
            let key = (state.age.to_bits(), dt.to_bits());
            let mut k = self
                .kit
                .lock()
                .unwrap_or_else(std::sync::PoisonError::into_inner);
            if k.as_ref().is_none_or(|k| k.key != key) {
                *k = Some(Arc::new(crate::rotation_follow::FollowKit::new(
                    &x,
                    &info.i_rot,
                    &self.controls,
                    &self.kap,
                    key,
                )));
            }
        }
        for k in 1..nz {
            let mut d = out.d_mix[k];
            if d < 1e-10 {
                d = 0.0;
            }
            t.d[k] = d;
            let rho_face = (t.dq[k - 1] * t.rho[k] + t.dq[k] * t.rho[k - 1])
                / (t.dq[k - 1] + t.dq[k]);
            let f = PI4 * t.r[k] * t.r[k] * rho_face;
            t.cdc[k] = d * (f * f);
            if d != 0.0 && d_non_rot[k] < out.d_mix_rotation[k] {
                t.class[k] = MixClass::Rotation;
            }
        }
        t.cdc[0] = t.cdc[1];
        let key = (state.age.to_bits(), dt.to_bits());
        let mut held = self
            .products
            .lock()
            .unwrap_or_else(std::sync::PoisonError::into_inner);
        if held.as_ref().is_none_or(|p| p.key != key) {
            *held = Some(RotationProducts {
                key,
                am_nu_omega: out.am_nu_omega.clone(),
                am_nu_j: out.am_nu_j.clone(),
                d_es: out.d_es.clone(),
                d_st: out.d_st.clone(),
                nu_st: out.nu_st.clone(),
                d_mix: out.d_mix.clone(),
                d_mix_rotation: out.d_mix_rotation.clone(),
                opacity: self.other_torque.is_some().then(|| kap.to_vec()),
            });
        }
        Ok(out)
    }
}

impl crate::mixing::ConvectiveMixing {
    /// [`RotationHook::first_half`] with rotation on.
    pub(crate) fn omega_first_half<P: MathPolicy>(
        &self,
        state: &mut State,
        dt: f64,
    ) -> Result<Option<crate::omega_step::MeanSpeciesD>, EngineError> {
        match (&self.rotation_hook, &self.rotation) {
            (Some(h), Some(r)) => h.first_half::<P>(state, r, dt),
            _ => Ok(None),
        }
    }

    /// [`RotationHook::second_half`] with rotation on.
    pub(crate) fn omega_second_half<P: MathPolicy>(
        &self,
        state: &mut State,
        dt: f64,
    ) -> Result<(), EngineError> {
        match (&self.rotation_hook, &self.rotation) {
            (Some(h), Some(r)) => h.second_half::<P>(state, r, dt),
            _ => Ok(()),
        }
    }
}

/// Uses precomputed `glc` under Ledoux, computes `smoothed_brunt_B` when
/// `glc` is empty under Schwarzschild (`calculate_Brunt_B = .true.`,
/// `hydro_vars.f90:1079-1094`), and rejects mismatched non-empty lengths.
fn resolve_brunt_b<'a>(
    glc: &'a [f64],
    nz: usize,
    compute: impl FnOnce() -> Result<Vec<f64>, String>,
) -> Result<std::borrow::Cow<'a, [f64]>, String> {
    if glc.len() == nz {
        Ok(std::borrow::Cow::Borrowed(glc))
    } else if glc.is_empty() {
        let v = compute()?;
        if v.len() != nz {
            return Err(format!(
                "rotation mixing: computed smoothed brunt_B length {} != nz {nz}",
                v.len()
            ));
        }
        Ok(std::borrow::Cow::Owned(v))
    } else {
        Err(format!(
            "rotation mixing: smoothed brunt_B length {} != nz {nz}",
            glc.len()
        ))
    }
}

#[cfg(test)]
mod st_start_tests {
    use super::{resolve_brunt_b, st_previous, StInfo, StStart};

    fn info(age: f64, v: f64) -> StInfo {
        StInfo {
            step_age: age.to_bits(),
            dq: vec![0.25, 0.5, 0.25],
            d_st: vec![v, 2.0 * v, 3.0 * v],
            nu_st: vec![10.0 * v, 20.0 * v, 30.0 * v],
        }
    }

    fn bits(i: &StInfo) -> Vec<u64> {
        i.dq.iter()
            .chain(&i.d_st)
            .chain(&i.nu_st)
            .map(|x| x.to_bits())
            .collect()
    }

    #[test]
    fn the_first_model_of_a_run_has_no_start_information_and_no_smoothing() {
        let mut st = StStart::default();
        let pm = st.begin_try(0.0_f64.to_bits());
        assert!(pm.is_none());
        assert!(!st_previous(pm.as_ref(), false).active);
    }

    #[test]
    fn a_new_step_reads_the_converged_try_of_the_step_before() {
        let mut st = StStart::default();
        let _ = st.begin_try(0.0_f64.to_bits());
        st.converged(info(0.0, 1.0));
        let pm = st.begin_try(1.0_f64.to_bits()).expect("start information");
        assert_eq!(bits(&pm), bits(&info(0.0, 1.0)));
        assert!(st_previous(Some(&pm), false).active);
    }

    #[test]
    fn a_retried_try_leaves_the_start_values_unchanged_bit_for_bit() {
        let mut st = StStart::default();
        let _ = st.begin_try(0.0_f64.to_bits());
        st.converged(info(0.0, 1.0));
        let first = st.begin_try(1.0_f64.to_bits()).expect("first try");
        // The try converges, then the step is retried at the same start.
        st.converged(info(1.0, 7.0));
        let retry = st.begin_try(1.0_f64.to_bits()).expect("retry");
        assert_eq!(bits(&first), bits(&retry));
        // The retry's converged try is what the next step reads.
        st.converged(info(1.0, 3.0));
        let next = st.begin_try(2.0_f64.to_bits()).expect("next step");
        assert_eq!(bits(&next), bits(&info(1.0, 3.0)));
    }

    #[test]
    fn a_relax_run_does_not_smooth() {
        let i = info(0.0, 1.0);
        assert!(!st_previous(Some(&i), true).active);
    }

    #[test]
    fn resolve_brunt_b_reuses_ledoux_computes_empty_and_rejects_mismatch() {
        let given = vec![1.0, 2.0, 3.0];
        let out = resolve_brunt_b(&given, 3, || panic!("must not compute"))
            .expect("ledoux");
        assert_eq!(&*out, &[1.0, 2.0, 3.0]);

        let out =
            resolve_brunt_b(&[], 3, || Ok(vec![4.0, 5.0, 6.0])).expect("empty");
        assert_eq!(&*out, &[4.0, 5.0, 6.0]);

        assert!(resolve_brunt_b(&[1.0, 2.0], 3, || Ok(vec![0.0; 3])).is_err());
        assert!(resolve_brunt_b(&[], 3, || Ok(vec![0.0; 2])).is_err());
    }

    #[test]
    fn omega_mix_retry_errors_become_recoverable_diverged_and_others_stay_fatal(
    ) {
        use spyres_next_engine::error::{EngineError, SolveError};

        for msg in [
            "omega mix: no convergence in the allowed number of iterations \
             (retry)",
            "omega mix: num_iters == max_iters_per_substep (retry)",
        ] {
            match super::omega_mix_error(msg.to_owned()) {
                EngineError::Solve(se) => {
                    assert!(se.is_recoverable(), "must be recoverable: {se}");
                    assert_eq!(
                        se,
                        SolveError::Diverged {
                            iteration: 0,
                            detail: Some(msg.to_owned()),
                        }
                    );
                }
                other => panic!(
                    "expected recoverable SolveError::Diverged for `{msg}`, \
                     got {other:?}"
                ),
            }
        }

        for msg in [
            "omega mix: the state carries no j_rot",
            "omega mix: viscosities of 3 faces for 8",
            "omega mix: omega(1) = NaN",
        ] {
            match super::omega_mix_error(msg.to_owned()) {
                EngineError::Component {
                    component: "star-rotation-mixing",
                    message,
                } => assert_eq!(message, msg),
                other => panic!(
                    "expected fatal EngineError::Component for `{msg}`, \
                     got {other:?}"
                ),
            }
        }
    }

    #[test]
    fn thomas_zero_pivots_from_mix_omega_map_to_recoverable_diverged() {
        use spyres_next_engine::error::{EngineError, SolveError};

        use crate::omega_mix::mix_omega;

        let errs = [
            mix_omega(
                &[2.0, 3.0],
                &[1.0, 1.0],
                &[2.0, 2.0],
                &[-1.0, 0.0],
                &[0.0, 0.0],
                4.0,
            )
            .expect_err("interior zero pivot"),
            mix_omega(
                &[1.0, 2.0, 3.0],
                &[1.0, 1.0, 1.0],
                &[2.0, 2.0, 1.0],
                &[0.0, -1.0, 0.0],
                &[0.0, 0.0, 0.0],
                4.0,
            )
            .expect_err("final-face zero pivot"),
        ];
        for msg in errs {
            assert!(msg.contains("zero pivot"), "{msg}");
            match super::omega_mix_error(msg.clone()) {
                EngineError::Solve(se) => {
                    assert!(se.is_recoverable(), "must be recoverable: {se}");
                    assert_eq!(
                        se,
                        SolveError::Diverged {
                            iteration: 0,
                            detail: Some(msg),
                        }
                    );
                }
                other => panic!(
                    "expected recoverable SolveError::Diverged for zero \
                     pivot, got {other:?}"
                ),
            }
        }
    }
}
